// Lifting a recovered handler Region to LLVM IR (stage 2 of devirtualization).
//
// lift_region turns a Region (region.cpp) into one function
// `i64 @f(ptr state, ptr mem)` with one basic block per native instruction,
// wired by the region's own static edges, that returns the guest address the
// VM dispatches to next (or kRegionFault). With the VM's bookkeeping
// registers concrete it then folds to a fixpoint: -O2, constant reads of
// read-only image memory, and a stack window that turns constant-address
// stack traffic into IR-visible memory so pushes forward to pops. Optional
// leaf-helper inlining happens before the fixpoint; MBA and carry-loop
// folding follow it.
//
// append_native_region (native_region.hpp) is the other entry point: it adds
// regions to one shared, unoptimized function under a rollback transaction
// so overlapping handlers share IR (used by NativeHandlerCache, explore.cpp).

#include "taroo/devirt/lift.hpp"
#include "native_region.hpp"

#include "taroo/analysis/mba.hpp"
#include "taroo/lift/optimize.hpp"
#include "taroo/lift/runtime.hpp"
#include "taroo/lift/translator.hpp"

#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/ValueHandle.h>
#include <llvm/Support/ModRef.h>
#include <llvm/Transforms/Utils/Cloning.h>

#include <algorithm>
#include <format>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <vector>

namespace taroo::devirt {

std::map<std::uint32_t, std::uint64_t> concrete_registers(
    const lift::StateLayout &layout, const std::map<std::string, std::uint64_t> &by_name) {
    std::map<std::uint32_t, std::uint64_t> out;
    for (const auto &[name, value] : by_name)
        if (auto reg = layout.registers().find(name)) out.emplace(*reg, value);
    return out;
}

namespace {

/// The fixed-width runtime accessors, `__taroo_read_<N>` and
// `__taroo_write_<N>` (see taroo/lift/runtime.hpp), share these prefixes.
constexpr llvm::StringLiteral kReadPrefix = "__taroo_read_";
constexpr llvm::StringLiteral kWritePrefix = "__taroo_write_";

llvm::StringRef runtime_name(std::string_view name) { return {name.data(), name.size()}; }

// Optimize/rewrite rounds lift_region runs before it stops looking for a
// fixpoint. Each round can only expose constants the previous one forwarded,
// and real handlers settle in two or three.
constexpr int kMaxFoldRounds = 8;

// Bytes fetched to translate one native instruction: enough for the longest
// x86-64 encoding (15 bytes; AArch64 needs 4), rounded up. region.cpp walks
// with exactly 15; a decoded instruction is never longer than either.
constexpr std::size_t kInstructionFetchBytes = 16;

// Loads from non-writable image memory read what the image holds: the
// protector cannot write there, so the bytecode stream is a constant. The
// runtime read calls are rewritten in place, before anything else runs.
std::size_t fold_image_reads(llvm::Function &fn, const image::BinaryImage &image) {
    std::size_t folded = 0;
    std::vector<llvm::CallInst *> reads;
    for (llvm::BasicBlock &block : fn)
        for (llvm::Instruction &inst : block)
            if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst))
                if (const llvm::Function *callee = call->getCalledFunction();
                    callee && callee->getName().starts_with(kReadPrefix))
                    reads.push_back(call);
    for (llvm::CallInst *call : reads) {
        if (call->arg_size() < 2) continue;
        auto *address = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1));
        auto *type = llvm::dyn_cast<llvm::IntegerType>(call->getType());
        if (address == nullptr || type == nullptr) continue;
        const unsigned bits = type->getBitWidth();
        if (bits == 0 || bits % 8 != 0 || bits > 64) continue;
        const std::uint64_t at = address->getZExtValue();
        const unsigned width = bits / 8;
        // Every byte must be read-only, not just the first: a read at the end
        // of a read-only segment can run on into an adjacent writable one,
        // whose runtime contents the image does not know.
        bool constant = at <= UINT64_MAX - (width - 1);
        for (unsigned i = 0; i < width && constant; ++i) {
            const image::Segment *segment = image.segment_at(at + i);
            constant = segment != nullptr && !image::has(segment->perms, image::Perm::Write);
        }
        if (!constant) continue;
        std::uint8_t bytes[8] = {};
        if (!image.read(at, {bytes, width})) continue;
        std::uint64_t value = 0;
        for (unsigned i = 0; i < width; ++i) value |= std::uint64_t{bytes[i]} << (8 * i);
        call->replaceAllUsesWith(llvm::ConstantInt::get(type, value));
        call->eraseFromParent();
        ++folded;
    }
    return folded;
}

// One runtime memory call that falls inside the stack window.
struct WindowAccess {
    enum class Kind { Read, Write, ReadBytes, WriteBytes };
    llvm::CallInst *call = nullptr;
    Kind kind = Kind::Read;
    std::uint64_t offset = 0; // from the window's low end
    std::uint64_t size = 0;   // bytes
};

// A runtime read or write call (scalar or byte-buffer) and what is known of
// its extent. A byte-buffer call whose buffer lies in the window or its entry
// snapshot (the entry seed, however the optimizer reshaped it) is not one:
// rewritten onto the window it would become a self-copy.
struct RuntimeAccess {
    llvm::CallInst *call = nullptr;
    WindowAccess::Kind kind = WindowAccess::Kind::Read;
    std::optional<std::uint64_t> address; // when constant
    std::optional<std::uint64_t> size;    // bytes, when constant
    bool writes() const {
        return kind == WindowAccess::Kind::Write || kind == WindowAccess::Kind::WriteBytes;
    }
};

std::optional<RuntimeAccess> runtime_access(llvm::CallInst &call, const llvm::Value *window,
                                            const llvm::Value *snapshot) {
    const llvm::Function *callee = call.getCalledFunction();
    if (callee == nullptr) return std::nullopt;
    const llvm::StringRef name = callee->getName();
    RuntimeAccess access{&call};
    if (name == runtime_name(lift::runtime::kReadBytes) || name == runtime_name(lift::runtime::kWriteBytes)) {
        access.kind = name == runtime_name(lift::runtime::kWriteBytes) ? WindowAccess::Kind::WriteBytes
                                                                       : WindowAccess::Kind::ReadBytes;
        if (call.arg_size() != 4 || !call.getArgOperand(2)->getType()->isPointerTy()) return std::nullopt;
        const llvm::Value *buffer = llvm::getUnderlyingObject(call.getArgOperand(2));
        if (buffer != nullptr && (buffer == window || buffer == snapshot)) return std::nullopt;
        if (const auto *length = llvm::dyn_cast<llvm::ConstantInt>(call.getArgOperand(3));
            length != nullptr && length->getValue().getActiveBits() <= 64)
            access.size = length->getZExtValue();
    } else {
        llvm::StringRef width = name;
        if (width.consume_front(kWritePrefix)) access.kind = WindowAccess::Kind::Write;
        else if (width.consume_front(kReadPrefix)) access.kind = WindowAccess::Kind::Read;
        else return std::nullopt;
        unsigned bits = 0;
        if (width.getAsInteger(10, bits) || bits == 0 || bits % 8 != 0) return std::nullopt;
        if (call.arg_size() < (access.writes() ? 3u : 2u)) return std::nullopt;
        access.size = bits / 8;
    }
    if (const auto *address = llvm::dyn_cast<llvm::ConstantInt>(call.getArgOperand(1)))
        access.address = address->getZExtValue();
    return access;
}

// `call` as an access wholly inside [low, high) at a constant address, which
// can become a load, store or memmove on the window, or nothing.
std::optional<WindowAccess> window_access(llvm::CallInst &call, std::uint64_t low, std::uint64_t high,
                                          const llvm::Value *window, const llvm::Value *snapshot) {
    auto access = runtime_access(call, window, snapshot);
    if (!access || !access->address || !access->size || *access->size == 0) return std::nullopt;
    // The rewrite replaces a read with an integer load.
    if (access->kind == WindowAccess::Kind::Read && !call.getType()->isIntegerTy()) return std::nullopt;
    const std::uint64_t at = *access->address, size = *access->size;
    if (at < low || at >= high || high - at < size) return std::nullopt;
    return WindowAccess{&call, access->kind, at - low, size};
}

// Whether some runtime access in `fn` keeps the window from being a faithful
// mirror of the guest stack, so that no access may move onto it yet:
//  - a write whose address is not a constant. It may fold onto a window slot
//    later, but until then LLVM sees it as touching inaccessible memory
//    only, so -O2 would forward a window store past it to a later window
//    load and keep the stale value. (A read at an unknown address does no
//    harm: should its address fold into the window, a later round rewrites
//    it, where it stands, onto the window.)
//  - a write of unknown length, which may reach into the window;
//  - an access at a constant address that straddles an edge of the window,
//    or a read the rewrite cannot replace: either would bypass the mirror.
// Waiting is all it takes: the rounds stop once nothing changes, and the
// window then stays unused.
bool blocks_window(llvm::Function &fn, std::uint64_t low, std::uint64_t high, const llvm::Value *window,
                   const llvm::Value *snapshot) {
    for (llvm::BasicBlock &block : fn)
        for (llvm::Instruction &inst : block) {
            auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
            auto access = call ? runtime_access(*call, window, snapshot) : std::nullopt;
            if (!access) continue;
            if (access->writes() && (!access->address || !access->size)) return true;
            if (!access->address || !access->size || *access->size == 0) continue;
            const std::uint64_t at = *access->address, size = *access->size;
            const bool starts_inside = at >= low && at < high;
            const bool reaches_in = at < low && low - at < size;
            if (reaches_in || (starts_inside && high - at < size)) return true;
            if (starts_inside && !window_access(*call, low, high, window, snapshot)) return true;
        }
    return false;
}

// Rewrites one window access into a load, store or memmove on `window`.
void rewrite_window_access(const WindowAccess &access, llvm::Value *window) {
    llvm::CallInst *call = access.call;
    llvm::IRBuilder<> b(call);
    llvm::Value *slot = b.CreateConstGEP1_64(b.getInt8Ty(), window, access.offset);
    switch (access.kind) {
    case WindowAccess::Kind::WriteBytes:
        b.CreateMemMove(slot, llvm::MaybeAlign(1), call->getArgOperand(2), llvm::MaybeAlign(1), access.size);
        break;
    case WindowAccess::Kind::ReadBytes:
        b.CreateMemMove(call->getArgOperand(2), llvm::MaybeAlign(1), slot, llvm::MaybeAlign(1), access.size);
        break;
    case WindowAccess::Kind::Write:
        // The value is the third argument, an i<N> per the runtime contract.
        b.CreateAlignedStore(call->getArgOperand(2), slot, llvm::MaybeAlign(1));
        break;
    case WindowAccess::Kind::Read: {
        llvm::Type *type = b.getIntNTy(static_cast<unsigned>(access.size * 8));
        llvm::Value *value = b.CreateAlignedLoad(type, slot, llvm::MaybeAlign(1));
        call->replaceAllUsesWith(b.CreateZExtOrTrunc(value, call->getType()));
        break;
    }
    }
    call->eraseFromParent();
}

// An opaque call that reads the window before every return while rewriting
// rounds remain. It is never part of the result: StackWindow::finish erases it.
constexpr llvm::StringLiteral kStackKeepAlive = "taroo.devirt.stack_window_keepalive";

// The stack window: the guest stack memory around the concrete stack pointer,
// [low, high), mirrored in one alloca. The runtime read/write calls at
// constant addresses inside it become loads and stores on that alloca. Until
// they do, a store and the load that reads it back are two opaque calls and
// nothing connects them, so the VM's decode chain cannot fold.
//
// The mirror has to stay faithful across the optimize/rewrite rounds:
//  - It is seeded at entry from runtime memory (`__taroo_read` into an entry
//    snapshot, then copied into the window), so a slot the region never wrote
//    reads its runtime value rather than an uninitialized alloca.
//  - While rounds remain, a keep-alive call before every return reads it, so
//    neither dead-store elimination nor SROA can drop or split it: a store
//    rewritten in one round is still there for a load whose address only
//    becomes constant in a later round.
//  - It is held by identity, never looked up again by name.
//  - No access moves onto it while blocks_window() finds a runtime write
//    whose address has not folded yet, or an access straddling an edge of
//    the window (see there).
// It is a private mirror: stores to it are not written back to runtime
// memory, and runtime calls other than reads and writes (indirect calls,
// opaque intrinsics) neither see nor change it. A region lifted with the
// window is meant to be read, with the stack as the region's scratch space.
// finish() removes the keep-alive calls and optimizes once more, so SROA can
// promote the window. If no read of an unwritten slot survives, the seed
// read is dropped too, with the snapshot or the window it was folded into.
class StackWindow {
public:
    StackWindow(llvm::Function &fn, std::uint64_t low, std::uint64_t high) : fn_(fn), low_(low), high_(high) {}

    // One rewriting round; returns how many accesses moved onto the window.
    std::size_t lower() {
        if (blocks_window(fn_, low_, high_, window_, snapshot_)) return 0;
        std::vector<WindowAccess> accesses;
        for (llvm::BasicBlock &block : fn_)
            for (llvm::Instruction &inst : block)
                if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst))
                    if (auto access = window_access(*call, low_, high_, window_, snapshot_))
                        accesses.push_back(*access);
        if (accesses.empty()) return 0;
        if (!created_) create();
        // The keep-alive calls hold the window; if it is gone anyway, leave
        // the remaining accesses as runtime calls rather than guess.
        if (window_ == nullptr) return 0;
        for (const WindowAccess &access : accesses) rewrite_window_access(access, window_);
        return accesses.size();
    }

    // After the last round: let the optimizer have the window.
    void finish(llvm::Module &module) {
        if (!created_) return;
        if (llvm::Function *keepalive = module.getFunction(kStackKeepAlive)) {
            std::vector<llvm::CallInst *> calls;
            for (llvm::User *user : keepalive->users())
                if (auto *call = llvm::dyn_cast<llvm::CallInst>(user); call && call->getFunction() == &fn_)
                    calls.push_back(call);
            for (llvm::CallInst *call : calls) call->eraseFromParent();
            if (keepalive->use_empty()) keepalive->eraseFromParent();
        }
        lift::optimize(module);
        drop_unread_snapshot();
    }

private:
    void create() {
        created_ = true;
        llvm::Module &module = *fn_.getParent();
        llvm::LLVMContext &ctx = module.getContext();
        llvm::BasicBlock &entry = fn_.getEntryBlock();
        llvm::IRBuilder<> b(&entry, entry.getFirstInsertionPt());
        const std::uint64_t bytes = high_ - low_;
        llvm::Type *type = llvm::ArrayType::get(b.getInt8Ty(), bytes);
        auto *window = b.CreateAlloca(type, nullptr, "vm.stack");
        auto *snapshot = b.CreateAlloca(type, nullptr, "vm.stack.entry");
        b.CreateCall(lift::runtime::read_bytes(module),
                     {fn_.getArg(1), b.getInt64(low_), snapshot, b.getInt64(bytes)});
        b.CreateMemCpy(window, llvm::MaybeAlign(1), snapshot, llvm::MaybeAlign(1), bytes);

        // It reads its argument and has an effect of its own, so it is
        // neither dead nor movable; it does not capture the window, so the
        // optimizer still knows no other call can touch it.
        llvm::FunctionCallee keepalive = module.getOrInsertFunction(
            kStackKeepAlive, llvm::FunctionType::get(b.getVoidTy(), {b.getPtrTy()}, false));
        if (auto *declaration = llvm::dyn_cast<llvm::Function>(keepalive.getCallee())) {
            declaration->addFnAttr(llvm::Attribute::NoUnwind);
            declaration->addFnAttr(llvm::Attribute::WillReturn);
            declaration->setMemoryEffects(llvm::MemoryEffects::argMemOnly(llvm::ModRefInfo::Ref) |
                                          llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::ModRef));
        }
        for (llvm::BasicBlock &block : fn_)
            if (auto *ret = llvm::dyn_cast_or_null<llvm::ReturnInst>(block.getTerminator())) {
                llvm::CallInst *call = llvm::IRBuilder<>(ret).CreateCall(keepalive, {window});
                call->addParamAttr(0, llvm::Attribute::getWithCaptureInfo(ctx, llvm::CaptureInfo::none()));
            }
        window_ = window;
        snapshot_ = snapshot;
    }

    // The seed is needed only while something still reads a window slot the
    // region did not write first. -O2 may have folded the snapshot into the
    // window (memcpy forwarding makes the seed read straight into
    // `vm.stack`), so check whichever of the two allocas survives: one whose
    // only users are seed reads into it is never read, and goes with them.
    void drop_unread_snapshot() {
        for (llvm::Value *held : {static_cast<llvm::Value *>(snapshot_), static_cast<llvm::Value *>(window_)})
            if (auto *alloca = llvm::dyn_cast_or_null<llvm::AllocaInst>(held)) drop_if_only_seeded(*alloca);
    }

    static void drop_if_only_seeded(llvm::AllocaInst &alloca) {
        std::vector<llvm::CallInst *> seeds;
        for (llvm::Use &use : alloca.uses()) {
            auto *call = llvm::dyn_cast<llvm::CallInst>(use.getUser());
            const llvm::Function *callee = call ? call->getCalledFunction() : nullptr;
            // The seed is read_bytes(mem, low, alloca, size): the alloca only
            // as its destination, argument 2.
            if (callee == nullptr || callee->getName() != runtime_name(lift::runtime::kReadBytes) ||
                use.getOperandNo() != 2)
                return;
            seeds.push_back(call);
        }
        for (llvm::CallInst *seed : seeds) seed->eraseFromParent();
        alloca.eraseFromParent();
    }

    llvm::Function &fn_;
    std::uint64_t low_, high_;
    bool created_ = false;
    llvm::WeakTrackingVH window_, snapshot_;
};

// Shared emission code: default lifting still emits every instruction in the
// same order. The cache path supplies only new native blocks and uses the
// region's own membership to retain exactly its original static fault edges.
template<class FindBlock, class ShouldEmit>
Result<std::size_t> emit_native_steps(
    llvm::Module &module, const lift::StateLayout &layout,
    const sem::Lifter &lifter, const image::BinaryImage &image,
    const Region &region, llvm::Function &function, llvm::BasicBlock *unreached,
    const RegionLiftOptions &options, FindBlock &&find_block, ShouldEmit &&should_emit,
    const std::map<std::uint64_t, llvm::Function *> *helpers = nullptr) {
    auto *state = function.getArg(0);
    auto *mem = function.getArg(1);
    auto *i64 = llvm::Type::getInt64Ty(module.getContext());
    std::size_t emitted = 0;
    std::map<std::uint64_t, llvm::BasicBlock *> frontiers;
    lift::FragmentTranslator translator(module, layout);
    // A fault inside the region ends it: there is no answer on that path.
    translator.set_exit_hook([&](lift::Builder &) { return state; });
    translator.set_leave_hook([&](lift::Builder &b) {
        b.CreateRet(llvm::ConstantInt::get(i64, kRegionFault));
    });

    std::uint8_t bytes[kInstructionFetchBytes] = {};
    for (const auto &[address, step] : region.steps) {
        if (!should_emit(address)) continue;
        ++emitted;
        lift::Builder b(find_block(address));
        std::size_t have = sizeof(bytes);
        if (!image.read(address, bytes)) {
            // The region may end beside an unmapped byte. Re-read its available
            // prefix so retained-fragment validation and decoding stay exact.
            for (have = 0; have < sizeof(bytes); ++have)
                if (!image.read(address + have, {&bytes[have], 1})) break;
        }
        const sem::FragmentRef *fragment = nullptr;
        std::optional<sem::Fragment> fresh_fragment;
        if (const auto &saved = step.retained; saved && saved->fragment &&
            saved->arch == lifter.arch() && saved->arch == image.arch() &&
            saved->optimized == lifter.optimizes_fragments() &&
            saved->fragment->address() == address && saved->fragment->length() == step.length &&
            step.length && saved->encoding.size() == step.length && step.length <= have &&
            std::equal(saved->encoding.begin(), saved->encoding.end(), bytes)) {
            fragment = saved->fragment.get();
            if (options.fragment_diagnostics) ++options.fragment_diagnostics->reused_fragments;
        } else {
            if (options.fragment_diagnostics) ++options.fragment_diagnostics->fresh_fragment_lifts;
            auto lifted = lifter.lift_instruction({bytes, have}, address);
            if (!lifted) {
                // Reached only through junk the protector guards (see Region).
                b.CreateBr(unreached);
                continue;
            }
            fresh_fragment.emplace(std::move(*lifted));
            fragment = &*fresh_fragment;
        }
        if (auto ok = translator.emit(b, state, mem, *fragment); !ok) return std::unexpected(ok.error());

        const sem::Control control = fragment->control();
        if (helpers && step.synthetic_flow && control.kind() == archsem::ControlKind::Call) {
            auto call_target = control.successor(archsem::SuccessorRole::CallTarget);
            auto address = call_target ? call_target->address() : std::nullopt;
            auto helper = address ? helpers->find(*address) : helpers->end();
            auto *continuation = find_block(step.address + step.length);
            if (helper != helpers->end() && continuation) {
                // The original CALL was already emitted, including its stack
                // write. The helper's RET loads and pops that exact address.
                auto *target = b.CreateCall(helper->second, {state, mem});
                auto *outside = llvm::BasicBlock::Create(module.getContext(), "helper.unexpected", &function);
                llvm::IRBuilder<>(outside).CreateRet(target);
                b.CreateCondBr(b.CreateICmpEQ(target, b.getInt64(step.address + step.length)), continuation, outside);
                continue;
            }
        }
        auto exit = region.exits.find(address);
        const bool dispatches = exit != region.exits.end() && exit->second == RegionExit::Dispatch;
        if (dispatches) {
            // The one number this region exists to produce: where the VM
            // decided to go. The fragment names it: a computed jump or call
            // carries the target as a value, and so does a `ret`, whose
            // lifted form reads it off the stack. (Only the block-function
            // wrapper stores it to the program counter, and there is no
            // wrapper here.)
            llvm::Value *target = nullptr;
            for (archsem::Successor successor : control.successors())
                if (auto value = successor.target_value()) {
                    target = translator.value(*value);
                    if (target != nullptr) break;
                }
            if (target == nullptr) {
                b.CreateBr(unreached);
                continue;
            }
            target = b.CreateZExtOrTrunc(target, i64);
            if (options.internal_dispatch_targets.empty()) b.CreateRet(target);
            else {
                auto *outside = llvm::BasicBlock::Create(module.getContext(), "dispatch.outside", &function);
                llvm::IRBuilder<>(outside).CreateRet(target);
                std::set<std::uint64_t> added;
                for (auto at : options.internal_dispatch_targets)
                    if (auto *destination = find_block(at); destination && added.insert(at).second) {
                        auto *next = llvm::BasicBlock::Create(module.getContext(), "dispatch.next", &function);
                        b.CreateCondBr(b.CreateICmpEQ(target, llvm::ConstantInt::get(i64, at)), destination, next);
                        b.SetInsertPoint(next);
                    }
                b.CreateBr(outside);
            }
            continue;
        }
        if (step.successors.empty()) {
            b.CreateBr(unreached);
            continue;
        }
        auto block_for = [&](std::uint64_t to) -> llvm::BasicBlock * {
            auto *block = find_block(to);
            if (block) return block;
            if (!options.preserve_static_frontiers) return unreached;
            auto [it, inserted] = frontiers.try_emplace(to, nullptr);
            if (inserted) {
                it->second = llvm::BasicBlock::Create(module.getContext(),
                    std::format("frontier_{:x}", to), &function);
                llvm::IRBuilder<>(it->second).CreateRet(llvm::ConstantInt::get(i64, to));
            }
            return it->second;
        };
        if (step.successors.size() == 1) {
            b.CreateBr(block_for(step.successors.front()));
            continue;
        }
        // A conditional branch: both arms are in the region, and the opaque
        // predicate among them folds once the bookkeeping is concrete. Which
        // arm the condition selects comes from the successor roles, not from
        // the addresses: either arm may be the lower one.
        // The condition is on the edges: a successor is guarded When a value
        // holds or Unless it does. Taking it from there (rather than from the
        // control node, which x86 leaves unset) also says which arm is which:
        // the first guarded successor is the taken arm, and the unguarded one
        // (or a second guarded one) is the fallthrough.
        llvm::Value *cond = nullptr;
        std::optional<std::uint64_t> taken, fallthrough;
        for (archsem::Successor successor : control.successors()) {
            auto to = successor.address();
            if (!to) continue;
            const archsem::Guard guard = successor.guard();
            if (guard != archsem::Guard::When && guard != archsem::Guard::Unless) {
                fallthrough = *to; // unguarded: where it goes otherwise
                continue;
            }
            if (successor.guard_value() == archsem::kNoValue) continue;
            llvm::Value *value = translator.value(successor.guard_value());
            if (value == nullptr) continue;
            if (!value->getType()->isIntegerTy(1))
                value = b.CreateICmpNE(value, llvm::ConstantInt::get(value->getType(), 0));
            if (guard == archsem::Guard::Unless) value = b.CreateNot(value);
            if (cond == nullptr) {
                cond = value;
                taken = *to;
            } else {
                fallthrough = *to;
            }
        }
        if (cond == nullptr || !taken || !fallthrough) {
            // More than two ways out, or a condition or arm the fragment did
            // not name: take neither rather than guess.
            b.CreateBr(unreached);
            continue;
        }
        b.CreateCondBr(cond, block_for(*taken), block_for(*fallthrough));
    }

    return emitted;
}

} // namespace

namespace {
// Translator helper blocks, setup allocas, runtime declarations, and diagnostic
// strings are appended during emission. Roll back all of them on rejection;
// no existing native instruction or synthetic entry branch is rewritten.
class NativeAppendTransaction {
    llvm::Module &module_;
    llvm::Function *last_function_;
    llvm::GlobalVariable *last_global_;
    llvm::Function *function_;
    llvm::BasicBlock *last_block_;
    llvm::Instruction *entry_branch_;
    std::vector<std::pair<llvm::Function *, llvm::AttributeList>> attributes_;
    bool committed_ = false;
public:
    NativeAppendTransaction(llvm::Module &module, llvm::Function *function)
        : module_(module),
          last_function_(module.empty() ? nullptr : &*module.rbegin()),
          last_global_(module.global_empty() ? nullptr : &*std::prev(module.global_end())),
          function_(function), last_block_(function ? &function->back() : nullptr),
          entry_branch_(function ? function->getEntryBlock().getTerminator() : nullptr) {
        for (auto &fn : module) attributes_.emplace_back(&fn, fn.getAttributes());
    }
    ~NativeAppendTransaction() {
        if (committed_) return;
        if (function_) {
            // First sever every edge/SSA use in new blocks, then remove any
            // entry setup instructions their emission introduced.
            auto *first = last_block_->getNextNode();
            for (auto *block = first; block; block = block->getNextNode()) block->dropAllReferences();
            auto &entry = function_->getEntryBlock();
            for (auto it = entry.begin(); it != entry.end();) {
                auto &inst = *it++;
                if (&inst != entry_branch_) inst.dropAllReferences();
            }
            for (auto it = entry.begin(); it != entry.end();) {
                auto &inst = *it++;
                if (&inst != entry_branch_) inst.eraseFromParent();
            }
            while (first) {
                auto *next = first->getNextNode();
                first->eraseFromParent();
                first = next;
            }
        }
        auto new_function = last_function_ ? std::next(last_function_->getIterator()) : module_.begin();
        auto new_global = last_global_ ? std::next(last_global_->getIterator()) : module_.global_begin();
        for (auto it = new_function; it != module_.end(); ++it) it->dropAllReferences();
        for (auto it = new_global; it != module_.global_end(); ++it) it->dropAllReferences();
        while (new_function != module_.end()) {
            auto &function = *new_function++;
            function.eraseFromParent();
        }
        while (new_global != module_.global_end()) {
            auto &global = *new_global++;
            global.eraseFromParent();
        }
        for (const auto &[fn, attributes] : attributes_) fn->setAttributes(attributes);
    }
    void commit() noexcept { committed_ = true; }
};
}

Result<detail::NativeRegionAppend> detail::append_native_region(
    llvm::Module &module, const lift::StateLayout &layout,
    const sem::Lifter &lifter, const image::BinaryImage &image,
    const Region &region, std::string_view name, NativeRegionStorage &storage) {
    if (&layout.type()->getContext() != &module.getContext() || lifter.arch() != image.arch() ||
        layout.registers().arch() != image.arch())
        return make_error(ErrorCode::InvalidArgument, "shared native region context or architecture mismatch");
    if (!region.steps.contains(region.entry))
        return make_error(ErrorCode::InvalidArgument, "shared native region has no entry instruction");
    if (std::ranges::any_of(region.exits, [](const auto &exit) { return exit.second == RegionExit::Budget; }))
        return make_error(ErrorCode::Incomplete, "shared native region has a recovery budget exit");
    if (storage.function && (storage.module != &module || storage.layout != &layout ||
        storage.lifter != &lifter || storage.image != &image || storage.function->getParent() != &module))
        return make_error(ErrorCode::InvalidArgument, "shared native region binding mismatch");
    if (!storage.function && (!storage.blocks.empty() || !storage.shapes.empty() || module.getFunction(name)))
        return make_error(ErrorCode::InvalidArgument, "shared native region storage is not empty");
    if (storage.function) {
        const auto &entry = storage.function->getEntryBlock();
        const auto *branch = llvm::dyn_cast<llvm::BranchInst>(entry.getTerminator());
        if (entry.size() != 1 || !branch || !branch->isUnconditional() ||
            !storage.unreached || storage.unreached->getParent() != storage.function)
            return make_error(ErrorCode::InvalidArgument, "shared native region has entry setup");
    }

    // Only new shapes are retained locally. Existing records are validated in
    // place; no append copies the whole accumulated graph or its map indexes.
    std::map<std::uint64_t, NativeRegionStorage::Shape> new_shapes;
    for (const auto &[at, step] : region.steps) {
        if (step.address != at || !step.length || step.length > kInstructionFetchBytes)
            return make_error(ErrorCode::InvalidArgument, "malformed shared native instruction");
        std::vector<std::uint8_t> encoding(step.length);
        if (!image.read(at, encoding))
            return make_error(ErrorCode::InvalidArgument, "shared native instruction bytes unavailable");
        std::optional<RegionExit> exit;
        if (const auto found = region.exits.find(at); found != region.exits.end()) exit = found->second;
        std::vector<bool> successor_present;
        for (auto target : step.successors) successor_present.push_back(region.steps.contains(target));
        if (const auto found = storage.shapes.find(at); found != storage.shapes.end()) {
            const auto &shape = found->second;
            if (!storage.blocks.contains(at) || shape.length != step.length ||
                shape.successors != step.successors || shape.synthetic_flow != step.synthetic_flow ||
                shape.exit != exit || shape.encoding != encoding || shape.successor_present != successor_present)
                return make_error(ErrorCode::InvalidArgument, "shared native instruction shape or bytes changed");
        } else {
            if (storage.blocks.contains(at))
                return make_error(ErrorCode::InvalidArgument, "shared native instruction missing shape");
            new_shapes.emplace(at, NativeRegionStorage::Shape{
                step.length, step.successors, step.synthetic_flow, exit, std::move(encoding), std::move(successor_present)});
        }
    }

    NativeAppendTransaction transaction(module, storage.function);
    auto *fn = storage.function;
    const bool first = !fn;
    auto *unreached = storage.unreached;
    auto *last_old_block = fn ? &fn->back() : nullptr;
    if (first) {
        auto &context = module.getContext();
        auto *ptr = llvm::PointerType::getUnqual(context);
        fn = llvm::Function::Create(llvm::FunctionType::get(llvm::Type::getInt64Ty(context), {ptr, ptr}, false),
            llvm::Function::ExternalLinkage, name, module);
        fn->getArg(0)->setName("state");
        fn->getArg(1)->setName("mem");
        fn->addParamAttr(0, llvm::Attribute::NoAlias);
        llvm::BasicBlock::Create(context, "entry", fn);
    }
    std::map<std::uint64_t, llvm::BasicBlock *> new_blocks;
    for (const auto &[at, shape] : new_shapes)
        new_blocks.emplace(at, llvm::BasicBlock::Create(module.getContext(), std::format("i_{:x}", at), fn));
    auto find_block = [&](std::uint64_t at) -> llvm::BasicBlock * {
        if (!region.steps.contains(at)) return nullptr;
        if (const auto found = new_blocks.find(at); found != new_blocks.end()) return found->second;
        return storage.blocks.at(at);
    };
    if (first) {
        unreached = llvm::BasicBlock::Create(module.getContext(), "unreached", fn);
        llvm::IRBuilder<>(unreached).CreateRet(llvm::ConstantInt::get(llvm::Type::getInt64Ty(module.getContext()), kRegionFault));
        lift::Builder(&fn->getEntryBlock()).CreateBr(find_block(region.entry));
    }
    RegionLiftOptions options;
    options.optimize = options.deobfuscate = options.fold_image_reads = options.stack_memory = false;
    auto emitted = emit_native_steps(module, layout, lifter, image, region, *fn, unreached,
        options, find_block, [&](std::uint64_t at) { return new_blocks.contains(at); });
    if (!emitted) return std::unexpected(emitted.error());
    if (fn->getEntryBlock().size() != 1)
        return make_error(ErrorCode::Unsupported, "shared native emission introduced entry setup");
    for (const auto &[at, block] : new_blocks)
        if (!block->phis().empty())
            return make_error(ErrorCode::Unsupported, "shared native entry requires incoming SSA values");
    auto *first_new_block = first ? fn->getEntryBlock().getNextNode() : last_old_block->getNextNode();
    for (auto *block = first_new_block; block; block = block->getNextNode()) {
        if (!block->getTerminator())
            return make_error(ErrorCode::Unsupported, "shared native emission left an unterminated block");
        for (const auto &inst : *block) for (const auto &operand : inst.operands())
            if (const auto *definition = llvm::dyn_cast<llvm::Instruction>(operand.get());
                definition && (!lift::guest_pc(inst) || lift::guest_pc(*definition) != lift::guest_pc(inst)))
                return make_error(ErrorCode::Unsupported, "shared native emission has a cross-native SSA dependency");
    }
    auto *selected_entry = find_block(region.entry);
    storage.blocks.merge(new_blocks);
    storage.shapes.merge(new_shapes);
    storage.function = fn;
    storage.unreached = unreached;
    storage.module = &module;
    storage.layout = &layout;
    storage.lifter = &lifter;
    storage.image = &image;
    transaction.commit();
    return NativeRegionAppend{fn, selected_entry, *emitted};
}

namespace {

// The window [low, high) around the concrete stack pointer, or nothing when
// stack memory is off or the stack pointer is not concrete.
std::optional<std::pair<std::uint64_t, std::uint64_t>> stack_window_bounds(const lift::StateLayout &layout,
                                                                           const RegionLiftOptions &options) {
    if (!options.stack_memory) return std::nullopt;
    const auto sp = options.concrete.find(layout.registers().stack_pointer());
    if (sp == options.concrete.end()) return std::nullopt;
    return std::pair{sp->second - options.stack_below, sp->second + options.stack_above};
}

// Instructions and distinct addresses a call target may have to count as a
// small leaf helper worth inlining.
constexpr std::uint64_t kMaxLeafHelperInstructions = 64;

// For RegionLiftOptions::inline_small_calls: every direct call target of the
// region that is a small leaf (no calls of its own, every exit a `ret`),
// lifted raw into its own internal always-inline function, by target.
Result<std::map<std::uint64_t, llvm::Function *>> lift_leaf_helpers(
    llvm::Module &module, const lift::StateLayout &layout, const sem::Lifter &lifter,
    const image::BinaryImage &image, const Region &region, const std::string &fn_name) {
    std::map<std::uint64_t, llvm::Function *> helpers;
    std::set<std::uint64_t> inspected;
    for (const auto &[site, step] : region.steps) {
        if (!step.synthetic_flow || !step.retained) continue;
        const auto control = step.retained->fragment->control();
        if (control.kind() != archsem::ControlKind::Call) continue;
        const auto successor = control.successor(archsem::SuccessorRole::CallTarget);
        const auto target = successor ? successor->address() : std::nullopt;
        if (!target || !inspected.insert(*target).second) continue;
        RegionOptions limits;
        limits.max_instructions = limits.max_states = kMaxLeafHelperInstructions;
        limits.retain_fragments = true;
        auto helper = recover_region(lifter, image, *target, limits);
        if (!helper || !helper->complete()) continue;
        bool leaf = !helper->exits.empty();
        for (const auto &[at, body] : helper->steps) {
            auto kind = body.retained->fragment->control().kind();
            if (kind == archsem::ControlKind::Call) leaf = false;
            if (auto exit = helper->exits.find(at); exit != helper->exits.end())
                if (exit->second != RegionExit::Dispatch || kind != archsem::ControlKind::Return) leaf = false;
        }
        if (!leaf) continue;
        RegionLiftOptions raw;
        raw.optimize = raw.deobfuscate = raw.stack_memory = raw.fold_image_reads = false;
        auto lifted = lift_region(module, layout, lifter, image, *helper,
            std::format("{}.helper_{:x}", fn_name, *target), raw);
        if (!lifted) return std::unexpected(lifted.error());
        (*lifted)->setLinkage(llvm::GlobalValue::InternalLinkage);
        (*lifted)->addFnAttr(llvm::Attribute::AlwaysInline);
        helpers.emplace(*target, *lifted);
    }
    return helpers;
}

// Inline only the native helpers lift_leaf_helpers created, then delete the
// ones nothing calls any more. A module-wide inliner would also expand typed
// hardware operations (CPUID, etc.) into generic opaque wrappers and hide
// their semantics from the raw evaluator.
std::optional<Error> inline_leaf_helpers(llvm::Function &fn,
                                         const std::map<std::uint64_t, llvm::Function *> &helpers) {
    std::vector<llvm::CallInst *> calls;
    for (auto &block : fn) for (auto &inst : block)
        if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst))
            for (const auto &[target, helper] : helpers)
                if (call->getCalledFunction() == helper) calls.push_back(call);
    for (auto *call : calls) {
        llvm::InlineFunctionInfo info;
        auto result = llvm::InlineFunction(*call, info);
        if (!result.isSuccess())
            return Error{ErrorCode::InvalidArgument,
                std::format("native helper inlining failed: {}", result.getFailureReason())};
    }
    for (const auto &[target, helper] : helpers)
        if (helper->use_empty()) helper->eraseFromParent();
    return std::nullopt;
}

// Give SROA ownership of the working register file. Direct loads and stores
// through the external State pointer do not become loop PHIs, so a helper's
// balanced stack updates otherwise remain memory-backed. Runtime operations
// receive the working state whenever their native descriptor says they access
// registers. Copy every field back on each ordinary/fault region exit,
// including unexpected return targets.
void localize_state(llvm::Function &fn, const lift::StateLayout &layout) {
    llvm::Value *state = fn.getArg(0);
    llvm::IRBuilder<> setup(&fn.getEntryBlock(), fn.getEntryBlock().getFirstInsertionPt());
    auto *local = setup.CreateAlloca(layout.type(), nullptr, "native.state");
    state->replaceAllUsesWith(local);
    const auto registers = static_cast<std::uint32_t>(layout.registers().registers().size());
    for (std::uint32_t reg = 0; reg < registers; ++reg)
        setup.CreateStore(setup.CreateLoad(layout.field_type(reg), layout.pointer(setup, state, reg)),
                          layout.pointer(setup, local, reg));
    for (auto &block : fn)
        if (auto *ret = llvm::dyn_cast<llvm::ReturnInst>(block.getTerminator())) {
            llvm::IRBuilder<> finish(ret);
            for (std::uint32_t reg = 0; reg < registers; ++reg)
                finish.CreateStore(finish.CreateLoad(layout.field_type(reg), layout.pointer(finish, local, reg)),
                                   layout.pointer(finish, state, reg));
        }
}

} // namespace

Result<llvm::Function *> lift_region(llvm::Module &module, const lift::StateLayout &layout,
                                     const sem::Lifter &lifter, const image::BinaryImage &image,
                                     const Region &region, std::string_view name,
                                     const RegionLiftOptions &options) {
    llvm::LLVMContext &ctx = module.getContext();
    llvm::Type *ptr = llvm::PointerType::getUnqual(ctx);
    llvm::Type *i64 = llvm::Type::getInt64Ty(ctx);
    std::string fn_name(name);
    // Any existing symbol is refused, a declaration included: LLVM would give
    // the new function a uniquified name, and the caller would get back a
    // function that is not the one it named.
    if (module.getFunction(fn_name) != nullptr)
        return make_error(ErrorCode::InvalidArgument, std::format("{} is already defined", fn_name));
    auto *fn = llvm::Function::Create(llvm::FunctionType::get(i64, {ptr, ptr}, false),
                                      llvm::Function::ExternalLinkage, fn_name, module);
    llvm::Value *state = fn->getArg(0);
    llvm::Value *mem = fn->getArg(1);
    state->setName("state");
    mem->setName("mem");
    fn->addParamAttr(0, llvm::Attribute::NoAlias);

    auto fail = [&](Error error) -> Result<llvm::Function *> {
        fn->eraseFromParent();
        return std::unexpected(std::move(error));
    };

    // One block per guest instruction, so the region's own edges wire them.
    auto *entry = llvm::BasicBlock::Create(ctx, "entry", fn);
    std::map<std::uint64_t, llvm::BasicBlock *> blocks;
    for (const auto &[address, step] : region.steps)
        blocks[address] = llvm::BasicBlock::Create(ctx, std::format("i_{:x}", address), fn);
    if (!blocks.contains(region.entry))
        return fail(Error{ErrorCode::InvalidArgument, "the region has no entry instruction"});

    // A path that leaves the region without reaching a dispatch: a fault, or
    // an instruction nothing decoded. Both are "no answer", not a target.
    auto *unreached = llvm::BasicBlock::Create(ctx, "unreached", fn);
    llvm::IRBuilder<>(unreached).CreateRet(llvm::ConstantInt::get(i64, kRegionFault));

    {
        lift::Builder b(entry);
        for (const auto &[reg, value] : options.concrete) {
            llvm::Type *type = layout.field_type(reg);
            if (!type->isIntegerTy()) continue;
            b.CreateStore(llvm::ConstantInt::get(type, value), layout.pointer(b, state, reg));
        }
        b.CreateBr(blocks.at(region.entry));
    }

    std::map<std::uint64_t, llvm::Function *> helpers;
    if (options.inline_small_calls) {
        auto lifted = lift_leaf_helpers(module, layout, lifter, image, region, fn_name);
        if (!lifted) return fail(lifted.error());
        helpers = std::move(*lifted);
    }
    if (auto emitted = emit_native_steps(module, layout, lifter, image, region, *fn, unreached,
            options, [&](std::uint64_t at) -> llvm::BasicBlock * {
                const auto found = blocks.find(at);
                return found == blocks.end() ? nullptr : found->second;
            },
            [](std::uint64_t) { return true; }, &helpers); !emitted)
        return fail(emitted.error());
    if (!helpers.empty())
        if (auto error = inline_leaf_helpers(*fn, helpers)) return fail(std::move(*error));
    if (!options.optimize) {
        if (options.fold_image_reads) fold_image_reads(*fn, image);
        return fn;
    }
    if (options.inline_small_calls) localize_state(*fn, layout);

    // An address is a constant only once the arithmetic that built it has
    // folded, and a rewritten access only forwards once the optimizer runs
    // again -- and each round of forwarding exposes further constants (the
    // decode chain reads back what an earlier instruction pushed). So
    // optimize, rewrite, and go round until nothing new turns up. `fn` is an
    // external definition, so no optimizer run deletes or renames it.
    std::optional<StackWindow> window;
    if (auto bounds = stack_window_bounds(layout, options)) window.emplace(*fn, bounds->first, bounds->second);
    for (int round = 0; round < kMaxFoldRounds; ++round) {
        lift::optimize(module);
        std::size_t changed = 0;
        if (options.fold_image_reads) changed += fold_image_reads(*fn, image);
        if (window) changed += window->lower();
        if (changed == 0) break;
    }
    if (window) window->finish(module);
    if (options.deobfuscate) {
        analysis::MbaOptions mba;
        if (options.inline_small_calls) mba.max_bits = 512;
        if (auto folded = analysis::simplify_mba(*fn, mba); !folded) return std::unexpected(folded.error());
        lift::optimize(module);
    }
    if (options.fold_carry_loops)
        while (analysis::simplify_carry_loops(*fn) != 0) lift::optimize(module);
    return fn;
}

} // namespace taroo::devirt
