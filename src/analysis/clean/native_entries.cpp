// Native entry declaration and emission, call rewriting, @taroo.icall
// dispatch, guest/native type and value conversion, and fixpoint
// optimization for Cleaner (see clean_internal.hpp).

#include "clean_internal.hpp"

#include "taroo/analysis/program_module.hpp"
#include "taroo/lift/function.hpp"
#include "taroo/lift/optimize.hpp"
#include "taroo/lift/runtime.hpp"

#include <llvm/Analysis/ConstantFolding.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <set>
#include <vector>
#include <string_view>

namespace taroo::analysis::detail {

namespace {

namespace rt = lift::runtime;

constexpr unsigned kForeignArgRegs = 8; // rcx, rdx, r8, r9, xmm0-3
constexpr unsigned kForeignStackArgs = 12;

// Guest code computes addresses as integers; where the optimizer has
// reduced one to a known object's address plus a constant
// (`inttoptr(ptrtoint(%stack) + 24)`, a va_list walk once inlined), it is
// a pointer into that object again: a GEP, which SROA can promote. LLVM
// keeps the inttoptr (it cannot assume the provenance); in the clean IR
// every such integer derives from the function's own stack (or the image).
std::optional<std::pair<llvm::Value *, std::int64_t>> int_pointer(llvm::Value *v, int depth = 0) {
    if (depth > kMaxProvenanceDepth) return std::nullopt;
    if (auto *cast = llvm::dyn_cast<llvm::PtrToIntInst>(v)) return std::pair{cast->getOperand(0), std::int64_t{0}};
    if (auto *expr = llvm::dyn_cast<llvm::ConstantExpr>(v);
        expr && expr->getOpcode() == llvm::Instruction::PtrToInt)
        return std::pair{expr->getOperand(0), std::int64_t{0}};
    auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(v);
    if (binary == nullptr) return std::nullopt;
    auto *constant = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1));
    if (constant == nullptr) return std::nullopt;
    std::int64_t c = constant->getSExtValue();
    auto base = int_pointer(binary->getOperand(0), depth + 1);
    if (!base) return std::nullopt;
    switch (binary->getOpcode()) {
    case llvm::Instruction::Add: base->second += c; return base;
    case llvm::Instruction::Sub: base->second -= c; return base;
    default: return std::nullopt;
    }
}

// The guest address of stack parameter `p` for entry stack pointer `sp`.
llvm::Value *stack_slot(llvm::IRBuilderBase &b, llvm::Value *sp, const Param &p) {
    return b.CreateAdd(sp, b.getInt64(static_cast<std::uint64_t>(*p.stack_offset)));
}

// A function's frame below its entry stack pointer (FunctionFacts::frame_bytes, never negative).
std::uint64_t frame_of(const FunctionFacts &f) {
    return static_cast<std::uint64_t>(std::max<std::int64_t>(f.frame_bytes, 0));
}

} // namespace

// ── phases of run() ──
// State-passing bodies: sub_<entry> definitions (renamed state.sub_<entry>
// by run(), so the native entries can take the names).
void Cleaner::index_bodies() {
    for (llvm::Function &fn : module_) {
        if (fn.isDeclaration()) continue;
        llvm::StringRef raw = fn.getName();
        auto entry = lift::parse_function_name(std::string_view(raw.data(), raw.size()));
        if (!entry) continue;
        bodies_[*entry] = &fn;
        body_entry_[&fn] = *entry;
    }
}

// A native entry for every lifted function with a signature; conforming_
// records which may be called natively (and inlined into their entry).
void Cleaner::declare_natives() {
    for (const auto &[entry, f] : facts_.functions) {
        if (!bodies_.contains(entry) || !f.signature) continue;
        Signature sig = *f.signature;
        // A variadic function takes more than its fixed parameters: on
        // Win64 its native entry takes the machine's view (every register
        // position and the stack slots callers fill); elsewhere calls to
        // it keep passing the whole register state.
        bool expanded = !sig.variadic || expand_variadic(sig);
        // Registers passed on to a callee no one can see travel too. A
        // vector argument register carries a float or double (Win64 and
        // SysV pass wider vectors by reference or on the stack): its low
        // 64 bits.
        for (std::uint32_t reg : sig.forwarded) {
            Param p;
            p.reg = reg;
            p.kind = std::ranges::contains(fp_args_, reg) ? ParamKind::Float : ParamKind::Int;
            p.bits = 64;
            sig.params.push_back(p);
        }
        native_sigs_[entry] = sig;
        natives_[entry] = declare_native(entry, f);
        conforming_[entry] = f.abi_conforming && expanded;
    }
}

// Bodies behind a native entry become internal: a conforming one is
// inlined into its entry (its State then promoted to SSA); the others
// stay out of line, keeping their State.
void Cleaner::mark_bodies(CleanProgram &out) {
    for (const auto &[entry, native] : natives_) {
        llvm::Function *body = bodies_.at(entry);
        body->setLinkage(llvm::Function::InternalLinkage);
        if (conforming_[entry]) {
            body->addFnAttr(llvm::Attribute::AlwaysInline);
            out.native.push_back(entry);
        } else {
            body->addFnAttr(llvm::Attribute::NoInline);
            out.state_kept.push_back(entry);
        }
        out.names[entry] = native->getName().str();
    }
}

// O2, then rounds of fold-and-reoptimize. Folding a read-only load can
// expose another constant address (a table read through a table), and
// rebasing inttoptr into GEPs off @image lets LLVM see through the
// arithmetic. A round stops the loop when it finds nothing to fold or
// rebase, or when it only rebased and the module did not shrink.
void Cleaner::optimize_to_fixpoint() {
    constexpr int kMaxFoldRounds = 8;
    lift::optimize(module_, lift::OptLevel::O2);
    std::size_t size = module_.getInstructionCount();
    for (int round = 0; round < kMaxFoldRounds; ++round) {
        const bool rebased = rebase_int_pointers();
        const bool folded = fold_readonly_loads();
        if (!rebased && !folded) break;
        lift::optimize(module_, lift::OptLevel::O2);
        const std::size_t new_size = module_.getInstructionCount();
        if (!folded && new_size >= size) break; // only rebasing, and it gained nothing
        size = new_size;
    }
}

// ── stack addresses through integers ──
// Replaces each `inttoptr` whose integer is a stack alloca's or @image's
// address plus a constant (see int_pointer) with a GEP off that object.
// Returns whether any was replaced.
bool Cleaner::rebase_int_pointers() {
    bool changed = false;
    for (llvm::Function &fn : module_)
        for (llvm::Instruction &inst : llvm::make_early_inc_range(llvm::instructions(fn))) {
            auto *cast = llvm::dyn_cast<llvm::IntToPtrInst>(&inst);
            if (cast == nullptr) continue;
            auto source = int_pointer(cast->getOperand(0));
            if (!source) continue;
            const llvm::Value *object = llvm::getUnderlyingObject(source->first);
            if (!llvm::isa<llvm::AllocaInst>(object) && object != image_global_.global) continue;
            llvm::IRBuilder<> b(cast);
            llvm::Value *pointer = b.CreateGEP(b.getInt8Ty(), source->first, b.getInt64(source->second));
            cast->replaceAllUsesWith(pointer);
            cast->eraseFromParent();
            changed = true;
        }
    return changed;
}

// ── read-only memory ──
// A load from non-writable image memory at a constant offset reads what
// the image holds: the program cannot write there (natively it would
// fault). Excluded is what the loader writes despite read-only pages:
// import slots (the IAT often lives in .rdata) and .00cfg (the Control
// Flow Guard check pointer).
bool Cleaner::fold_readonly_loads() {
    if (image_global_.global == nullptr || !image_global_.global->hasInitializer()) return false;
    llvm::Constant *init = image_global_.global->getInitializer();
    const llvm::DataLayout &layout = module_.getDataLayout();
    auto readonly = [&](std::uint64_t address, std::uint64_t size) {
        for (const image::Segment &segment : image_.segments())
            if (segment.contains(address))
                return address + size <= segment.end() && !image::has(segment.perms, image::Perm::Write) &&
                       segment.name != ".00cfg";
        return false;
    };
    auto loader_written = [&](std::uint64_t address, std::uint64_t size) {
        for (std::uint64_t slot = address & ~7ull; slot < address + size; slot += 8)
            if (image_.import_at_slot(slot) != nullptr) return true;
        return false;
    };
    bool changed = false;
    for (llvm::Function &fn : module_)
        for (llvm::Instruction &inst : llvm::make_early_inc_range(llvm::instructions(fn))) {
            auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst);
            if (load == nullptr || !load->isSimple()) continue;
            llvm::Type *type = load->getType();
            if (!type->isIntegerTy() && !type->isPointerTy() && !type->isFloatingPointTy()) continue;
            llvm::APInt offset(64, 0);
            const llvm::Value *base =
                load->getPointerOperand()->stripAndAccumulateConstantOffsets(layout, offset, true);
            if (base != image_global_.global || offset.isNegative()) continue;
            std::uint64_t at = offset.getZExtValue(), size = layout.getTypeStoreSize(type);
            if (at + size > image_global_.size) continue;
            std::uint64_t address = image_global_.address + at;
            if (!readonly(address, size) || loader_written(address, size)) continue;
            if (llvm::Constant *value = llvm::ConstantFoldLoadFromConst(init, type, offset, layout)) {
                load->replaceAllUsesWith(value);
                load->eraseFromParent();
                changed = true;
                ++folded_loads_;
            }
        }
    if (std::getenv("TAROO_DEBUG_FOLD")) std::fprintf(stderr, "fold: %zu read-only loads\n", folded_loads_);
    return changed;
}

// ── types ──
llvm::Type *Cleaner::type_of(const Param &p) const {
    switch (p.kind) {
    case ParamKind::Float: return p.bits == 32 ? llvm::Type::getFloatTy(ctx_) : llvm::Type::getDoubleTy(ctx_);
    case ParamKind::Vector: return llvm::FixedVectorType::get(llvm::Type::getInt64Ty(ctx_), 2);
    case ParamKind::Int: break;
    }
    if (p.pointer) return ptr_type();
    return llvm::IntegerType::get(ctx_, p.bits);
}

llvm::FunctionType *Cleaner::native_type(const Signature &sig) const {
    std::vector<llvm::Type *> params;
    for (const Param &p : sig.params) params.push_back(type_of(p));
    llvm::Type *ret = sig.ret ? type_of(*sig.ret) : llvm::Type::getVoidTy(ctx_);
    return llvm::FunctionType::get(ret, params, false);
}

// ── guest memory in the IR before lowering: the runtime's calls ──
llvm::Value *Cleaner::guest_read(llvm::IRBuilderBase &b, unsigned bits, llvm::Value *address) {
    return b.CreateCall(rt::read(module_, bits), {llvm::ConstantPointerNull::get(ptr_type()), address});
}

void Cleaner::guest_write(llvm::IRBuilderBase &b, llvm::Value *address, llvm::Value *value) {
    unsigned bits = value->getType()->getIntegerBitWidth();
    b.CreateCall(rt::write(module_, bits), {llvm::ConstantPointerNull::get(ptr_type()), address, value});
}

// A value of `p`'s type from the i64 guest value `raw`.
llvm::Value *Cleaner::from_raw(llvm::IRBuilderBase &b, const Param &p, llvm::Value *raw) {
    llvm::Type *type = type_of(p);
    if (type->isPointerTy()) return b.CreateCall(to_ptr_, {raw});
    if (type->isFloatingPointTy())
        return b.CreateBitCast(b.CreateTrunc(raw, b.getIntNTy(type->getPrimitiveSizeInBits())), type);
    if (type->isVectorTy()) return b.CreateInsertElement(llvm::PoisonValue::get(type), raw, b.getInt64(0));
    return b.CreateTrunc(raw, type);
}

// The i64 guest value of `v` (a native argument or result).
llvm::Value *Cleaner::to_raw(llvm::IRBuilderBase &b, llvm::Value *v) {
    llvm::Type *type = v->getType();
    if (type->isPointerTy()) return b.CreatePtrToInt(v, i64());
    if (type->isFloatingPointTy())
        return b.CreateZExt(b.CreateBitCast(v, b.getIntNTy(type->getPrimitiveSizeInBits())), i64());
    if (type->isVectorTy()) return b.CreateExtractElement(v, b.getInt64(0));
    return b.CreateZExt(v, i64());
}

// `p` from a State (at a call: the callee's entry stack pointer is `sp`).
llvm::Value *Cleaner::load_param(llvm::IRBuilderBase &b, llvm::Value *state, const Param &p, llvm::Value *sp) {
    if (p.stack_offset) return from_raw(b, p, guest_read(b, 64, stack_slot(b, sp, p)));
    llvm::Type *type = type_of(p);
    llvm::Value *field = layout_.pointer(b, state, p.reg);
    if (type->isFloatingPointTy() || type->isVectorTy()) return b.CreateLoad(type, field);
    return from_raw(b, p, b.CreateLoad(i64(), field));
}

// `value` of `p` into a State (a native entry's parameters).
void Cleaner::store_param(llvm::IRBuilderBase &b, llvm::Value *state, const Param &p, llvm::Value *value,
                          llvm::Value *sp) {
    if (p.stack_offset) {
        guest_write(b, stack_slot(b, sp, p), to_raw(b, value));
        return;
    }
    llvm::Value *field = layout_.pointer(b, state, p.reg);
    if (value->getType()->isFloatingPointTy() || value->getType()->isVectorTy()) {
        b.CreateStore(value, field);
        return;
    }
    b.CreateStore(to_raw(b, value), field);
}

// Whether `fn` (a state-passing body) or a defined function it calls reads
// the State's gs_base field.
bool Cleaner::reads_gs_base(const llvm::Function *fn) const {
    const std::uint64_t field = layout_.offset_of(*file_.find("gs_base"));
    const llvm::DataLayout &dl = module_.getDataLayout();
    std::set<const llvm::Function *> seen;
    std::vector<const llvm::Function *> work{fn};
    while (!work.empty()) {
        const llvm::Function *f = work.back();
        work.pop_back();
        if (f == nullptr || f->isDeclaration() || !seen.insert(f).second) continue;
        for (const llvm::Instruction &inst : llvm::instructions(*f)) {
            if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
                std::int64_t offset = 0;
                const llvm::Value *base = llvm::GetPointerBaseWithConstantOffset(load->getPointerOperand(), offset, dl);
                if (f->arg_size() == 0 || base != f->getArg(0) || static_cast<std::uint64_t>(offset) != field) continue;
                // Copied into another State's gs_base (around a call) is no use.
                const bool copied = llvm::all_of(load->users(), [&](const llvm::User *user) {
                    const auto *store = llvm::dyn_cast<llvm::StoreInst>(user);
                    std::int64_t to = 0;
                    return store != nullptr && store->getValueOperand() == load &&
                           llvm::GetPointerBaseWithConstantOffset(store->getPointerOperand(), to, dl) != nullptr &&
                           static_cast<std::uint64_t>(to) == field;
                });
                if (!copied) return true;
            } else if (const auto *call = llvm::dyn_cast<llvm::CallBase>(&inst)) {
                work.push_back(call->getCalledFunction());
            }
        }
    }
    return false;
}

// ── native entries ──
llvm::Function *Cleaner::declare_native(std::uint64_t entry, const FunctionFacts &f) {
    std::string name = f.name.empty() ? lift::function_name(entry) : f.name;
    // Imports are declared under their own names: a function named like one
    // (an import thunk `FindTextW: jmp [__imp_FindTextW]` the loader did not
    // recognize) would otherwise become its own callee, a loop.
    const bool import_name = std::ranges::any_of(image_.imports(), [&](const image::Import &i) { return i.name == name; });
    if (import_name || module_.getFunction(name) != nullptr) name += std::format(".{:x}", entry);
    return llvm::Function::Create(native_type(native_sigs_.at(entry)), llvm::Function::ExternalLinkage, name, module_);
}

// A Win64 variadic function as the machine sees it: its fixed parameters,
// then the remaining register positions (a variadic argument travels in
// the integer register, a float in both it and the vector register), then
// every stack slot up to the highest one a call site writes. The body's
// own prologue spills the registers to the home area for va_arg.
bool Cleaner::expand_variadic(Signature &sig) const {
    if (cc_ != CallingConv::Win64) return false;
    std::vector<Param> registers, stack;
    for (const Param &p : sig.params) (p.stack_offset ? stack : registers).push_back(p);
    for (std::size_t i = registers.size(); i < int_args_.size(); ++i) {
        Param p;
        p.reg = int_args_[i];
        p.bits = 64;
        registers.push_back(p);
    }
    // Stack slots are 8 bytes each.
    std::int64_t next = first_stack_param_offset(cc_);
    for (const Param &p : stack) next = std::max(next, *p.stack_offset + 8);
    for (; next <= sig.variadic_stack_top; next += 8) {
        Param p;
        p.bits = 64;
        p.stack_offset = next;
        stack.push_back(p);
    }
    sig.params = std::move(registers);
    sig.params.insert(sig.params.end(), stack.begin(), stack.end());
    return true;
}

// Stack bytes a native entry reserves above its entry stack pointer:
// the return address (x86-64), home space (Win64), stack parameters.
std::uint64_t Cleaner::above_entry(const Signature &sig) const {
    std::uint64_t top = static_cast<std::uint64_t>(first_stack_param_offset(cc_));
    for (const Param &p : sig.params)
        if (p.stack_offset) top = std::max<std::uint64_t>(top, static_cast<std::uint64_t>(*p.stack_offset) + 8);
    return top;
}

// A call from a lifted body that rewrite_calls leaves state-passing: the
// callee is a lifted body without a conforming native entry (and not a
// stack probe or dispatch thunk, which are rewritten by their meaning).
// It shares its caller's State, so its frame grows down the caller's
// stack alloca; a call to a conforming native gets its own alloca.
bool Cleaner::stays_state_passing(std::uint64_t callee) const {
    if (!bodies_.contains(callee)) return false;
    if (auto f = facts_.functions.find(callee); f != facts_.functions.end()) {
        using Helper = FunctionFacts::Helper;
        if (f->second.helper == Helper::StackProbe || f->second.helper == Helper::DispatchThunk) return false;
    }
    auto conforming = conforming_.find(callee);
    return !natives_.contains(callee) || conforming == conforming_.end() || !conforming->second;
}

// Stack bytes below `entry`'s own frame used by the state-passing
// callees it reaches; see analysis::state_callee_stack.
std::uint64_t Cleaner::state_callee_stack(std::uint64_t entry) {
    return analysis::state_callee_stack(
        facts_, entry, [this](std::uint64_t callee) { return stays_state_passing(callee); },
        static_cast<std::uint64_t>(first_stack_param_offset(cc_)), callee_stack_);
}

// The native entry `native` of `entry`:
//
//   %state = alloca State (zeroed)        ; registers of this activation
//   %stack = alloca [below + above x i8]  ; its guest stack
//   SP     = %stack + below (- return address on x86-64)
//   store the parameters into their registers / stack slots
//   call @state.sub_<entry>(%state, null)
//   ret the result register
void Cleaner::define_native(std::uint64_t entry, llvm::Function *native) {
    const FunctionFacts &f = facts_.functions.at(entry);
    const Signature &sig = native_sigs_.at(entry);
    llvm::Function *body = bodies_.at(entry);
    llvm::IRBuilder<> b(llvm::BasicBlock::Create(ctx_, "entry", native));
    llvm::Value *state = b.CreateAlloca(layout_.type(), nullptr, "state");
    b.CreateMemSet(state, b.getInt8(0), layout_.size(), llvm::MaybeAlign(16));
    // The control state a user thread starts with (SSE/AVX enabled, default
    // MXCSR and x87 control word); left zero, every SSE instruction faults.
    layout_.store_user_environment(b, state);
    // Code run natively reaches thread-local data through the host thread's
    // segment base. A Win64 image's gs base is the TEB, whose self pointer
    // is gs:[0x30].
    // Only for a body that reads it (itself or a state-passing callee): the
    // load is a real read of gs, which the original code may never make.
    if (x86_ && cc_ == CallingConv::Win64 && reads_gs_base(body)) {
        llvm::Value *self = llvm::ConstantExpr::getIntToPtr(b.getInt64(kTebSelfOffset),
                                                            llvm::PointerType::get(ctx_, kGsAddressSpace));
        b.CreateStore(b.CreateLoad(i64(), self, "teb"), layout_.pointer(b, state, *file_.find("gs_base")));
    }
    // The frame, what the state-passing callees it reaches use below it,
    // then the slack; at least the return-address slot, so the entry
    // stack pointer never lies below the alloca.
    const std::uint64_t used = frame_of(f) + state_callee_stack(entry);
    const std::uint64_t below =
        align_stack(used + std::max<std::uint64_t>(options_.stack_slack, return_address_bytes()));
    const std::uint64_t size = below + align_stack(above_entry(sig));
    llvm::Value *stack = b.CreateAlloca(llvm::ArrayType::get(b.getInt8Ty(), size), nullptr, "stack");
    llvm::cast<llvm::AllocaInst>(stack)->setAlignment(llvm::Align(kStackAlign));
    // x86-64 entry SP is 8 below a 16-byte boundary (the return address).
    llvm::Value *entry_sp =
        b.CreatePtrToInt(b.CreateConstGEP1_64(b.getInt8Ty(), stack, below - return_address_bytes()), i64());
    b.CreateStore(entry_sp, layout_.pointer(b, state, file_.stack_pointer()));
    if (x86_) guest_write(b, entry_sp, b.getInt64(0)); // return-address slot
    for (std::size_t i = 0; i < sig.params.size(); ++i)
        store_param(b, state, sig.params[i], native->getArg(static_cast<unsigned>(i)), entry_sp);
    b.CreateCall(body, {state, llvm::ConstantPointerNull::get(ptr_type())});
    if (!sig.ret) {
        b.CreateRetVoid();
        return;
    }
    b.CreateRet(load_param(b, state, *sig.ret, entry_sp));
}

// ── calls ──
void Cleaner::collect_calls() {
    for (llvm::Function &fn : module_) {
        if (!body_entry_.contains(&fn)) continue;
        for (llvm::BasicBlock &block : fn)
            for (llvm::Instruction &inst : block)
                if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) calls_.push_back(call);
    }
}

// The result of a native call into the State, the volatile registers
// undefined (but for return registers the callee keeps), and the
// callee's return popping its return address.
void Cleaner::after_native_call(llvm::IRBuilderBase &b, llvm::Value *state, const Signature &sig, llvm::Value *result,
                                llvm::Value *sp) {
    const std::optional<Param> &ret = sig.ret;
    for (std::uint32_t reg : volatile_)
        if (!std::ranges::contains(sig.preserved_results, reg))
            b.CreateStore(llvm::PoisonValue::get(layout_.field_type(reg)), layout_.pointer(b, state, reg));
    if (ret && result != nullptr) {
        Param where = *ret;
        if (where.kind == ParamKind::Int) where.reg = ret_;
        else where.reg = fret_;
        store_param(b, state, where, result, sp);
    }
    pop_return_address(b, state, sp);
}

// SP = `sp` (the callee's entry SP) plus the return address its `ret`
// pops (x86-64; AArch64 returns through x30 and leaves SP alone).
void Cleaner::pop_return_address(llvm::IRBuilderBase &b, llvm::Value *state, llvm::Value *sp) {
    if (!x86_) return;
    b.CreateStore(b.CreateAdd(sp, b.getInt64(return_address_bytes())),
                  layout_.pointer(b, state, file_.stack_pointer()));
}

void Cleaner::rewrite_call(llvm::CallInst *call, const Signature &sig, llvm::FunctionCallee target) {
    llvm::IRBuilder<> b(call);
    llvm::Value *state = call->getArgOperand(0);
    llvm::Value *mem = call->getArgOperand(1);
    llvm::Value *sp = b.CreateLoad(i64(), layout_.pointer(b, state, file_.stack_pointer()));
    std::vector<llvm::Value *> args;
    for (const Param &p : sig.params) args.push_back(load_param(b, state, p, sp));
    llvm::Value *result = b.CreateCall(target, args);
    after_native_call(b, state, sig, sig.ret ? result : nullptr, sp);
    if (!call->getType()->isVoidTy()) call->replaceAllUsesWith(mem);
    call->eraseFromParent();
}

// A signature for a callee nothing is known about: every integer
// argument register, an integer result.
Signature Cleaner::default_signature() const {
    Signature sig;
    sig.cc = cc_;
    for (std::uint32_t reg : int_args_) {
        Param p;
        p.reg = reg;
        p.bits = 64;
        sig.params.push_back(p);
    }
    Param r;
    r.reg = ret_;
    r.bits = 64;
    sig.ret = r;
    return sig;
}

// A Win64 callee takes its first four arguments positionally (rcx/xmm0,
// rdx/xmm1, ...) and reads only what its prototype has. Passing every
// position costs nothing and keeps an argument the call-site evidence
// missed (a register set before an earlier call, a merged store).
void Cleaner::pad_register_params(Signature &sig) const {
    std::vector<Param> registers(int_args_.size());
    std::vector<Param> stack;
    std::vector<bool> taken(int_args_.size(), false);
    for (const Param &p : sig.params) {
        if (p.stack_offset) {
            stack.push_back(p);
            continue;
        }
        for (std::size_t i = 0; i < int_args_.size(); ++i)
            if (p.reg == int_args_[i] || (i < fp_args_.size() && p.reg == fp_args_[i])) {
                registers[i] = p;
                taken[i] = true;
            }
    }
    for (std::size_t i = 0; i < int_args_.size(); ++i)
        if (!taken[i]) {
            registers[i].reg = int_args_[i];
            registers[i].bits = 64;
        }
    sig.params = std::move(registers);
    sig.params.insert(sig.params.end(), stack.begin(), stack.end());
}

void Cleaner::rewrite_calls() {
    for (llvm::CallInst *call : calls_) {
        llvm::Function *callee = call->getCalledFunction();
        if (callee == nullptr) continue;
        llvm::StringRef name = callee->getName();
        if (auto body = body_entry_.find(callee); body != body_entry_.end()) {
            std::uint64_t entry = body->second;
            // Runtime helpers, by their meaning.
            switch (facts_.functions.at(entry).helper) {
            case FunctionFacts::Helper::StackProbe: drop_probe(call); continue;
            case FunctionFacts::Helper::DispatchThunk:
                rewrite_indirect(call, load_register(call, ret_));
                continue;
            default: break;
            }
            auto native = natives_.find(entry);
            if (native == natives_.end() || !conforming_[entry]) continue; // stays state-passing
            rewrite_call(call, native_sigs_.at(entry), native->second);
        } else if (auto import = parse_import_name(std::string_view(name.data(), name.size()))) {
            Signature sig = default_signature();
            if (auto it = facts_.import_signatures.find(name.str()); it != facts_.import_signatures.end())
                sig = it->second;
            // An import leaves whatever it returns in the result register,
            // read or not (a tail call passes it on).
            if (!sig.ret) {
                Param r;
                r.reg = ret_;
                r.bits = 64;
                sig.ret = r;
            }
            if (cc_ == CallingConv::Win64 && !sig.variadic) pad_register_params(sig);
            llvm::FunctionType *type = native_type(sig);
            if (sig.variadic) type = llvm::FunctionType::get(type->getReturnType(), type->params(), true);
            llvm::FunctionCallee target = module_.getOrInsertFunction(std::string(*import), type);
            rewrite_call(call, sig, target);
        } else if (rt::is_call_to(callee, rt::kCallIndirect)) {
            rewrite_indirect(call);
        }
    }
}

// ── indirect calls ──
// `{i64, i64} @taroo.icall(i64 target, i64 sp, i64 <int args>..., i64 <fp args>..., i64 rax, i64 xmm0)`:
// the argument registers' values; returns the integer and FP result
// registers (low 64 bits).
void Cleaner::make_icall() {
    // ..., then the result registers' values at the call: a callee that
    // keeps them (Signature::preserved_results) hands them back.
    std::vector<llvm::Type *> params{i64(), i64()};
    for (std::size_t i = 0; i < int_args_.size() + fp_args_.size() + 2; ++i) params.push_back(i64());
    auto *result = llvm::StructType::get(ctx_, {i64(), i64()});
    icall_ = llvm::Function::Create(llvm::FunctionType::get(result, params, false), llvm::Function::InternalLinkage,
                                    "taroo.icall", module_);
    llvm::IRBuilder<> b(llvm::BasicBlock::Create(ctx_, "entry", icall_));
    llvm::Value *target = icall_->getArg(0);
    llvm::Value *sp = icall_->getArg(1);
    auto reg_value = [&](std::uint32_t reg) -> llvm::Value * {
        for (std::size_t i = 0; i < int_args_.size(); ++i)
            if (int_args_[i] == reg) return icall_->getArg(static_cast<unsigned>(2 + i));
        for (std::size_t i = 0; i < fp_args_.size(); ++i)
            if (fp_args_[i] == reg) return icall_->getArg(static_cast<unsigned>(2 + int_args_.size() + i));
        return b.getInt64(0);
    };
    auto *other = llvm::BasicBlock::Create(ctx_, "other", icall_);
    auto *sw = b.CreateSwitch(target, other, static_cast<unsigned>(natives_.size()));
    std::vector<std::pair<llvm::Function *, llvm::BasicBlock *>> by_native;
    llvm::Value *ret_in = icall_->getArg(static_cast<unsigned>(2 + int_args_.size() + fp_args_.size()));
    llvm::Value *fret_in = icall_->getArg(static_cast<unsigned>(3 + int_args_.size() + fp_args_.size()));
    auto pack = [&](llvm::IRBuilderBase &cb, const Signature &sig, llvm::Value *value) {
        const std::optional<Param> &ret = sig.ret;
        llvm::Value *out = llvm::PoisonValue::get(result);
        llvm::Value *raw = ret && value ? to_raw(cb, value) : nullptr;
        bool fp = ret && ret->kind != ParamKind::Int;
        auto slot = [&](bool mine, std::uint32_t reg, llvm::Value *in) -> llvm::Value * {
            if (mine && raw) return raw;
            return std::ranges::contains(sig.preserved_results, reg) ? in : cb.getInt64(0);
        };
        out = cb.CreateInsertValue(out, slot(ret && !fp, ret_, ret_in), {0});
        out = cb.CreateInsertValue(out, slot(fp, fret_, fret_in), {1});
        return out;
    };
    for (const auto &[entry, native] : natives_) {
        const Signature &sig = native_sigs_.at(entry);
        auto *block = llvm::BasicBlock::Create(ctx_, std::format("fn_{:x}", entry), icall_);
        llvm::IRBuilder<> cb(block);
        std::vector<llvm::Value *> args;
        for (const Param &p : sig.params) {
            llvm::Value *raw = p.stack_offset ? guest_read(cb, 64, stack_slot(cb, sp, p)) : reg_value(p.reg);
            args.push_back(from_raw(cb, p, raw));
        }
        llvm::Value *value = cb.CreateCall(native, args);
        cb.CreateRet(pack(cb, sig, sig.ret ? value : nullptr));
        sw->addCase(llvm::ConstantInt::get(llvm::cast<llvm::IntegerType>(i64()), entry), block);
        by_native.emplace_back(native, block);
    }
    // A native function's own address (a callback that went through
    // native code or memory): the same typed call.
    if (host_domain_)
        for (const auto &[native, block] : by_native) {
            auto *next = llvm::BasicBlock::Create(ctx_, "other", icall_);
            llvm::IRBuilder<> tb(other);
            tb.CreateCondBr(tb.CreateICmpEQ(target, tb.CreatePtrToInt(native, i64())), block, next);
            other = next;
        }
    // Not a lifted function: native code (an import's callback, a
    // pointer from outside), called with every argument register.
    llvm::IRBuilder<> ob(other);
    llvm::Value *value = nullptr;
    llvm::Value *fvalue = ob.getInt64(0);
    if (options_.trap_foreign_calls) {
        llvm::FunctionCallee hook =
            module_.getOrInsertFunction("__taroo_foreign_call", llvm::FunctionType::get(i64(), {i64()}, false));
        value = ob.CreateCall(hook, {target});
    } else if (x86_ && cc_ == CallingConv::Win64) {
        // Without the callee's prototype, set what any Win64 callee may
        // read: rcx/rdx/r8/r9, xmm0-3 and the stack arguments. The
        // icall's arguments after (target, sp) are exactly those eight
        // registers in the thunk's order (int_args_, then fp_args_).
        assert(int_args_.size() + fp_args_.size() == kForeignArgRegs);
        auto *regs = ob.CreateAlloca(llvm::ArrayType::get(i64(), kForeignArgRegs + 1), nullptr, "foreign.regs");
        for (std::size_t i = 0; i < kForeignArgRegs; ++i)
            ob.CreateStore(icall_->getArg(static_cast<unsigned>(2 + i)),
                           ob.CreateConstGEP2_64(regs->getAllocatedType(), regs, 0, i));
        llvm::Value *stack_args =
            ob.CreateIntToPtr(ob.CreateAdd(sp, ob.getInt64(first_stack_param_offset(cc_))), ptr_type());
        value = ob.CreateCall(foreign_call(), {ob.CreateIntToPtr(target, ptr_type()), regs, stack_args});
        fvalue = ob.CreateLoad(i64(), ob.CreateConstGEP2_64(regs->getAllocatedType(), regs, 0, kForeignArgRegs));
    } else {
        std::vector<llvm::Type *> native_params(int_args_.size(), i64());
        auto *native_type = llvm::FunctionType::get(i64(), native_params, false);
        std::vector<llvm::Value *> args;
        for (std::size_t i = 0; i < int_args_.size(); ++i)
            args.push_back(icall_->getArg(static_cast<unsigned>(2 + i)));
        value = ob.CreateCall(native_type, ob.CreateIntToPtr(target, ptr_type()), args);
    }
    llvm::Value *out = ob.CreateInsertValue(llvm::PoisonValue::get(result), value, {0});
    ob.CreateRet(ob.CreateInsertValue(out, fvalue, {1}));
}

// `i64 @taroo.call_foreign(ptr target, ptr regs, ptr stack_args)`: calls
// `target` with rcx, rdx, r8, r9, xmm0-3 from regs[0..7] and the first
// kForeignStackArgs stack arguments copied from stack_args; returns rax
// and stores xmm0 to regs[8]. Win64 only. The thunk is module-level
// inline assembly (with SEH unwind info) because LLVM IR cannot express
// "call with these exact registers set" for an unknown prototype.
llvm::FunctionCallee Cleaner::foreign_call() {
    constexpr std::string_view name = "taroo.call_foreign";
    if (!module_.getFunction(name))
        module_.appendModuleInlineAsm(std::format(R"(.intel_syntax noprefix
.text
.def "{0}"; .scl 2; .type 32; .endef
.p2align 4
.seh_proc "{0}"
"{0}":
    push rbp
    .seh_pushreg rbp
    push rsi
    .seh_pushreg rsi
    push rdi
    .seh_pushreg rdi
    mov rbp, rsp
    .seh_setframe rbp, 0
    .seh_endprologue
    mov r10, rcx
    mov rsi, rdx
    mov r11, r8
    sub rsp, {1}
    xor eax, eax
1:
    mov rcx, qword ptr [r11 + 8*rax]
    mov qword ptr [rsp + 8*rax + 32], rcx
    inc eax
    cmp eax, {2}
    jb 1b
    mov rcx, qword ptr [rsi]
    mov rdx, qword ptr [rsi + 8]
    mov r8, qword ptr [rsi + 16]
    mov r9, qword ptr [rsi + 24]
    movq xmm0, qword ptr [rsi + 32]
    movq xmm1, qword ptr [rsi + 40]
    movq xmm2, qword ptr [rsi + 48]
    movq xmm3, qword ptr [rsi + 56]
    call r10
    movq qword ptr [rsi + 64], xmm0
    mov rsp, rbp
    pop rdi
    pop rsi
    pop rbp
    ret
.seh_endproc
.att_syntax)",
                                                  name, (32 + 8 * kForeignStackArgs + 15) & ~15u, kForeignStackArgs));
    return module_.getOrInsertFunction(
        name, llvm::FunctionType::get(i64(), {ptr_type(), ptr_type(), ptr_type()}, false));
}

// A guest register's value in the State right before `call`.
llvm::Value *Cleaner::load_register(llvm::CallInst *call, std::uint32_t reg) {
    llvm::IRBuilder<> b(call);
    return b.CreateLoad(i64(), layout_.pointer(b, call->getArgOperand(0), reg));
}

// A call to a stack probe (__chkstk): it only touches the guard pages
// below the stack and preserves every register, so it goes; its return
// pops the return address the call pushed.
void Cleaner::drop_probe(llvm::CallInst *call) {
    llvm::IRBuilder<> b(call);
    llvm::Value *state = call->getArgOperand(0);
    llvm::Value *mem = call->getArgOperand(1);
    if (x86_) {
        llvm::Value *field = layout_.pointer(b, state, file_.stack_pointer());
        b.CreateStore(b.CreateAdd(b.CreateLoad(i64(), field), b.getInt64(return_address_bytes())), field);
    }
    if (!call->getType()->isVoidTy()) call->replaceAllUsesWith(mem);
    call->eraseFromParent();
}

void Cleaner::rewrite_indirect(llvm::CallInst *call) { rewrite_indirect(call, call->getArgOperand(2)); }

// An indirect call to `target` (also a call through a CFG dispatch thunk:
// the target is in rax).
void Cleaner::rewrite_indirect(llvm::CallInst *call, llvm::Value *target) {
    llvm::IRBuilder<> b(call);
    llvm::Value *state = call->getArgOperand(0);
    llvm::Value *mem = call->getArgOperand(1);
    llvm::Value *sp = b.CreateLoad(i64(), layout_.pointer(b, state, file_.stack_pointer()));
    std::vector<llvm::Value *> args{target, sp};
    for (std::uint32_t reg : int_args_) args.push_back(b.CreateLoad(i64(), layout_.pointer(b, state, reg)));
    for (std::uint32_t reg : fp_args_) args.push_back(b.CreateLoad(i64(), layout_.pointer(b, state, reg)));
    args.push_back(b.CreateLoad(i64(), layout_.pointer(b, state, ret_)));
    args.push_back(b.CreateLoad(i64(), layout_.pointer(b, state, fret_)));
    llvm::Value *result = b.CreateCall(icall_, args);
    for (std::uint32_t reg : volatile_)
        b.CreateStore(llvm::PoisonValue::get(layout_.field_type(reg)), layout_.pointer(b, state, reg));
    b.CreateStore(b.CreateExtractValue(result, {0}), layout_.pointer(b, state, ret_));
    b.CreateStore(b.CreateExtractValue(result, {1}), layout_.pointer(b, state, fret_));
    pop_return_address(b, state, sp);
    if (!call->getType()->isVoidTy()) call->replaceAllUsesWith(mem);
    call->eraseFromParent();
}

} // namespace taroo::analysis::detail
