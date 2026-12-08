// Guest memory address provenance (place/host), memory and leftover runtime
// lowering, Cleaner's phase driver (run), and the public lift_clean and
// state_callee_stack entry points (see taroo/analysis/clean.hpp).

#include "clean_internal.hpp"

#include "taroo/analysis/mba.hpp"
#include "taroo/analysis/program_module.hpp"
#include "taroo/lift/function.hpp"
#include "taroo/lift/optimize.hpp"
#include "taroo/lift/runtime.hpp"

#include <llvm/IR/Constants.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <expected>
#include <functional>
#include <string_view>

namespace taroo::analysis::detail {

namespace {

namespace rt = lift::runtime;

// `add`, or an `or` of operands with no common bits (an add LLVM
// rewrote): adds its operands.
bool is_additive(const llvm::BinaryOperator *binary) {
    return binary->getOpcode() == llvm::Instruction::Add ||
           (binary->getOpcode() == llvm::Instruction::Or &&
            llvm::cast<llvm::PossiblyDisjointInst>(binary)->isDisjoint());
}

} // namespace

Cleaner::Cleaner(llvm::LLVMContext &ctx, const discover::Program &program, const ProgramFacts &facts,
                 const CleanOptions &options, llvm::Module &module)
    : ctx_(ctx), image_(program.image()), facts_(facts), options_(options), module_(module),
      file_(arch::RegisterFile::get(image_.arch())), layout_(ctx, file_),
      cc_(default_calling_convention(image_)), x86_(image_.arch() == Arch::X86_64) {
    const arch::Abi &abi = arch::Abi::get(cc_);
    int_args_ = abi.int_args;
    fp_args_ = abi.float_args;
    ret_ = abi.int_return;
    fret_ = abi.float_return;
    volatile_ = abi.volatile_regs;
    // Image addresses are told apart from small integers only when the
    // image sits away from zero (not an ELF shared object at base 0).
    std::uint64_t low = ~0ull;
    for (const image::Segment &segment : image_.segments()) low = std::min(low, segment.address);
    host_domain_ = low != ~0ull && low >= kMinHostDomainBase;
}

// Clean-IR generation (lift_clean), the last stage of the static pipeline:
//
//   Program -> lift_program -> analyze (ProgramFacts) -> lift_clean -> CleanProgram
//
// Phases of run(), in order:
//   1. index the state-passing bodies and collect their calls;
//   2. declare a native function per signature and define it as a wrapper
//      that sets up a State and a private stack alloca around the body;
//   3. rewrite calls between bodies, to imports and through pointers into
//      native calls (@taroo.icall for indirect ones);
//   4. inline the ABI-conforming bodies (O1) so the State becomes SSA;
//   5. build the single @image global and map guest data addresses to it;
//   6. lower the guest memory accesses to loads and stores by provenance,
//      and the remaining runtime calls to traps or constants;
//   7. simplify MBA, fold read-only image loads, optimize, name the data.
//
// The order matters:
//   - calls are collected before the bodies are renamed and rewritten;
//   - natives_ exists before make_icall, make_image_global (relocated slots
//     pointing at a native hold its address) and convert_data_constants;
//   - the State is promoted (O1) before memory is lowered, so stack
//     addresses are visible as the stack alloca plus a constant;
//   - @taroo.guest is created after O1 (which would drop it unused) and
//     before convert_data_constants, which must skip it.
Result<CleanProgram> Cleaner::run() {
    CleanProgram out;
    // 1. The state-passing bodies and their calls.
    index_bodies();
    collect_calls();
    for (const auto &[entry, body] : bodies_) body->setName("state." + lift::function_name(entry));
    make_placeholders();
    // 2. Native entries, then 3. native calls.
    declare_natives();
    make_icall();
    for (const auto &[entry, native] : natives_) define_native(entry, native);
    rewrite_calls();
    mark_bodies(out);
    // 4. Inline the conforming bodies and promote the State, so stack
    // addresses show as the stack alloca plus a constant...
    lift::optimize(module_, lift::OptLevel::O1);
    // 5. ...then turn guest memory accesses into loads and stores (the
    // optimizer dropped the helpers nothing used).
    to_ptr_ = module_.getFunction("taroo.ptr");
    make_image_global();
    // Without @image every image address would be dereferenced as a raw
    // host pointer (and @taroo.guest would be a plain inttoptr).
    if (image_global_.global == nullptr &&
        std::ranges::any_of(image_.segments(), [](const image::Segment &s) { return s.size != 0; }))
        return make_error(ErrorCode::Unsupported,
                          "clean: image segments span more than 2 GiB; cannot build @image");
    make_guest_helper();
    if (host_domain_) convert_data_constants();
    // 6. Memory accesses and the remaining runtime calls.
    lower_memory();
    lower_leftovers();
    // 7. Fold the MBA the guest carried (LLVM's InstCombine does not),
    // then optimize around the rewrites.
    if (options_.deobfuscate) (void)simplify_mba(module_);
    if (options_.optimize) optimize_to_fixpoint();
    // Drop orphaned Win64 taroo.call_foreign COFF inline-asm stubs once
    // optimization eliminates unused @taroo.icall paths so modules stay valid
    // for non-COFF ORC JIT targets too.
    if (llvm::Function *fc = module_.getFunction("taroo.call_foreign");
        fc == nullptr || fc->use_empty()) {
        if (fc != nullptr) fc->eraseFromParent();
        module_.setModuleInlineAsm("");
    }
    name_data();

    std::string errors;
    llvm::raw_string_ostream stream(errors);
    if (llvm::verifyModule(module_, &stream))
        return make_error(ErrorCode::Internal, "clean module does not verify: " + errors.substr(0, 400));
    return out;
}

// Placeholder for guest values becoming pointers, resolved once the
// State is promoted (see lower_memory): a pointer that came in as a
// pointer stays that pointer.
void Cleaner::make_placeholders() {
    to_ptr_ = llvm::Function::Create(llvm::FunctionType::get(ptr_type(), {i64()}, false),
                                     llvm::Function::ExternalLinkage, "taroo.ptr", module_);
    to_ptr_->setDoesNotAccessMemory();
    to_ptr_->setDoesNotThrow();
    to_ptr_->setWillReturn();
}

// ── memory ──
// `address` as a base pointer plus an i64 offset: the stack alloca or a
// pointer parameter (through ptrtoint), @image (a constant image address
// at top level, or inside arithmetic when host_domain_ keeps image
// addresses separated from small field offsets); else the @taroo.guest
// mapping. is_placeable answers whether the walk finds a base without
// emitting anything.
std::pair<llvm::Value *, llvm::Value *> Cleaner::place(llvm::IRBuilderBase &b, llvm::Value *address, int depth) {
    if (depth < kMaxProvenanceDepth) {
        if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(address);
            c && c->getBitWidth() <= 64 && (depth == 0 || host_domain_))
            if (const ImageGlobal *s = image_containing(c->getZExtValue()))
                return {s->global, b.getInt64(c->getZExtValue() - s->address)};
        if (auto *cast = llvm::dyn_cast<llvm::PtrToIntOperator>(address))
            return {cast->getPointerOperand(), b.getInt64(0)};
        if (auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(address)) {
            llvm::Value *lhs = binary->getOperand(0), *rhs = binary->getOperand(1);
            const bool add = is_additive(binary);
            if (add || binary->getOpcode() == llvm::Instruction::Sub) {
                if (is_placeable(lhs, depth + 1)) {
                    auto [base, offset] = place(b, lhs, depth + 1);
                    return {base, add ? b.CreateAdd(offset, rhs) : b.CreateSub(offset, rhs)};
                }
                if (add && is_placeable(rhs, depth + 1)) {
                    auto [base, offset] = place(b, rhs, depth + 1);
                    return {base, b.CreateAdd(offset, lhs)};
                }
            }
        }
    }
    // Host-domain data: every value is a host address.
    if (host_domain_) return {b.CreateIntToPtr(address, ptr_type()), b.getInt64(0)};
    return {b.CreateCall(guest_, {address}), b.getInt64(0)};
}

bool Cleaner::is_placeable(llvm::Value *address, int depth) const {
    if (depth >= kMaxProvenanceDepth) return false;
    if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(address);
        c && c->getBitWidth() <= 64 && (depth == 0 || host_domain_))
        return image_containing(c->getZExtValue()) != nullptr;
    if (llvm::isa<llvm::PtrToIntOperator>(address)) return true;
    if (auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(address)) {
        const bool add = is_additive(binary);
        if (add || binary->getOpcode() == llvm::Instruction::Sub)
            return is_placeable(binary->getOperand(0), depth + 1) ||
                   (add && is_placeable(binary->getOperand(1), depth + 1));
    }
    return false;
}

llvm::Value *Cleaner::host(llvm::IRBuilderBase &b, llvm::Value *address) {
    auto [base, offset] = place(b, address);
    return b.CreateGEP(b.getInt8Ty(), base, offset);
}

// The guest memory accesses (__taroo_read_*/write_*, read/write_bytes)
// become loads, stores and memcpys at host(address); the taroo.ptr
// placeholders become the host pointer of their guest value.
void Cleaner::lower_memory() {
    std::vector<llvm::CallInst *> accesses;
    for (llvm::Function &fn : module_)
        for (llvm::BasicBlock &block : fn)
            for (llvm::Instruction &inst : block)
                if (rt::match_memory_access(inst)) accesses.push_back(llvm::cast<llvm::CallInst>(&inst));
    if (to_ptr_ != nullptr) {
        std::vector<llvm::CallInst *> conversions;
        for (llvm::User *user : to_ptr_->users())
            if (auto *call = llvm::dyn_cast<llvm::CallInst>(user)) conversions.push_back(call);
        for (llvm::CallInst *call : conversions) {
            llvm::IRBuilder<> b(call);
            call->replaceAllUsesWith(host(b, call->getArgOperand(0)));
            call->eraseFromParent();
        }
        to_ptr_->eraseFromParent();
        to_ptr_ = nullptr;
    }
    for (llvm::CallInst *call : accesses) {
        auto access = rt::match_memory_access(*call);
        llvm::IRBuilder<> b(call);
        llvm::Value *address = call->getArgOperand(rt::kAddressArg);
        switch (access->kind) {
        case rt::AccessKind::ReadBytes:
            b.CreateMemCpy(call->getArgOperand(rt::kBufferArg), llvm::MaybeAlign(1), host(b, address),
                           llvm::MaybeAlign(1), call->getArgOperand(rt::kLengthArg));
            break;
        case rt::AccessKind::WriteBytes:
            b.CreateMemCpy(host(b, address), llvm::MaybeAlign(1), call->getArgOperand(rt::kBufferArg),
                           llvm::MaybeAlign(1), call->getArgOperand(rt::kLengthArg));
            break;
        case rt::AccessKind::Read: {
            llvm::Value *value = b.CreateAlignedLoad(call->getType(), host(b, address), llvm::MaybeAlign(1));
            call->replaceAllUsesWith(value);
            break;
        }
        case rt::AccessKind::Write:
            b.CreateAlignedStore(call->getArgOperand(rt::kValueArg), host(b, address), llvm::MaybeAlign(1));
            break;
        }
        call->eraseFromParent();
    }
}

// The runtime calls left: faults trap, environment reads take their
// fallback, nothing unwinds, the block budget never runs out.
void Cleaner::lower_leftovers() {
    std::vector<llvm::CallInst *> runtime_calls;
    for (llvm::Function &fn : module_)
        for (llvm::BasicBlock &block : fn)
            for (llvm::Instruction &inst : block)
                if (rt::is_runtime_call(inst)) runtime_calls.push_back(llvm::cast<llvm::CallInst>(&inst));
    for (llvm::CallInst *call : runtime_calls) {
        std::string_view name(call->getCalledFunction()->getName());
        llvm::IRBuilder<> b(call);
        if (name == rt::kFault || name == rt::kStop) {
            if (options_.report_stops) {
                llvm::FunctionCallee hook = module_.getOrInsertFunction(
                    "__taroo_test_stop", llvm::FunctionType::get(b.getVoidTy(), {b.getInt64Ty()}, false));
                b.CreateCall(hook, {call->getArgOperand(2)});
            }
            b.CreateIntrinsic(llvm::Intrinsic::trap, {}, llvm::ArrayRef<llvm::Value *>{});
        } else if (name == rt::kEnvironment) {
            call->replaceAllUsesWith(call->getArgOperand(3));
        } else if (name == rt::kUnwind) {
            call->replaceAllUsesWith(b.getInt64(0));
        } else if (name == rt::kTick) {
            call->replaceAllUsesWith(b.getTrue());
        } else {
            continue; // opaque intrinsics, monitors: kept as external calls
        }
        call->eraseFromParent();
    }
    if (llvm::Function *opaque = module_.getFunction(std::string(rt::kOpaque))) opaque->setName("taroo.opaque");
}

} // namespace taroo::analysis::detail

namespace taroo::analysis {

std::uint64_t state_callee_stack(const ProgramFacts &facts, std::uint64_t entry,
                                 const std::function<bool(std::uint64_t)> &stays_state_passing,
                                 std::uint64_t per_call_bytes, std::map<std::uint64_t, CalleeStack> &memo) {
    // A function reached again while its walk is in progress is recursion:
    // its in-progress entry says so, and the caller still counts the one
    // activation it makes (call bytes and frame). Recursion does not replace
    // the bounded need of the other callees; the budget is added to it.
    std::function<CalleeStack(std::uint64_t)> need = [&](std::uint64_t e) -> CalleeStack {
        if (auto known = memo.find(e); known != memo.end()) return known->second;
        auto f = facts.functions.find(e);
        if (f == facts.functions.end()) return {};
        memo[e] = CalleeStack{0, true}; // in progress
        CalleeStack out;
        for (std::uint64_t callee : f->second.callees) {
            if (!stays_state_passing(callee)) continue;
            auto callee_facts = facts.functions.find(callee);
            if (callee_facts == facts.functions.end()) {
                out.recursive = true; // no facts: no static bound
                continue;
            }
            const CalleeStack inner = need(callee);
            const auto frame = static_cast<std::uint64_t>(std::max<std::int64_t>(callee_facts->second.frame_bytes, 0));
            out.bounded = std::max(out.bounded, per_call_bytes + frame + inner.bounded);
            out.recursive = out.recursive || inner.recursive;
        }
        memo[e] = out;
        return out;
    };
    const CalleeStack total = need(entry);
    return total.bounded + (total.recursive ? kRecursionStackBytes : 0);
}

Result<CleanProgram> lift_clean(llvm::LLVMContext &context, const discover::Program &program,
                                const ProgramFacts &facts, const CleanOptions &options) {
    // The cleaner needs its own lift: unoptimized (it inlines and promotes the
    // State itself), without analysis markers, and with the dispatcher, so an
    // unresolved indirect jump still has a callee to lower. The analysis
    // module behind `facts` was lifted with different options and cannot be
    // reused.
    ProgramLiftOptions lift_options;
    lift_options.optimize = false;
    lift_options.abi_flags_dead = true;
    lift_options.dispatcher = true;
    auto lifted = lift_program(context, program, lift_options);
    if (!lifted) return std::unexpected(lifted.error());
    // Indirect calls become @taroo.icall calls, not the state dispatcher.
    if (llvm::Function *dispatch = lifted->module->getFunction(std::string(lift::runtime::kCallIndirect)))
        dispatch->deleteBody();
    detail::Cleaner cleaner(context, program, facts, options, *lifted->module);
    auto out = cleaner.run();
    if (!out) return out;
    out->module = std::move(lifted->module);
    out->failed = std::move(lifted->failed);
    return out;
}

} // namespace taroo::analysis
