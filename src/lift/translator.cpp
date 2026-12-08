// Fragment → LLVM IR (see taroo/lift/translator.hpp).
//
// FragmentTranslator::Impl walks one archsem fragment's nodes in order and
// keeps an archsem value id → llvm::Value map (`values`). Integers are always
// kept at exactly the width archsem gives the value (fit()). Registers go
// through StateLayout, guest memory through the __taroo_* runtime calls,
// floating point is bitcast int <-> float around LLVM FP operations
// (constrained intrinsics in strictfp functions), and opaque intrinsics
// become calls to typed `__taroo_op.*` wrappers around __taroo_opaque.
//
// build_instruction_function at the end of the file wraps one fragment as a
// complete single-step function that also computes the next PC.

#include "taroo/lift/translator.hpp"

#include "taroo/lift/runtime.hpp"
#include "taroo/sem/choice.hpp"
#include "taroo/sem/registers.hpp"

#include <llvm/ADT/APInt.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/ModRef.h>

#include <array>
#include <bit>
#include <format>

namespace taroo::lift {

using archsem::AtomicOp;
using archsem::BinOp;
using archsem::CmpOp;
using archsem::ConvertOp;
using archsem::FpOp;
using archsem::UnOp;
using sem::Node;
using sem::NodeKind;

namespace {

// Round-to-odd (AArch64 FCVTXN and archsem's `.rto` operations) has no LLVM
// rounding mode and no lowering here: the default mode would silently round
// to nearest-even instead, so such operations are Unsupported.
bool is_round_to_odd(const archsem::FpInfo &info) { return info.rounding() == archsem::Rounding::Odd; }

} // namespace

bool is_hint_intrinsic(std::string_view name) {
    return name == "PAUSE" || name == "x86.pause" || name.starts_with("x86.prefetch") ||
           name.starts_with("arm.prefetch") || name == "arm.yield";
}

bool is_aarch64_fp_effects(std::string_view name) {
    return name.starts_with("aarch64.") && name.ends_with(".effects");
}

bool is_aarch64_fixed_fp_convert(std::string_view name) {
    return name == "aarch64.scvtf.fixed" || name == "aarch64.ucvtf.fixed" ||
           name == "aarch64.fcvtzs.fixed" || name == "aarch64.fcvtzu.fixed";
}

bool is_inline_intrinsic(std::string_view name) {
    return is_hint_intrinsic(name) || name == "aarch64.memory.address" ||
           name == "aarch64.memory.unprivileged.address" || name == "aarch64.simd.structure.postindex_address" ||
           name == "aarch64.simd.write_extent" || name == "aarch64.fp.round.controls" ||
           is_aarch64_fp_effects(name) || is_aarch64_fixed_fp_convert(name);
}

Result<void> check_translatable(const sem::FragmentRef &fragment, bool in_function) {
    switch (fragment.control().kind()) {
    case archsem::ControlKind::Repeat:
    case archsem::ControlKind::LoopLatch:
        if (in_function) break;
        [[fallthrough]];
    case archsem::ControlKind::Other:
        return make_error(ErrorCode::Unsupported,
                          std::format("control {}", archsem::to_string(fragment.control().kind())));
    default: break;
    }
    for (Node node : fragment.nodes()) {
        switch (node.kind()) {
        case NodeKind::LoadTry:
            return make_error(ErrorCode::Unsupported, "fault-reporting load requires a fallible memory callback");
        case NodeKind::Load:
        case NodeKind::LoadCond:
        case NodeKind::Store:
        case NodeKind::StoreCond:
            if (node.memory().endian() == archsem::Endian::Big)
                return make_error(ErrorCode::Unsupported, "big-endian memory access");
            break;
        case NodeKind::AtomicRmw:
            if (node.inputs().size() != 2)
                return make_error(ErrorCode::Unsupported, "predicated atomic");
            break;
        case NodeKind::AtomicCmpxchg:
            if (node.inputs().size() != 3)
                return make_error(ErrorCode::Unsupported, "predicated cmpxchg");
            break;
        case NodeKind::LoadExclusive:
            if (node.inputs().size() != 1)
                return make_error(ErrorCode::Unsupported, "predicated exclusive load");
            break;
        case NodeKind::StoreExclusive:
            if (node.inputs().size() != 2)
                return make_error(ErrorCode::Unsupported, "predicated exclusive store");
            break;
        case NodeKind::FpBinOp:
            if (node.fpop() == FpOp::MulX || node.fpop() == FpOp::Unknown)
                return make_error(ErrorCode::Unsupported, "fp binop");
            break;
        default: break;
        }
    }
    for (std::size_t i = 0; i < fragment.nodes().size(); ++i)
        if (auto info = fragment.fp(i); info && is_round_to_odd(*info))
            return make_error(ErrorCode::Unsupported, "round-to-odd floating point");
    return {};
}

llvm::FunctionType *lifted_function_type(llvm::LLVMContext &context) {
    llvm::Type *ptr = llvm::PointerType::getUnqual(context);
    return llvm::FunctionType::get(ptr, {ptr, ptr}, false);
}

llvm::Value *as_bool(Builder &builder, llvm::Value *v) {
    if (v->getType()->isIntegerTy(1)) return v;
    return builder.CreateICmpNE(v, llvm::ConstantInt::get(v->getType(), 0));
}

// ─── emission ───────────────────────────────────────────────────────────────

// Per-fragment emission state. node() translates one node; everything else
// is a helper for a family of nodes.
struct FragmentTranslator::Impl {
    llvm::Module &module;
    const StateLayout &layout;
    const arch::RegisterFile &file;
    Builder &b;
    llvm::Value *state; // the working State the fragment reads and writes
    llvm::Value *mem;   // the runtime's memory token
    const sem::FragmentRef &fragment;
    std::vector<llvm::Value *> &values; // archsem value id -> IR value
    std::uint64_t pc;                   // stored to the program counter on a fault
    const FragmentTranslator::ExitHook &exit_hook;
    const FragmentTranslator::LeaveHook &leave_hook;
    const FragmentTranslator::FaultHook &fault_hook;

    llvm::LLVMContext &ctx() { return module.getContext(); }
    llvm::IntegerType *ity(unsigned bits) { return llvm::IntegerType::get(ctx(), bits); }

    Result<llvm::Value *> in(const Node &node, std::size_t i) {
        if (i >= node.inputs().size())
            return make_error(ErrorCode::LiftFailed, "missing node input");
        sem::ValueId id = node.input(i);
        if (id >= values.size() || values[id] == nullptr)
            return make_error(ErrorCode::LiftFailed, std::format("value v{} used before def", id));
        return values[id];
    }

    llvm::Value *fit(llvm::Value *v, unsigned bits) {
        unsigned have = v->getType()->getIntegerBitWidth();
        if (have == bits) return v;
        return have < bits ? b.CreateZExt(v, ity(bits)) : b.CreateTrunc(v, ity(bits));
    }

    llvm::Value *as_bool(llvm::Value *v) { return lift::as_bool(b, v); }

    void define(sem::ValueId id, llvm::Value *v) {
        if (id >= values.size()) values.resize(id + 1, nullptr);
        unsigned bits = fragment.bits_of(id);
        if (bits != 0 && v->getType()->isIntegerTy()) v = fit(v, bits);
        values[id] = v;
    }
    void define(const Node &node, llvm::Value *v) {
        if (auto out = node.output()) define(*out, v);
    }

    llvm::Value *address(llvm::Value *v) { return fit(v, 64); }

    // ── runtime memory ──
    llvm::Value *load(llvm::Value *addr, unsigned bits) {
        if (runtime::has_scalar_access(bits))
            return b.CreateCall(runtime::read(module, bits), {mem, addr});
        unsigned bytes = (bits + 7) / 8;
        llvm::Type *slot = ity(bytes * 8);
        llvm::Value *tmp = entry_alloca(slot);
        b.CreateCall(runtime::read_bytes(module), {mem, addr, tmp, b.getInt64(bytes)});
        return fit(b.CreateLoad(slot, tmp), bits);
    }

    void store(llvm::Value *addr, llvm::Value *value, unsigned bits) {
        value = fit(value, bits);
        if (runtime::has_scalar_access(bits)) {
            b.CreateCall(runtime::write(module, bits), {mem, addr, value});
            return;
        }
        unsigned bytes = (bits + 7) / 8;
        llvm::Type *slot = ity(bytes * 8);
        llvm::Value *tmp = entry_alloca(slot);
        b.CreateStore(fit(value, bytes * 8), tmp);
        b.CreateCall(runtime::write_bytes(module), {mem, addr, tmp, b.getInt64(bytes)});
    }

    llvm::Value *entry_alloca(llvm::Type *type) {
        llvm::Function *fn = b.GetInsertBlock()->getParent();
        llvm::IRBuilder<> entry(&fn->getEntryBlock(), fn->getEntryBlock().begin());
        return entry.CreateAlloca(type);
    }

    // ── faults ──
    // A block that leaves through the fault path: store the PC to the
    // working state, then either hand over to the fault hook, or call
    // __taroo_fault and end the path (leave hook, else `ret %mem`).
    llvm::BasicBlock *fault_block(std::string_view name) {
        llvm::Function *fn = b.GetInsertBlock()->getParent();
        auto *block = llvm::BasicBlock::Create(ctx(), "fault", fn);
        Builder fb(block);
        fb.getInserter().pc = b.getInserter().pc;
        fb.CreateStore(fb.getInt64(pc),
                       layout.pointer(fb, state, file.program_counter()));
        if (fault_hook) {
            fault_hook(fb, name);
            return block;
        }
        llvm::Value *real = exit_hook ? exit_hook(fb) : state;
        fb.CreateCall(runtime::fault(module),
                      {real, mem, fb.getInt64(pc), fb.CreateGlobalString(name)});
        if (leave_hook)
            leave_hook(fb);
        else
            fb.CreateRet(mem);
        return block;
    }

    void continue_in_new_block(std::string_view name) {
        llvm::Function *fn = b.GetInsertBlock()->getParent();
        b.SetInsertPoint(llvm::BasicBlock::Create(ctx(), llvm::StringRef(name.data(), name.size()),
                                                  fn));
    }

    // ── floating point ──
    llvm::Type *float_type(unsigned bits, archsem::FpFormat format) {
        if (format == archsem::FpFormat::BF16) return llvm::Type::getBFloatTy(ctx());
        switch (bits) {
        case 16: return llvm::Type::getHalfTy(ctx());
        case 32: return llvm::Type::getFloatTy(ctx());
        case 64: return llvm::Type::getDoubleTy(ctx());
        case 80: return llvm::Type::getX86_FP80Ty(ctx());
        case 128: return llvm::Type::getFP128Ty(ctx());
        default: return nullptr;
        }
    }

    // llvm.set.rounding encoding: 0 toward zero, 1 nearest-even, 2 upward,
    // 3 downward, 4 nearest-away. kKeepRounding: leave the mode alone.
    static constexpr int kKeepRounding = -1;
    static int rounding_code(archsem::Rounding r) {
        switch (r) {
        case archsem::Rounding::Zero: return 0;
        case archsem::Rounding::Up: return 2;
        case archsem::Rounding::Down: return 3;
        case archsem::Rounding::NearestAway: return 4;
        // Dynamic and nearest-even run in the current (default) mode.
        // Round-to-odd never gets here: it is rejected as Unsupported.
        default: return kKeepRounding;
        }
    }

    // Runs `body` under rounding mode `r`, restoring the previous mode.
    // This is sound under optimization because any fragment with a static
    // rounding mode makes the function strictfp (needs_strict_fp), so the
    // builder emits constrained FP operations that cannot move across the
    // get/set_rounding bracket.
    llvm::Value *with_rounding(archsem::Rounding r, const std::function<llvm::Value *()> &body) {
        int code = rounding_code(r);
        if (code == kKeepRounding) return body();
        llvm::ArrayRef<llvm::Type *> none;
        llvm::Value *saved = b.CreateIntrinsic(b.getInt32Ty(), llvm::Intrinsic::get_rounding,
                                               llvm::ArrayRef<llvm::Value *>{});
        b.CreateIntrinsic(llvm::Intrinsic::set_rounding, none, {b.getInt32(code)});
        llvm::Value *result = body();
        b.CreateIntrinsic(llvm::Intrinsic::set_rounding, none, {saved});
        return result;
    }

    // The constrained (strictfp) twin of an FP intrinsic fp_call emits.
    static llvm::Intrinsic::ID constrained_of(llvm::Intrinsic::ID plain) {
        switch (plain) {
        case llvm::Intrinsic::rint: return llvm::Intrinsic::experimental_constrained_rint;
        case llvm::Intrinsic::roundeven: return llvm::Intrinsic::experimental_constrained_roundeven;
        case llvm::Intrinsic::round: return llvm::Intrinsic::experimental_constrained_round;
        case llvm::Intrinsic::trunc: return llvm::Intrinsic::experimental_constrained_trunc;
        case llvm::Intrinsic::ceil: return llvm::Intrinsic::experimental_constrained_ceil;
        case llvm::Intrinsic::floor: return llvm::Intrinsic::experimental_constrained_floor;
        case llvm::Intrinsic::minimum: return llvm::Intrinsic::experimental_constrained_minimum;
        case llvm::Intrinsic::maximum: return llvm::Intrinsic::experimental_constrained_maximum;
        case llvm::Intrinsic::minnum: return llvm::Intrinsic::experimental_constrained_minnum;
        case llvm::Intrinsic::maxnum: return llvm::Intrinsic::experimental_constrained_maxnum;
        case llvm::Intrinsic::fma: return llvm::Intrinsic::experimental_constrained_fma;
        case llvm::Intrinsic::sqrt: return llvm::Intrinsic::experimental_constrained_sqrt;
        case llvm::Intrinsic::sin: return llvm::Intrinsic::experimental_constrained_sin;
        case llvm::Intrinsic::cos: return llvm::Intrinsic::experimental_constrained_cos;
        case llvm::Intrinsic::tan: return llvm::Intrinsic::experimental_constrained_tan;
        default: return llvm::Intrinsic::not_intrinsic;
        }
    }

    // An FP intrinsic that depends on the FP environment: its constrained
    // form in strictfp code (the builder is FP-constrained), else the plain one.
    llvm::Value *fp_call(llvm::Intrinsic::ID plain, std::initializer_list<llvm::Value *> args) {
        llvm::Type *type = (*args.begin())->getType();
        std::vector<llvm::Value *> list(args);
        if (!b.getIsFPConstrained()) return b.CreateIntrinsic(plain, {type}, list);
        llvm::Function *fn = llvm::Intrinsic::getOrInsertDeclaration(&module, constrained_of(plain), {type});
        return b.CreateConstrainedFPCall(fn, list);
    }

    // Rounds to an integral value in mode `r` (rint: the current mode).
    llvm::Value *round_integral(llvm::Value *f, archsem::Rounding r) {
        llvm::Intrinsic::ID id = llvm::Intrinsic::rint;
        switch (r) {
        case archsem::Rounding::NearestEven: id = llvm::Intrinsic::roundeven; break;
        case archsem::Rounding::NearestAway: id = llvm::Intrinsic::round; break;
        case archsem::Rounding::Zero: id = llvm::Intrinsic::trunc; break;
        case archsem::Rounding::Up: id = llvm::Intrinsic::ceil; break;
        case archsem::Rounding::Down: id = llvm::Intrinsic::floor; break;
        default: break;
        }
        return fp_call(id, {f});
    }

    Result<llvm::Value *> fp_binary(FpOp op, std::span<llvm::Value *const> args, unsigned bits,
                                    const std::optional<archsem::FpInfo> &info) {
        // Also checked by check_translatable; function lifting does not run it.
        if (info && is_round_to_odd(*info))
            return make_error(ErrorCode::Unsupported, "round-to-odd floating point");
        llvm::Type *ft = float_type(bits, info ? info->format() : archsem::FpFormat::None);
        if (ft == nullptr)
            return make_error(ErrorCode::Unsupported, std::format("fp width {}", bits));
        std::vector<llvm::Value *> f;
        for (llvm::Value *a : args) f.push_back(b.CreateBitCast(fit(a, bits), ft));
        archsem::Rounding r = info ? info->rounding() : archsem::Rounding::Dynamic;
        llvm::Value *result = with_rounding(r, [&]() -> llvm::Value * {
            switch (op) {
            case FpOp::Add: return b.CreateFAdd(f[0], f[1]);
            case FpOp::Sub: return b.CreateFSub(f[0], f[1]);
            case FpOp::Mul: return b.CreateFMul(f[0], f[1]);
            case FpOp::Div: return b.CreateFDiv(f[0], f[1]);
            case FpOp::Rem: return b.CreateFRem(f[0], f[1]);
            case FpOp::Min: return fp_call(llvm::Intrinsic::minimum, {f[0], f[1]});
            case FpOp::Max: return fp_call(llvm::Intrinsic::maximum, {f[0], f[1]});
            case FpOp::MinNm: return fp_call(llvm::Intrinsic::minnum, {f[0], f[1]});
            case FpOp::MaxNm: return fp_call(llvm::Intrinsic::maxnum, {f[0], f[1]});
            case FpOp::Fma:
                if (f.size() < 3) return nullptr;
                return fp_call(llvm::Intrinsic::fma, {f[0], f[1], f[2]});
            default: return nullptr;
            }
        });
        if (result == nullptr) return make_error(ErrorCode::Unsupported, "fp operation");
        return b.CreateBitCast(result, ity(bits));
    }

    // A node with typed FP detail (FpInfo): binary, FMA, unary, compare,
    // float <-> float / int conversions.
    Result<llvm::Value *> fp_intrinsic(const Node &node, const archsem::FpInfo &info) {
        if (is_round_to_odd(info))
            return make_error(ErrorCode::Unsupported, "round-to-odd floating point");
        std::vector<llvm::Value *> args;
        for (std::size_t i = 0; i < node.inputs().size(); ++i) {
            auto v = in(node, i);
            if (!v) return std::unexpected(v.error());
            args.push_back(*v);
        }
        if (args.empty()) return make_error(ErrorCode::LiftFailed, "fp intrinsic without operands");
        unsigned bits = info.bits();
        llvm::Type *ft = float_type(bits, info.format());

        switch (info.kind()) {
        case archsem::FpKind::Binary:
            return fp_binary(info.binop(), args, bits, info);
        case archsem::FpKind::Fma:
            return fp_binary(FpOp::Fma, args, bits, info);
        case archsem::FpKind::Unary: {
            if (ft == nullptr) break;
            llvm::Value *a = b.CreateBitCast(fit(args[0], bits), ft);
            llvm::Value *r = nullptr;
            switch (info.unop()) {
            case archsem::FpUnOp::Sqrt:
                r = with_rounding(info.rounding(), [&] { return fp_call(llvm::Intrinsic::sqrt, {a}); });
                break;
            case archsem::FpUnOp::Neg: r = b.CreateFNeg(a); break;
            case archsem::FpUnOp::Abs: r = b.CreateUnaryIntrinsic(llvm::Intrinsic::fabs, a); break;
            case archsem::FpUnOp::Round: r = round_integral(a, info.rounding()); break;
            case archsem::FpUnOp::Sin: r = fp_call(llvm::Intrinsic::sin, {a}); break;
            case archsem::FpUnOp::Cos: r = fp_call(llvm::Intrinsic::cos, {a}); break;
            case archsem::FpUnOp::Tan: r = fp_call(llvm::Intrinsic::tan, {a}); break;
            default: break;
            }
            if (r == nullptr) break;
            return b.CreateBitCast(r, ity(bits));
        }
        case archsem::FpKind::Compare: {
            if (ft == nullptr || args.size() < 2) break;
            llvm::Value *x = b.CreateBitCast(fit(args[0], bits), ft);
            llvm::Value *y = b.CreateBitCast(fit(args[1], bits), ft);
            llvm::CmpInst::Predicate p;
            switch (info.predicate()) {
            case archsem::FpCmp::Oeq: p = llvm::CmpInst::FCMP_OEQ; break;
            case archsem::FpCmp::One: p = llvm::CmpInst::FCMP_ONE; break;
            case archsem::FpCmp::Olt: p = llvm::CmpInst::FCMP_OLT; break;
            case archsem::FpCmp::Ole: p = llvm::CmpInst::FCMP_OLE; break;
            case archsem::FpCmp::Ogt: p = llvm::CmpInst::FCMP_OGT; break;
            case archsem::FpCmp::Oge: p = llvm::CmpInst::FCMP_OGE; break;
            case archsem::FpCmp::Ord: p = llvm::CmpInst::FCMP_ORD; break;
            case archsem::FpCmp::Uno: p = llvm::CmpInst::FCMP_UNO; break;
            case archsem::FpCmp::Ueq: p = llvm::CmpInst::FCMP_UEQ; break;
            case archsem::FpCmp::Une: p = llvm::CmpInst::FCMP_UNE; break;
            default: return make_error(ErrorCode::Unsupported, "fp compare predicate");
            }
            return b.CreateFCmp(p, x, y);
        }
        case archsem::FpKind::Convert: {
            llvm::Type *to = float_type(info.result_bits(), info.result_format());
            if (ft == nullptr || to == nullptr) break;
            llvm::Value *a = b.CreateBitCast(fit(args[0], bits), ft);
            llvm::Value *r = with_rounding(info.rounding(), [&] {
                return b.CreateFPCast(a, to);
            });
            return b.CreateBitCast(r, ity(info.result_bits()));
        }
        case archsem::FpKind::ToInteger: {
            if (ft == nullptr) break;
            llvm::Value *a = round_integral(b.CreateBitCast(fit(args[0], bits), ft),
                                            info.rounding());
            llvm::Intrinsic::ID id =
                info.is_signed() ? llvm::Intrinsic::fptosi_sat : llvm::Intrinsic::fptoui_sat;
            llvm::Value *saturated = b.CreateIntrinsic(id, {ity(info.result_bits()), ft}, {a});
            if (file.arch() != Arch::X86_64) return saturated;  // AArch64 saturates, NaN to 0
            // archsem leaves a NaN or out-of-range result to the architecture.
            // x86 writes the integer indefinite: the signed minimum, or all
            // ones from an unsigned conversion. Saturation already gives the
            // signed minimum below the range and all ones above it.
            const unsigned n = info.result_bits();
            llvm::Value *indefinite, *out;
            if (info.is_signed()) {
                llvm::APFloat bound(ft->getFltSemantics());
                bound.convertFromAPInt(llvm::APInt::getOneBitSet(n + 1, n - 1), false, llvm::APFloat::rmNearestTiesToEven);
                out = b.CreateFCmpUGE(a, llvm::ConstantFP::get(ft, bound));  // NaN or >= 2^(n-1)
                indefinite = llvm::ConstantInt::get(ity(n), llvm::APInt::getSignedMinValue(n));
            } else {
                out = b.CreateFCmpULT(a, llvm::ConstantFP::get(ft, 0.0));  // NaN or negative
                indefinite = llvm::ConstantInt::get(ity(n), llvm::APInt::getAllOnes(n));
            }
            return b.CreateSelect(out, indefinite, saturated);
        }
        case archsem::FpKind::FromInteger: {
            llvm::Type *to = float_type(info.result_bits(), info.result_format());
            if (to == nullptr) break;
            llvm::Value *a = fit(args[0], bits);
            llvm::Value *r = with_rounding(info.rounding(), [&] {
                return info.is_signed() ? b.CreateSIToFP(a, to) : b.CreateUIToFP(a, to);
            });
            return b.CreateBitCast(r, ity(info.result_bits()));
        }
        }
        return make_error(ErrorCode::Unsupported,
                          std::format("fp intrinsic {}", node.op_name()));
    }

    // `__taroo_op.<name>.<signature>[.<contract>]`: one typed wrapper per
    // intrinsic, signature and descriptor contract, with the memory effects
    // its descriptor allows, whose body marshals to the generic
    // __taroo_opaque(state, mem, name, args, results).
    llvm::Function *opaque_wrapper(const Node &node, const std::optional<archsem::IntrinsicInfo> &info,
                                   const std::vector<llvm::Type *> &args,
                                   const std::vector<unsigned> &results) {
        // The State is passed only when the descriptor lists register
        // effects: an escaping State would keep SROA from promoting it.
        const bool touches_state = takes_state(info);
        // What the descriptor says the operation touches beyond its operands.
        const bool touches_memory = !info || info->memory() != archsem::OpaqueMemory::None;
        const bool is_volatile = !info || info->is_volatile();
        const bool will_return = info && info->faults() == archsem::OpaqueFaults::None &&
                                 info->control() == archsem::OpaqueControl::Fallthrough;

        std::string signature;
        for (llvm::Type *t : args) signature += std::format(".i{}", t->getIntegerBitWidth());
        signature += ".r";
        for (unsigned bits : results) signature += std::format(".i{}", bits);
        // Instances of one intrinsic can carry different descriptors (e.g.
        // segment-register reads only where a segment applies). Everything
        // that shapes the wrapper is part of the name, so a cached wrapper is
        // never called with the wrong arity or the wrong effects. Contract
        // letters: s takes the State, n touches no guest memory, p is not
        // volatile, w will return. The most conservative contract (no
        // State, guest memory, volatile, may not return) adds no suffix.
        std::string contract;
        if (touches_state) contract += "s";
        if (!touches_memory) contract += "n";
        if (!is_volatile) contract += "p";
        if (will_return) contract += "w";
        std::string name = std::format("{}{}{}{}", runtime::kOpaqueOpPrefix, node.op_name(), signature,
                                       contract.empty() ? "" : ".", contract);
        if (llvm::Function *existing = module.getFunction(name)) return existing;

        const unsigned first = touches_state ? 2 : 1;
        llvm::Type *ptr = llvm::PointerType::getUnqual(ctx());
        std::vector<llvm::Type *> params{ptr};
        if (touches_state) params.insert(params.begin(), ptr);
        params.insert(params.end(), args.begin(), args.end());
        std::vector<llvm::Type *> result_types;
        for (unsigned bits : results) result_types.push_back(ity(bits));
        llvm::Type *ret = results.empty()       ? llvm::Type::getVoidTy(ctx())
                          : results.size() == 1 ? result_types[0]
                                                : llvm::StructType::get(ctx(), result_types);
        auto *fn = llvm::Function::Create(llvm::FunctionType::get(ret, params, false),
                                          llvm::Function::InternalLinkage, name, module);
        fn->addFnAttr(llvm::Attribute::NoUnwind);

        llvm::MemoryEffects effects = llvm::MemoryEffects::none();
        if (touches_state) effects |= llvm::MemoryEffects::argMemOnly(llvm::ModRefInfo::ModRef);
        if (touches_memory || is_volatile)
            effects |= llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::ModRef);
        if (will_return) fn->addFnAttr(llvm::Attribute::WillReturn);
        fn->setMemoryEffects(effects);

        // Body: operands and results through i64 limb arrays.
        llvm::IRBuilder<> wb(llvm::BasicBlock::Create(ctx(), "entry", fn));
        std::size_t arg_limbs = 0, result_limbs = 0;
        for (llvm::Type *t : args) arg_limbs += (t->getIntegerBitWidth() + 63) / 64;
        for (unsigned bits : results) result_limbs += (bits + 63) / 64;
        llvm::Value *arg_buf = wb.CreateAlloca(wb.getInt64Ty(), wb.getInt64(std::max<std::size_t>(1, arg_limbs)));
        llvm::Value *res_buf = wb.CreateAlloca(wb.getInt64Ty(), wb.getInt64(std::max<std::size_t>(1, result_limbs)));
        std::size_t limb = 0;
        for (unsigned i = 0; i < args.size(); ++i) {
            unsigned limbs = (args[i]->getIntegerBitWidth() + 63) / 64;
            llvm::Value *wide = wb.CreateZExt(fn->getArg(i + first), wb.getIntNTy(limbs * 64));
            wb.CreateStore(wide, wb.CreateConstGEP1_64(wb.getInt64Ty(), arg_buf, limb));
            limb += limbs;
        }
        wb.CreateCall(runtime::opaque(module),
                      {touches_state ? static_cast<llvm::Value *>(fn->getArg(0))
                                     : llvm::ConstantPointerNull::get(llvm::PointerType::getUnqual(ctx())),
                       fn->getArg(first - 1), wb.CreateGlobalString(node.op_name()), arg_buf, res_buf});
        limb = 0;
        llvm::Value *out = results.size() > 1 ? llvm::PoisonValue::get(ret) : nullptr;
        for (unsigned i = 0; i < results.size(); ++i) {
            unsigned limbs = (results[i] + 63) / 64;
            llvm::Value *v = wb.CreateTrunc(
                wb.CreateLoad(wb.getIntNTy(limbs * 64), wb.CreateConstGEP1_64(wb.getInt64Ty(), res_buf, limb)),
                result_types[i]);
            limb += limbs;
            if (results.size() == 1) out = v;
            else out = wb.CreateInsertValue(out, v, {i});
        }
        if (results.empty()) wb.CreateRetVoid();
        else wb.CreateRet(out);
        return fn;
    }

    static bool takes_state(const std::optional<archsem::IntrinsicInfo> &info) {
        return !info || !info->registers().empty();
    }

    // AArch64 address preparation. Architectura routes every load/store
    // address through one of these intrinsics so that an environment can
    // apply SP-alignment checks, checked pointer arithmetic (FEAT_CPA) and
    // address masks. taroo models the default user-mode environment, the
    // one archsem's reference machine uses without explicit bindings: no SP
    // alignment check, plain 64-bit arithmetic, no tag masking. Lowered
    // inline, the address arithmetic stays visible to the stack and memory
    // analyses; an opaque call would hide every stack access behind it.
    //
    // Returns nullopt when `node` is not one of them.
    std::optional<Result<void>> address_intrinsic(const Node &node) {
        // Flag bits of aarch64.memory.address's third input (Architectura's
        // arm64/ordinary_memory.rs).
        constexpr std::uint64_t kPostIndex = 4; // address = base, then base += delta
        constexpr std::uint64_t kDirect = 8;    // address = raw, base unchanged
        const std::string_view name = node.op_name();
        const auto outs = node.outputs();
        auto inputs = [&](std::size_t count) -> Result<std::vector<llvm::Value *>> {
            std::vector<llvm::Value *> values;
            for (std::size_t i = 0; i < count; ++i) {
                auto v = in(node, i);
                if (!v) return std::unexpected(v.error());
                values.push_back(*v);
            }
            return values;
        };
        auto u64 = [&](llvm::Value *v) { return b.CreateZExtOrTrunc(v, b.getInt64Ty()); };
        auto out = [&](std::size_t i, llvm::Value *v) {
            define(outs[i], b.CreateZExtOrTrunc(v, ity(std::max<unsigned>(1, fragment.bits_of(outs[i])))));
        };

        if (name == "aarch64.memory.address") {
            // (base, raw effective address, flags, post-index delta, enabled)
            //   -> (access address, written-back base)
            if (node.inputs().size() != 5 || outs.size() != 2) return std::nullopt;
            auto v = inputs(5);
            if (!v) return std::unexpected(v.error());
            llvm::Value *base = u64((*v)[0]), *raw = u64((*v)[1]), *flags = u64((*v)[2]);
            llvm::Value *delta = u64((*v)[3]);
            llvm::Value *enabled = b.CreateICmpNE(u64((*v)[4]), b.getInt64(0));
            auto has = [&](std::uint64_t bit) { return b.CreateICmpNE(b.CreateAnd(flags, bit), b.getInt64(0)); };
            // Disabled or direct: the access uses raw and the base is kept.
            llvm::Value *indexed = b.CreateAnd(enabled, b.CreateNot(has(kDirect)));
            llvm::Value *post = b.CreateAnd(indexed, has(kPostIndex));
            out(0, b.CreateSelect(post, base, raw));
            out(1, b.CreateSelect(post, b.CreateAdd(base, delta), b.CreateSelect(indexed, raw, base)));
            return Result<void>{};
        }
        if (name == "aarch64.memory.unprivileged.address") {
            // (base, raw effective address, uses SP) -> access address
            if (node.inputs().size() != 3 || outs.size() != 1) return std::nullopt;
            auto v = inputs(3);
            if (!v) return std::unexpected(v.error());
            out(0, u64((*v)[1]));
            return Result<void>{};
        }
        if (name == "aarch64.simd.structure.postindex_address") {
            // (base, delta) -> written-back base
            if (node.inputs().size() != 2 || outs.size() != 1) return std::nullopt;
            auto v = inputs(2);
            if (!v) return std::unexpected(v.error());
            out(0, b.CreateAdd(u64((*v)[0]), u64((*v)[1])));
            return Result<void>{};
        }
        return std::nullopt;
    }

    // Opaque intrinsic: a typed call to its wrapper (see opaque_wrapper).
    Result<void> opaque_call(const Node &node, std::size_t index) {
        if (is_hint_intrinsic(node.op_name())) {
            for (sem::ValueId out : node.outputs())
                define(out, b.CreateFreeze(llvm::PoisonValue::get(ity(std::max<unsigned>(1, fragment.bits_of(out))))));
            return {};
        }
        // Default user-mode non-SVE AArch64 environment (matching
        // archsem::Machine's default Arm64Guest where simd_sve_enabled is
        // false): NEON/scalar SIMD writes clear up to 128 bits. Lowering
        // inline keeps the local State from escaping into __taroo_opaque,
        // which would otherwise block SROA across the entire function.
        if (node.op_name() == "aarch64.simd.write_extent" && node.inputs().empty() && node.outputs().size() == 1) {
            const sem::ValueId out = node.outputs()[0];
            define(out, llvm::ConstantInt::get(ity(std::max<unsigned>(1, fragment.bits_of(out))), 128));
            return {};
        }
        // AArch64 FP `.effects` markers with no outputs only update sticky
        // IEEE exception flags in FPSR (unmodelled by taroo; difftest masks
        // FPSR exception bits). Keeping them opaque escapes the local State.
        if (is_aarch64_fp_effects(node.op_name()) && node.outputs().empty()) return {};
        // Default AArch64 CPU without FEAT_AFP: effective FPCR AH/NEP/FIZ
        // controls read as zero (matching Architectura's default Arm64Guest).
        if (node.op_name() == "aarch64.fp.round.controls" && node.inputs().size() == 1 && node.outputs().size() == 1) {
            const sem::ValueId out = node.outputs()[0];
            define(out, llvm::ConstantInt::get(ity(std::max<unsigned>(1, fragment.bits_of(out))), 0));
            return {};
        }
        // Scalar AArch64 fixed-point FP conversions (`SCVTF`/`UCVTF`/`FCVTZS`/
        // `FCVTZU` with `#fbits`): Architectura leaves these as opaque
        // primitives (issue valeria-org/architectura#16). Lower 32/64-bit
        // scalar forms inline via exact IEEE power-of-two scaling.
        if (is_aarch64_fixed_fp_convert(node.op_name()) && node.inputs().size() == 2 && node.outputs().size() == 1) {
            const sem::ValueId out = node.outputs()[0];
            const unsigned out_bits = fragment.bits_of(out);
            auto src_res = in(node, 0);
            auto fbits_res = in(node, 1);
            if (!src_res) return std::unexpected(src_res.error());
            if (!fbits_res) return std::unexpected(fbits_res.error());
            llvm::Value *src = *src_res;
            llvm::Value *fbits_raw = *fbits_res;
            const unsigned src_bits = src->getType()->getIntegerBitWidth();
            if ((src_bits == 32 || src_bits == 64) && (out_bits == 32 || out_bits == 64)) {
                // In AArch64 6-bit fixed-point immediate encoding, 0 encodes 64.
                llvm::Value *fb64 = b.CreateZExtOrTrunc(fbits_raw, b.getInt64Ty());
                llvm::Value *fb_eff = b.CreateSelect(b.CreateICmpEQ(fb64, b.getInt64(0)), b.getInt64(64), fb64);
                auto scale_factor = [&](unsigned fp_bits, bool negative_exp) -> llvm::Value * {
                    const std::uint64_t bias = fp_bits == 32 ? 127 : 1023;
                    const std::uint64_t mant = fp_bits == 32 ? 23 : 52;
                    llvm::Value *exp = negative_exp ? b.CreateSub(b.getInt64(bias), fb_eff)
                                                    : b.CreateAdd(b.getInt64(bias), fb_eff);
                    llvm::Value *bits_val = b.CreateShl(exp, b.getInt64(mant));
                    llvm::Type *fp_ty = fp_bits == 32 ? llvm::Type::getFloatTy(ctx()) : llvm::Type::getDoubleTy(ctx());
                    return b.CreateBitCast(b.CreateTruncOrBitCast(bits_val, ity(fp_bits)), fp_ty);
                };
                if (node.op_name() == "aarch64.scvtf.fixed" || node.op_name() == "aarch64.ucvtf.fixed") {
                    llvm::Type *fp_ty = out_bits == 32 ? llvm::Type::getFloatTy(ctx()) : llvm::Type::getDoubleTy(ctx());
                    llvm::Value *fp = node.op_name() == "aarch64.scvtf.fixed" ? b.CreateSIToFP(src, fp_ty)
                                                                              : b.CreateUIToFP(src, fp_ty);
                    llvm::Value *scaled = b.CreateFMul(fp, scale_factor(out_bits, true));
                    define(out, b.CreateBitCast(scaled, ity(out_bits)));
                    return {};
                }
                llvm::Type *fp_ty = src_bits == 32 ? llvm::Type::getFloatTy(ctx()) : llvm::Type::getDoubleTy(ctx());
                llvm::Value *fp = b.CreateBitCast(src, fp_ty);
                llvm::Value *scaled = b.CreateFMul(fp, scale_factor(src_bits, false));
                const llvm::Intrinsic::ID id = node.op_name() == "aarch64.fcvtzs.fixed" ? llvm::Intrinsic::fptosi_sat
                                                                                         : llvm::Intrinsic::fptoui_sat;
                llvm::Function *sat = llvm::Intrinsic::getOrInsertDeclaration(&module, id, {ity(out_bits), fp_ty});
                define(out, b.CreateCall(sat, {scaled}));
                return {};
            }
        }
        if (auto lowered = address_intrinsic(node)) return *lowered;
        std::optional<archsem::IntrinsicInfo> info = fragment.intrinsic(index);
        std::vector<llvm::Value *> args{mem};
        if (takes_state(info)) args.insert(args.begin(), state);
        std::vector<llvm::Type *> arg_types;
        for (std::size_t i = 0; i < node.inputs().size(); ++i) {
            auto v = in(node, i);
            if (!v) return std::unexpected(v.error());
            args.push_back(*v);
            arg_types.push_back((*v)->getType());
        }
        std::vector<unsigned> results;
        for (sem::ValueId out : node.outputs()) results.push_back(std::max<unsigned>(1, fragment.bits_of(out)));
        llvm::Function *wrapper = opaque_wrapper(node, info, arg_types, results);
        llvm::Value *call = b.CreateCall(wrapper, args);
        auto outs = node.outputs();
        if (outs.size() == 1) define(outs[0], call);
        for (unsigned i = 0; outs.size() > 1 && i < outs.size(); ++i)
            define(outs[i], b.CreateExtractValue(call, {i}));
        return {};
    }

    // ── integer operations ──
    llvm::Value *shift(BinOp op, llvm::Value *a, llvm::Value *count) {
        unsigned bits = a->getType()->getIntegerBitWidth();
        count = fit(count, bits);
        llvm::Value *width = llvm::ConstantInt::get(a->getType(), bits);
        llvm::Value *in_range = b.CreateICmpULT(count, width);
        // archsem proves counts are in range; keep the IR total anyway.
        llvm::Value *safe = b.CreateSelect(in_range, count, llvm::ConstantInt::get(a->getType(), 0));
        switch (op) {
        case BinOp::Shl:
            return b.CreateSelect(in_range, b.CreateShl(a, safe),
                                  llvm::ConstantInt::get(a->getType(), 0));
        case BinOp::LShr:
            return b.CreateSelect(in_range, b.CreateLShr(a, safe),
                                  llvm::ConstantInt::get(a->getType(), 0));
        case BinOp::AShr:
            return b.CreateSelect(in_range, b.CreateAShr(a, safe),
                                  b.CreateAShr(a, llvm::ConstantInt::get(a->getType(), bits - 1)));
        case BinOp::Rol: return b.CreateIntrinsic(llvm::Intrinsic::fshl, {a->getType()}, {a, a, count});
        case BinOp::Ror: return b.CreateIntrinsic(llvm::Intrinsic::fshr, {a->getType()}, {a, a, count});
        default: return nullptr;
        }
    }

    llvm::Value *divide(BinOp op, llvm::Value *a, llvm::Value *d) {
        // archsem traps division by zero / overflow before dividing; keep
        // the IR free of UB regardless.
        llvm::Type *t = a->getType();
        llvm::Value *zero = llvm::ConstantInt::get(t, 0);
        llvm::Value *one = llvm::ConstantInt::get(t, 1);
        llvm::Value *is_zero = b.CreateICmpEQ(d, zero);
        llvm::Value *safe = b.CreateSelect(is_zero, one, d);
        if (op == BinOp::SDiv || op == BinOp::SRem) {
            unsigned bits = t->getIntegerBitWidth();
            llvm::Value *min = llvm::ConstantInt::get(t, llvm::APInt::getSignedMinValue(bits));
            llvm::Value *overflow = b.CreateAnd(b.CreateICmpEQ(a, min),
                                                b.CreateICmpEQ(d, llvm::ConstantInt::getAllOnesValue(t)));
            safe = b.CreateSelect(overflow, one, safe);
        }
        switch (op) {
        case BinOp::UDiv: return b.CreateUDiv(a, safe);
        case BinOp::URem: return b.CreateURem(a, safe);
        case BinOp::SDiv: return b.CreateSDiv(a, safe);
        default: return b.CreateSRem(a, safe);
        }
    }

    Result<llvm::Value *> binop(const Node &node) {
        auto a = in(node, 0), c = in(node, 1);
        if (!a) return a;
        if (!c) return c;
        llvm::Value *x = *a;
        llvm::Value *y = fit(*c, x->getType()->getIntegerBitWidth());
        llvm::Type *t = x->getType();
        auto intrinsic = [&](llvm::Intrinsic::ID id) {
            return b.CreateBinaryIntrinsic(id, x, y);
        };
        switch (node.binop()) {
        case BinOp::Add: return b.CreateAdd(x, y);
        case BinOp::Sub: return b.CreateSub(x, y);
        case BinOp::Mul: return b.CreateMul(x, y);
        case BinOp::UDiv:
        case BinOp::SDiv:
        case BinOp::URem:
        case BinOp::SRem: return divide(node.binop(), x, y);
        case BinOp::And: return b.CreateAnd(x, y);
        case BinOp::Or: return b.CreateOr(x, y);
        case BinOp::Xor: return b.CreateXor(x, y);
        case BinOp::AndNot: return b.CreateAnd(x, b.CreateNot(y));
        case BinOp::OrNot: return b.CreateOr(x, b.CreateNot(y));
        case BinOp::Xnor: return b.CreateNot(b.CreateXor(x, y));
        case BinOp::Shl:
        case BinOp::LShr:
        case BinOp::AShr:
        case BinOp::Rol:
        case BinOp::Ror: return shift(node.binop(), x, *c);
        case BinOp::SMin: return intrinsic(llvm::Intrinsic::smin);
        case BinOp::SMax: return intrinsic(llvm::Intrinsic::smax);
        case BinOp::UMin: return intrinsic(llvm::Intrinsic::umin);
        case BinOp::UMax: return intrinsic(llvm::Intrinsic::umax);
        case BinOp::AddSatS: return intrinsic(llvm::Intrinsic::sadd_sat);
        case BinOp::AddSatU: return intrinsic(llvm::Intrinsic::uadd_sat);
        case BinOp::SubSatS: return intrinsic(llvm::Intrinsic::ssub_sat);
        case BinOp::SubSatU: return intrinsic(llvm::Intrinsic::usub_sat);
        case BinOp::MulWideU:
        case BinOp::MulWideS: {
            unsigned wide = t->getIntegerBitWidth() * 2;
            bool is_signed = node.binop() == BinOp::MulWideS;
            llvm::Value *wx = is_signed ? b.CreateSExt(x, ity(wide)) : b.CreateZExt(x, ity(wide));
            llvm::Value *wy = is_signed ? b.CreateSExt(y, ity(wide)) : b.CreateZExt(y, ity(wide));
            return b.CreateMul(wx, wy);
        }
        default: break;
        }
        return make_error(ErrorCode::Unsupported, std::format("binop {}", node.op()));
    }

    Result<llvm::Value *> unop(const Node &node) {
        auto a = in(node, 0);
        if (!a) return a;
        llvm::Value *x = *a;
        llvm::Value *no_poison = b.getFalse();
        switch (node.unop()) {
        case UnOp::Not: return b.CreateNot(x);
        case UnOp::Neg: return b.CreateNeg(x);
        case UnOp::Popcnt: return b.CreateUnaryIntrinsic(llvm::Intrinsic::ctpop, x);
        case UnOp::Clz:
            return b.CreateIntrinsic(llvm::Intrinsic::ctlz, {x->getType()}, {x, no_poison});
        case UnOp::Ctz:
            return b.CreateIntrinsic(llvm::Intrinsic::cttz, {x->getType()}, {x, no_poison});
        case UnOp::Bswap:
            if (x->getType()->getIntegerBitWidth() % 16 != 0) break;
            return b.CreateUnaryIntrinsic(llvm::Intrinsic::bswap, x);
        case UnOp::BitReverse: return b.CreateUnaryIntrinsic(llvm::Intrinsic::bitreverse, x);
        default: break;
        }
        return make_error(ErrorCode::Unsupported, std::format("unop {}", node.op()));
    }

    Result<llvm::Value *> compare(const Node &node) {
        auto a = in(node, 0), c = in(node, 1);
        if (!a) return a;
        if (!c) return c;
        llvm::Value *x = *a;
        llvm::Value *y = fit(*c, x->getType()->getIntegerBitWidth());
        llvm::CmpInst::Predicate p;
        switch (node.cmp()) {
        case CmpOp::Eq: p = llvm::CmpInst::ICMP_EQ; break;
        case CmpOp::Ne: p = llvm::CmpInst::ICMP_NE; break;
        case CmpOp::ULt: p = llvm::CmpInst::ICMP_ULT; break;
        case CmpOp::ULe: p = llvm::CmpInst::ICMP_ULE; break;
        case CmpOp::UGt: p = llvm::CmpInst::ICMP_UGT; break;
        case CmpOp::UGe: p = llvm::CmpInst::ICMP_UGE; break;
        case CmpOp::SLt: p = llvm::CmpInst::ICMP_SLT; break;
        case CmpOp::SLe: p = llvm::CmpInst::ICMP_SLE; break;
        case CmpOp::SGt: p = llvm::CmpInst::ICMP_SGT; break;
        case CmpOp::SGe: p = llvm::CmpInst::ICMP_SGE; break;
        default: return make_error(ErrorCode::Unsupported, std::format("compare {}", node.op()));
        }
        return b.CreateICmp(p, x, y);
    }

    llvm::Value *atomic_op(AtomicOp op, llvm::Value *old, llvm::Value *v) {
        switch (op) {
        case AtomicOp::Add: return b.CreateAdd(old, v);
        case AtomicOp::Sub: return b.CreateSub(old, v);
        case AtomicOp::And: return b.CreateAnd(old, v);
        case AtomicOp::Or: return b.CreateOr(old, v);
        case AtomicOp::Xor: return b.CreateXor(old, v);
        case AtomicOp::Xchg: return v;
        case AtomicOp::Clr: return b.CreateAnd(old, b.CreateNot(v));
        case AtomicOp::Neg: return b.CreateNeg(old);
        case AtomicOp::Not: return b.CreateNot(old);
        case AtomicOp::Min:
        case AtomicOp::SMin: return b.CreateBinaryIntrinsic(llvm::Intrinsic::smin, old, v);
        case AtomicOp::Max:
        case AtomicOp::SMax: return b.CreateBinaryIntrinsic(llvm::Intrinsic::smax, old, v);
        case AtomicOp::UMin: return b.CreateBinaryIntrinsic(llvm::Intrinsic::umin, old, v);
        case AtomicOp::UMax: return b.CreateBinaryIntrinsic(llvm::Intrinsic::umax, old, v);
        default: return nullptr;
        }
    }

    Result<llvm::Value *> read_register(const sem::Register &reg) {
        if (file.is_zero_register(sem::key_of(reg))) return llvm::ConstantInt::get(ity(reg.bits()), 0);
        auto slice = sem::resolve(file, reg);
        if (!slice) return std::unexpected(slice.error());
        return layout.read(b, state, *slice);
    }

    Result<void> write_register(const sem::Register &reg, llvm::Value *value,
                                archsem::WritePolicy policy) {
        if (file.is_zero_register(sem::key_of(reg))) return {};
        auto slice = sem::resolve(file, reg);
        if (!slice) return std::unexpected(slice.error());
        layout.write(b, state, *slice, fit(value, slice->bits),
                     static_cast<arch::WritePolicy>(policy));
        return {};
    }

    // ── node helpers ──
    // The first N inputs of `node`, or the first missing one's error.
    template <std::size_t N>
    Result<std::array<llvm::Value *, N>> inputs(const Node &node) {
        std::array<llvm::Value *, N> out{};
        for (std::size_t i = 0; i < N; ++i) {
            auto v = in(node, i);
            if (!v) return std::unexpected(v.error());
            out[i] = *v;
        }
        return out;
    }

    // Every input of `node`.
    Result<std::vector<llvm::Value *>> all_inputs(const Node &node) {
        std::vector<llvm::Value *> out;
        for (std::size_t i = 0; i < node.inputs().size(); ++i) {
            auto v = in(node, i);
            if (!v) return std::unexpected(v.error());
            out.push_back(*v);
        }
        return out;
    }

    // Emits `body` only when the i1 `condition` holds:
    //   br %condition, %<then_name>, %<join_name>
    // and leaves the builder at the start of the join block. Returns the
    // block `body` ended in (the then-side predecessor of the join).
    template <class Body>
    Result<llvm::BasicBlock *> when(llvm::Value *condition, const char *then_name, const char *join_name,
                                    Body &&body) {
        llvm::Function *fn = b.GetInsertBlock()->getParent();
        auto *then = llvm::BasicBlock::Create(ctx(), then_name, fn);
        auto *join = llvm::BasicBlock::Create(ctx(), join_name, fn);
        b.CreateCondBr(condition, then, join);
        b.SetInsertPoint(then);
        if (Result<void> ok = body(); !ok) return std::unexpected(ok.error());
        llvm::BasicBlock *then_end = b.GetInsertBlock();
        b.CreateBr(join);
        b.SetInsertPoint(join);
        return then_end;
    }

    // ── register nodes ──
    Result<void> write_register_if(const Node &n) {
        auto ops = inputs<2>(n); // value, condition
        if (!ops) return std::unexpected(ops.error());
        llvm::Value *value = (*ops)[0], *condition = (*ops)[1];
        auto done = when(as_bool(condition), "reg.write", "reg.done",
                         [&] { return write_register(n.reg(), value, n.write_policy()); });
        if (!done) return std::unexpected(done.error());
        return {};
    }

    // A register selected at run time from `lane` consecutive registers
    // (base, base+1, ...): a read selects among all of them, a write
    // rewrites each with either the new element or its current value.
    Result<void> indexed_register(const Node &n) {
        auto idx = in(n, 0);
        if (!idx) return std::unexpected(idx.error());
        sem::Register base = n.reg();
        arch::RegKey key = sem::key_of(base);
        llvm::Value *index_value = fit(*idx, 32);
        llvm::Value *result = nullptr;
        llvm::Value *element = nullptr;
        if (n.kind() == NodeKind::IndexedRegisterWrite) {
            auto v = in(n, 1);
            if (!v) return std::unexpected(v.error());
            element = fit(*v, base.bits());
        }
        for (std::uint32_t i = 0; i < n.lane(); ++i) {
            auto slice = file.resolve({key.bank, key.role, key.cid + i}, base.offset(), base.bits());
            if (!slice) return std::unexpected(slice.error());
            llvm::Value *hit = b.CreateICmpEQ(index_value, b.getInt32(i));
            llvm::Value *current = layout.read(b, state, *slice);
            if (element == nullptr) {
                result = result == nullptr ? current : b.CreateSelect(hit, current, result);
            } else {
                layout.write(b, state, *slice, b.CreateSelect(hit, element, current),
                             arch::WritePolicy::Default);
            }
        }
        if (result != nullptr) define(n, result);
        return {};
    }

    // ── value nodes ──
    Result<llvm::Value *> convert(const Node &n) {
        auto v = in(n, 0);
        if (!v) return std::unexpected(v.error());
        llvm::Type *to = ity(n.bits());
        unsigned have = (*v)->getType()->getIntegerBitWidth();
        if (have == n.bits()) return *v;
        switch (n.convert()) {
        case ConvertOp::Zext: return b.CreateZExt(*v, to);
        case ConvertOp::Sext: return b.CreateSExt(*v, to);
        case ConvertOp::Trunc: return b.CreateTrunc(*v, to);
        }
        return make_error(ErrorCode::Unsupported, "convert");
    }

    Result<llvm::Value *> select(const Node &n) {
        auto ops = inputs<3>(n); // condition, true value, false value
        if (!ops) return std::unexpected(ops.error());
        auto [c, t, f] = *ops;
        unsigned bits = t->getType()->getIntegerBitWidth();
        return b.CreateSelect(as_bool(c), t, fit(f, bits));
    }

    // Lane `n.lane()` (of width n.bits()) of a packed vector value.
    Result<llvm::Value *> extract_element(const Node &n) {
        auto v = in(n, 0);
        if (!v) return std::unexpected(v.error());
        std::uint64_t shift_bits = std::uint64_t{n.lane()} * n.bits();
        llvm::Value *x = *v;
        if (shift_bits != 0) x = b.CreateLShr(x, shift_bits);
        return fit(x, n.bits());
    }

    // The packed vector with lane `n.lane()` replaced by the element.
    Result<llvm::Value *> insert_element(const Node &n) {
        auto ops = inputs<2>(n); // vector, element
        if (!ops) return std::unexpected(ops.error());
        auto [v, e] = *ops;
        unsigned width = v->getType()->getIntegerBitWidth();
        unsigned element = e->getType()->getIntegerBitWidth();
        std::uint64_t offset = std::uint64_t{n.lane()} * element;
        llvm::APInt mask = llvm::APInt::getBitsSet(width, offset, offset + element);
        llvm::Value *kept = b.CreateAnd(v, llvm::ConstantInt::get(ctx(), ~mask));
        llvm::Value *placed = b.CreateShl(fit(e, width), offset);
        return b.CreateOr(kept, placed);
    }

    Result<llvm::Value *> choice(const Node &n, std::size_t index) {
        auto info = fragment.choice(index);
        if (!info) return b.CreateFreeze(llvm::PoisonValue::get(ity(n.bits())));
        std::vector<std::uint64_t> limbs = sem::canonical_choice(info->request());
        llvm::Value *canonical = llvm::ConstantInt::get(ctx(), llvm::APInt(n.bits(), limbs));
        // Values from the environment (rdtsc, rdrand, ...): ask the runtime,
        // which may answer with the canonical value.
        bool environment = info->kind() == archsem::ChoiceKind::Environment ||
                           info->kind() == archsem::ChoiceKind::Entropy;
        if (!environment || n.bits() > 64) return canonical;
        llvm::Value *value = b.CreateCall(runtime::environment(module),
                                          {mem, b.getInt32(static_cast<std::uint32_t>(info->kind())),
                                           b.getInt32(info->id()), fit(canonical, 64)});
        return fit(value, n.bits());
    }

    // ── memory nodes ──
    // AArch64 ordered accesses (LDAR/STLR, LDAPR, LDLAR/STLLR, LDAP1/STL1)
    // carry a guest-defined atomicity policy: whether a misaligned one faults
    // depends on FEAT_LSE2 and the alignment controls. taroo lifts for the
    // same baseline as archsem's reference machine, without LSE2, where every
    // misaligned ordered access raises an alignment fault. Plain and pair
    // accesses (unordered) never fault for alignment there.
    void check_ordered_alignment(const Node &n, std::size_t index, llvm::Value *addr) {
        if (file.arch() != Arch::AArch64) return;
        auto access = fragment.memory_access(index);
        if (!access || access->atomicity() != archsem::Atomicity::Other) return;
        switch (access->ordering()) {
        case archsem::MemoryOrder::NotApplicable:
        case archsem::MemoryOrder::Unordered:
        case archsem::MemoryOrder::Relaxed: return;
        default: break;
        }
        const unsigned bits = n.memory().data_bits();
        if (bits <= 8 || bits > 128 || !std::has_single_bit(bits)) return;
        llvm::Value *misaligned = b.CreateICmpNE(b.CreateAnd(addr, b.getInt64(bits / 8 - 1)), b.getInt64(0));
        llvm::Function *fn = b.GetInsertBlock()->getParent();
        auto *cont = llvm::BasicBlock::Create(ctx(), "aligned", fn);
        b.CreateCondBr(misaligned,
                       fault_block(bits == 128 ? "aarch64.ordered_simd.alignment" : "aarch64.ordered_gpr.alignment"),
                       cont);
        b.SetInsertPoint(cont);
    }

    // A load that only happens when its condition holds; 0 otherwise.
    Result<llvm::Value *> load_if(const Node &n) {
        auto ops = inputs<2>(n); // address, condition
        if (!ops) return std::unexpected(ops.error());
        llvm::Value *a = (*ops)[0], *c = (*ops)[1];
        unsigned bits = n.memory().data_bits();
        llvm::BasicBlock *from = b.GetInsertBlock();
        llvm::Value *loaded = nullptr;
        auto then_end = when(as_bool(c), "load.then", "load.join", [&]() -> Result<void> {
            loaded = load(address(a), bits);
            return {};
        });
        if (!then_end) return std::unexpected(then_end.error());
        llvm::PHINode *phi = b.CreatePHI(ity(bits), 2);
        phi->addIncoming(loaded, *then_end);
        phi->addIncoming(llvm::ConstantInt::get(ity(bits), 0), from);
        return phi;
    }

    Result<void> store_node(const Node &n, std::size_t index) {
        auto ops = inputs<2>(n); // address, value
        if (!ops) return std::unexpected(ops.error());
        llvm::Value *a = (*ops)[0], *v = (*ops)[1];
        unsigned bits = n.memory().data_bits();
        if (n.kind() == NodeKind::Store) {
            llvm::Value *addr = address(a);
            check_ordered_alignment(n, index, addr);
            store(addr, v, bits);
            return {};
        }
        auto c = in(n, 2); // StoreCond: the condition
        if (!c) return std::unexpected(c.error());
        auto done = when(as_bool(*c), "store.then", "store.join", [&]() -> Result<void> {
            store(address(a), v, bits);
            return {};
        });
        if (!done) return std::unexpected(done.error());
        return {};
    }

    // Atomics are single-threaded here: a load, the operation, a store.
    Result<llvm::Value *> atomic_rmw(const Node &n) {
        auto ops = inputs<2>(n); // address, operand
        if (!ops) return std::unexpected(ops.error());
        auto [a, v] = *ops;
        unsigned bits = n.memory().data_bits();
        llvm::Value *addr = address(a);
        llvm::Value *old = load(addr, bits);
        llvm::Value *updated = atomic_op(n.atomic(), old, fit(v, bits));
        if (updated == nullptr) return make_error(ErrorCode::Unsupported, "atomic op");
        store(addr, updated, bits);
        return old;
    }

    // Outputs: the old value, and whether it matched (and was replaced).
    Result<void> atomic_cmpxchg(const Node &n) {
        auto ops = inputs<3>(n); // address, expected, desired
        if (!ops) return std::unexpected(ops.error());
        llvm::Value *a = (*ops)[0], *expected = (*ops)[1], *desired = (*ops)[2];
        unsigned bits = n.memory().data_bits();
        llvm::Value *addr = address(a);
        llvm::Value *old = load(addr, bits);
        llvm::Value *ok = b.CreateICmpEQ(old, fit(expected, bits));
        auto done = when(ok, "cas.store", "cas.join", [&]() -> Result<void> {
            store(addr, desired, bits);
            return {};
        });
        if (!done) return std::unexpected(done.error());
        auto outs = n.outputs();
        if (outs.size() > 0) define(outs[0], old);
        if (outs.size() > 1) define(outs[1], ok);
        return {};
    }

    // Load-exclusive: arm the runtime's monitor on the address, then load.
    Result<llvm::Value *> load_exclusive(const Node &n) {
        auto a = in(n, 0);
        if (!a) return std::unexpected(a.error());
        unsigned bits = n.memory().data_bits();
        llvm::Value *addr = address(*a);
        b.CreateCall(runtime::monitor_arm(module), {mem, addr, b.getInt64((bits + 7) / 8)});
        return load(addr, bits);
    }

    // Store-exclusive: store only while the monitor still holds.
    Result<llvm::Value *> store_exclusive(const Node &n) {
        auto ops = inputs<2>(n); // address, value
        if (!ops) return std::unexpected(ops.error());
        llvm::Value *a = (*ops)[0], *v = (*ops)[1];
        unsigned bits = n.memory().data_bits();
        llvm::Value *addr = address(a);
        llvm::Value *held = b.CreateCall(runtime::monitor_check(module), {mem, addr, b.getInt64((bits + 7) / 8)});
        auto done = when(held, "stx.store", "stx.join", [&]() -> Result<void> {
            store(addr, v, bits);
            return {};
        });
        if (!done) return std::unexpected(done.error());
        // Status: 0 on success, 1 on failure (AArch64 STXR convention).
        return b.CreateZExt(b.CreateNot(held), ity(32));
    }

    // ── floating-point nodes ──
    // FpBinOp / FpFma: the operation is on the node itself; FpInfo, when
    // present, adds the format and rounding mode.
    Result<void> fp_node(const Node &n, std::size_t index) {
        auto args = all_inputs(n);
        if (!args) return std::unexpected(args.error());
        auto info = fragment.fp(index);
        // ABI 4.9 omits FpInfo for the dedicated FMA node. The default
        // three-operand form carries its rounding mode in the node view.
        if (n.kind() == NodeKind::FpFma && !info &&
            (n.inputs().size() != 3 || n.op_name() != "fma.Dynamic" ||
             n.detail() != "round_source=None, control=None"))
            return make_error(ErrorCode::Unsupported, "fma with explicit rounding or control");
        auto r = fp_binary(n.fpop(), *args, n.bits(), info);
        if (!r) return std::unexpected(r.error());
        define(n, *r);
        if (info && info->status() && n.outputs().size() > 1)
            define(*info->status(), llvm::ConstantInt::get(ity(fragment.bits_of(*info->status())), 0));
        return {};
    }

    // Nodes whose operation is described by FpInfo, and opaque intrinsics
    // (an Intrinsic node without FpInfo).
    Result<void> typed_intrinsic(const Node &n, std::size_t index) {
        if (auto info = fragment.fp(index)) {
            auto r = fp_intrinsic(n, *info);
            if (!r) return std::unexpected(r.error());
            define(n, *r);
            // Raised-exception status is not modeled yet: report none.
            if (info->status())
                define(*info->status(),
                       llvm::ConstantInt::get(ity(std::max<unsigned>(1, fragment.bits_of(*info->status()))), 0));
            return {};
        }
        if (n.kind() == NodeKind::Intrinsic) return opaque_call(n, index);
        return make_error(ErrorCode::Unsupported, "typed floating-point operation without supported detail");
    }

    // ── fault nodes ──
    // Leaves through the fault path when the i1 `fault` holds.
    Result<void> fault_if(const Node &n, std::string_view name, bool fault_when, const char *continue_name) {
        auto c = in(n, 0);
        if (!c) return std::unexpected(c.error());
        llvm::Function *fn = b.GetInsertBlock()->getParent();
        auto *cont = llvm::BasicBlock::Create(ctx(), continue_name, fn);
        llvm::BasicBlock *fault = fault_block(name);
        if (fault_when)
            b.CreateCondBr(as_bool(*c), fault, cont);
        else
            b.CreateCondBr(as_bool(*c), cont, fault);
        b.SetInsertPoint(cont);
        return {};
    }

    // ── one node ──
    Result<void> node(const Node &n, std::size_t index) {
        auto set = [&](Result<llvm::Value *> v) -> Result<void> {
            if (!v) return std::unexpected(v.error());
            define(n, *v);
            return {};
        };
        switch (n.kind()) {
        case NodeKind::Const:
            return set(llvm::ConstantInt::get(ity(std::max<unsigned>(1, n.bits())), n.constant()));
        case NodeKind::WideConst: {
            auto limbs = n.limbs();
            llvm::APInt value(n.bits(), llvm::ArrayRef<std::uint64_t>(limbs.begin(), limbs.size()));
            return set(llvm::ConstantInt::get(ctx(), value));
        }
        case NodeKind::OpaqueValue: return set(b.CreateFreeze(llvm::PoisonValue::get(ity(n.bits()))));
        case NodeKind::Choice: return set(choice(n, index));
        case NodeKind::ReadReg: return set(read_register(n.reg()));
        case NodeKind::WriteReg: {
            auto v = in(n, 0);
            if (!v) return std::unexpected(v.error());
            return write_register(n.reg(), *v, n.write_policy());
        }
        case NodeKind::WriteRegCond: return write_register_if(n);
        case NodeKind::IndexedRegisterRead:
        case NodeKind::IndexedRegisterWrite: return indexed_register(n);
        case NodeKind::BinOp: return set(binop(n));
        case NodeKind::UnOp: return set(unop(n));
        case NodeKind::Compare: return set(compare(n));
        case NodeKind::Convert: return set(convert(n));
        case NodeKind::Select: return set(select(n));
        case NodeKind::ExtractElement: return set(extract_element(n));
        case NodeKind::InsertElement: return set(insert_element(n));
        case NodeKind::Load: {
            auto a = in(n, 0);
            if (!a) return std::unexpected(a.error());
            llvm::Value *addr = address(*a);
            check_ordered_alignment(n, index, addr);
            return set(load(addr, n.memory().data_bits()));
        }
        case NodeKind::LoadCond: return set(load_if(n));
        case NodeKind::Store:
        case NodeKind::StoreCond: return store_node(n, index);
        case NodeKind::FpBinOp:
        case NodeKind::FpFma: return fp_node(n, index);
        case NodeKind::FpFmaStatus:
        case NodeKind::FpUnary:
        case NodeKind::FpCompare:
        case NodeKind::FpBinOpStatus:
        case NodeKind::Intrinsic: return typed_intrinsic(n, index);
        case NodeKind::AtomicRmw: return set(atomic_rmw(n));
        case NodeKind::AtomicCmpxchg: return atomic_cmpxchg(n);
        case NodeKind::LoadExclusive: return set(load_exclusive(n));
        case NodeKind::StoreExclusive: return set(store_exclusive(n));
        case NodeKind::ClearReservation:
            // The runtime consumes the reservation on every check, including a miss.
            b.CreateCall(runtime::monitor_check(module), {mem, b.getInt64(0), b.getInt64(0)});
            return {};
        case NodeKind::Fence:
        case NodeKind::Commit: return {};
        case NodeKind::Fault:
            b.CreateBr(fault_block(n.op_name()));
            continue_in_new_block("after.fault");
            return {};
        case NodeKind::TrapIf: return fault_if(n, n.op_name(), /*fault_when=*/true, "no.trap");
        // A modeled-domain assumption: execution continues only while its
        // one-bit input holds, otherwise it leaves through the fault path.
        case NodeKind::Require: return fault_if(n, "requirement", /*fault_when=*/false, "required");
        // A write-permission probe moves no data. Guest stores here carry no
        // modeled write faults either, so the probe adds no behavior.
        case NodeKind::ProbeWrite: return {};
        default: break;
        }
        return make_error(ErrorCode::Unsupported,
                          std::format("node kind {}", archsem::to_string(n.kind())));
    }
};

FragmentTranslator::FragmentTranslator(llvm::Module &module, const StateLayout &layout)
    : module_(&module), layout_(&layout) {}

Result<void> FragmentTranslator::emit(Builder &builder, llvm::Value *state, llvm::Value *mem,
                                      const sem::FragmentRef &fragment) {
    values_.assign(fragment.value_bits().size(), nullptr);
    // Every instruction emitted for this fragment carries !taroo.pc.
    llvm::LLVMContext &ctx = module_->getContext();
    const std::uint64_t address = fragment.address().value_or(0);
    builder.getInserter().pc = llvm::MDNode::get(
        ctx, llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(llvm::Type::getInt64Ty(ctx), address)));
    Impl impl{.module = *module_,
              .layout = *layout_,
              .file = layout_->registers(),
              .b = builder,
              .state = state,
              .mem = mem,
              .fragment = fragment,
              .values = values_,
              .pc = address,
              .exit_hook = exit_hook_,
              .leave_hook = leave_hook_,
              .fault_hook = fault_hook_};
    std::size_t index = 0;
    for (Node node : fragment.nodes()) {
        if (auto done = impl.node(node, index++); !done)
            return make_error(done.error().code,
                              std::format("{} ({}): {}", fragment.disassembly(),
                                          archsem::to_string(node.kind()), done.error().message));
    }
    return {};
}

void PcInserter::InsertHelper(llvm::Instruction *inst, const llvm::Twine &name,
                              llvm::BasicBlock::iterator where) const {
    llvm::IRBuilderDefaultInserter::InsertHelper(inst, name, where);
    if (pc != nullptr) inst->setMetadata(kPcMetadata, pc);
}

std::optional<std::uint64_t> guest_pc(const llvm::Instruction &inst) {
    llvm::MDNode *node = inst.getMetadata(kPcMetadata);
    if (node == nullptr || node->getNumOperands() == 0) return std::nullopt;
    auto *value = llvm::mdconst::dyn_extract<llvm::ConstantInt>(node->getOperand(0));
    if (value == nullptr) return std::nullopt;
    return value->getZExtValue();
}

llvm::Value *FragmentTranslator::value(sem::ValueId id) const {
    return id < values_.size() ? values_[id] : nullptr;
}

bool needs_strict_fp(const sem::FragmentRef &fragment) {
    for (std::size_t i = 0; i < fragment.nodes().size(); ++i)
        if (auto info = fragment.fp(i))
            switch (info->rounding()) {
            case archsem::Rounding::Zero:
            case archsem::Rounding::Up:
            case archsem::Rounding::Down:
            case archsem::Rounding::NearestAway: return true;
            default: break;
            }
    return false;
}

void make_strict_fp(llvm::Function &fn, Builder &builder) {
    fn.addFnAttr(llvm::Attribute::StrictFP);
    builder.setIsFPConstrained(true);
    builder.setDefaultConstrainedExcept(llvm::fp::ebIgnore);
    builder.setDefaultConstrainedRounding(llvm::RoundingMode::Dynamic);
}

// ─── instruction functions ──────────────────────────────────────────────────

Result<llvm::Function *> build_instruction_function(llvm::Module &module,
                                                    const StateLayout &layout,
                                                    const sem::FragmentRef &fragment,
                                                    std::string_view name) {
    if (auto ok = check_translatable(fragment); !ok) return std::unexpected(ok.error());

    llvm::LLVMContext &ctx = module.getContext();
    auto *fn = llvm::Function::Create(lifted_function_type(ctx), llvm::Function::ExternalLinkage,
                                      llvm::StringRef(name.data(), name.size()), module);
    llvm::Value *state = fn->getArg(0);
    llvm::Value *mem = fn->getArg(1);
    state->setName("state");
    mem->setName("mem");

    Builder b(llvm::BasicBlock::Create(ctx, "entry", fn));
    if (needs_strict_fp(fragment)) make_strict_fp(*fn, b);
    FragmentTranslator translator(module, layout);
    if (auto ok = translator.emit(b, state, mem, fragment); !ok) {
        fn->eraseFromParent();
        return std::unexpected(ok.error());
    }

    const arch::RegisterFile &file = layout.registers();
    std::uint64_t address = fragment.address().value_or(0);
    std::uint64_t next = address + fragment.length();
    llvm::Value *pc_slot = layout.pointer(b, state, file.program_counter());

    auto fault_to = [&](std::string_view why) {
        auto *block = llvm::BasicBlock::Create(ctx, "trap", fn);
        Builder fb(block);
        fb.CreateStore(fb.getInt64(address), layout.pointer(fb, state, file.program_counter()));
        fb.CreateCall(runtime::fault(module),
                      {state, mem, fb.getInt64(address), fb.CreateGlobalString(why)});
        fb.CreateRet(mem);
        return block;
    };
    auto stop_to = [&](std::string_view why) {
        auto *block = llvm::BasicBlock::Create(ctx, "stop", fn);
        Builder sb(block);
        sb.CreateCall(runtime::stop(module),
                      {state, mem, sb.getInt64(address), sb.CreateGlobalString(why)});
        sb.CreateRet(mem);
        return block;
    };

    auto value_of = [&](sem::ValueId id) -> llvm::Value * { return translator.value(id); };

    // Default successor first, then guarded ones override it in order.
    llvm::Value *pc = b.getInt64(next);
    std::vector<archsem::Successor> guarded;
    for (archsem::Successor s : fragment.control().successors()) {
        // A call's return target is where control resumes afterwards (for
        // CFG building), not where this instruction transfers to.
        if (fragment.control().kind() == archsem::ControlKind::Call &&
            s.role() == archsem::SuccessorRole::ReturnTarget)
            continue;
        bool unguarded = s.guard() == archsem::Guard::Always ||
                         s.guard() == archsem::Guard::SelectorDefault;
        if (!unguarded) {
            guarded.push_back(s);
            continue;
        }
        switch (s.destination()) {
        case archsem::Destination::NextInstruction:
        case archsem::Destination::Direct: pc = b.getInt64(*s.address()); break;
        case archsem::Destination::Indirect: {
            llvm::Value *target = value_of(*s.target_value());
            if (target == nullptr) return make_error(ErrorCode::LiftFailed, "indirect target");
            pc = b.CreateZExtOrTrunc(target, b.getInt64Ty());
            break;
        }
        case archsem::Destination::Trap:
            b.CreateBr(fault_to(s.detail()));
            b.SetInsertPoint(llvm::BasicBlock::Create(ctx, "dead", fn));
            break;
        case archsem::Destination::Stop:
        case archsem::Destination::Incomplete:
            b.CreateBr(stop_to(s.detail()));
            b.SetInsertPoint(llvm::BasicBlock::Create(ctx, "dead", fn));
            break;
        default: return make_error(ErrorCode::Unsupported, "successor destination");
        }
    }
    for (archsem::Successor s : guarded) {
        llvm::Value *guard = s.guard_value() == archsem::kNoValue ? nullptr : value_of(s.guard_value());
        if (guard == nullptr) return make_error(ErrorCode::LiftFailed, "successor guard");
        llvm::Value *taken = nullptr;
        switch (s.guard()) {
        case archsem::Guard::When:
            taken = b.CreateICmpNE(guard, llvm::ConstantInt::get(guard->getType(), 0));
            break;
        case archsem::Guard::Unless:
            taken = b.CreateICmpEQ(guard, llvm::ConstantInt::get(guard->getType(), 0));
            break;
        case archsem::Guard::SelectorEquals:
            taken = b.CreateICmpEQ(guard, llvm::ConstantInt::get(guard->getType(), s.case_value()));
            break;
        default: return make_error(ErrorCode::Unsupported, "successor guard kind");
        }
        switch (s.destination()) {
        case archsem::Destination::NextInstruction:
        case archsem::Destination::Direct:
            pc = b.CreateSelect(taken, b.getInt64(*s.address()), pc);
            break;
        case archsem::Destination::Indirect: {
            llvm::Value *target = value_of(*s.target_value());
            if (target == nullptr) return make_error(ErrorCode::LiftFailed, "indirect target");
            pc = b.CreateSelect(taken, b.CreateZExtOrTrunc(target, b.getInt64Ty()), pc);
            break;
        }
        case archsem::Destination::Trap: {
            auto *cont = llvm::BasicBlock::Create(ctx, "no.trap", fn);
            b.CreateCondBr(taken, fault_to(s.detail()), cont);
            b.SetInsertPoint(cont);
            break;
        }
        case archsem::Destination::Stop:
        case archsem::Destination::Incomplete: {
            auto *cont = llvm::BasicBlock::Create(ctx, "no.stop", fn);
            b.CreateCondBr(taken, stop_to(s.detail()), cont);
            b.SetInsertPoint(cont);
            break;
        }
        default: return make_error(ErrorCode::Unsupported, "successor destination");
        }
    }
    b.CreateStore(pc, pc_slot);
    b.CreateRet(mem);
    return fn;
}

} // namespace taroo::lift
