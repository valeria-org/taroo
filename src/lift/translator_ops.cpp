// Out-of-line operation lowering for FragmentTranslator::Impl: arithmetic,
// bit-vector, floating-point (including strictfp helpers), SIMD element, and
// opaque-intrinsic translation to LLVM IR.

#include "translator_internal.hpp"

#include "taroo/lift/runtime.hpp"

#include <llvm/ADT/APFloat.h>
#include <llvm/ADT/APInt.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/ModRef.h>

#include <algorithm>
#include <format>
#include <string>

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

// llvm.set.rounding encoding: 0 toward zero, 1 nearest-even, 2 upward,
// 3 downward, 4 nearest-away. kKeepRounding: leave the mode alone.
constexpr int kKeepRounding = -1;

int rounding_code(archsem::Rounding r) {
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

// The constrained (strictfp) twin of an FP intrinsic fp_call emits.
llvm::Intrinsic::ID constrained_of(llvm::Intrinsic::ID plain) {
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

bool takes_state(const std::optional<archsem::IntrinsicInfo> &info) {
    return !info || !info->registers().empty();
}

} // namespace

// ── floating point ──

llvm::Type *FragmentTranslator::Impl::float_type(unsigned bits, archsem::FpFormat format) {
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

// Runs `body` under rounding mode `r`, restoring the previous mode.
// This is sound under optimization because any fragment with a static
// rounding mode makes the function strictfp (needs_strict_fp), so the
// builder emits constrained FP operations that cannot move across the
// get/set_rounding bracket.
llvm::Value *FragmentTranslator::Impl::with_rounding(archsem::Rounding r,
                                                     const std::function<llvm::Value *()> &body) {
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

// An FP intrinsic that depends on the FP environment: its constrained
// form in strictfp code (the builder is FP-constrained), else the plain one.
llvm::Value *FragmentTranslator::Impl::fp_call(llvm::Intrinsic::ID plain,
                                               std::initializer_list<llvm::Value *> args) {
    llvm::Type *type = (*args.begin())->getType();
    std::vector<llvm::Value *> list(args);
    if (!b.getIsFPConstrained()) return b.CreateIntrinsic(plain, {type}, list);
    llvm::Function *fn = llvm::Intrinsic::getOrInsertDeclaration(&module, constrained_of(plain), {type});
    return b.CreateConstrainedFPCall(fn, list);
}

// Rounds to an integral value in mode `r` (rint: the current mode).
llvm::Value *FragmentTranslator::Impl::round_integral(llvm::Value *f, archsem::Rounding r) {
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

Result<llvm::Value *> FragmentTranslator::Impl::fp_binary(FpOp op, std::span<llvm::Value *const> args,
                                                          unsigned bits,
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
Result<llvm::Value *> FragmentTranslator::Impl::fp_intrinsic(const Node &node,
                                                             const archsem::FpInfo &info) {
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

// ── opaque and inline intrinsics ──

// `__taroo_op.<name>.<signature>[.<contract>]`: one typed wrapper per
// intrinsic, signature and descriptor contract, with the memory effects
// its descriptor allows, whose body marshals to the generic
// __taroo_opaque(state, mem, name, args, results).
llvm::Function *FragmentTranslator::Impl::opaque_wrapper(
    const Node &node, const std::optional<archsem::IntrinsicInfo> &info,
    const std::vector<llvm::Type *> &args, const std::vector<unsigned> &results) {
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
std::optional<Result<void>> FragmentTranslator::Impl::address_intrinsic(const Node &node) {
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
Result<void> FragmentTranslator::Impl::opaque_call(const Node &node, std::size_t index) {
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

llvm::Value *FragmentTranslator::Impl::shift(BinOp op, llvm::Value *a, llvm::Value *count) {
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

llvm::Value *FragmentTranslator::Impl::divide(BinOp op, llvm::Value *a, llvm::Value *d) {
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

Result<llvm::Value *> FragmentTranslator::Impl::binop(const Node &node) {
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

Result<llvm::Value *> FragmentTranslator::Impl::unop(const Node &node) {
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

Result<llvm::Value *> FragmentTranslator::Impl::compare(const Node &node) {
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

llvm::Value *FragmentTranslator::Impl::atomic_op(AtomicOp op, llvm::Value *old, llvm::Value *v) {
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

// ── value and SIMD element nodes ──

Result<llvm::Value *> FragmentTranslator::Impl::convert(const Node &n) {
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

Result<llvm::Value *> FragmentTranslator::Impl::select(const Node &n) {
    auto ops = inputs<3>(n); // condition, true value, false value
    if (!ops) return std::unexpected(ops.error());
    auto [c, t, f] = *ops;
    unsigned bits = t->getType()->getIntegerBitWidth();
    return b.CreateSelect(as_bool(c), t, fit(f, bits));
}

// Lane `n.lane()` (of width n.bits()) of a packed vector value.
Result<llvm::Value *> FragmentTranslator::Impl::extract_element(const Node &n) {
    auto v = in(n, 0);
    if (!v) return std::unexpected(v.error());
    std::uint64_t shift_bits = std::uint64_t{n.lane()} * n.bits();
    llvm::Value *x = *v;
    if (shift_bits != 0) x = b.CreateLShr(x, shift_bits);
    return fit(x, n.bits());
}

// The packed vector with lane `n.lane()` replaced by the element.
Result<llvm::Value *> FragmentTranslator::Impl::insert_element(const Node &n) {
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

// ── floating-point nodes ──

// FpBinOp / FpFma: the operation is on the node itself; FpInfo, when
// present, adds the format and rounding mode.
Result<void> FragmentTranslator::Impl::fp_node(const Node &n, std::size_t index) {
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
Result<void> FragmentTranslator::Impl::typed_intrinsic(const Node &n, std::size_t index) {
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

// ── strictfp helpers ──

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

} // namespace taroo::lift
