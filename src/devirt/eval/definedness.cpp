// Value lookup, LLVM poison/definedness analysis, and non-relational
// known-bits transfer for taroo::devirt::Evaluator.

#include "eval_internal.hpp"
#include "../native_entry.hpp"

#include "taroo/arch/register_file.hpp"
#include "taroo/lift/runtime.hpp"

#include <llvm/ADT/MapVector.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <format>
#include <ranges>
#include <utility>
#include <vector>

namespace taroo::devirt {

// ── value lookup, known-bits & definedness engine ──

llvm::KnownBits Evaluator::bits(const llvm::Value *value) {
    if (auto concrete = get(value)) return llvm::KnownBits::makeConstant(*concrete);
    if (auto it = partial_.find(value); it != partial_.end()) return it->second;
    return llvm::KnownBits(value->getType()->isIntegerTy()
                               ? value->getType()->getIntegerBitWidth() : 64);
}

// Definedness (poison) analysis. It began with signed division, but it
// decides for any LLVM value whether it is a defined machine value, before
// that value may become an exact expression, a recorded path predicate, a
// memory address or a dispatch target:
//   - is_defined_value: no poison or undef reaches the value;
//   - freezes_are_defined: every freeze the value depends on freezes a
//     defined value, so the freeze cannot pick an arbitrary result;
//   - value_excludes: the value can never equal a candidate, given its
//     known bits and the select conditions assumed on the way to it.

// No poison reaches `value`, and every freeze it depends on freezes a
// defined value, so its expression denotes what the machine computes.
bool Evaluator::defined_machine_value(const llvm::Value *value) {
    unsigned defined_work = definedness_work, freeze_work = definedness_work;
    return is_defined_value(value, defined_work) && freezes_are_defined(value, freeze_work);
}

bool Evaluator::is_defined_value(const llvm::Value *value, unsigned &work, unsigned depth) {
    if (!work || depth > 24) return false;
    --work;
    if (llvm::isa<llvm::ConstantInt>(value)) return true;
    if (llvm::isa<llvm::PoisonValue, llvm::UndefValue>(value)) return false;
    const auto *inst = llvm::dyn_cast<llvm::Instruction>(value);
    if (!inst || inst->hasPoisonGeneratingMetadata() || inst->hasPoisonGeneratingReturnAttributes())
        return false;
    auto child = [&](const llvm::Value *v) { return is_defined_value(v, work, depth + 1); };
    if (llvm::isa<llvm::FreezeInst>(inst)) return true;
    // These are reads of concrete machine bits in the evaluator's model.
    if (llvm::isa<llvm::LoadInst>(inst)) return true;
    if (const auto *call = llvm::dyn_cast<llvm::CallInst>(inst)) {
        if (auto access = lift::runtime::match_scalar_access(*call); access && access->is_read()) return true;
        if (const auto *intr = llvm::dyn_cast<llvm::IntrinsicInst>(call)) {
            switch (intr->getIntrinsicID()) {
            case llvm::Intrinsic::umin: case llvm::Intrinsic::umax:
            case llvm::Intrinsic::smin: case llvm::Intrinsic::smax:
            case llvm::Intrinsic::uadd_sat: case llvm::Intrinsic::usub_sat:
            case llvm::Intrinsic::fshl: case llvm::Intrinsic::fshr:
            case llvm::Intrinsic::bswap: case llvm::Intrinsic::bitreverse:
            case llvm::Intrinsic::ctpop:
                for (const auto &arg : call->args()) if (!child(arg)) return false;
                return true;
            case llvm::Intrinsic::ctlz: case llvm::Intrinsic::cttz: {
                if (!child(call->getArgOperand(0))) return false;
                const auto flag = get(call->getArgOperand(1));
                return flag && (flag->isZero() || !bits(call->getArgOperand(0)).One.isZero());
            }
            default: break;
            }
        }
        return false;
    }
    if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(inst)) {
        if (!child(cast->getOperand(0))) return false;
        if (cast->getOpcode() == llvm::Instruction::ZExt)
            return !cast->hasNonNeg() || bits(cast->getOperand(0)).isNonNegative();
        return (cast->getOpcode() == llvm::Instruction::SExt ||
                cast->getOpcode() == llvm::Instruction::Trunc) && !cast->hasPoisonGeneratingFlags();
    }
    if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(inst))
        return child(select->getCondition()) && child(select->getTrueValue()) && child(select->getFalseValue());
    if (const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(inst)) {
        if (!child(cmp->getOperand(0)) || !child(cmp->getOperand(1))) return false;
        if (!cmp->hasSameSign()) return true;
        const auto a = bits(cmp->getOperand(0)), b = bits(cmp->getOperand(1));
        return (a.isNonNegative() && b.isNonNegative()) || (a.isNegative() && b.isNegative());
    }
    if (const auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
        if (!child(bin->getOperand(0)) || !child(bin->getOperand(1))) return false;
        switch (bin->getOpcode()) {
        case llvm::Instruction::And: case llvm::Instruction::Xor:
            return true;
        case llvm::Instruction::Or:
            return !llvm::cast<llvm::PossiblyDisjointInst>(bin)->isDisjoint() ||
                   (bits(bin->getOperand(0)).Zero | bits(bin->getOperand(1)).Zero).isAllOnes();
        case llvm::Instruction::Add: case llvm::Instruction::Sub: case llvm::Instruction::Mul:
            return !bin->hasPoisonGeneratingFlags();
        case llvm::Instruction::Shl: case llvm::Instruction::LShr: case llvm::Instruction::AShr: {
            const auto a = bits(bin->getOperand(0)), b = bits(bin->getOperand(1));
            const auto width = a.getBitWidth();
            if (!b.getMaxValue().ult(width)) return false;
            const auto shift = b.getMaxValue().getLimitedValue();
            if (bin->getOpcode() == llvm::Instruction::Shl)
                return (!bin->hasNoUnsignedWrap() || a.countMinLeadingZeros() >= shift) &&
                       (!bin->hasNoSignedWrap() || a.countMinSignBits() > shift);
            return !bin->isExact() || a.countMinTrailingZeros() >= shift;
        }
        default: break;
        }
    }
    return false;
}

bool Evaluator::freezes_are_defined(const llvm::Value *value, unsigned &work, unsigned depth) {
    if (!work || depth > 24) return false;
    --work;
    const auto *inst = llvm::dyn_cast<llvm::Instruction>(value);
    if (!inst || llvm::isa<llvm::LoadInst>(inst)) return true;
    if (const auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(inst)) {
        unsigned defined_work = 512;
        if (!is_defined_value(freeze->getOperand(0), defined_work)) return false;
    }
    if (const auto *call = llvm::dyn_cast<llvm::CallInst>(inst)) {
        if (!llvm::isa<llvm::IntrinsicInst>(call)) return true;
        for (const auto &arg : call->args())
            if (!freezes_are_defined(arg, work, depth + 1)) return false;
        return true;
    }
    for (const auto &operand : inst->operands())
        if (!freezes_are_defined(operand, work, depth + 1)) return false;
    return true;
}

// Evaluate only constants, casts, comparisons and Boolean connectives under
// a hypothetical bad input. A contradiction with a select's path condition
// is an exact certificate; an unrecognized shape simply returns unknown.
Evaluator::Val Evaluator::division_hypothesis(const llvm::Value *value, const llvm::Value *a,
                                              const llvm::APInt &av, const llvm::Value *b,
                                              const llvm::APInt &bv, unsigned &work, unsigned depth) {
    if (!work || depth > 24) return std::nullopt;
    --work;
    if (value == a) return av;
    if (value == b) return bv;
    if (auto concrete = get(value)) return concrete;
    auto child = [&](const llvm::Value *v) {
        return division_hypothesis(v, a, av, b, bv, work, depth + 1);
    };
    if (const auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(value))
        return child(freeze->getOperand(0));
    if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(value)) {
        auto v = child(cast->getOperand(0));
        if (!v || !cast->getType()->isIntegerTy()) return std::nullopt;
        const auto width = cast->getType()->getIntegerBitWidth();
        switch (cast->getOpcode()) {
        case llvm::Instruction::Trunc: return v->trunc(width);
        case llvm::Instruction::ZExt: return v->zext(width);
        case llvm::Instruction::SExt: return v->sext(width);
        default: return std::nullopt;
        }
    }
    if (const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(value)) {
        auto x = child(cmp->getOperand(0)), y = child(cmp->getOperand(1));
        if (!x || !y) return std::nullopt;
        return llvm::APInt(1, llvm::ICmpInst::compare(*x, *y, cmp->getPredicate()));
    }
    if (const auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(value);
        bin && bin->getType()->isIntegerTy(1)) {
        auto x = child(bin->getOperand(0)), y = child(bin->getOperand(1));
        switch (bin->getOpcode()) {
        case llvm::Instruction::And:
            if ((x && x->isZero()) || (y && y->isZero())) return llvm::APInt(1, 0);
            if (x && y) return *x & *y;
            break;
        case llvm::Instruction::Or:
            if ((x && !x->isZero()) || (y && !y->isZero())) return llvm::APInt(1, 1);
            if (x && y) return *x | *y;
            break;
        case llvm::Instruction::Xor:
            if (x && y) return *x ^ *y;
            break;
        default: break;
        }
    }
    return std::nullopt;
}

bool Evaluator::value_excludes(const llvm::Value *value, const llvm::APInt &candidate,
                               std::vector<DivisionAssumption> &assumptions,
                               unsigned &work, unsigned depth) {
    if (!work || depth > 24) return false;
    --work;
    const auto known = bits(value);
    if (!(known.Zero & candidate).isZero() || !(known.One & ~candidate).isZero())
        return true;
    for (const auto &assumption : assumptions) {
        unsigned condition_work = 64;
        auto hypothetical = division_hypothesis(assumption.condition, value, candidate,
            nullptr, candidate, condition_work);
        if (hypothetical && !hypothetical->isZero() != assumption.truth) return true;
    }
    if (const auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(value))
        return value_excludes(freeze->getOperand(0), candidate, assumptions, work, depth + 1);
    if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(value)) {
        if (cast->getOpcode() != llvm::Instruction::ZExt &&
            cast->getOpcode() != llvm::Instruction::SExt) return false;
        const auto width = cast->getOperand(0)->getType()->getIntegerBitWidth();
        const auto narrow = candidate.trunc(width);
        const auto extended = cast->getOpcode() == llvm::Instruction::ZExt
            ? narrow.zext(candidate.getBitWidth()) : narrow.sext(candidate.getBitWidth());
        if (extended != candidate) return true;
        return value_excludes(cast->getOperand(0), narrow, assumptions, work, depth + 1);
    }
    if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(value)) {
        assumptions.push_back({select->getCondition(), true});
        const auto yes = value_excludes(select->getTrueValue(), candidate, assumptions, work, depth + 1);
        assumptions.back().truth = false;
        const auto no = value_excludes(select->getFalseValue(), candidate, assumptions, work, depth + 1);
        assumptions.pop_back();
        return yes && no;
    }
    if (const auto *intr = llvm::dyn_cast<llvm::IntrinsicInst>(value)) {
        switch (intr->getIntrinsicID()) {
        case llvm::Intrinsic::umin: case llvm::Intrinsic::umax:
        case llvm::Intrinsic::smin: case llvm::Intrinsic::smax:
            // Min/max always returns one operand. No range approximation
            // or assumed independence between operands is needed here.
            return value_excludes(intr->getArgOperand(0), candidate, assumptions, work, depth + 1) &&
                   value_excludes(intr->getArgOperand(1), candidate, assumptions, work, depth + 1);
        default: break;
        }
    }
    return false;
}

bool Evaluator::signed_division_domain(const llvm::Value *a, const llvm::Value *b,
                                       std::vector<DivisionAssumption> &assumptions,
                                       unsigned &work, unsigned depth) {
    if (!work || depth > 24) return false;
    --work;
    if (const auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(a))
        return signed_division_domain(freeze->getOperand(0), b, assumptions, work, depth + 1);
    if (const auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(b))
        return signed_division_domain(a, freeze->getOperand(0), assumptions, work, depth + 1);
    const auto width = a->getType()->getIntegerBitWidth();
    const auto minimum = llvm::APInt::getSignedMinValue(width);
    const auto minus_one = llvm::APInt::getAllOnes(width);
    const bool nonzero = value_excludes(b, llvm::APInt(width, 0), assumptions, work);
    bool overflow_excluded = value_excludes(a, minimum, assumptions, work) ||
                             value_excludes(b, minus_one, assumptions, work);
    if (!overflow_excluded)
        for (const auto &assumption : assumptions) {
            unsigned condition_work = 64;
            auto hypothetical = division_hypothesis(assumption.condition, a, minimum,
                b, minus_one, condition_work);
            if (hypothetical && !hypothetical->isZero() != assumption.truth) {
                overflow_excluded = true;
                break;
            }
        }
    if (nonzero && overflow_excluded) return true;
    // Guarded division is relational: split the divisor's selects and use
    // their exact Boolean conditions, never just intersect independent bits.
    if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(b)) {
        assumptions.push_back({select->getCondition(), true});
        const auto yes = signed_division_domain(a, select->getTrueValue(), assumptions, work, depth + 1);
        assumptions.back().truth = false;
        const auto no = signed_division_domain(a, select->getFalseValue(), assumptions, work, depth + 1);
        assumptions.pop_back();
        return yes && no;
    }
    return false;
}

bool Evaluator::signed_division_operands_defined(const llvm::BinaryOperator *bin) {
    // Check freeze hazards before any KnownBits exclusion: the evaluator's
    // ordinary bit propagation cannot certify facts beneath a potentially
    // poison freeze, whose result may be any value of the full result type.
    unsigned freeze_work = 1024;
    if (!freezes_are_defined(bin->getOperand(0), freeze_work) ||
        !freezes_are_defined(bin->getOperand(1), freeze_work)) return false;
    unsigned defined_work = 1024;
    return is_defined_value(bin->getOperand(0), defined_work) &&
           is_defined_value(bin->getOperand(1), defined_work);
}

bool Evaluator::count_zero_defined(const llvm::CallInst *call) {
    // Count-zero is total only when is_zero_poison is false. Check machine
    // value definedness before using any facts that might cross a freeze.
    if (call->hasPoisonGeneratingMetadata()) return false;
    const auto *operand = call->getArgOperand(0);
    if (!defined_machine_value(operand)) return false;
    const auto flag = get(call->getArgOperand(1));
    if (!flag) return false;
    if (!flag->isZero()) {
        std::vector<DivisionAssumption> assumptions;
        unsigned work = 256;
        if (!value_excludes(operand,
            llvm::APInt(operand->getType()->getIntegerBitWidth(), 0), assumptions, work)) return false;
    }
    // LLVM can infer a narrow count range from a forced one bit. Keep the
    // annotation only after proving every possible count lies inside it;
    // an invalid range still makes this intrinsic's result opaque.
    const auto known = bits(operand);
    const auto width = known.getBitWidth();
    const bool leading = call->getCalledFunction()->getIntrinsicID() == llvm::Intrinsic::ctlz;
    const unsigned minimum = leading ? known.Zero.countLeadingOnes() : known.Zero.countTrailingOnes();
    unsigned maximum = leading ? known.One.countLeadingZeros() : known.One.countTrailingZeros();
    if (!flag->isZero()) maximum = std::min(maximum, width - 1);
    for (const auto &attribute : call->getAttributes().getRetAttrs()) {
        if (attribute.hasAttribute(llvm::Attribute::NoUndef)) continue;
        if (!attribute.hasAttribute(llvm::Attribute::Range)) return false;
        const auto &range = attribute.getValueAsConstantRange();
        for (unsigned count = minimum; count <= maximum; ++count)
            if (!range.contains(llvm::APInt(width, count))) return false;
    }
    return true;
}

bool Evaluator::signed_division_defined(const llvm::BinaryOperator *bin) {
    if (!signed_division_operands_defined(bin)) return false;
    std::vector<DivisionAssumption> assumptions;
    unsigned work = 256;
    if (!signed_division_domain(bin->getOperand(0), bin->getOperand(1), assumptions, work)) return false;
    if (bin->getOpcode() == llvm::Instruction::SDiv && bin->isExact()) {
        const auto a = get(bin->getOperand(0)), b = get(bin->getOperand(1));
        // An exact quotient additionally requires zero remainder. Recognize
        // only certified cases; unknown divisibility stays opaque.
        return (a && a->isZero()) || (b && (b->isOne() || b->isAllOnes())) ||
               (a && b && a->srem(*b).isZero());
    }
    return true;
}

void Evaluator::set_bits(const llvm::Value *value, llvm::KnownBits known) {
#if TAROO_HAS_BITWRIGHT
    expressions_.erase(value);
#endif
    values_[value] = known.isConstant() ? Val(known.getConstant()) : std::nullopt;
    partial_.insert_or_assign(value, std::move(known));
}

void Evaluator::set(const llvm::Value *value, Val of) {
    if (!of && value->getType()->isIntegerTy()) {
        set_bits(value, infer_bits(value));
#if TAROO_HAS_BITWRIGHT
        if (!get(value)) {
            // Built from specialized operands, a specialized memory read or a
            // fresh leaf: already a fixed point of the current bindings.
            auto e = build_expression(value);
            expressions_[value] = e;
            if (e && !(memory_.symbolic_bindings_.empty() && memory_.symbolic_masks_.empty())) {
                specialized_.emplace(e.raw(), e);
                arena().mark_fixed(e, facts());
            }
        }
#endif
        return;
    }
#if TAROO_HAS_BITWRIGHT
    expressions_.erase(value);
#endif
    partial_.erase(value);
    values_[value] = std::move(of);
}


// ── resolution & non-relational known-bits transfer ──

// The concrete value of `value`, if the path determines it: directly, or
// through the known bits of its expression under the path's facts (which
// are recorded for the value either way).
Evaluator::Val Evaluator::resolve(const llvm::Value *value) {
    if (auto concrete = get(value)) return concrete;
#if TAROO_HAS_BITWRIGHT
    auto e = expression(value);
    if (!e) return std::nullopt;
    auto known = arena().known_with_indices(e, memory_.symbolic_indices_);
    if (!known.isConstant() && e.width() <= 64)
        if (auto values = arena().finite(e, resolve_finite_values); values && !values->empty()) {
            auto bounded = llvm::KnownBits::makeConstant(llvm::APInt(64, values->front()).trunc(e.width()));
            for (auto candidate : *values)
                bounded = bounded.intersectWith(
                    llvm::KnownBits::makeConstant(llvm::APInt(64, candidate).trunc(e.width())));
            known = known.unionWith(bounded);
        }
    known = known.unionWith(bits(value));
    set_bits(value, known);
    expressions_[value] = e;
#endif
    return get(value);
}

Evaluator::Val Evaluator::resolve_memory_address(const llvm::Value *value) {
    if (auto concrete = resolve(value)) return concrete;
#if TAROO_HAS_BITWRIGHT
    if (options_.normalize_expressions) {
        if (defined_machine_value(value)) {
            auto normalized = specialize(normalize(
                specialize(arena().simplify(expression(value)))));
            if (normalized)
                if (auto constant = normalized.value()) return SymbolicArena::integer(*constant);
        }
    }
#endif
    return std::nullopt;
}

// A non-relational abstraction: retain only facts valid for every guest
// input. This does not pick values for unknown flags or assume that two
// unrelated unknowns are equal. Memory owns the masks, never IR pointers.
llvm::KnownBits Evaluator::infer_bits(const llvm::Value *value) {
    using K = llvm::KnownBits;
    const unsigned width = value->getType()->getIntegerBitWidth();
    if (const auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(value))
        return bits(freeze->getOperand(0));
    if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(value)) {
        if (auto at = get(load->getPointerOperand()); at && width <= 64)
            return memory_.read_bits(at->getLimitedValue(), (width + 7) / 8)
                .zextOrTrunc(width);
    }
    if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(value)) {
        const auto a = bits(cast->getOperand(0));
        switch (cast->getOpcode()) {
        case llvm::Instruction::Trunc: return a.trunc(width);
        case llvm::Instruction::ZExt: return a.zext(width);
        case llvm::Instruction::SExt: return a.sext(width);
        default: break;
        }
    }
    if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(value)) {
        if (auto cond = get(select->getCondition()))
            return bits(cond->isZero() ? select->getFalseValue() : select->getTrueValue());
        return bits(select->getTrueValue()).intersectWith(bits(select->getFalseValue()));
    }
    if (const auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(value)) {
        auto a = bits(bin->getOperand(0)), b = bits(bin->getOperand(1));
        switch (bin->getOpcode()) {
        case llvm::Instruction::Add: return K::add(a, b);
        case llvm::Instruction::Sub: return K::sub(a, b);
        case llvm::Instruction::Mul: return K::mul(a, b);
        case llvm::Instruction::And: return a & b;
        case llvm::Instruction::Or: return a | b;
        case llvm::Instruction::Xor: return a ^ b;
        case llvm::Instruction::UDiv:
            if (!b.One.isZero()) return K::udiv(a, b);
            break;
        case llvm::Instruction::URem:
            if (!b.One.isZero()) return K::urem(a, b);
            break;
        case llvm::Instruction::SDiv:
            if (signed_division_defined(bin)) return K::sdiv(a, b);
            break;
        case llvm::Instruction::SRem:
            if (signed_division_defined(bin)) return K::srem(a, b);
            break;
        // The concrete evaluator gives oversized shifts a total meaning;
        // LLVM's KnownBits assumes poison there. Only use its transfer
        // functions when every possible shift is in range.
        case llvm::Instruction::Shl:
            if (b.getMaxValue().ult(width)) return K::shl(a, b);
            break;
        case llvm::Instruction::LShr:
            if (b.getMaxValue().ult(width)) return K::lshr(a, b);
            break;
        case llvm::Instruction::AShr:
            if (b.getMaxValue().ult(width)) return K::ashr(a, b);
            break;
        default: break;
        }
    }
    if (const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(value)) {
#if TAROO_HAS_BITWRIGHT
        if (const auto fits = signed_quotient_fit_compare(cmp))
            return K::makeConstant(llvm::APInt(1, *fits));
#endif
        auto a = bits(cmp->getOperand(0)), b = bits(cmp->getOperand(1));
        std::optional<bool> result;
        switch (cmp->getPredicate()) {
        case llvm::CmpInst::ICMP_EQ: result = K::eq(a, b); break;
        case llvm::CmpInst::ICMP_NE: result = K::ne(a, b); break;
        case llvm::CmpInst::ICMP_UGT: result = K::ugt(a, b); break;
        case llvm::CmpInst::ICMP_UGE: result = K::uge(a, b); break;
        case llvm::CmpInst::ICMP_ULT: result = K::ult(a, b); break;
        case llvm::CmpInst::ICMP_ULE: result = K::ule(a, b); break;
        case llvm::CmpInst::ICMP_SGT: result = K::sgt(a, b); break;
        case llvm::CmpInst::ICMP_SGE: result = K::sge(a, b); break;
        case llvm::CmpInst::ICMP_SLT: result = K::slt(a, b); break;
        case llvm::CmpInst::ICMP_SLE: result = K::sle(a, b); break;
        default: break;
        }
        if (result) return K::makeConstant(llvm::APInt(1, *result));
    }
    if (const auto *call = llvm::dyn_cast<llvm::CallInst>(value)) {
        if (auto access = lift::runtime::match_scalar_access(*call); access && access->is_read() && width <= 64)
            if (auto at = get(access->address))
                return memory_.read_bits(at->getLimitedValue(), (width + 7) / 8)
                    .zextOrTrunc(width);
        if (const auto *intr = llvm::dyn_cast<llvm::IntrinsicInst>(call)) {
            switch (intr->getIntrinsicID()) {
            case llvm::Intrinsic::bswap: return bits(call->getArgOperand(0)).byteSwap();
            case llvm::Intrinsic::bitreverse: return bits(call->getArgOperand(0)).reverseBits();
            case llvm::Intrinsic::abs: return bits(call->getArgOperand(0)).abs();
            case llvm::Intrinsic::uadd_sat:
                return K::uadd_sat(bits(call->getArgOperand(0)), bits(call->getArgOperand(1)));
            case llvm::Intrinsic::usub_sat:
                return K::usub_sat(bits(call->getArgOperand(0)), bits(call->getArgOperand(1)));
            case llvm::Intrinsic::umin:
            case llvm::Intrinsic::umax:
            case llvm::Intrinsic::smin:
            case llvm::Intrinsic::smax: {
                const auto a = bits(call->getArgOperand(0)), b = bits(call->getArgOperand(1));
                switch (intr->getIntrinsicID()) {
                case llvm::Intrinsic::umin: return K::umin(a, b);
                case llvm::Intrinsic::umax: return K::umax(a, b);
                case llvm::Intrinsic::smin: return K::smin(a, b);
                default: return K::smax(a, b);
                }
            }
            case llvm::Intrinsic::fshl:
            case llvm::Intrinsic::fshr: {
                auto shift = get(call->getArgOperand(2));
                if (!shift) break;
                const unsigned by = static_cast<unsigned>(shift->urem(width));
                const auto a = bits(call->getArgOperand(0));
                const auto b = bits(call->getArgOperand(1));
                const bool left = intr->getIntrinsicID() == llvm::Intrinsic::fshl;
                if (by == 0) return left ? a : b;
                auto amount = K::makeConstant(llvm::APInt(width, by));
                auto rest = K::makeConstant(llvm::APInt(width, width - by));
                return left ? K::shl(a, amount) | K::lshr(b, rest)
                            : K::shl(a, rest) | K::lshr(b, amount);
            }
            default: break;
            }
        }
    }
    return K(width);
}

// The value of an operand: a constant, or what the path computed.
Evaluator::Val Evaluator::get(const llvm::Value *value) {
    if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(value)) return c->getValue();
    if (llvm::isa<llvm::ConstantPointerNull>(value)) return llvm::APInt(64, 0);
    // A floating-point value is its interchange encoding.
    if (const auto *c = llvm::dyn_cast<llvm::ConstantFP>(value)) return c->getValueAPF().bitcastToAPInt();
    if (auto it = values_.find(value); it != values_.end()) return it->second;
    return std::nullopt;
}


} // namespace taroo::devirt
