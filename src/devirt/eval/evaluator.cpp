// Core partial evaluator (taroo::devirt::Evaluator) and public entry points
// (evaluate, detail::evaluate_native_entry).
//
// Walks one lifted region (`i64 @(ptr state, ptr mem)`) block by block:
//   - known-bits propagation and LLVM poison/definedness analysis
//   - bitwright symbolic expression construction, normalization, specialization,
//     path-equality constraints, and IEEE 754 floating-point semantics
//   - call dispatch (compiler memory intrinsics, scalar intrinsics, wide and
//     scalar runtime memory accesses, indexed accesses, immutable table reads,
//     and runtime helpers)
//   - instruction evaluation (memory, select/compare, cast, binary arithmetic)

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

// ── entry points & block execution ──

Result<EvalResult> Evaluator::run() {
#if TAROO_HAS_BITWRIGHT
    if (!memory_.symbolic_arena_) memory_.symbolic_arena_ = std::make_shared<SymbolicArena>();
    locals_.symbolic_arena_ = memory_.symbolic_arena_;
    out_.memory_trace_complete = options_.capture_semantics && options_.capture_memory_effects;
#endif
    // The State lives at a fixed place in the evaluator's address space,
    // so a getelementptr on it is just arithmetic.
    for (const auto &[reg, value] : options_.registers) {
        const std::uint64_t bytes = layout_.store_size_of(reg);
        memory_.write(options_.state_base + layout_.offset_of(reg),
                      static_cast<unsigned>(std::min<std::uint64_t>(bytes, 8)), value);
    }
    if (options_.return_address && options_.seed_return_address) {
        const std::uint32_t sp = layout_.registers().stack_pointer();
        if (auto at = memory_.read(options_.state_base + layout_.offset_of(sp), 8))
            memory_.write(*at, 8, *options_.return_address);
    }
    set(fn_.getArg(0), llvm::APInt(64, options_.state_base));
    // The memory token is not an address; nothing may dereference it.
    set(fn_.getArg(1), llvm::APInt(64, 0));

    const llvm::BasicBlock *block = &fn_.getEntryBlock();
    const llvm::BasicBlock *from = nullptr;
    while (block != nullptr) {
        if (out_.steps >= options_.max_steps) {
            out_.stop = EvalStop::Budget;
            return finish();
        }
        auto next = step(*block, from);
        if (!next) return std::unexpected(next.error());
        const auto *successor = *next && !from && block == &fn_.getEntryBlock() && native_entry_
            ? native_entry_ : *next;
        from = block;
        block = successor;
    }
    return finish();
}

Result<EvalResult> Evaluator::finish() {
    out_.memory_trace_complete &= out_.semantic_gaps.empty() &&
        (out_.stop == EvalStop::Dispatch || out_.stop == EvalStop::Returned);
    const std::size_t count = layout_.registers().registers().size();
#if TAROO_HAS_BITWRIGHT
    if (options_.normalize_state_at_boundaries &&
        (out_.stop == EvalStop::Dispatch || out_.stop == EvalStop::Returned)) {
        for (std::uint32_t reg = 0; reg < count; ++reg) {
            const auto bytes = layout_.store_size_of(reg);
            if (!bytes || bytes > 64) continue;
            const auto at = options_.state_base + layout_.offset_of(reg);
            const auto first = memory_.symbolic_bytes_.lower_bound(at);
            // Avoid materializing untouched registers as fresh inputs.
            if (first == memory_.symbolic_bytes_.end() || first->first >= at + bytes) continue;
            const auto original = read_expression(at, static_cast<unsigned>(bytes));
            // The purpose is to compact carried expressions, not to spend
            // the solver budget proving every volatile register constant.
            // Address/branch resolution still uses the configured prover.
            const auto normalized = normalize(original, false);
            if (!normalized || normalized == original) continue;
            memory_.write_bits(at, arena().known(normalized), "normalized register state");
            write_expression(at, static_cast<unsigned>(bytes), normalized);
            // The representation changed, but every expression still denotes
            // the same bits under the already recorded path constraints.
            specialized_.clear();
            facts_.reset();
        }
    }
#endif
    for (std::uint32_t reg = 0; reg < count; ++reg) {
        const std::uint64_t bytes = layout_.store_size_of(reg);
        if (bytes == 0 || bytes > 8) continue; // a vector: not a number here
        const std::uint64_t at = options_.state_base + layout_.offset_of(reg);
#if TAROO_HAS_BITWRIGHT
        if (options_.capture_semantics && options_.capture_register_expressions)
            out_.register_expressions.emplace(reg, snapshot(read_expression(at, static_cast<unsigned>(bytes))));
        // Ordinary data stores keep expressions lazy. At the function
        // return, expose constants proved by those expressions as outputs,
        // just as address/branch resolution does during the walk.
        if (out_.stop == EvalStop::Returned && !memory_.read(at, static_cast<unsigned>(bytes)) &&
            memory_.symbolic_bytes_.contains(at)) {
            const auto expression = read_expression(at, static_cast<unsigned>(bytes));
            const auto known = arena().known_with_indices(expression, memory_.symbolic_indices_);
            if (known.isConstant()) memory_.write(at, static_cast<unsigned>(bytes), known.getConstant().getZExtValue());
        }
#endif
        if (auto value = memory_.read(at, static_cast<unsigned>(bytes)))
            out_.registers[reg] = *value;
        else if (std::string_view source = memory_.source(at); !source.empty())
            out_.symbolic_registers[reg] = std::string(source);
    }
    return out_;
}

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

// ── symbolic expression & floating-point engine ──

#if TAROO_HAS_BITWRIGHT

// A pure LLVM round trip of `value` (normalize_expression_llvm), then,
// with prove_constants, solver-proved constant substitution; repeated for
// up to constant_proof_rounds while it keeps changing the expression.
bw::Expr Evaluator::normalize(bw::Expr value, bool try_proof) {
    const bool prove = options_.prove_constants && try_proof;
    const auto rounds = prove ? std::max(1u, options_.constant_proof_rounds) : 1u;
    for (unsigned round = 0; round < rounds; ++round) {
        const auto original = value;
        value = normalize_expression_llvm(arena(), value);
        if (prove)
            value = prove_expression_constants(arena(), value, options_.constant_proofs,
                                               options_.constant_root_timeout_ms,
                                               options_.constant_proof_cache);
        if (!value || value.value() || value == original) break;
    }
    return value;
}

// Specialization substitutes every path binding and mask through the whole
// operand DAG; operands are revisited many times while a handler grows its
// expressions. Results are memoized until the bindings or masks change
// (constrain()). A specialized value is a fixed point: its bound inputs are
// replaced and its masked inputs shielded.
bw::Expr Evaluator::specialize(bw::Expr value) {
    if (!value) return value;
    if (memory_.symbolic_bindings_.empty() && memory_.symbolic_masks_.empty()) return value;
    if (auto found = specialized_.find(value.raw()); found != specialized_.end()) return found->second;
    auto result = arena().specialize(value, memory_.symbolic_bindings_, memory_.symbolic_masks_);
    specialized_.emplace(value.raw(), result);
    specialized_.emplace(result.raw(), result);
    return result;
}

void Evaluator::constrain(bw::Expr root, std::uint64_t chosen) {
    arena().constrain_address(root, chosen, memory_.symbolic_masks_);
    specialized_.clear();
    facts_.reset();
}

// Exact, defined path equalities include Boolean branches and selected
// indexed addresses. Keep their original expression as proof evidence;
// do not substitute an equality into itself when testing a candidate.
void Evaluator::record_checked_predicate(const llvm::Value *value, bw::Expr root, std::uint64_t expected) {
    if (!root || root.width() > 64 || memory_.symbolic_checked_predicates_.size() >= 32) return;
    if (snapshot(root).exact() && defined_machine_value(value))
        memory_.symbolic_checked_predicates_.emplace_back(root.raw(), expected);
}

// Called only after the complete branch condition has exact, nonpoison
// semantics. A taken equality (or untaken inequality) proves the operand's
// bit pattern; the opposite branch does not prove any particular value.
void Evaluator::constrain_branch_equality(const llvm::Value *value, bw::Expr condition, bool take) {
    const auto node = condition.node();
    if (condition.width() != 1 || node.kind != bw::Kind::Compare) return;
    const auto op = static_cast<bw::CmpOp>(node.op);
    if (!((op == bw::CmpOp::Eq && take) || (op == bw::CmpOp::Ne && !take))) return;
    auto operand = node.children[0], constant = node.children[1];
    if (!constant.value()) std::swap(operand, constant);
    const auto literal = constant.value();
    if (!literal || operand.value() || operand.width() > 64 ||
        operand.width() != constant.width()) return;
    const auto chosen = SymbolicArena::integer(*literal).getZExtValue();
    // Keep this derived equality separately from the Boolean predicate so
    // candidate checks can reconstruct only certified inverse constraints.
    record_checked_predicate(value, operand, chosen);
    constrain(operand, chosen);
}

bool Evaluator::candidate_contradicts_branch(bw::Expr address, std::uint64_t candidate) {
    if (!address || address.width() != 64 || memory_.symbolic_bindings_.size() > 256) return false;
    const auto &predicates = memory_.symbolic_checked_predicates_;
    if (predicates.empty()) return false;
    SymbolicArena::Masks certified_masks;
    for (auto [id, expected] : predicates)
        arena().constrain_address(arena().context.wrap(id), expected, certified_masks);
    auto base_masks = certified_masks;
    // Legacy address bindings can lack definedness evidence. They are not
    // proof inputs here. Nor may an equality substitute into itself.
    for (auto [id, expected] : predicates) base_masks.erase(id);
    SymbolicArena::Masks inferred;
    arena().constrain_address(address, candidate, inferred);
    for (const auto &[id, restriction] : inferred) {
        // Contradiction with a previously proved path bit is sufficient.
        if (auto found = certified_masks.find(id); found != certified_masks.end())
            if ((found->second.second ^ restriction.second) & found->second.first & restriction.first)
                return true;
        auto &combined = base_masks[id];
        combined.second = (combined.second & ~restriction.first) | (restriction.second & restriction.first);
        combined.first |= restriction.first;
    }
    for (const auto &[id, expected] : predicates) {
        const auto condition = arena().context.wrap(id);
        if (!snapshot(condition).exact()) continue;
        const auto hypothetical = arena().specialize(condition, {}, base_masks);
        const auto known = arena().known(arena().simplify(hypothetical));
        if (known.isConstant() && known.getConstant().getZExtValue() != expected) return true;
    }
    return false;
}

void Evaluator::filter_branch_candidates(const llvm::Value *value, bw::Expr address,
                                         std::vector<std::uint64_t> &candidates) {
    if (memory_.symbolic_checked_predicates_.empty() || memory_.symbolic_bindings_.size() > 256) return;
    if (!address || !snapshot(address).exact() || !defined_machine_value(value)) return;
    std::erase_if(candidates, [&](auto candidate) { return candidate_contradicts_branch(address, candidate); });
}

bw::Expr Evaluator::expression(const llvm::Value *value) {
    if (fp_format(value->getType())) {
        if (auto v = get(value)) return arena().constant(*v);
        if (auto it = expressions_.find(value); it != expressions_.end()) return specialize(it->second);
        return fresh_expression(llvm::KnownBits(value->getType()->getPrimitiveSizeInBits().getFixedValue()));
    }
    if (!value->getType()->isIntegerTy() || value->getType()->getIntegerBitWidth() > 512)
        return {};
    if (auto v = get(value)) return arena().constant(*v);
    if (auto it = expressions_.find(value); it != expressions_.end()) return specialize(it->second);
    // Unsupported operations get independent leaves, not fake semantics.
    return fresh_expression(bits(value));
}

void Evaluator::write_expression(ByteStore &store, std::uint64_t at, unsigned bytes, bw::Expr value) {
    if (!value) return;
    if (value.width() < bytes * 8) value = value.zext(static_cast<std::uint16_t>(bytes * 8));
    store.symbolic_bytes_.assign_range(at, bytes, [&](unsigned i) {
        return ByteStore::SymbolicByte{value.raw(), i * 8};
    });
}

bw::Expr Evaluator::read_expression(std::uint64_t at, unsigned bytes) {
    // The same specialization as semantic_value, under the cached facts.
    const auto stored = arena().context.wrap(memory_.semantic_value(at, bytes, false).id_);
    if (memory_.symbolic_bindings_.empty() && memory_.symbolic_masks_.empty()) return stored;
    return arena().specialize(stored, memory_.symbolic_bindings_, memory_.symbolic_masks_, facts());
}

bool Evaluator::sign_extended_width(bw::Expr value, unsigned narrow, unsigned depth) {
    if (!value || !narrow || narrow > value.width() || depth > 8) return false;
    if (narrow == value.width()) return true;
    if (auto constant = value.value()) return SymbolicArena::integer(*constant).isSignedIntN(narrow);
    if (arena().known(value).countMinSignBits() > value.width() - narrow) return true;
    const auto node = value.node();
    if (node.kind == bw::Kind::Sext)
        return node.children[0].width() <= narrow ||
               sign_extended_width(node.children[0], narrow, depth + 1);
    if (node.kind == bw::Kind::Extract && node.lo == 0)
        return sign_extended_width(node.children[0], narrow, depth + 1);
    auto sign_word = [&](bw::Expr high, bw::Expr low) {
        const auto h = high.node();
        if (high.width() != low.width() || h.kind != bw::Kind::Binary ||
            static_cast<bw::BinOp>(h.op) != bw::BinOp::AShr || h.children[0] != low)
            return false;
        const auto by = h.children[1].value();
        return by && SymbolicArena::integer(*by) == llvm::APInt(low.width(), low.width() - 1);
    };
    if (node.kind == bw::Kind::Concat && node.children[1].width() == narrow)
        return sign_word(node.children[0], node.children[1]);
    if (node.kind != bw::Kind::Binary || static_cast<bw::BinOp>(node.op) != bw::BinOp::Or ||
        value.width() != 2 * narrow) return false;
    // Raw CQO materialization: zext(x) | (zext(ashr(x,w-1)) << w).
    // The exact shared child identity is essential; a separate high word
    // with the same width or bit facts is not a sign-extension certificate.
    for (unsigned side = 0; side < 2; ++side) {
        const auto lo = node.children[side].node(), shift = node.children[1 - side].node();
        if (lo.kind != bw::Kind::Zext || lo.children[0].width() != narrow ||
            shift.kind != bw::Kind::Binary || static_cast<bw::BinOp>(shift.op) != bw::BinOp::Shl)
            continue;
        const auto by = shift.children[1].value();
        const auto hi = shift.children[0].node();
        if (!by || SymbolicArena::integer(*by) != llvm::APInt(value.width(), narrow) ||
            hi.kind != bw::Kind::Zext || hi.children[0].width() != narrow) continue;
        if (sign_word(hi.children[0], lo.children[0])) return true;
    }
    return false;
}

std::optional<bool> Evaluator::signed_quotient_fit_compare(const llvm::ICmpInst *cmp) {
    if ((cmp->getPredicate() != llvm::CmpInst::ICMP_EQ &&
         cmp->getPredicate() != llvm::CmpInst::ICMP_NE) || cmp->hasPoisonGeneratingAnnotations())
        return std::nullopt;
    for (unsigned side = 0; side < 2; ++side) {
        const auto *quotient = cmp->getOperand(side);
        const auto *extended = llvm::dyn_cast<llvm::SExtInst>(cmp->getOperand(1 - side));
        if (!extended || extended->hasPoisonGeneratingAnnotations()) continue;
        const auto *truncated = llvm::dyn_cast<llvm::TruncInst>(extended->getOperand(0));
        if (!truncated || truncated->hasPoisonGeneratingAnnotations() ||
            truncated->getOperand(0) != quotient || extended->getType() != quotient->getType()) continue;
        const auto narrow = truncated->getType()->getIntegerBitWidth();
        const auto wide = quotient->getType()->getIntegerBitWidth();
        if (narrow >= wide || wide > 512) continue;
        unsigned depth = 0;
        while (const auto *select = llvm::dyn_cast<llvm::SelectInst>(quotient)) {
            if (++depth > 8 || select->hasPoisonGeneratingAnnotations()) break;
            unsigned freeze_work = 256, defined_work = 256;
            const auto *condition = select->getCondition();
            if (!freezes_are_defined(condition, freeze_work) ||
                !is_defined_value(condition, defined_work)) break;
            const auto chosen = get(condition);
            if (!chosen) break;
            quotient = chosen->isZero() ? select->getFalseValue() : select->getTrueValue();
        }
        const auto *division = llvm::dyn_cast<llvm::BinaryOperator>(quotient);
        if (!division || division->getOpcode() != llvm::Instruction::SDiv ||
            division->hasPoisonGeneratingMetadata() || division->hasPoisonGeneratingReturnAttributes() ||
            !signed_division_defined(division)) continue;
        const auto numerator = expression(division->getOperand(0));
        if (!sign_extended_width(numerator, narrow)) continue;
        // Rounding towards zero cannot increase magnitude. The sole way
        // a defined wide quotient escapes the narrow signed interval is
        // narrow MIN / -1. Preserve that real machine-overflow case.
        std::vector<DivisionAssumption> assumptions;
        unsigned work = 256;
        const auto minimum = llvm::APInt::getSignedMinValue(narrow).sext(wide);
        const bool numerator_safe = (narrow > 1 && sign_extended_width(numerator, narrow - 1)) ||
            value_excludes(division->getOperand(0), minimum, assumptions, work);
        const bool divisor_safe = value_excludes(division->getOperand(1),
            llvm::APInt::getAllOnes(wide), assumptions, work);
        if (numerator_safe || divisor_safe) return cmp->getPredicate() == llvm::CmpInst::ICMP_EQ;
    }
    return std::nullopt;
}

// Reuse the bounded address-choice replay protocol for indirect control.
// Candidates over-approximate the expression; membership is not evidence
// that a target is feasible, executable, or a successful function return.
bool Evaluator::choose_dispatch(const llvm::ReturnInst &ret, Val &resolved) {
    const auto *value = ret.getReturnValue();
    if (!value || !value->getType()->isIntegerTy(64)) return false;
    if (!defined_machine_value(value)) return false;
    const auto raw = expression(value);
    auto target = options_.capture_semantics
        ? specialize(arena().simplify(raw)) : raw;
    auto candidates = arena().finite(target, options_.max_read_addresses);
    if (!candidates && options_.normalize_expressions) {
        target = specialize(normalize(target));
        candidates = arena().finite(target, options_.max_read_addresses);
    }
    if (target != raw)
        if (auto original = arena().finite(raw, options_.max_read_addresses)) {
            if (!candidates) candidates = std::move(original);
            else std::erase_if(*candidates, [&](auto at) {
                return !std::ranges::binary_search(*original, at);
            });
        }
    const auto known = bits(value);
    auto conflicts = [&](auto at) {
        return (at & known.Zero.getZExtValue()) ||
            (at & known.One.getZExtValue()) != known.One.getZExtValue();
    };
    if (candidates) {
        std::erase_if(*candidates, conflicts);
        filter_branch_candidates(value, raw, *candidates);
    }
    if (auto pc = pc_of(ret); pc) {
        if (auto choice = options_.dispatch_choices_at.find(*pc); choice != options_.dispatch_choices_at.end()) {
            const auto at = choice->second;
            if (!snapshot(raw).exact() || conflicts(at) ||
                (candidates && !std::ranges::binary_search(*candidates, at))) {
                out_.stop = EvalStop::Unsupported;
                out_.detail = std::format("indirect target choice {:#x} at {:#x} conflicts with known semantics",
                                          at, *pc);
                return true;
            }
            if (candidates && candidates->size() == 1) {
                resolved = llvm::APInt(64, at);
                return false;
            }
            if (options_.capture_semantics)
                out_.guards.push_back(snapshot(raw.eq(raw.constant(at))));
            record_checked_predicate(value, raw, at);
            memory_.symbolic_bindings_.emplace_back(raw.raw(), at);
            constrain(raw, at);
            out_.dispatch_choices_taken.emplace_back(*pc, at);
            resolved = llvm::APInt(64, at);
            return false;
        }
    }
    auto unresolved_dispatch = [&] {
        out_.dispatch_address = pc_of(ret);
        if (options_.capture_semantics) out_.unresolved_target = snapshot(raw);
    };
    if (!candidates || candidates->empty()) {
        unresolved_dispatch();
        return false;
    }
    if (candidates->size() == 1) {
        resolved = llvm::APInt(64, candidates->front());
        return false;
    }
    if (!options_.fork_indexed_reads) {
        unresolved_dispatch();
        return false;
    }
    if (out_.indexed_choices_taken >= options_.indexed_choices.size()) {
        unresolved_dispatch();
        out_.stop = EvalStop::DataBranch;
        out_.branch_address = pc_of(ret);
        out_.read_choices = *candidates;
        if (options_.capture_semantics) out_.fork_expression = snapshot(target);
        out_.detail = std::format("indirect dispatch at {} has {} candidate targets",
                                  address_of(ret), candidates->size());
        return true;
    }
    const auto selected = options_.indexed_choices[out_.indexed_choices_taken];
    if (selected >= candidates->size()) {
        out_.stop = EvalStop::Unsupported;
        out_.detail = std::format("dispatch choice {} is outside {} candidates", selected, candidates->size());
        return true;
    }
    const auto at = (*candidates)[selected];
    if (options_.capture_semantics)
        out_.guards.push_back(snapshot(target.eq(target.constant(at))));
    record_checked_predicate(value, raw, at);
    if (target != raw) {
        memory_.symbolic_bindings_.emplace_back(raw.raw(), at);
        constrain(raw, at);
    }
    memory_.symbolic_bindings_.emplace_back(target.raw(), at);
    constrain(target, at);
    ++out_.indexed_choices_taken;
    resolved = llvm::APInt(64, at);
    return false;
}

// A value no execution makes zero: known nonzero bits, or the lifter's
// guard select(v == 0, nonzero, v) around a divisor, possibly nested.
bool Evaluator::never_zero(const llvm::Value *value, unsigned depth) {
    if (!bits(value).One.isZero()) return true;
    if (depth > 8) return false;
    if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(value);
        cast && (cast->getOpcode() == llvm::Instruction::ZExt || cast->getOpcode() == llvm::Instruction::SExt))
        return never_zero(cast->getOperand(0), depth + 1);
    const auto *select = llvm::dyn_cast<llvm::SelectInst>(value);
    if (!select) return false;
    const auto *a = select->getTrueValue(), *b = select->getFalseValue();
    if (never_zero(a, depth + 1) && never_zero(b, depth + 1)) return true;
    const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(select->getCondition());
    const auto *zero = cmp ? llvm::dyn_cast<llvm::ConstantInt>(cmp->getOperand(1)) : nullptr;
    if (!zero || !zero->isZero()) return false;
    const auto *tested = cmp->getOperand(0);
    if (cmp->getPredicate() == llvm::CmpInst::ICMP_EQ) return b == tested && never_zero(a, depth + 1);
    if (cmp->getPredicate() == llvm::CmpInst::ICMP_NE) return a == tested && never_zero(b, depth + 1);
    return false;
}

bw::Expr Evaluator::build_expression(const llvm::Value *value) {
    const auto width = static_cast<std::uint16_t>(value->getType()->getIntegerBitWidth());
    if (width > 512) return {};
    auto fallback = [&] { return fresh_expression(bits(value)); };
    if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(value)) {
        if (auto at = get(load->getPointerOperand()); at && width <= 64)
            return read_expression(at->getLimitedValue(), (width + 7) / 8).trunc(width);
    }
    if (const auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(value)) {
        const auto a = expression(bin->getOperand(0)), b = expression(bin->getOperand(1));
        if (!a || !b) return fallback();
        switch (bin->getOpcode()) {
        case llvm::Instruction::Add: return a + b;
        case llvm::Instruction::Sub: return a - b;
        case llvm::Instruction::Mul: return a * b;
        case llvm::Instruction::And: return a & b;
        case llvm::Instruction::Or: return a | b;
        case llvm::Instruction::Xor: return a ^ b;
        case llvm::Instruction::Shl: return a << b;
        case llvm::Instruction::LShr: return a >> b;
        case llvm::Instruction::AShr: return a.ashr(b);
        case llvm::Instruction::UDiv:
        case llvm::Instruction::URem:
            // Bitvector division is total; LLVM division is not. Keep an
            // unproved zero divisor opaque rather than inventing a value.
            if (never_zero(bin->getOperand(1)))
                return bin->getOpcode() == llvm::Instruction::UDiv ? a.udiv(b) : a.urem(b);
            return fallback();
        case llvm::Instruction::SDiv:
        case llvm::Instruction::SRem:
            if (signed_division_defined(bin))
                return bin->getOpcode() == llvm::Instruction::SDiv ? a.sdiv(b) : a.srem(b);
            return fallback();
        default: return fallback();
        }
    }
    if (const auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(value))
        return expression(freeze->getOperand(0));
    if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(value)) {
        auto a = expression(cast->getOperand(0));
        if (!a) return fallback();
        switch (cast->getOpcode()) {
        case llvm::Instruction::Trunc: return a.trunc(width);
        case llvm::Instruction::ZExt: return a.zext(width);
        case llvm::Instruction::SExt: return a.sext(width);
        default: return fallback();
        }
    }
    if (const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(value)) {
        const auto a = expression(cmp->getOperand(0)), b = expression(cmp->getOperand(1));
        if (!a || !b) return fallback();
        switch (cmp->getPredicate()) {
        case llvm::CmpInst::ICMP_EQ: return a.eq(b);
        case llvm::CmpInst::ICMP_NE: return a.ne(b);
        case llvm::CmpInst::ICMP_UGT: return a.ugt(b);
        case llvm::CmpInst::ICMP_UGE: return a.uge(b);
        case llvm::CmpInst::ICMP_ULT: return a.ult(b);
        case llvm::CmpInst::ICMP_ULE: return a.ule(b);
        case llvm::CmpInst::ICMP_SGT: return a.sgt(b);
        case llvm::CmpInst::ICMP_SGE: return a.sge(b);
        case llvm::CmpInst::ICMP_SLT: return a.slt(b);
        case llvm::CmpInst::ICMP_SLE: return a.sle(b);
        default: return fallback();
        }
    }
    if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(value)) {
        auto c = expression(select->getCondition()), a = expression(select->getTrueValue()),
             b = expression(select->getFalseValue());
        if (c && a && b) return c.select(a, b);
    }
    if (const auto *call = llvm::dyn_cast<llvm::CallInst>(value)) {
        if (auto access = lift::runtime::match_scalar_access(*call); access && access->is_read() && width <= 64)
            if (auto at = get(access->address))
                return read_expression(at->getLimitedValue(), (width + 7) / 8).trunc(width);
        if (const auto *intr = llvm::dyn_cast<llvm::IntrinsicInst>(call)) {
            auto a = call->arg_empty() ? bw::Expr{} : expression(call->getArgOperand(0));
            if (!a) return fallback();
            switch (intr->getIntrinsicID()) {
            case llvm::Intrinsic::bswap: return a.bswap();
            case llvm::Intrinsic::bitreverse: return a.bitrev();
            case llvm::Intrinsic::ctpop: return a.popcnt();
            case llvm::Intrinsic::ctlz:
            case llvm::Intrinsic::cttz:
                if (count_zero_defined(call))
                    return intr->getIntrinsicID() == llvm::Intrinsic::ctlz ? a.clz() : a.ctz();
                break;
            case llvm::Intrinsic::umin:
            case llvm::Intrinsic::umax:
            case llvm::Intrinsic::smin:
            case llvm::Intrinsic::smax: {
                auto b = expression(call->getArgOperand(1));
                if (!b) break;
                switch (intr->getIntrinsicID()) {
                case llvm::Intrinsic::umin: return a.ult(b).select(a, b);
                case llvm::Intrinsic::umax: return a.ugt(b).select(a, b);
                case llvm::Intrinsic::smin: return a.slt(b).select(a, b);
                default: return a.sgt(b).select(a, b);
                }
            }
            case llvm::Intrinsic::fshl:
            case llvm::Intrinsic::fshr: {
                auto b = expression(call->getArgOperand(1));
                auto shift = expression(call->getArgOperand(2));
                if (!b || !shift) break;
                const bool left = intr->getIntrinsicID() == llvm::Intrinsic::fshl;
                if (a == b) return left ? a.rotl(shift) : a.rotr(shift);
                const auto size = shift.constant(width), by = shift.urem(size);
                // Bitvector shifts are total at width. The zero-count case
                // consequently selects a for fshl and b for fshr; export
                // totalizes the shifts before emitting LLVM instructions.
                return left ? (a << by) | (b >> (size - by))
                            : (a << (size - by)) | (b >> by);
            }
            case llvm::Intrinsic::usub_sat:
            case llvm::Intrinsic::uadd_sat: {
                auto b = expression(call->getArgOperand(1));
                if (!b) break;
                if (intr->getIntrinsicID() == llvm::Intrinsic::usub_sat)
                    return a.ult(b).select(a.constant(0), a - b);
                auto sum = a + b;
                return sum.ult(a).select(~a.constant(0), sum);
            }
            default: break;
            }
        }
    }
    return fallback();
}

// IEEE 754 binary formats LLVM and bitwright share. x87's 80-bit type
// is not one of them: it stays unmodeled, as before.
std::optional<bw::FpFormat> Evaluator::fp_format(const llvm::Type *type) {
    if (type->isHalfTy()) return bw::F16;
    if (type->isBFloatTy()) return bw::BF16;
    if (type->isFloatTy()) return bw::F32;
    if (type->isDoubleTy()) return bw::F64;
    if (type->isFP128Ty()) return bw::F128;
    return std::nullopt;
}

// A result built by floating(): a constant is the concrete value (the
// operations on constants fold exactly), anything else an expression.
void Evaluator::set_floating(const llvm::Instruction &inst, bw::Expr e) {
    if (!e) {
        set(&inst, std::nullopt);
        return;
    }
    if (auto value = e.value()) {
        set(&inst, SymbolicArena::integer(*value));
        return;
    }
    if (inst.getType()->isIntegerTy()) set_bits(&inst, arena().known(e));
    else {
        partial_.erase(&inst);
        values_[&inst] = std::nullopt;
    }
    expressions_[&inst] = e;
    // Built from specialized operands: already a fixed point.
    if (!(memory_.symbolic_bindings_.empty() && memory_.symbolic_masks_.empty())) {
        specialized_.emplace(e.raw(), e);
        arena().mark_fixed(e, facts());
    }
}

// Floating-point instructions: exact IEEE 754 semantics under the
// rounding the IR states (round to nearest even when it states none).
// Returns false for an instruction that involves no supported format.
bool Evaluator::floating(const llvm::Instruction &inst) {
    const auto result = fp_format(inst.getType());
    std::optional<bw::FpFormat> operand;
    for (const auto &use : inst.operands())
        if (auto f = fp_format(use.get()->getType())) {
            operand = f;
            break;
        }
    if (!result && !operand) return false;
    if (llvm::isa<llvm::PHINode, llvm::LoadInst, llvm::StoreInst>(inst)) return false;
    const auto format = operand ? *operand : *result;
    auto e = [&](unsigned i) { return expression(inst.getOperand(i)); };
    bw::Expr out;
    if (const auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(&inst)) {
        switch (bin->getOpcode()) {
        case llvm::Instruction::FAdd: out = e(0).fadd(e(1), format); break;
        case llvm::Instruction::FSub: out = e(0).fsub(e(1), format); break;
        case llvm::Instruction::FMul: out = e(0).fmul(e(1), format); break;
        case llvm::Instruction::FDiv: out = e(0).fdiv(e(1), format); break;
        default: break; // frem is fmod, not the IEEE remainder
        }
    } else if (const auto *unary = llvm::dyn_cast<llvm::UnaryOperator>(&inst)) {
        if (unary->getOpcode() == llvm::Instruction::FNeg) out = e(0).fneg(format);
    } else if (llvm::isa<llvm::FCmpInst, llvm::ConstrainedFPCmpIntrinsic>(inst)) {
        const auto a = e(0), b = e(1);
        const auto unordered = a.fisnan(format) | b.fisnan(format);
        using P = llvm::CmpInst::Predicate;
        const auto *constrained = llvm::dyn_cast<llvm::ConstrainedFPCmpIntrinsic>(&inst);
        switch (constrained ? constrained->getPredicate() : llvm::cast<llvm::FCmpInst>(inst).getPredicate()) {
        case P::FCMP_FALSE: out = arena().constant(llvm::APInt(1, 0)); break;
        case P::FCMP_TRUE: out = arena().constant(llvm::APInt(1, 1)); break;
        case P::FCMP_OEQ: out = a.feq(b, format); break;
        case P::FCMP_OGT: out = a.fgt(b, format); break;
        case P::FCMP_OGE: out = a.fge(b, format); break;
        case P::FCMP_OLT: out = a.flt(b, format); break;
        case P::FCMP_OLE: out = a.fle(b, format); break;
        case P::FCMP_ONE: out = a.flt(b, format) | a.fgt(b, format); break;
        case P::FCMP_ORD: out = ~unordered; break;
        case P::FCMP_UNO: out = unordered; break;
        case P::FCMP_UEQ: out = unordered | a.feq(b, format); break;
        case P::FCMP_UGT: out = unordered | a.fgt(b, format); break;
        case P::FCMP_UGE: out = unordered | a.fge(b, format); break;
        case P::FCMP_ULT: out = unordered | a.flt(b, format); break;
        case P::FCMP_ULE: out = unordered | a.fle(b, format); break;
        case P::FCMP_UNE: out = ~a.feq(b, format); break;
        default: break;
        }
    } else if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(&inst)) {
        const auto a = e(0);
        const unsigned width = inst.getType()->getPrimitiveSizeInBits().getFixedValue();
        switch (cast->getOpcode()) {
        case llvm::Instruction::BitCast:
            if (a && a.width() == width) out = a;
            break;
        case llvm::Instruction::SIToFP:
        case llvm::Instruction::UIToFP:
            if (result) out = a.to_float(*result, bw::Rounding::Rne, cast->getOpcode() == llvm::Instruction::SIToFP);
            break;
        // Out-of-range conversions are poison in LLVM; saturation refines them.
        case llvm::Instruction::FPToSI:
        case llvm::Instruction::FPToUI:
            out = a.to_int(static_cast<std::uint16_t>(width), format, bw::Rounding::Rtz,
                           cast->getOpcode() == llvm::Instruction::FPToSI);
            break;
        case llvm::Instruction::FPExt:
        case llvm::Instruction::FPTrunc:
            if (result) out = a.fconvert(*result, format);
            break;
        default: break;
        }
    } else if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(&inst)) {
        if (auto cond = get(select->getCondition())) out = cond->isZero() ? e(2) : e(1);
        else if (const auto c = expression(select->getCondition())) out = c.select(e(1), e(2));
    } else if (llvm::isa<llvm::FreezeInst>(inst)) {
        out = e(0);
    } else if (const auto *intr = llvm::dyn_cast<llvm::IntrinsicInst>(&inst)) {
        const auto id = intr->getIntrinsicID();
        // Constrained intrinsics carry their rounding as metadata. The
        // dynamic mode is the default MXCSR/FPCR one, to nearest even.
        if (const auto *constrained = llvm::dyn_cast<llvm::ConstrainedFPIntrinsic>(intr))
            if (auto mode = constrained->getRoundingMode(); mode && *mode != llvm::RoundingMode::NearestTiesToEven &&
                *mode != llvm::RoundingMode::Dynamic) {
                set(&inst, std::nullopt);
                return true;
            }
        std::optional<bw::Rounding> integral;
        switch (id) {
        case llvm::Intrinsic::trunc: case llvm::Intrinsic::experimental_constrained_trunc:
            integral = bw::Rounding::Rtz; break;
        case llvm::Intrinsic::floor: case llvm::Intrinsic::experimental_constrained_floor:
            integral = bw::Rounding::Rtn; break;
        case llvm::Intrinsic::ceil: case llvm::Intrinsic::experimental_constrained_ceil:
            integral = bw::Rounding::Rtp; break;
        case llvm::Intrinsic::round: case llvm::Intrinsic::experimental_constrained_round:
            integral = bw::Rounding::Rna; break;
        case llvm::Intrinsic::roundeven: case llvm::Intrinsic::experimental_constrained_roundeven:
        case llvm::Intrinsic::rint: case llvm::Intrinsic::experimental_constrained_rint:
        case llvm::Intrinsic::nearbyint: case llvm::Intrinsic::experimental_constrained_nearbyint:
            integral = bw::Rounding::Rne; break;
        default: break;
        }
        if (integral) out = e(0).fround(format, *integral);
        else switch (id) {
        case llvm::Intrinsic::sqrt: case llvm::Intrinsic::experimental_constrained_sqrt:
            out = e(0).fsqrt(format); break;
        case llvm::Intrinsic::fabs: out = e(0).fabs(format); break;
        case llvm::Intrinsic::copysign: out = e(0).fcopysign(e(1), format); break;
        case llvm::Intrinsic::fma: case llvm::Intrinsic::experimental_constrained_fma:
            out = e(0).ffma(e(1), e(2), format); break;
        case llvm::Intrinsic::experimental_constrained_fadd: out = e(0).fadd(e(1), format); break;
        case llvm::Intrinsic::experimental_constrained_fsub: out = e(0).fsub(e(1), format); break;
        case llvm::Intrinsic::experimental_constrained_fmul: out = e(0).fmul(e(1), format); break;
        case llvm::Intrinsic::experimental_constrained_fdiv: out = e(0).fdiv(e(1), format); break;
        case llvm::Intrinsic::fptosi_sat: case llvm::Intrinsic::fptoui_sat:
            out = e(0).to_int(static_cast<std::uint16_t>(inst.getType()->getIntegerBitWidth()), format,
                              bw::Rounding::Rtz, id == llvm::Intrinsic::fptosi_sat);
            break;
        default: break;
        }
    } else {
        return false; // calls keep their own handling
    }
    set_floating(inst, out);
    return true;
}

// An external proof may justify this choice, but the evaluator records it
// only as an assumption. Bind the exact pre-choice address, not its sample.
bool Evaluator::replay_memory_address(const llvm::CallInst &call, Val &resolved) {
    const auto pc = pc_of(call);
    if (!pc) return false;
    const auto choice = options_.memory_choices_at.find(*pc);
    if (choice == options_.memory_choices_at.end()) return false;
    const auto *value = call.getArgOperand(1);
    const auto raw = expression(value);
    const auto at = choice->second;
    const auto known = bits(value);
    auto candidates = raw ? arena().finite(specialize(raw), options_.max_read_addresses) : std::nullopt;
    if (!raw || raw.width() != 64 || !snapshot(raw).exact() || !defined_machine_value(value) ||
        (at & known.Zero.getZExtValue()) ||
        (at & known.One.getZExtValue()) != known.One.getZExtValue() ||
        (candidates && !std::ranges::binary_search(*candidates, at))) {
        out_.stop = EvalStop::Unsupported;
        out_.detail = std::format("memory address choice {:#x} at {:#x} conflicts with known semantics", at, *pc);
        return true;
    }
    if (options_.capture_semantics)
        out_.guards.push_back(snapshot(raw.eq(raw.constant(at))));
    record_checked_predicate(value, raw, at);
    memory_.symbolic_bindings_.emplace_back(raw.raw(), at);
    constrain(raw, at);
    out_.memory_choices_taken.emplace_back(*pc, at);
    resolved = llvm::APInt(64, at);
    return true;
}

// A read of constant image memory at an address its known bits confine
// to a small cube inside non-writable sections: the value is a selection
// over every address of the cube (a table lookup), without forking.
bool Evaluator::immutable_table_read(const llvm::CallInst &call, unsigned bytes) {
    const auto *image = memory_.image();
    if (!image) return false;
    const auto known = this->bits(call.getArgOperand(1));
    if (known.getBitWidth() != 64) return false;
    const std::uint64_t fixed = known.One.getZExtValue();
    const std::uint64_t free = ~(known.Zero | known.One).getZExtValue();
    // Each entry is a select node in every expression that reads it.
    if (std::popcount(free) > 6) return false;
    auto constant_at = [&](std::uint64_t at) -> std::optional<std::uint64_t> {
        for (unsigned i = 0; i < bytes; ++i) {
            const auto *segment = image->segment_at(at + i);
            if (!segment || image::has(segment->perms, image::Perm::Write) || memory_.written().contains(at + i))
                return std::nullopt;
        }
        return memory_.read(at, bytes);
    };
    std::vector<std::pair<std::uint64_t, std::uint64_t>> table;
    // Every subset of the free bits, in increasing order.
    for (std::uint64_t subset = 0;; subset = (subset - free) & free) {
        const auto at = fixed | subset;
        const auto value = constant_at(at);
        if (!value) return false;
        table.emplace_back(at, *value);
        if (subset == free) break;
    }
    const auto address = expression(call.getArgOperand(1));
    if (!address) return false;
    const unsigned width = bytes * 8;
    auto result = arena().constant(llvm::APInt(width, table.back().second));
    for (std::size_t i = table.size() - 1; i-- > 0;)
        if (table[i].second != table.back().second)
            result = address.eq(arena().constant(llvm::APInt(64, table[i].first)))
                         .select(arena().constant(llvm::APInt(width, table[i].second)), result);
    set_bits(&call, arena().known(result));
    expressions_[&call] = result;
    // Like a joined indexed read: the selection is the value, but it does
    // not identify the one table entry the guest actually read.
    if (options_.capture_semantics && options_.capture_memory_effects) out_.memory_trace_complete = false;
    return true;
}

#endif // TAROO_HAS_BITWRIGHT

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

Evaluator::PhiIncoming Evaluator::phi_incoming(const llvm::PHINode &phi, const llvm::BasicBlock *from) {
    PhiIncoming incoming;
    if (!from) return incoming;
    const llvm::Value *value = phi.getIncomingValueForBlock(from);
    if (phi.getType()->isIntegerTy()) {
#if TAROO_HAS_BITWRIGHT
        incoming.expression = expression(value);
#endif
        incoming.known = bits(value);
    }
#if TAROO_HAS_BITWRIGHT
    else if (fp_format(phi.getType())) incoming.expression = expression(value);
#endif
    else incoming.value = get(value);
    return incoming;
}

void Evaluator::assign_phi(const llvm::PHINode &phi, const llvm::BasicBlock *from, const PhiIncoming &incoming) {
    if (from && phi.getType()->isIntegerTy()) {
        set_bits(&phi, incoming.known);
#if TAROO_HAS_BITWRIGHT
        expressions_[&phi] = incoming.expression;
#endif
    }
#if TAROO_HAS_BITWRIGHT
    else if (from && fp_format(phi.getType())) set_floating(phi, incoming.expression);
#endif
    else set(&phi, incoming.value);
}

// One block, to its successor. nullptr ends the run.
Result<const llvm::BasicBlock *> Evaluator::step(const llvm::BasicBlock &block,
                                                 const llvm::BasicBlock *from) {
    auto trace = [&](const llvm::Instruction &inst) {
        if (!options_.trace_dispatch_dependencies) return;
        provenance_.observe(inst, from, [&](const llvm::Value *v) -> std::optional<std::uint64_t> {
            auto n = get(v);
            return n && n->getBitWidth() <= 64 ? std::optional(n->getZExtValue()) : std::nullopt;
        }, [&](const llvm::Value *v) { return local_base(v) != nullptr; },
           memory_, options_, out_, layout_.size());
    };
    // A block's phis take their incoming values in parallel, as they
    // were on leaving `from`. A phi reading another phi of this block (a
    // loop header that swaps or rotates values) must not see that phi's
    // new value, so capture those incoming values before assigning any.
    using ParallelPhi = std::pair<const llvm::PHINode *, PhiIncoming>;
    std::vector<ParallelPhi> parallel_phis;
    if (from)
        for (const llvm::PHINode &phi : block.phis())
            if (const auto *source = llvm::dyn_cast<llvm::PHINode>(phi.getIncomingValueForBlock(from));
                source && source->getParent() == &block)
                parallel_phis.emplace_back(&phi, phi_incoming(phi, from));
    for (const llvm::Instruction &inst : block) {
        ++out_.steps;
        if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(&inst)) {
            const auto parallel = std::ranges::find(parallel_phis, phi, &ParallelPhi::first);
            assign_phi(*phi, from, parallel != parallel_phis.end() ? parallel->second : phi_incoming(*phi, from));
            trace(inst);
            continue;
        }
        if (const auto *ret = llvm::dyn_cast<llvm::ReturnInst>(&inst)) {
            Val value = ret->getReturnValue() == nullptr ? std::nullopt
                                                         : resolve(ret->getReturnValue());
            if (!value) {
#if TAROO_HAS_BITWRIGHT
                if (ret->getReturnValue() && memory_.image()) {
                    const auto target = arena().simplify(expression(ret->getReturnValue()));
                    const auto binding = arena().import_slots.find(target.raw());
                    if (binding != arena().import_slots.end()) {
                        const auto *import = memory_.image()->import_at_slot(binding->second);
                        if (options_.model_external_calls && import &&
                            external_call(*import, binding->second, inst))
                            return nullptr;
                        out_.stop = EvalStop::Import;
                        out_.import_slot = binding->second;
                        out_.detail = std::format("{}!{} via slot {:#x} at {}",
                            import->module, import->name, binding->second, address_of(inst));
                        if (options_.trace_dispatch_dependencies)
                            out_.dispatch_sources = provenance_.sources(ret->getReturnValue());
                        return nullptr;
                    }
                }
                if (choose_dispatch(*ret, value)) return nullptr;
#endif
                if (!value) {
                    out_.stop = EvalStop::Unknown;
                    out_.detail =
                        std::format("the dispatch target is not determined, at {}: from {}",
                                    address_of(inst), explain(ret->getReturnValue()));
                    if (ret->getReturnValue()) {
                        const auto known = bits(ret->getReturnValue());
                        if (known.getBitWidth() <= 64)
                            out_.detail += std::format(" (known zero {:#x}, one {:#x})",
                                                       known.Zero.getZExtValue(), known.One.getZExtValue());
                    }
                    return nullptr;
                }
            }
            const std::uint64_t target = value->getLimitedValue();
            if (target == ~0ull) {
                out_.stop = EvalStop::Fault;
                return nullptr;
            }
            out_.stop = options_.return_address && target == *options_.return_address
                            ? EvalStop::Returned
                            : EvalStop::Dispatch;
            out_.next = target;
            if (options_.trace_dispatch_dependencies)
                out_.dispatch_sources = provenance_.sources(ret->getReturnValue());
            return nullptr;
        }
        if (const auto *branch = llvm::dyn_cast<llvm::BranchInst>(&inst)) {
            if (branch->isUnconditional()) return branch->getSuccessor(0);
            const auto branch_pc = pc_of(inst);
            const auto branch_visit = branch_pc ? ++out_.conditional_branch_visits[*branch_pc] : 0;
#if TAROO_HAS_BITWRIGHT
            last_condition_ = branch->getCondition();
#endif
            if (options_.trace_dispatch_dependencies) provenance_.branch(branch->getCondition());
            Val cond = resolve(branch->getCondition());
            const bool positional_choice = out_.branches_taken < options_.branch_choices.size();
            std::optional<bool> supplied_choice;
            if (positional_choice) supplied_choice = options_.branch_choices[out_.branches_taken];
            else if (auto pc = pc_of(inst)) {
                if (auto found = options_.branch_choices_at_visit.find({*pc, branch_visit});
                    found != options_.branch_choices_at_visit.end()) supplied_choice = found->second;
                else if (auto found = options_.branch_choices_at.find(*pc);
                    found != options_.branch_choices_at.end()) supplied_choice = found->second;
            }
#if TAROO_HAS_BITWRIGHT
            bw::Expr normalized_condition;
            if (!cond && options_.normalize_expressions) {
                if (defined_machine_value(branch->getCondition())) {
                    normalized_condition = normalize(
                        specialize(arena().simplify(expression(branch->getCondition()))),
                        // Supplied choices are explicitly guarded replay
                        // assumptions. Spend solver work on the new fork;
                        // do not re-prove the entire replay prefix.
                        !supplied_choice.has_value());
                    // An earlier replay guard can have a different raw
                    // DAG but the same normalized predicate. These facts
                    // belong to this ByteStore path, never to the arena.
                    // Rebuilding an expression from specialized operands
                    // does not rule out matching a compound guard root.
                    // Bypass the "already fixed" cache for this fresh
                    // canonical form and apply equalities in path order.
                    auto under_guards = normalized_condition;
                    for (const auto &[id, chosen] : memory_.symbolic_bindings_) {
                        auto predicate = arena().context.wrap(id);
                        under_guards = arena().context.substitute(under_guards,
                            {{predicate, predicate.constant(chosen)}});
                    }
                    if (auto constant = under_guards.value())
                        cond = SymbolicArena::integer(*constant);
                }
            }
#endif
            const bool trace_branch = branch_pc && options_.trace_branch_addresses.contains(*branch_pc);
            if (trace_branch && out_.conditional_branch_trace.size() >= 256)
                out_.conditional_branch_trace_truncated = true;
            if (trace_branch && out_.conditional_branch_trace.size() < 256) {
                ConditionalBranchTrace event;
                event.instruction = *branch_pc;
                event.visit = branch_visit;
                event.step = out_.steps;
                if (cond) event.resolved = !cond->isZero();
                event.supplied = supplied_choice;
                event.taken = event.resolved ? event.resolved : supplied_choice;
#if TAROO_HAS_BITWRIGHT
                if (options_.capture_semantics) {
                    event.condition = snapshot(expression(branch->getCondition()));
                    if (!cond && supplied_choice) event.guard_index = out_.guards.size();
                }
#endif
                out_.conditional_branch_trace.push_back(std::move(event));
            }
            if (!cond) {
                // Not the protector's doing: a branch the evaluator
                // cannot decide is one the guest's own data decides. Both
                // arms are ordinary addresses, so a caller can ask for
                // either without the condition ever being solved.
                if (supplied_choice) {
                    const bool take = *supplied_choice;
#if TAROO_HAS_BITWRIGHT
                    const auto condition = expression(branch->getCondition());
                    if (options_.capture_semantics) {
                        out_.guards.push_back(snapshot(take ? condition : ~condition));
                    }
                    if (condition && snapshot(condition).exact() &&
                        defined_machine_value(branch->getCondition())) {
                        record_checked_predicate(branch->getCondition(), condition, take ? 1 : 0);
                        memory_.symbolic_bindings_.emplace_back(condition.raw(), take ? 1 : 0);
                        if (normalized_condition)
                            memory_.symbolic_bindings_.emplace_back(normalized_condition.raw(), take ? 1 : 0);
                        constrain(condition, take ? 1 : 0);
                        constrain_branch_equality(branch->getCondition(), condition, take);
                    }
#endif
                    if (positional_choice) ++out_.branches_taken;
                    else out_.address_choices_taken.emplace_back(*pc_of(inst), take);
                    return branch->getSuccessor(take ? 0 : 1);
                }
                out_.stop = EvalStop::DataBranch;
#if TAROO_HAS_BITWRIGHT
                if (options_.capture_semantics) out_.fork_expression = snapshot(expression(branch->getCondition()));
#endif
                out_.branch_address = pc_of(inst);
                out_.branch_visit = branch_visit;
                out_.detail = std::format("at {}: from {}", address_of(inst),
                                          explain(branch->getCondition()));
                return nullptr;
            }
            return branch->getSuccessor(cond->isZero() ? 1 : 0);
        }
        if (const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
            if (auto ok = visit_call(*call); !ok) return std::unexpected(ok.error());
            trace(inst);
            if (out_.stop != EvalStop::Budget) return nullptr;
            continue;
        }
        if (auto ok = visit(inst); !ok) return std::unexpected(ok.error());
        trace(inst);
        if (out_.stop != EvalStop::Budget) return nullptr;
    }
    out_.stop = EvalStop::Unsupported;
    out_.detail = "a block with no terminator";
    return nullptr;
}

// ── address space, locals & diagnostics ──

std::optional<std::uint64_t> Evaluator::pc_of(const llvm::Instruction &inst) const {
    if (const llvm::MDNode *md = inst.getMetadata("taroo.pc"))
        if (md->getNumOperands() > 0)
            if (const auto *value = llvm::dyn_cast<llvm::ValueAsMetadata>(md->getOperand(0)))
                if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(value->getValue()))
                    return c->getZExtValue();
    return std::nullopt;
}

std::string Evaluator::address_of(const llvm::Instruction &inst) const {
    auto pc = pc_of(inst);
    return pc ? std::format("{:#x}", *pc) : "?";
}

// Why a value came out unknown: the first thing on the way to it that
// produced an unknown from nothing unknown -- a load of memory nothing
// determined, or a call the evaluator does not model.
std::string Evaluator::explain(const llvm::Value *value, int depth) {
    if (depth > 64 || value == nullptr) return "?";
    const auto *inst = llvm::dyn_cast<llvm::Instruction>(value);
    if (inst == nullptr) return "a value with no definition";
    for (const llvm::Use &use : inst->operands()) {
        const llvm::Value *operand = use.get();
        if (!llvm::isa<llvm::Instruction>(operand)) continue;
        if (auto it = values_.find(operand); it != values_.end() && !it->second)
            return explain(operand, depth + 1);
    }
    // A load or a runtime read of memory the guest's data reached: keep
    // going, through what wrote that memory.
    std::optional<std::uint64_t> from;
    if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(inst)) {
        if (Val address = get(load->getPointerOperand())) from = address->getLimitedValue();
    } else if (const auto *call = llvm::dyn_cast<llvm::CallInst>(inst)) {
        if (auto access = lift::runtime::match_scalar_access(*call); access && access->is_read())
            if (Val address = get(access->address)) from = address->getLimitedValue();
    }
    if (from)
        if (std::string_view source = memory_.source(*from); !source.empty())
            return std::string(source);

    std::string what = inst->getOpcodeName();
    if (const auto *call = llvm::dyn_cast<llvm::CallInst>(inst))
        if (const llvm::Function *callee = call->getCalledFunction())
            what = callee->getName().str();
    return std::format("{} at {}", what, address_of(*inst));
}

// Records where an unknown came from, the first time each place does it.
void Evaluator::note_unknown(const std::string &why) {
    if (out_.unknown_roots.size() >= 16) return;
    for (const std::string &seen : out_.unknown_roots)
        if (seen == why) return;
    out_.unknown_roots.push_back(why);
}

void Evaluator::unsupported(const llvm::Instruction &inst, std::string_view what) {
    out_.stop = EvalStop::Unsupported;
    out_.detail = std::format("{} at {}", what, address_of(inst));
}

// Only alloca/GEP provenance grants access to compiler-local storage;
// a guest integer with the same numerical address must not alias it.
const llvm::AllocaInst *Evaluator::local_base(const llvm::Value *pointer) const {
    pointer = pointer->stripPointerCasts();
    while (const auto *gep = llvm::dyn_cast<llvm::GEPOperator>(pointer))
        pointer = gep->getPointerOperand()->stripPointerCasts();
    return llvm::dyn_cast<llvm::AllocaInst>(pointer);
}

std::optional<std::uint64_t> Evaluator::local_address(const llvm::Value *pointer, unsigned bytes) {
    const auto *base = local_base(pointer);
    const auto allocation = allocations_.find(base);
    const auto address = get(pointer), start = base ? get(base) : Val{};
    if (allocation == allocations_.end() || !address || !start) return {};
    const auto at = address->getLimitedValue(), first = start->getLimitedValue();
    if (at < first || at - first > allocation->second || bytes > allocation->second - (at - first))
        return {};
    return at;
}

bool Evaluator::local_initialized(std::uint64_t at, unsigned bytes) const {
    for (unsigned i = 0; i < bytes; ++i)
        if (!locals_.written_.contains(at + i) && !locals_.unknown_.contains(at + i)) return false;
    return true;
}

// ── call dispatch ──

// Evaluates bounded non-volatile compiler memset/memcpy/memmove intrinsics
// targeting either compiler-local allocas or the CPU State buffer.
void Evaluator::visit_mem_intrinsic(const llvm::MemIntrinsic &intrinsic) {
    const auto length = get(intrinsic.getLength());
    if (!length || length->ugt(max_local_bytes) || intrinsic.isVolatile()) {
        unsupported(intrinsic, "unbounded or volatile compiler memory intrinsic");
        return;
    }
    const auto count = static_cast<unsigned>(length->getZExtValue());
    if (!count) return;
    auto storage = [&](const llvm::Value *pointer, bool reading)
        -> std::optional<std::pair<ByteStore *, std::uint64_t>> {
        const auto value = get(pointer);
        if (!value || value->getBitWidth() > 64) return {};
        const auto at = value->getZExtValue();
        if (at > UINT64_MAX - (count - 1)) return {};
        if (local_base(pointer)) {
            if (!local_address(pointer, count) || (reading && !local_initialized(at, count)))
                return {};
            return std::pair{&locals_, at};
        }
        if (!in_state(at) || count > layout_.size() - (at - options_.state_base)) return {};
        return std::pair{&memory_, at};
    };
    const auto destination = storage(intrinsic.getRawDest(), false);
    if (!destination) {
        unsupported(intrinsic, "compiler memory intrinsic without a bounded destination");
        return;
    }
    if (const auto *set_inst = llvm::dyn_cast<llvm::MemSetInst>(&intrinsic)) {
        const auto known = bits(set_inst->getValue());
#if TAROO_HAS_BITWRIGHT
        const auto value = expression(set_inst->getValue());
#endif
        for (unsigned i = 0; i < count; ++i) {
            const auto at = destination->second + i;
            destination->first->write_bits(at, known, "compiler memset");
#if TAROO_HAS_BITWRIGHT
            write_expression(*destination->first, at, 1, value);
            if (options_.capture_semantics && destination->first == &memory_)
                out_.semantic_writes.push_back({at, 1, snapshot(value)});
#endif
        }
        return;
    }
    const auto *transfer = llvm::dyn_cast<llvm::MemTransferInst>(&intrinsic);
    const auto source = transfer ? storage(transfer->getRawSource(), true) : std::nullopt;
    if (!source) {
        unsupported(intrinsic, "compiler memory transfer without a bounded initialized source");
        return;
    }
    // Snapshot before any destination write: memmove may overlap.
    // Byte-sized expressions also preserve symbolic wide transfers
    // without exceeding the expression backend's integer width.
    std::vector<llvm::KnownBits> known;
    known.reserve(count);
#if TAROO_HAS_BITWRIGHT
    std::vector<bw::Expr> values;
    values.reserve(count);
#endif
    for (unsigned i = 0; i < count; ++i) {
        known.push_back(source->first->read_bits(source->second + i, 1));
#if TAROO_HAS_BITWRIGHT
        values.push_back(arena().context.wrap(source->first->semantic_value(source->second + i, 1, false).id_));
#endif
    }
    for (unsigned i = 0; i < count; ++i) {
        const auto at = destination->second + i;
        destination->first->write_bits(at, known[i], "compiler memory transfer");
#if TAROO_HAS_BITWRIGHT
        write_expression(*destination->first, at, 1, values[i]);
        if (options_.capture_semantics && destination->first == &memory_)
            out_.semantic_writes.push_back({at, 1, snapshot(values[i])});
#endif
    }
}

// Evaluates scalar LLVM bit-manipulation, min/max, saturation, and no-op
// intrinsics; leaves unrecognized intrinsics unknown and notes side effects.
void Evaluator::visit_intrinsic_call(const llvm::IntrinsicInst &intrinsic) {
    switch (intrinsic.getIntrinsicID()) {
    case llvm::Intrinsic::ctpop: {
        Val v = get(intrinsic.getArgOperand(0));
        set(&intrinsic, v ? Val(llvm::APInt(v->getBitWidth(), v->popcount())) : std::nullopt);
        return;
    }
    case llvm::Intrinsic::bswap: {
        Val v = get(intrinsic.getArgOperand(0));
        set(&intrinsic, v ? Val(v->byteSwap()) : std::nullopt);
        return;
    }
    case llvm::Intrinsic::ctlz:
    case llvm::Intrinsic::cttz: {
        if (!count_zero_defined(&intrinsic)) {
            set(&intrinsic, std::nullopt);
            return;
        }
        Val v = get(intrinsic.getArgOperand(0));
        if (!v) {
            set(&intrinsic, std::nullopt);
            return;
        }
        const unsigned n = intrinsic.getIntrinsicID() == llvm::Intrinsic::ctlz
                               ? v->countLeadingZeros()
                               : v->countTrailingZeros();
        set(&intrinsic, llvm::APInt(v->getBitWidth(), n));
        return;
    }
    case llvm::Intrinsic::fshl:
    case llvm::Intrinsic::fshr: {
        // A rotate: a protector's favourite, so worth the arithmetic.
        Val a = get(intrinsic.getArgOperand(0)), b = get(intrinsic.getArgOperand(1)),
            c = get(intrinsic.getArgOperand(2));
        if (!a || !b || !c) {
            set(&intrinsic, std::nullopt);
            return;
        }
        const unsigned width = a->getBitWidth();
        unsigned by = static_cast<unsigned>(c->urem(llvm::APInt(width, width)).getLimitedValue());
        if (intrinsic.getIntrinsicID() == llvm::Intrinsic::fshr) by = (width - by) % width;
        if (by == 0) {
            set(&intrinsic, intrinsic.getIntrinsicID() == llvm::Intrinsic::fshl ? *a : *b);
            return;
        }
        set(&intrinsic, a->shl(by) | b->lshr(width - by));
        return;
    }
    case llvm::Intrinsic::bitreverse: {
        Val v = get(intrinsic.getArgOperand(0));
        set(&intrinsic, v ? Val(v->reverseBits()) : std::nullopt);
        return;
    }
    case llvm::Intrinsic::abs: {
        Val v = get(intrinsic.getArgOperand(0));
        set(&intrinsic, v ? Val(v->abs()) : std::nullopt);
        return;
    }
    case llvm::Intrinsic::umin:
    case llvm::Intrinsic::umax:
    case llvm::Intrinsic::smin:
    case llvm::Intrinsic::smax: {
        Val a = get(intrinsic.getArgOperand(0)), b = get(intrinsic.getArgOperand(1));
        if (!a || !b) {
            set(&intrinsic, std::nullopt);
            return;
        }
        switch (intrinsic.getIntrinsicID()) {
        case llvm::Intrinsic::umin: set(&intrinsic, a->ult(*b) ? *a : *b); break;
        case llvm::Intrinsic::umax: set(&intrinsic, a->ugt(*b) ? *a : *b); break;
        case llvm::Intrinsic::smin: set(&intrinsic, a->slt(*b) ? *a : *b); break;
        default: set(&intrinsic, a->sgt(*b) ? *a : *b); break;
        }
        return;
    }
    // Saturation is total even when ordinary addition/subtraction
    // would wrap. Preserve the exact expression for symbolic lanes.
    case llvm::Intrinsic::uadd_sat:
    case llvm::Intrinsic::usub_sat: {
        Val a = get(intrinsic.getArgOperand(0)), b = get(intrinsic.getArgOperand(1));
        set(&intrinsic, a && b ? Val(intrinsic.getIntrinsicID() == llvm::Intrinsic::uadd_sat
            ? a->uadd_sat(*b) : a->usub_sat(*b)) : std::nullopt);
        return;
    }
    case llvm::Intrinsic::assume:
    case llvm::Intrinsic::experimental_noalias_scope_decl:
    case llvm::Intrinsic::lifetime_start:
    case llvm::Intrinsic::lifetime_end:
    case llvm::Intrinsic::donothing:
        return;
    default: break;
    }
    // Any other intrinsic the lift emitted: its result is unknown.
    if (options_.capture_semantics && intrinsic.mayHaveSideEffects())
        out_.semantic_gaps.push_back("unmodeled intrinsic effects: " +
                                     intrinsic.getCalledFunction()->getName().str());
    set(&intrinsic, std::nullopt);
}

// Evaluates __taroo_read / __taroo_write wide byte-buffer transfers between
// guest memory and an evaluator-local alloca transport buffer.
void Evaluator::visit_wide_memory_call(const llvm::CallInst &call, const lift::runtime::MemoryAccess &access) {
    const auto count = get(access.length);
    const auto address = resolve_memory_address(access.address);
    if (!count || count->isZero() || count->ugt(64) || !address) {
        unsupported(call, "wide memory access with unresolved address or size");
        return;
    }
    const auto bytes = static_cast<unsigned>(count->getZExtValue());
    const auto buffer = local_address(access.buffer, bytes);
    if (!buffer || address->getLimitedValue() > UINT64_MAX - (bytes - 1)) {
        unsupported(call, "wide memory access without a bounded local buffer");
        return;
    }
    const bool writing = access.is_write();
    const auto at = address->getLimitedValue();
    if (writing && !local_initialized(*buffer, bytes)) {
        unsupported(call, "wide write from an uninitialized local buffer");
        return;
    }
    auto &source = writing ? locals_ : memory_;
    auto &destination = writing ? memory_ : locals_;
    const auto from = writing ? *buffer : at, to = writing ? at : *buffer;
    const auto known = source.read_bits(from, bytes);
#if TAROO_HAS_BITWRIGHT
    const auto value = specialize(arena().context.wrap(source.semantic_value(from, bytes, false).id_));
    if (options_.capture_semantics && writing)
        out_.semantic_writes.push_back({at, bytes, snapshot(value)});
    if (options_.capture_semantics && options_.capture_memory_effects) {
        auto captured = snapshot(value);
        out_.memory_trace_complete &= captured.exact();
        out_.memory_accesses.push_back({writing, at, bytes, captured, pc_of(call), out_.steps, 0, {}});
    }
#endif
    destination.write_bits(to, known, "wide runtime transfer");
#if TAROO_HAS_BITWRIGHT
    write_expression(destination, to, bytes, value);
#endif
    if (in_state(at)) return; // register traffic, as on the scalar path
    if (!writing) {
        out_.reads.emplace_back(at, bytes);
        return;
    }
    // EvalWrite::value holds at most 8 bytes: log a fully concrete
    // transfer as concrete 8-byte chunks, so known data is not taken
    // for the guest's. Anything partly unknown stays one entry.
    std::vector<EvalWrite> chunks;
    for (unsigned offset = 0; offset < bytes; offset += 8) {
        const unsigned chunk = std::min(8u, bytes - offset);
        const auto chunk_value = source.read(from + offset, chunk);
        if (!chunk_value) {
            chunks.clear();
            break;
        }
        chunks.push_back({at + offset, chunk, chunk_value, {}, out_.steps});
    }
    if (chunks.empty()) out_.writes.push_back({at, bytes, std::nullopt, "wide runtime transfer", out_.steps});
    else out_.writes.insert(out_.writes.end(), chunks.begin(), chunks.end());
}

// Evaluates __taroo_read_<N> / __taroo_write_<N> scalar guest-memory accesses,
// falling back to replayed addresses, bounded indexed accesses, and constant
// image table lookups before stopping with EvalStop::Unknown.
void Evaluator::visit_scalar_memory_call(const llvm::CallInst &call, const lift::runtime::MemoryAccess &access) {
    const bool writing = access.is_write();
    const unsigned width = access.scalar_bits;
    const unsigned bytes = width / 8;
    Val address = resolve_memory_address(access.address);
#if TAROO_HAS_BITWRIGHT
    if (!address && replay_memory_address(call, address) && !address) return;
#endif
    if (!address) {
        // A replayed indexed store selects exactly one address before
        // entering the ordinary write path. Reads may also join values;
        // writes must never apply their effect to every alternative.
        const bool handled = access_indexed(call, bytes, writing, address);
        if (handled && (!writing || !address)) return;
#if TAROO_HAS_BITWRIGHT
        if (!handled && !writing && immutable_table_read(call, bytes)) return;
#endif
        if (!handled) {
            out_.stop = EvalStop::Unknown;
            out_.detail = std::format("a guest address the path does not determine, at {}", address_of(call));
            const auto known = bits(access.address);
            if (known.getBitWidth() <= 64)
                out_.detail += std::format(" (known zero {:#x}, one {:#x})",
                                           known.Zero.getZExtValue(), known.One.getZExtValue());
            out_.detail += ": " + explain(access.address);
#if TAROO_HAS_BITWRIGHT
            if (options_.trace_dispatch_dependencies)
                out_.unresolved_address = snapshot(expression(access.address));
#endif
            return;
        }
    }
    const std::uint64_t at = address->getLimitedValue();
    if (writing) {
        if (at > UINT64_MAX - (bytes - 1)) {
            unsupported(call, "guest write range wraps the address space");
            return;
        }
#if TAROO_HAS_BITWRIGHT
        if (options_.capture_semantics)
            out_.semantic_writes.push_back({at, bytes, snapshot(expression(access.value))});
        if (options_.capture_semantics && options_.capture_memory_effects) {
            auto value = snapshot(expression(access.value));
            out_.memory_trace_complete &= value.exact();
            out_.memory_accesses.push_back({true, at, bytes, value, pc_of(call), out_.steps, 0, {}});
        }
#endif
        Val value = get(access.value);
        std::string why;
        if (value) {
            memory_.write(at, bytes, value->getLimitedValue());
        } else {
            why = explain(access.value);
            memory_.write_bits(at, bits(access.value), why);
#if TAROO_HAS_BITWRIGHT
            write_expression(at, bytes, expression(access.value));
#endif
            note_unknown(why);
        }
        if (!in_state(at)) {
            EvalWrite write;
            write.address = at;
            write.bytes = bytes;
            write.order = out_.steps;
            if (value) write.value = value->getLimitedValue();
            else write.symbolic = why;
            out_.writes.push_back(write);
        }
        return;
    }
    if (!in_state(at)) out_.reads.emplace_back(at, bytes);
#if TAROO_HAS_BITWRIGHT
    if (options_.capture_semantics && options_.capture_memory_effects) {
        auto value = snapshot(read_expression(at, bytes));
        out_.memory_trace_complete &= value.exact();
        out_.memory_accesses.push_back({false, at, bytes, value, pc_of(call), out_.steps, 0, {}});
    }
#endif
    auto value = memory_.read(at, bytes);
    set(&call, value ? Val(llvm::APInt(width, *value)) : std::nullopt);
}

// Evaluates non-memory __taroo_* runtime helpers: architectural faults (with
// #DE cause extraction), modelled environment reads (cpuid/xgetbv/rdtsc),
// unmodelled environment reads, and unsupported opaque/runtime helpers.
void Evaluator::visit_runtime_helper_call(const llvm::CallInst &call, const llvm::Function &callee) {
    namespace rt = lift::runtime;
    const llvm::StringRef name = callee.getName();
    const auto op = rt::opaque_op_name(&callee);
    if (rt::is_call_to(&callee, rt::kFault)) {
        out_.stop = EvalStop::Fault;
        out_.detail = name.str();
        if (call.arg_size() == 4)
            if (const auto *name_global = llvm::dyn_cast<llvm::GlobalVariable>(call.getArgOperand(3)->stripPointerCasts());
                name_global && name_global->hasInitializer())
                if (const auto *text = llvm::dyn_cast<llvm::ConstantDataSequential>(name_global->getInitializer());
                    text && text->isCString())
                    out_.fault = text->getAsCString().str();
#if TAROO_HAS_BITWRIGHT
        // The lifted divide tests (divisor == 0) | overflow before its
        // fault block: keep which one held, as an exact predicate.
        if (out_.fault == "#DE" && options_.capture_semantics)
            if (const auto *either = llvm::dyn_cast_or_null<llvm::BinaryOperator>(last_condition_);
                either && either->getOpcode() == llvm::Instruction::Or)
                for (const auto *operand : {either->getOperand(0), either->getOperand(1)})
                    if (const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(operand);
                        cmp && cmp->getPredicate() == llvm::CmpInst::ICMP_EQ)
                        if (const auto *zero = llvm::dyn_cast<llvm::ConstantInt>(cmp->getOperand(1)); zero && zero->isZero()) {
                            out_.fault_divisor_zero = snapshot(expression(cmp));
                            break;
                        }
#endif
#if TAROO_HAS_BITWRIGHT
    } else if (op && op->starts_with("x86.cpuid") && call.arg_size() == 3 &&
               call.getType()->isStructTy() && call.getType()->getStructNumElements() == 4) {
        cpuid(call);
    } else if (op && op->starts_with("x86.xgetbv") && call.arg_size() == 2 &&
               call.getType()->isIntegerTy(64)) {
        xgetbv(call);
    } else if (rt::is_call_to(&callee, rt::kEnvironment) && call.arg_size() == 4 && call.getType()->isIntegerTy(64) &&
               get(call.getArgOperand(1)) == llvm::APInt(32, 3) && get(call.getArgOperand(2)) &&
               get(call.getArgOperand(2))->ult(2)) {
        timestamp(call, get(call.getArgOperand(2))->getZExtValue());
#endif
    } else if (rt::is_call_to(&callee, rt::kEnvironment) ||
               (op && (op->starts_with("x86.cpuid") || op->starts_with("x86.xgetbv")))) {
        // Reads of the machine environment (time stamp, CPU identity,
        // enabled state) without memory effects. Their result is no
        // value recovery may assume: an unknown, so any use stays
        // inexact, while protector junk that discards it is exact.
        if (!call.getType()->isVoidTy()) set(&call, std::nullopt);
        if (options_.capture_semantics) out_.environment_reads.push_back(address_of(call));
    } else if (rt::is_call_to(&callee, rt::kOpaque) || op) {
        unsupported(call, "intrinsic model required: " + name.str());
    } else {
        unsupported(call, "runtime helper model required: " + name.str());
    }
}

Result<void> Evaluator::visit_call(const llvm::CallInst &call) {
    if (const auto *intrinsic = llvm::dyn_cast<llvm::MemIntrinsic>(&call)) {
        visit_mem_intrinsic(*intrinsic);
        return {};
    }
#if TAROO_HAS_BITWRIGHT
    if (llvm::isa<llvm::IntrinsicInst>(call) && floating(call)) return {};
#endif
    const llvm::Function *callee = call.getCalledFunction();
    if (callee == nullptr) {
        unsupported(call, "an indirect call");
        return {};
    }
    if (const auto *intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(&call)) {
        visit_intrinsic_call(*intrinsic);
        return {};
    }
    namespace rt = lift::runtime;
    // Wide runtime accesses use an LLVM alloca as a transport buffer.
    // Its bytes belong to this evaluation, never to the guest snapshot.
    if (auto access = rt::match_memory_access(call); access && access->is_bytes()) {
        visit_wide_memory_call(call, *access);
        return {};
    }
    // The runtime memory interface: the whole reason for a byte store.
    if (auto access = rt::match_scalar_access(call)) {
        visit_scalar_memory_call(call, *access);
        return {};
    }
    // An architectural fault and a missing runtime model are different
    // blockers. Neither permits execution past the call or a fallback
    // environment value to be substituted for the real observation.
    if (rt::is_runtime_call(callee)) {
        visit_runtime_helper_call(call, *callee);
        return {};
    }
    if (options_.capture_semantics) out_.semantic_gaps.push_back("unmodeled call: " + callee->getName().str());
    set(&call, std::nullopt);
    return {};
}

bool Evaluator::access_indexed(const llvm::CallInst &call, unsigned bytes, bool writing, Val &resolved) {
    const auto address = bits(call.getArgOperand(1));
    if (address.getBitWidth() != 64) return false;
    const llvm::APInt unknown = ~(address.Zero | address.One);
    const unsigned count = unknown.popcount();
    std::vector<std::uint64_t> addresses;
#if TAROO_HAS_BITWRIGHT
    const auto raw_index = expression(call.getArgOperand(1));
    // Block semantics needs one predicate for equivalent address formulas,
    // even when MBA noise gives repeated accesses different expression trees.
    auto index = options_.capture_semantics
        ? specialize(arena().simplify(raw_index)) : raw_index;
    if (auto candidates = arena().finite(index, options_.max_read_addresses))
        addresses = std::move(*candidates);
    if (addresses.empty() && options_.normalize_expressions) {
        if (defined_machine_value(call.getArgOperand(1))) {
            index = specialize(normalize(index));
            if (auto candidates = arena().finite(index, options_.max_read_addresses))
                addresses = std::move(*candidates);
        }
    }
    // Normalization can expose equivalent addresses but lose structural
    // finite-set precision (e.g. a zext(i1) rewritten into flag arithmetic).
    // Both sets over-approximate the same value, so retain their intersection.
    if (options_.capture_semantics && index != raw_index)
        if (auto original = arena().finite(raw_index, options_.max_read_addresses)) {
            if (addresses.empty()) addresses = std::move(*original);
            else std::erase_if(addresses, [&](auto value) {
                return !std::ranges::binary_search(*original, value);
            });
        }
#endif
    std::erase_if(addresses, [&](auto value) {
        return (value & address.Zero.getZExtValue()) ||
            (value & address.One.getZExtValue()) != address.One.getZExtValue();
    });
    if (addresses.empty()) {
        if (count >= 32 || (std::uint64_t{1} << count) > options_.max_read_addresses)
            return false;
        addresses.push_back(address.One.getZExtValue());
        for (unsigned bit = 0; bit < 64; ++bit) {
            if (!unknown[bit]) continue;
            const auto size = addresses.size();
            for (std::size_t i = 0; i < size; ++i)
                addresses.push_back(addresses[i] | (std::uint64_t{1} << bit));
        }
    }
#if TAROO_HAS_BITWRIGHT
    filter_branch_candidates(call.getArgOperand(1), raw_index, addresses);
    if (addresses.empty()) {
        out_.stop = EvalStop::Unknown;
        out_.detail = "no indexed address satisfies the recorded path equalities";
        return true;
    }
#endif
    // The joined-read representation describes a value, not simultaneous
    // accesses. There is no corresponding sound unconditional joined store.
    if (writing && addresses.size() > 1 && !options_.fork_indexed_reads) return false;
    if (options_.fork_indexed_reads && addresses.size() > 1) {
        if (out_.indexed_choices_taken >= options_.indexed_choices.size()) {
            out_.stop = EvalStop::DataBranch;
            out_.branch_address = pc_of(call);
            out_.read_choices = addresses;
#if TAROO_HAS_BITWRIGHT
            if (options_.capture_semantics) out_.fork_expression = snapshot(index);
#endif
            out_.detail = std::format("indexed {} at {} has {} candidate addresses",
                                      writing ? "write" : "read", address_of(call), addresses.size());
            return true;
        }
        const unsigned selected = options_.indexed_choices[out_.indexed_choices_taken];
        if (selected >= addresses.size()) {
            out_.stop = EvalStop::Unsupported;
            out_.detail = std::format("indexed-{} choice {} is outside {} candidates",
                                      writing ? "write" : "read", selected, addresses.size());
            return true;
        }
#if TAROO_HAS_BITWRIGHT
        if (options_.capture_semantics)
            out_.guards.push_back(snapshot(index.eq(index.constant(addresses[selected]))));
        record_checked_predicate(call.getArgOperand(1), raw_index, addresses[selected]);
        if (index != raw_index) {
            memory_.symbolic_bindings_.emplace_back(raw_index.raw(), addresses[selected]);
            constrain(raw_index, addresses[selected]);
        }
        memory_.symbolic_bindings_.emplace_back(index.raw(), addresses[selected]);
        constrain(index, addresses[selected]);
#endif
        ++out_.indexed_choices_taken;
        const auto at = addresses[selected];
        if (writing) {
            out_.indexed_writes.push_back({bytes, addresses, selected});
            resolved = llvm::APInt(64, at);
            return true;
        }
        out_.indexed_reads.push_back({bytes, addresses, selected});
        out_.reads.emplace_back(at, bytes);
        set_bits(&call, memory_.read_bits(at, bytes));
#if TAROO_HAS_BITWRIGHT
        expressions_[&call] = read_expression(at, bytes);
        if (options_.capture_semantics && options_.capture_memory_effects) {
            auto value = snapshot(expressions_[&call]);
            out_.memory_trace_complete &= value.exact();
            out_.memory_accesses.push_back({false, at, bytes, value, pc_of(call), out_.steps, 0, {}});
        }
#endif
        return true;
    }
    if (writing) {
        // A proved singleton needs no path choice, just like a concrete
        // address. Finite-set inference is a conservative over-approximation.
        out_.indexed_writes.push_back({bytes, addresses, 0u});
        resolved = llvm::APInt(64, addresses.front());
        return true;
    }
    llvm::KnownBits joined(bytes * 8);
    bool first = true;
#if TAROO_HAS_BITWRIGHT
    bw::Expr selected;
    memory_.symbolic_indices_[index.raw()] = addresses;
#endif
    for (auto at : addresses) {
        const auto candidate = memory_.read_bits(at, bytes);
        joined = first ? candidate : joined.intersectWith(candidate);
#if TAROO_HAS_BITWRIGHT
        auto value = read_expression(at, bytes);
        selected = first ? value : index.eq(index.constant(at)).select(value, selected);
#endif
        first = false;
    }
    out_.indexed_reads.push_back({bytes, std::move(addresses), std::nullopt});
    set_bits(&call, std::move(joined));
#if TAROO_HAS_BITWRIGHT
    expressions_[&call] = selected;
    if (options_.capture_semantics && options_.capture_memory_effects) {
        const auto &actual_addresses = out_.indexed_reads.back().addresses;
        if (actual_addresses.size() == 1) {
            auto value = snapshot(selected);
            out_.memory_trace_complete &= value.exact();
            out_.memory_accesses.push_back({false, actual_addresses.front(), bytes, value, pc_of(call), out_.steps, 0, {}});
        } else {
            // A joined value is sufficient for value recovery but does not
            // identify the one memory operation that actually occurred.
            out_.memory_trace_complete = false;
        }
    }
#endif
    return true;
}

// ── instruction evaluation ──

// Evaluates GEP, alloca, load, and store instructions against the CPU State
// (`memory_`) or compiler-local alloca space (`locals_`). Returns false if
// `inst` is not one of these memory/address instructions.
bool Evaluator::visit_memory_inst(const llvm::Instruction &inst) {
    if (const auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&inst)) {
        Val base = get(gep->getPointerOperand());
        llvm::APInt offset(64, 0);
        llvm::SmallMapVector<llvm::Value *, llvm::APInt, 4> variable;
        if (!base || !llvm::cast<llvm::GEPOperator>(gep)->collectOffset(
                         fn_.getDataLayout(), 64, variable, offset) ||
            !variable.empty()) {
            set(gep, std::nullopt);
            return true;
        }
        set(gep, *base + offset);
        return true;
    }
    if (const auto *alloca = llvm::dyn_cast<llvm::AllocaInst>(&inst)) {
        // Somewhere of its own, below the State, sized by the allocation.
        const auto allocation = alloca->getAllocationSize(fn_.getDataLayout());
        if (!allocation || allocation->isScalable() || allocation->getFixedValue() > max_local_bytes) {
            unsupported(inst, "unbounded compiler-local allocation");
            return true;
        }
        const std::uint64_t size = allocation->getFixedValue();
        next_alloca_ -= size + alloca_gap;
        allocations_[alloca] = size;
        set(alloca, llvm::APInt(64, next_alloca_));
        return true;
    }
    if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
        Val address = get(load->getPointerOperand());
        llvm::Type *type = load->getType();
        if (!address || !type->isIntegerTy() || type->getIntegerBitWidth() > 512) {
            out_.memory_trace_complete = false;
            set(load, std::nullopt);
            return true;
        }
        const unsigned width = type->getIntegerBitWidth();
        const auto bytes = (width + 7) / 8;
        const bool local = local_base(load->getPointerOperand()) != nullptr;
        if (local && (!local_address(load->getPointerOperand(), bytes) ||
                      !local_initialized(address->getLimitedValue(), bytes))) {
            unsupported(inst, "out-of-bounds or uninitialized compiler-local load");
            return true;
        }
        if ((!local && (!in_state(address->getLimitedValue()) ||
            bytes > layout_.size() - (address->getLimitedValue() - options_.state_base))) ||
            load->isAtomic() || load->isVolatile())
            out_.memory_trace_complete = false;
        auto &storage = local ? locals_ : memory_;
        set_bits(load, storage.read_bits(address->getLimitedValue(), bytes).trunc(width));
#if TAROO_HAS_BITWRIGHT
        if (!get(load)) expressions_[load] = specialize(arena().context.wrap(
            storage.semantic_value(address->getLimitedValue(), bytes, false).id_)).trunc(width);
#endif
        return true;
    }
    if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
        Val address = get(store->getPointerOperand());
        if (!address) {
            out_.memory_trace_complete = false;
            if (options_.capture_semantics) out_.semantic_gaps.push_back("store with unknown address");
            return true;
        }
        llvm::Type *type = store->getValueOperand()->getType();
        // The bytes the store overwrites: (N+7)/8 for iN, and the full
        // width of a float, x86_fp80 (10) or vector (e.g. 16 for <2 x i64>),
        // so no byte of a wide non-integer store keeps a stale value.
        const llvm::TypeSize store_size = fn_.getDataLayout().getTypeStoreSize(type);
        if (store_size.isScalable()) {
            unsupported(inst, "scalable store");
            return true;
        }
        const auto bytes = static_cast<unsigned>(store_size.getFixedValue());
        const bool local = local_base(store->getPointerOperand()) != nullptr;
        if (local && (!local_address(store->getPointerOperand(), bytes) ||
                      !type->isIntegerTy() || type->getIntegerBitWidth() > 512)) {
            unsupported(inst, "unsupported compiler-local store");
            return true;
        }
        auto &storage = local ? locals_ : memory_;
        if ((!local && (!in_state(address->getLimitedValue()) ||
            bytes > layout_.size() - (address->getLimitedValue() - options_.state_base))) ||
            store->isAtomic() || store->isVolatile())
            out_.memory_trace_complete = false;
#if TAROO_HAS_BITWRIGHT
        if (options_.capture_semantics && !local)
            out_.semantic_writes.push_back({address->getLimitedValue(), bytes,
                type->isIntegerTy() ? snapshot(expression(store->getValueOperand())) : SemanticExpression{}});
#endif
        Val value = type->isIntegerTy() && type->getIntegerBitWidth() <= 64
                        ? get(store->getValueOperand())
                        : std::nullopt;
        if (value) {
            storage.write(address->getLimitedValue(), bytes, value->getLimitedValue());
        } else {
            std::string why = explain(store->getValueOperand());
            if (type->isIntegerTy())
                storage.write_bits(address->getLimitedValue(), bits(store->getValueOperand()), why);
            else storage.forget(address->getLimitedValue(), bytes, why);
#if TAROO_HAS_BITWRIGHT
            if (type->isIntegerTy())
                write_expression(storage, address->getLimitedValue(), bytes, expression(store->getValueOperand()));
#endif
            note_unknown(why);
        }
        return true;
    }
    return false;
}

// Evaluates SelectInst (keeping unknown conditions symbolic without consuming
// branch replay choices) and ICmpInst. Returns false for other instructions.
bool Evaluator::visit_compare_or_select(const llvm::Instruction &inst) {
    if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(&inst)) {
        Val cond = get(select->getCondition());
        // Keep selects symbolic. A replay choice belongs to a branch
        // that stopped evaluation; an earlier select must not consume it.
        if (!cond) {
            set(select, std::nullopt);
            return true;
        }
        const auto *chosen = cond->isZero() ? select->getFalseValue() : select->getTrueValue();
#if TAROO_HAS_BITWRIGHT
        auto e = expression(chosen);
#endif
        if (select->getType()->isIntegerTy()) set_bits(select, bits(chosen));
        else set(select, get(chosen));
#if TAROO_HAS_BITWRIGHT
        if (e) expressions_[select] = e;
#endif
        return true;
    }
    if (const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(&inst)) {
        Val a = get(cmp->getOperand(0)), b = get(cmp->getOperand(1));
        if (!a || !b) {
            set(cmp, std::nullopt);
            return true;
        }
        bool result = false;
        switch (cmp->getPredicate()) {
        case llvm::CmpInst::ICMP_EQ: result = a->eq(*b); break;
        case llvm::CmpInst::ICMP_NE: result = a->ne(*b); break;
        case llvm::CmpInst::ICMP_UGT: result = a->ugt(*b); break;
        case llvm::CmpInst::ICMP_UGE: result = a->uge(*b); break;
        case llvm::CmpInst::ICMP_ULT: result = a->ult(*b); break;
        case llvm::CmpInst::ICMP_ULE: result = a->ule(*b); break;
        case llvm::CmpInst::ICMP_SGT: result = a->sgt(*b); break;
        case llvm::CmpInst::ICMP_SGE: result = a->sge(*b); break;
        case llvm::CmpInst::ICMP_SLT: result = a->slt(*b); break;
        case llvm::CmpInst::ICMP_SLE: result = a->sle(*b); break;
        default: unsupported(inst, "an icmp predicate"); return true;
        }
        set(cmp, llvm::APInt(1, result));
        return true;
    }
    return false;
}

// Evaluates integer and pointer-to-integer casts (trunc, zext, sext, bitcast).
void Evaluator::visit_cast_op(const llvm::CastInst &cast) {
    Val v = get(cast.getOperand(0));
    llvm::Type *to = cast.getType();
    if (!v || !to->isIntegerTy()) {
        set(&cast, std::nullopt);
        return;
    }
    const unsigned width = to->getIntegerBitWidth();
    switch (cast.getOpcode()) {
    case llvm::Instruction::Trunc: set(&cast, v->trunc(width)); return;
    case llvm::Instruction::ZExt: set(&cast, v->zext(width)); return;
    case llvm::Instruction::SExt: set(&cast, v->sext(width)); return;
    case llvm::Instruction::PtrToInt:
    case llvm::Instruction::IntToPtr:
    case llvm::Instruction::BitCast: set(&cast, v->zextOrTrunc(width)); return;
    default: set(&cast, std::nullopt); return;
    }
}

// Evaluates concrete integer binary operators, totalizing oversized shifts and
// turning machine division-by-zero / signed-overflow / inexact-sdiv into faults.
void Evaluator::visit_binary_op(const llvm::BinaryOperator &binary) {
    Val a = get(binary.getOperand(0)), b = get(binary.getOperand(1));
    if (!a || !b) {
        set(&binary, std::nullopt);
        return;
    }
    const unsigned width = a->getBitWidth();
    switch (binary.getOpcode()) {
    case llvm::Instruction::Add: set(&binary, *a + *b); return;
    case llvm::Instruction::Sub: set(&binary, *a - *b); return;
    case llvm::Instruction::Mul: set(&binary, *a * *b); return;
    case llvm::Instruction::And: set(&binary, *a & *b); return;
    case llvm::Instruction::Or: set(&binary, *a | *b); return;
    case llvm::Instruction::Xor: set(&binary, *a ^ *b); return;
    case llvm::Instruction::Shl:
        set(&binary, b->uge(width) ? llvm::APInt(width, 0) : a->shl(*b));
        return;
    case llvm::Instruction::LShr:
        set(&binary, b->uge(width) ? llvm::APInt(width, 0) : a->lshr(*b));
        return;
    case llvm::Instruction::AShr:
        set(&binary, a->ashr(b->uge(width) ? width - 1 : b->getLimitedValue()));
        return;
    case llvm::Instruction::UDiv:
    case llvm::Instruction::URem:
    case llvm::Instruction::SDiv:
    case llvm::Instruction::SRem: {
        const bool signed_op = binary.getOpcode() == llvm::Instruction::SDiv ||
                               binary.getOpcode() == llvm::Instruction::SRem;
        if (signed_op && !signed_division_operands_defined(&binary)) {
            // Apparent constants from poison-generating instructions
            // are not concrete facts. Keep this result opaque too.
            set(&binary, std::nullopt);
            return;
        }
        if (b->isZero()) {
            // The guest divides by zero: a fault, as on the machine.
            out_.stop = EvalStop::Fault;
            out_.detail = std::format("a division by zero at {}", address_of(binary));
            return;
        }
        if (signed_op && a->isMinSignedValue() && b->isAllOnes()) {
            out_.stop = EvalStop::Fault;
            out_.detail = std::format("a signed division overflow at {}", address_of(binary));
            return;
        }
        if (binary.getOpcode() == llvm::Instruction::SDiv && binary.isExact() &&
            !a->srem(*b).isZero()) {
            out_.stop = EvalStop::Fault;
            out_.detail = std::format("an undefined exact signed division at {}", address_of(binary));
            return;
        }
        switch (binary.getOpcode()) {
        case llvm::Instruction::UDiv: set(&binary, a->udiv(*b)); break;
        case llvm::Instruction::URem: set(&binary, a->urem(*b)); break;
        case llvm::Instruction::SDiv: set(&binary, a->sdiv(*b)); break;
        default: set(&binary, a->srem(*b)); break;
        }
        return;
    }
    default: set(&binary, std::nullopt); return;
    }
}

Result<void> Evaluator::visit(const llvm::Instruction &inst) {
#if TAROO_HAS_BITWRIGHT
    if (const auto *extract = llvm::dyn_cast<llvm::ExtractValueInst>(&inst);
        extract && extract->getNumIndices() == 1 && inst.getType()->isIntegerTy())
        if (auto found = aggregates_.find(extract->getAggregateOperand());
            found != aggregates_.end() && extract->getIndices()[0] < found->second.size()) {
            const auto e = found->second[extract->getIndices()[0]];
            set_bits(&inst, arena().known(e));
            expressions_[&inst] = e;
            return {};
        }
    if (floating(inst)) return {};
#endif
    if (visit_memory_inst(inst)) return {};
    if (const auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(&inst)) {
        // Defined machine values are unchanged by LLVM's freeze. Opaque
        // inputs stay opaque; in particular this does not define poison.
        set(freeze, get(freeze->getOperand(0)));
        return {};
    }
    if (visit_compare_or_select(inst)) return {};
    if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(&inst)) {
        visit_cast_op(*cast);
        return {};
    }
    if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(&inst)) {
        visit_binary_op(*binary);
        return {};
    }
    if (llvm::isa<llvm::UnreachableInst>(&inst)) {
        out_.stop = EvalStop::Fault;
        out_.detail = "unreachable";
        return {};
    }
    // Anything else leaves its result unknown rather than stopping: it
    // may well be dead, and an unknown is a fact the caller can use.
    // Side effects cannot be discarded merely because the result is dead
    // (notably fences and atomic read/modify/write instructions).
    if (inst.mayHaveSideEffects()) {
        out_.memory_trace_complete = false;
        if (options_.capture_semantics)
            out_.semantic_gaps.push_back("unmodeled instruction effects: " + std::string(inst.getOpcodeName()));
    }
    if (!inst.getType()->isVoidTy()) set(&inst, std::nullopt);
    return {};
}

// ── public entry points ──

Result<EvalResult> evaluate(const llvm::Function &fn, const lift::StateLayout &layout,
                            ByteStore &memory, const EvalOptions &options) {
    return detail::evaluate_native_entry(fn, layout, memory, options, nullptr);
}

Result<EvalResult> detail::evaluate_native_entry(const llvm::Function &fn, const lift::StateLayout &layout,
                                                 ByteStore &memory, const EvalOptions &options,
                                                 const llvm::BasicBlock *entry) {
    if (fn.isDeclaration())
        return make_error(ErrorCode::InvalidArgument, "the region function has no body");
    if (fn.arg_size() != 2)
        return make_error(ErrorCode::InvalidArgument, "not a region function");
    if (options.fork_indexed_reads && !symbolic_evaluation_available())
        return make_error(ErrorCode::Unsupported, "indexed-read forks require bitwright");
    if (entry) {
        const auto &start = fn.getEntryBlock();
        const auto *branch = llvm::dyn_cast<llvm::BranchInst>(start.getTerminator());
        if (entry->getParent() != &fn || entry == &start || !entry->phis().empty() ||
            start.size() != 1 || !branch || !branch->isUnconditional())
            return make_error(ErrorCode::InvalidArgument, "invalid shared native entry");
    }
    Evaluator evaluator(fn, layout, memory, options, entry);
#if TAROO_HAS_BITWRIGHT
    try {
        return evaluator.run();
    } catch (const bw::Error &error) {
        return make_error(ErrorCode::Unsupported, std::format("symbolic evaluation: {}", error.what()));
    }
#else
    return evaluator.run();
#endif
}

} // namespace taroo::devirt
