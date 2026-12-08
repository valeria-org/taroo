// Symbolic bitwright expression construction, specialization, path-equality
// constraints, and IEEE 754 floating-point evaluation for taroo::devirt::Evaluator.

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


} // namespace taroo::devirt
