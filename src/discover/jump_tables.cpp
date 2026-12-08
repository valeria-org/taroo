// Jump-table resolution: which addresses can an indirect jump reach?
//
// The function is translated to LLVM IR with every indirect jump marked by a
// `__jump_site(site, target)` call, and optimized at O2. For each marker:
//   1. Slice: the target expression is followed backwards to its single
//      input (the leaf): a load of a State field (a register at entry) or a
//      phi. Anything else (a non-State load, an opaque call) gives up.
//   2. Candidates: values on the way from the leaf to the target whose
//      unsigned range is small, from the value itself (masks, extensions)
//      and the dominating branch conditions (the switch's range check).
//   3. Enumeration: candidates are tried smallest range first. For each
//      value of the candidate's range that the guards let through, the
//      target is evaluated concretely (Evaluator), reading table entries
//      from the image; the first candidate whose every result is executable
//      code resolves the site.
//   4. Classification: a table whose every entry is a relocated 64-bit
//      pointer is a table of functions (tail calls), otherwise a jump table
//      of this function's blocks.
// Two fallbacks follow: the opt-in, unsound table-extent scan, and the single
// constant target (GOT / IAT jumps).
//
// Debugging: TAROO_DUMP_JUMP_TABLES=1 prints the optimized module (or why
// translation failed); TAROO_TRACE_JUMPS prints each site's slice and
// extent-scan results. Both go to stderr.

#include "taroo/discover/jump_tables.hpp"

#include "taroo/lift/function.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/lift/optimize.hpp"
#include "taroo/lift/runtime.hpp"
#include "taroo/lift/state.hpp"

#include <llvm/Analysis/ConstantFolding.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/KnownBits.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

namespace taroo::discover {
namespace {

// Debug output switches, read from the environment once.
struct DebugFlags {
    bool dump = false;  // TAROO_DUMP_JUMP_TABLES (non-empty): print the optimized module
    bool trace = false; // TAROO_TRACE_JUMPS (set): print each site's slice and extent scan
};

const DebugFlags &debug_flags() {
    static const DebugFlags flags = [] {
        DebugFlags out;
        const char *dump = std::getenv("TAROO_DUMP_JUMP_TABLES");
        out.dump = dump != nullptr && *dump != '\0';
        out.trace = std::getenv("TAROO_TRACE_JUMPS") != nullptr;
        return out;
    }();
    return flags;
}

// A domain at most this large is enumerated value by value and filtered by
// the dominating guards even when it exceeds max_cases (a range check of an
// odd shape, e.g. `x == 124 || x - 10 <u 114`, on a 16-bit index).
constexpr std::uint64_t kMaxFilteredDomain = 1u << 16;
// Recursion limit for low_bits_equal's walk over two expressions.
constexpr int kMaxLowBitsDepth = 8;
// Recursion limit for boolean combinations of ICmpInst guards.
constexpr int kMaxConditionDepth = 8;
// Maximum number of predecessor paths expanded into a DNF guard clause list.
constexpr std::size_t kMaxGuardPredecessors = 8;
// Recursion limit for FastProgram's compilation of a condition.
constexpr int kMaxFastProgramDepth = 64;

// The run-time value of a relocated 64-bit pointer slot (a GOT entry, a
// pointer table in a PIE), if `slot` is one.
std::optional<std::uint64_t> relocated_pointer(const image::BinaryImage &image, std::uint64_t slot) {
    auto it = std::ranges::lower_bound(image.pointers(), slot, {}, &std::pair<std::uint64_t, std::uint64_t>::first);
    if (it == image.pointers().end() || it->first != slot) return std::nullopt;
    return it->second;
}

// A conditional branch's condition, with the outcome that leads on.
using Guard = std::pair<llvm::Value *, bool>;
// A conjunction of guards that all hold along one path to the jump site.
using GuardClause = std::vector<Guard>;

// The conditions of the conditional branches that dominate `block` through
// exactly one of their edges, nearest first, with the outcome on that edge.
GuardClause dominating_conditions(llvm::BasicBlock *block, llvm::DominatorTree &dt) {
    GuardClause out;
    for (llvm::DomTreeNode *node = dt.getNode(block); node != nullptr && node->getIDom() != nullptr;
         node = node->getIDom()) {
        llvm::BasicBlock *dom = node->getIDom()->getBlock();
        auto *branch = llvm::dyn_cast<llvm::BranchInst>(dom->getTerminator());
        if (branch == nullptr || !branch->isConditional()) continue;
        bool via_true = dt.dominates(llvm::BasicBlockEdge(dom, branch->getSuccessor(0)), block);
        bool via_false = dt.dominates(llvm::BasicBlockEdge(dom, branch->getSuccessor(1)), block);
        if (via_true != via_false) out.emplace_back(branch->getCondition(), via_true);
    }
    return out;
}

// Disjunction of reaching guard clauses for `block` (DNF): execution can reach
// `block` only if at least one clause holds. For a single-predecessor block
// (or a loop header / high-fan-in join) this is just `{dominating_conditions}`.
// For a small acyclic merge (like MSVC's `c == 'z' || c - 'a' < 5` dispatch),
// each reachable predecessor contributes its dominating guards plus its
// incoming branch edge condition.
std::vector<GuardClause> reaching_guard_clauses(llvm::BasicBlock *block, llvm::DominatorTree &dt) {
    GuardClause dom = dominating_conditions(block, dt);
    std::vector<llvm::BasicBlock *> preds;
    for (llvm::BasicBlock *pred : llvm::predecessors(block)) {
        if (!dt.isReachableFromEntry(pred)) continue;
        if (dt.dominates(block, pred)) return {std::move(dom)}; // back-edge / loop header
        preds.push_back(pred);
        if (preds.size() > kMaxGuardPredecessors) return {std::move(dom)};
    }
    if (preds.size() < 2) return {std::move(dom)};

    std::vector<GuardClause> clauses;
    clauses.reserve(preds.size());
    for (llvm::BasicBlock *pred : preds) {
        GuardClause clause = dominating_conditions(pred, dt);
        if (auto *br = llvm::dyn_cast<llvm::BranchInst>(pred->getTerminator());
            br != nullptr && br->isConditional() && br->getSuccessor(0) != br->getSuccessor(1)) {
            clause.emplace_back(br->getCondition(), br->getSuccessor(0) == block);
        }
        // If any reachable predecessor is completely unguarded, the disjunction
        // cannot be tighter than `dom`.
        if (clause.empty()) return {std::move(dom)};
        clauses.push_back(std::move(clause));
    }
    return clauses;
}

// The single input a jump target depends on: a load from the function's
// State argument (a register at entry), or a value the function computes
// that does not fold (a phi of several paths' indices, say).
struct Slice {
    llvm::Instruction *leaf = nullptr; // null: the target depends on no input
    bool ok = true;                    // false: some input is not a State field
};

// Whether `call` is the lifter's guest-memory read helper; `bits` receives
// its width.
bool is_guest_read(const llvm::CallInst *call, unsigned *bits) {
    auto access = lift::runtime::match_scalar_access(*call);
    if (!access || access->kind != lift::runtime::AccessKind::Read) return false;
    if (bits) *bits = access->scalar_bits;
    return true;
}

// Follows `v` backwards through side-effect-free computation and guest reads
// (table loads), recording its input in `slice`.
void collect(llvm::Value *v, llvm::Argument *state, Slice &slice, std::set<llvm::Value *> &seen) {
    if (!slice.ok || !seen.insert(v).second) return;
    if (llvm::isa<llvm::Constant>(v)) return;
    auto *inst = llvm::dyn_cast<llvm::Instruction>(v);
    if (inst == nullptr) {
        slice.ok = false;
        return;
    }
    if (auto *load = llvm::dyn_cast<llvm::LoadInst>(inst)) {
        // Only loads of State fields are inputs.
        if (load->getPointerOperand()->stripInBoundsConstantOffsets() != state) {
            slice.ok = false;
            return;
        }
        if (slice.leaf != nullptr && slice.leaf != load) {
            // Two loads of the same field are the same input.
            auto *other = llvm::dyn_cast<llvm::LoadInst>(slice.leaf);
            if (other == nullptr || other->getPointerOperand() != load->getPointerOperand()) slice.ok = false;
            return;
        }
        slice.leaf = load;
        return;
    }
    if (auto *call = llvm::dyn_cast<llvm::CallInst>(inst)) {
        if (is_guest_read(call, nullptr)) {
            collect(call->getArgOperand(1), state, slice, seen);
            return;
        }
        if (auto *intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(call)) {
            for (llvm::Value *arg : intrinsic->args()) collect(arg, state, slice, seen);
            return;
        }
        slice.ok = false;
        return;
    }
    if (inst->mayHaveSideEffects()) {
        slice.ok = false;
        return;
    }
    // A phi (an index merged from several paths) is the input itself: its
    // values are bounded where it is used, not followed through the merge.
    if (llvm::isa<llvm::PHINode>(inst)) {
        if (slice.leaf != nullptr && slice.leaf != inst) slice.ok = false;
        slice.leaf = inst;
        return;
    }
    for (llvm::Value *op : inst->operands()) collect(op, state, slice, seen);
}

// Concrete evaluation of the target expression with the leaf fixed: IR is
// constant-folded, guest reads come from the image (relocated pointer slots
// read as their relocated value), and every read is recorded.
class Evaluator {
public:
    Evaluator(const llvm::DataLayout &layout, const image::BinaryImage &image, llvm::Instruction *leaf)
        : layout_(layout), image_(image), leaf_(leaf) {}

    // `v` with the leaf (and every load of the leaf's field) set to
    // `leaf_value`; null when it does not fold to a constant.
    llvm::Constant *eval(llvm::Value *v, llvm::Constant *leaf_value) {
        memo_.clear();
        last_reads_.clear();
        leaf_value_ = leaf_value;
        return value(v);
    }

    // Evaluation with an intermediate value of the slice pinned instead of
    // the leaf; null when the result still depends on the leaf.
    llvm::Constant *eval_pinned(llvm::Value *v, llvm::Value *pinned, llvm::Constant *pinned_value) {
        memo_.clear();
        leaf_value_ = nullptr;
        memo_[pinned] = pinned_value;
        return value(v);
    }

    // Guest addresses read by all evaluations so far (with their widths).
    const std::set<std::pair<std::uint64_t, unsigned>> &reads() const { return reads_; }
    // Guest addresses read since the most recent eval() began (eval_pinned()
    // calls after it add to the set).
    const std::set<std::pair<std::uint64_t, unsigned>> &last_reads() const { return last_reads_; }

private:
    llvm::Constant *value(llvm::Value *v) {
        if (auto *c = llvm::dyn_cast<llvm::Constant>(v)) return c;
        if (auto it = memo_.find(v); it != memo_.end()) return it->second;
        llvm::Constant *result = compute(v);
        memo_[v] = result;
        return result;
    }

    llvm::Constant *compute(llvm::Value *v) {
        if (v == leaf_) return leaf_value_;
        auto *inst = llvm::dyn_cast<llvm::Instruction>(v);
        if (inst == nullptr) return nullptr;
        if (auto *load = llvm::dyn_cast<llvm::LoadInst>(inst))
            if (auto *leaf = llvm::dyn_cast_or_null<llvm::LoadInst>(leaf_);
                leaf && load->getPointerOperand() == leaf->getPointerOperand())
                return leaf_value_;
        if (auto *call = llvm::dyn_cast<llvm::CallInst>(inst)) {
            unsigned bits = 0;
            if (is_guest_read(call, &bits)) {
                auto *address = llvm::dyn_cast_or_null<llvm::ConstantInt>(value(call->getArgOperand(1)));
                if (address == nullptr) return nullptr;
                std::uint64_t raw = 0;
                std::uint8_t buffer[8] = {};
                std::uint64_t at = address->getZExtValue();
                if (!image_.read(at, {buffer, bits / 8})) return nullptr;
                reads_.emplace(at, bits);
                last_reads_.emplace(at, bits);
                std::memcpy(&raw, buffer, bits / 8);
                // A relocated pointer slot (GOT entry, pointer table in a PIE)
                // holds its relocated value at run time, not the file's bytes.
                if (bits == 64)
                    if (auto relocated = relocated_pointer(image_, at)) raw = *relocated;
                return llvm::ConstantInt::get(call->getType(), raw);
            }
            if (llvm::Function *fn = call->getCalledFunction()) {
                std::vector<llvm::Constant *> args;
                for (llvm::Value *arg : call->args()) {
                    llvm::Constant *c = value(arg);
                    if (c == nullptr) return nullptr;
                    args.push_back(c);
                }
                return llvm::ConstantFoldCall(call, fn, args);
            }
            return nullptr;
        }
        if (auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(inst)) return value(freeze->getOperand(0));
        std::vector<llvm::Constant *> ops;
        for (llvm::Value *op : inst->operands()) {
            llvm::Constant *c = value(op);
            if (c == nullptr) return nullptr;
            ops.push_back(c);
        }
        if (auto *cmp = llvm::dyn_cast<llvm::CmpInst>(inst))
            return llvm::ConstantFoldCompareInstOperands(cmp->getPredicate(), ops[0], ops[1], layout_);
        return llvm::ConstantFoldInstOperands(inst, ops, layout_);
    }

    const llvm::DataLayout &layout_;
    const image::BinaryImage &image_;
    llvm::Instruction *leaf_;
    llvm::Constant *leaf_value_ = nullptr;
    std::unordered_map<llvm::Value *, llvm::Constant *> memo_;
    std::set<std::pair<std::uint64_t, unsigned>> reads_;
    std::set<std::pair<std::uint64_t, unsigned>> last_reads_;
};

// Sound over-approximation of which bits of `leaf` can affect `root`. Used to
// verify that an unpinned low-bits candidate preserves every bit of `leaf`
// that the jump target actually reads (so setting `leaf = b` never drops
// higher or lower bits that the target depends on, such as `and x, ~15` on a
// power-of-2 range check or `and x, 1` on a parity guard).
llvm::APInt demanded_leaf_bits(llvm::Value *root, llvm::Instruction *leaf) {
    const unsigned leaf_bits = leaf->getType()->getIntegerBitWidth();
    auto *leaf_load = llvm::dyn_cast<llvm::LoadInst>(leaf);
    llvm::APInt result(leaf_bits, 0);
    std::map<llvm::Value *, llvm::APInt> visited;
    std::vector<std::pair<llvm::Value *, llvm::APInt>> work;
    if (root->getType()->isIntegerTy())
        work.emplace_back(root, llvm::APInt::getAllOnes(root->getType()->getIntegerBitWidth()));

    auto push = [&](llvm::Value *v, const llvm::APInt &mask) {
        if (!v->getType()->isIntegerTy() || mask.isZero()) return;
        const unsigned bits = v->getType()->getIntegerBitWidth();
        llvm::APInt m = mask.zextOrTrunc(bits);
        auto it = visited.find(v);
        if (it != visited.end()) {
            if (m.isSubsetOf(it->second)) return;
            it->second |= m;
            work.emplace_back(v, it->second);
            return;
        }
        visited.emplace(v, m);
        work.emplace_back(v, std::move(m));
    };

    while (!work.empty()) {
        auto [v, mask] = std::move(work.back());
        work.pop_back();
        if (v == leaf) {
            result |= mask.zextOrTrunc(leaf_bits);
            continue;
        }
        auto *inst = llvm::dyn_cast<llvm::Instruction>(v);
        if (inst == nullptr) continue;
        if (auto *load = llvm::dyn_cast<llvm::LoadInst>(inst)) {
            if (leaf_load != nullptr && load->getPointerOperand() == leaf_load->getPointerOperand())
                result |= mask.zextOrTrunc(leaf_bits);
            continue;
        }
        if (auto *trunc = llvm::dyn_cast<llvm::TruncInst>(inst)) {
            push(trunc->getOperand(0), mask.zext(trunc->getOperand(0)->getType()->getIntegerBitWidth()));
            continue;
        }
        if (auto *zext = llvm::dyn_cast<llvm::ZExtInst>(inst)) {
            push(zext->getOperand(0), mask.trunc(zext->getOperand(0)->getType()->getIntegerBitWidth()));
            continue;
        }
        if (auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
            const unsigned bits = mask.getBitWidth();
            auto *c1 = llvm::dyn_cast<llvm::ConstantInt>(bin->getOperand(1));
            switch (bin->getOpcode()) {
            case llvm::Instruction::And:
                if (c1 != nullptr) {
                    push(bin->getOperand(0), mask & c1->getValue());
                    continue;
                }
                break;
            case llvm::Instruction::Or:
                if (c1 != nullptr) {
                    push(bin->getOperand(0), mask & ~c1->getValue());
                    continue;
                }
                break;
            case llvm::Instruction::Xor:
                push(bin->getOperand(0), mask);
                push(bin->getOperand(1), mask);
                continue;
            case llvm::Instruction::Shl:
                if (c1 != nullptr && c1->getValue().ult(bits)) {
                    push(bin->getOperand(0), mask.lshr(c1->getValue()));
                    continue;
                }
                break;
            case llvm::Instruction::LShr:
                if (c1 != nullptr && c1->getValue().ult(bits)) {
                    push(bin->getOperand(0), mask.shl(c1->getValue()));
                    continue;
                }
                break;
            case llvm::Instruction::Add:
            case llvm::Instruction::Sub:
            case llvm::Instruction::Mul: {
                // Bit k of add/sub/mul depends only on bits 0..k of each operand.
                const unsigned active = bits - mask.countl_zero();
                const llvm::APInt low = llvm::APInt::getLowBitsSet(bits, active);
                push(bin->getOperand(0), low);
                push(bin->getOperand(1), low);
                continue;
            }
            default: break;
            }
        }
        // Conservative fallback for casts, guest reads, intrinsics, etc.:
        // demand every bit of every integer operand.
        for (llvm::Value *op : inst->operands())
            if (op->getType()->isIntegerTy())
                push(op, llvm::APInt::getAllOnes(op->getType()->getIntegerBitWidth()));
    }
    return result;
}

// The leaf, and the values derived from it by operations that keep a
// contiguous prefix of its low bits (trunc, zext, and-with-low-bit-mask),
// filtered to those whose retained bits cover every bit of `leaf` demanded by
// `target`. Setting `leaf = b` for each `b` in such a value's range is sound:
// no target-relevant bit of `leaf` is silently fixed to zero.
std::vector<llvm::Value *> low_bits_values(llvm::Instruction *leaf, llvm::Value *target) {
    if (!leaf->getType()->isIntegerTy()) return {leaf};
    const unsigned leaf_bits = leaf->getType()->getIntegerBitWidth();
    const llvm::APInt needed = demanded_leaf_bits(target, leaf);

    struct Entry {
        llvm::Value *value;
        llvm::APInt retained; // bits of `leaf` preserved verbatim in `value`
    };
    std::vector<Entry> all{{leaf, llvm::APInt::getAllOnes(leaf_bits)}};
    std::set<llvm::Value *> seen{leaf};
    for (std::size_t i = 0; i < all.size(); ++i) {
        const llvm::APInt parent_mask = all[i].retained;
        for (llvm::User *user : all[i].value->users()) {
            auto *inst = llvm::dyn_cast<llvm::Instruction>(user);
            if (inst == nullptr || !inst->getType()->isIntegerTy() || !seen.insert(inst).second) continue;
            llvm::APInt next_mask(leaf_bits, 0);
            if (llvm::isa<llvm::TruncInst>(inst)) {
                const unsigned k = inst->getType()->getIntegerBitWidth();
                next_mask = parent_mask & llvm::APInt::getLowBitsSet(leaf_bits, std::min(k, leaf_bits));
            } else if (llvm::isa<llvm::ZExtInst>(inst)) {
                next_mask = parent_mask;
            } else if (inst->getOpcode() == llvm::Instruction::And) {
                auto *c = llvm::dyn_cast<llvm::ConstantInt>(inst->getOperand(1));
                if (c == nullptr || !c->getValue().isMask()) continue;
                next_mask = parent_mask & c->getValue().zextOrTrunc(leaf_bits);
            } else {
                continue;
            }
            all.push_back({inst, std::move(next_mask)});
        }
    }
    std::vector<llvm::Value *> out;
    for (const Entry &entry : all)
        if (needed.isSubsetOf(entry.retained)) out.push_back(entry.value);
    return out;
}

// Whether the low bits of `wide` are `narrow` (narrow's width): the same
// computation on the low bits — a truncation of it, or the same add / sub /
// and / or / xor / mul / shl with truncated constants. (InstCombine keeps a
// 32-bit `lea eax, [rcx-2]` compared as `trunc(x) - 2 <u 18` apart from the
// zero-extended index `(x - 2) & 0xffffffff` it feeds the table.)
bool low_bits_equal(const llvm::Value *wide, const llvm::Value *narrow, int depth = 0) {
    if (depth > kMaxLowBitsDepth) return false;
    unsigned bits = narrow->getType()->getIntegerBitWidth();
    if (const auto *trunc = llvm::dyn_cast<llvm::TruncInst>(narrow)) {
        const llvm::Value *source = trunc->getOperand(0);
        if (source == wide) return true;
        // trunc(zext / sext(y)) is y's low bits when y is no narrower.
        if (const auto *ext = llvm::dyn_cast<llvm::CastInst>(wide);
            ext && (llvm::isa<llvm::ZExtInst>(ext) || llvm::isa<llvm::SExtInst>(ext)) && ext->getOperand(0) == source)
            return true;
    }
    if (const auto *ext = llvm::dyn_cast<llvm::CastInst>(wide);
        ext && (llvm::isa<llvm::ZExtInst>(ext) || llvm::isa<llvm::SExtInst>(ext)) && ext->getOperand(0) == narrow)
        return true;
    const auto *a = llvm::dyn_cast<llvm::BinaryOperator>(wide);
    const auto *b = llvm::dyn_cast<llvm::BinaryOperator>(narrow);
    if (a == nullptr || b == nullptr || a->getOpcode() != b->getOpcode()) return false;
    switch (a->getOpcode()) {
    case llvm::Instruction::Add:
    case llvm::Instruction::Sub:
    case llvm::Instruction::And:
    case llvm::Instruction::Or:
    case llvm::Instruction::Xor:
    case llvm::Instruction::Mul:
    case llvm::Instruction::Shl: break;
    default: return false;
    }
    auto same = [&](const llvm::Value *x, const llvm::Value *y) {
        const auto *cx = llvm::dyn_cast<llvm::ConstantInt>(x);
        const auto *cy = llvm::dyn_cast<llvm::ConstantInt>(y);
        if (cx != nullptr || cy != nullptr)
            return cx != nullptr && cy != nullptr && cx->getValue().trunc(bits) == cy->getValue();
        return low_bits_equal(x, y, depth + 1);
    };
    // A shift amount is not a low-bits operand: it must be the same value.
    if (a->getOpcode() == llvm::Instruction::Shl) {
        const auto *sa = llvm::dyn_cast<llvm::ConstantInt>(a->getOperand(1));
        const auto *sb = llvm::dyn_cast<llvm::ConstantInt>(b->getOperand(1));
        return sa && sb && sa->getZExtValue() == sb->getZExtValue() && same(a->getOperand(0), b->getOperand(0));
    }
    return same(a->getOperand(0), b->getOperand(0)) && same(a->getOperand(1), b->getOperand(1));
}

// Whether `value` is the zero extension of the narrower `narrow`.
bool zext_of(const llvm::Value *value, const llvm::Value *narrow) {
    if (!narrow->getType()->isIntegerTy() || !value->getType()->isIntegerTy()) return false;
    unsigned bits = narrow->getType()->getIntegerBitWidth();
    if (bits >= value->getType()->getIntegerBitWidth()) return false;
    if (const auto *zext = llvm::dyn_cast<llvm::ZExtInst>(value)) return zext->getOperand(0) == narrow;
    const auto *mask = llvm::dyn_cast<llvm::BinaryOperator>(value);
    if (mask == nullptr || mask->getOpcode() != llvm::Instruction::And) return false;
    const auto *m = llvm::dyn_cast<llvm::ConstantInt>(mask->getOperand(1));
    return m != nullptr && m->getValue().isMask(bits) && low_bits_equal(mask->getOperand(0), narrow);
}

// Sound over-approximation of `value`'s unsigned range given `cmp == holds`.
llvm::ConstantRange icmp_range(const llvm::ICmpInst *cmp, bool holds, llvm::Value *value) {
    const unsigned bits = value->getType()->getIntegerBitWidth();
    llvm::CmpInst::Predicate pred = holds ? cmp->getPredicate() : cmp->getInversePredicate();
    llvm::Value *lhs = cmp->getOperand(0);
    llvm::Value *rhs = cmp->getOperand(1);
    if (lhs != value && rhs == value) {
        std::swap(lhs, rhs);
        pred = llvm::CmpInst::getSwappedPredicate(pred);
    }
    const auto *constant = llvm::dyn_cast<llvm::ConstantInt>(rhs);
    if (constant == nullptr) return llvm::ConstantRange::getFull(bits);
    if (lhs == value)
        return llvm::ConstantRange::makeAllowedICmpRegion(pred, llvm::ConstantRange(constant->getValue()));
    // A check on a narrower value this one zero-extends (unsigned and equality
    // comparisons carry over identically in the wider bitwidth).
    if ((llvm::ICmpInst::isUnsigned(pred) || llvm::ICmpInst::isEquality(pred)) && zext_of(value, lhs))
        return llvm::ConstantRange::makeAllowedICmpRegion(
            pred, llvm::ConstantRange(constant->getValue().zext(bits)));
    return llvm::ConstantRange::getFull(bits);
}

// Sound over-approximation of `value`'s unsigned range given `condition == holds`:
// handles ICmpInst and boolean combinations (`and`, `or`, `xor` on i1 — e.g.
// AArch64 `cmp + b.hi`, which InstCombine leaves as `xor (icmp eq x, N),
// (icmp ugt x, N-1)` when Z and C flags stay live).
llvm::ConstantRange condition_range(llvm::Value *condition, bool holds, llvm::Value *value, int depth = 0) {
    const unsigned bits = value->getType()->getIntegerBitWidth();
    if (depth > kMaxConditionDepth) return llvm::ConstantRange::getFull(bits);
    if (const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(condition)) return icmp_range(cmp, holds, value);
    const auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(condition);
    if (bin == nullptr || !bin->getType()->isIntegerTy(1)) return llvm::ConstantRange::getFull(bits);
    llvm::Value *a = bin->getOperand(0);
    llvm::Value *b = bin->getOperand(1);
    switch (bin->getOpcode()) {
    case llvm::Instruction::And:
        if (holds)
            return condition_range(a, true, value, depth + 1)
                .intersectWith(condition_range(b, true, value, depth + 1));
        return condition_range(a, false, value, depth + 1)
            .unionWith(condition_range(b, false, value, depth + 1));
    case llvm::Instruction::Or:
        if (holds)
            return condition_range(a, true, value, depth + 1)
                .unionWith(condition_range(b, true, value, depth + 1));
        return condition_range(a, false, value, depth + 1)
            .intersectWith(condition_range(b, false, value, depth + 1));
    case llvm::Instruction::Xor: {
        if (const auto *cb = llvm::dyn_cast<llvm::ConstantInt>(b))
            return condition_range(a, cb->isOne() ? !holds : holds, value, depth + 1);
        if (const auto *ca = llvm::dyn_cast<llvm::ConstantInt>(a))
            return condition_range(b, ca->isOne() ? !holds : holds, value, depth + 1);
        const llvm::ConstantRange a_t = condition_range(a, true, value, depth + 1);
        const llvm::ConstantRange a_f = condition_range(a, false, value, depth + 1);
        const llvm::ConstantRange b_t = condition_range(b, true, value, depth + 1);
        const llvm::ConstantRange b_f = condition_range(b, false, value, depth + 1);
        if (holds) return a_t.intersectWith(b_f).unionWith(a_f.intersectWith(b_t));
        return a_t.intersectWith(b_t).unionWith(a_f.intersectWith(b_f));
    }
    default: return llvm::ConstantRange::getFull(bits);
    }
}

// The unsigned range of `value` where at least one clause of `clauses` holds:
// what the value itself implies (masks, extensions) intersected with each
// clause's guards, then unioned across all reaching clauses.
llvm::ConstantRange bound(llvm::Value *value, const std::vector<GuardClause> &clauses) {
    const llvm::ConstantRange base = llvm::computeConstantRange(value, /*ForSigned=*/false);
    if (clauses.empty()) return base;
    llvm::ConstantRange combined = llvm::ConstantRange::getEmpty(value->getType()->getIntegerBitWidth());
    for (const GuardClause &clause : clauses) {
        llvm::ConstantRange range = base;
        for (const auto &[condition, holds] : clause)
            range = range.intersectWith(condition_range(condition, holds, value));
        combined = combined.unionWith(range);
    }
    return combined;
}

// Conditions compiled once to straight-line APInt operations over one input
// (a pinned value, or the slice's leaf), to filter a large domain fast: only
// pure integer operations (anything else and compile() fails).
class FastProgram {
public:
    bool compile(const std::vector<llvm::Value *> &roots, llvm::Value *input) {
        input_ = input;
        for (llvm::Value *root : roots) {
            auto at = slot(root, 0);
            if (!at) return false;
            roots_.push_back(*at);
        }
        return true;
    }

    // The roots' values with the input `x` (nullopt where not defined, e.g.
    // a shift by the width or more).
    std::vector<std::optional<llvm::APInt>> run(const llvm::APInt &x) {
        values_.assign(ops_.size(), llvm::APInt());
        valid_.assign(ops_.size(), false);
        for (std::size_t i = 0; i < ops_.size(); ++i) {
            const Op &op = ops_[i];
            auto arg = [&](int k) -> const llvm::APInt & { return values_[k]; };
            bool ok = (op.a < 0 || valid_[op.a]) && (op.b < 0 || valid_[op.b]) && (op.c < 0 || valid_[op.c]);
            if (!ok) continue;
            llvm::APInt v;
            switch (op.kind) {
            case Op::Input: v = x.zextOrTrunc(op.bits); break;
            case Op::Const: v = op.constant; break;
            case Op::Trunc: v = arg(op.a).trunc(op.bits); break;
            case Op::ZExt: v = arg(op.a).zext(op.bits); break;
            case Op::SExt: v = arg(op.a).sext(op.bits); break;
            case Op::Copy: v = arg(op.a); break;
            case Op::Select: v = arg(op.a).isOne() ? arg(op.b) : arg(op.c); break;
            case Op::Compare: v = llvm::APInt(1, llvm::ICmpInst::compare(arg(op.a), arg(op.b), op.predicate)); break;
            case Op::Binary: {
                const llvm::APInt &a = arg(op.a), &b = arg(op.b);
                switch (op.opcode) {
                case llvm::Instruction::Add: v = a + b; break;
                case llvm::Instruction::Sub: v = a - b; break;
                case llvm::Instruction::Mul: v = a * b; break;
                case llvm::Instruction::And: v = a & b; break;
                case llvm::Instruction::Or: v = a | b; break;
                case llvm::Instruction::Xor: v = a ^ b; break;
                case llvm::Instruction::Shl:
                case llvm::Instruction::LShr:
                case llvm::Instruction::AShr:
                    if (b.uge(a.getBitWidth())) continue;
                    v = op.opcode == llvm::Instruction::Shl    ? a.shl(b)
                        : op.opcode == llvm::Instruction::LShr ? a.lshr(b)
                                                               : a.ashr(b);
                    break;
                case llvm::Instruction::UDiv:
                case llvm::Instruction::URem:
                    if (b.isZero()) continue;
                    v = op.opcode == llvm::Instruction::UDiv ? a.udiv(b) : a.urem(b);
                    break;
                default: continue;
                }
                break;
            }
            }
            values_[i] = std::move(v);
            valid_[i] = true;
        }
        std::vector<std::optional<llvm::APInt>> out;
        for (int root : roots_) out.push_back(valid_[root] ? std::optional(values_[root]) : std::nullopt);
        return out;
    }

private:
    struct Op {
        enum Kind { Input, Const, Trunc, ZExt, SExt, Copy, Select, Compare, Binary } kind = Const;
        unsigned opcode = 0;
        llvm::CmpInst::Predicate predicate = llvm::CmpInst::ICMP_EQ;
        int a = -1, b = -1, c = -1;
        unsigned bits = 0;
        llvm::APInt constant;
    };

    std::optional<int> slot(llvm::Value *v, int depth) {
        if (auto it = index_.find(v); it != index_.end()) return it->second;
        if (depth > kMaxFastProgramDepth || !v->getType()->isIntegerTy()) return std::nullopt;
        Op op;
        op.bits = v->getType()->getIntegerBitWidth();
        auto operand = [&](llvm::Value *in, int &into) {
            auto at = slot(in, depth + 1);
            if (at) into = *at;
            return at.has_value();
        };
        auto *input_load = llvm::dyn_cast<llvm::LoadInst>(input_);
        auto *load = llvm::dyn_cast<llvm::LoadInst>(v);
        if (v == input_ || (load && input_load && load->getPointerOperand() == input_load->getPointerOperand())) {
            op.kind = Op::Input;
        } else if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(v)) {
            op.constant = c->getValue();
        } else if (auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
            op.kind = Op::Binary;
            op.opcode = binary->getOpcode();
            if (!operand(binary->getOperand(0), op.a) || !operand(binary->getOperand(1), op.b)) return std::nullopt;
        } else if (auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(v)) {
            op.kind = Op::Compare;
            op.predicate = cmp->getPredicate();
            if (!operand(cmp->getOperand(0), op.a) || !operand(cmp->getOperand(1), op.b)) return std::nullopt;
        } else if (auto *select = llvm::dyn_cast<llvm::SelectInst>(v)) {
            op.kind = Op::Select;
            if (!operand(select->getCondition(), op.a) || !operand(select->getTrueValue(), op.b) ||
                !operand(select->getFalseValue(), op.c))
                return std::nullopt;
        } else if (auto *cast = llvm::dyn_cast<llvm::CastInst>(v)) {
            switch (cast->getOpcode()) {
            case llvm::Instruction::Trunc: op.kind = Op::Trunc; break;
            case llvm::Instruction::ZExt: op.kind = Op::ZExt; break;
            case llvm::Instruction::SExt: op.kind = Op::SExt; break;
            default: return std::nullopt;
            }
            if (!operand(cast->getOperand(0), op.a)) return std::nullopt;
        } else if (auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(v)) {
            op.kind = Op::Copy;
            if (!operand(freeze->getOperand(0), op.a)) return std::nullopt;
        } else {
            return std::nullopt;
        }
        ops_.push_back(std::move(op));
        int at = static_cast<int>(ops_.size()) - 1;
        index_[v] = at;
        return at;
    }

    llvm::Value *input_ = nullptr;
    std::vector<Op> ops_;
    std::map<llvm::Value *, int> index_;
    std::vector<int> roots_;
    std::vector<llvm::APInt> values_;
    std::vector<bool> valid_;
};

// Whether every guest read `evaluator` made is of a relocated 64-bit pointer:
// the entries of a table of code pointers (function-pointer table, GOT / PLT
// slot), whose targets are other functions, not blocks of this one.
bool reads_only_code_pointers(const Evaluator &evaluator, const image::BinaryImage &image) {
    if (evaluator.reads().empty()) return false;
    for (const auto &[address, bits] : evaluator.reads())
        if (bits != 64 || !relocated_pointer(image, address)) return false;
    return true;
}

// The targets of one resolved site, and whether they came from a table of
// code pointers (tail calls) rather than a jump table.
struct Resolution {
    std::vector<std::uint64_t> targets;
    bool pointer_table = false;
};

void record(ResolvedJumps &result, std::uint64_t site, Resolution resolution) {
    (resolution.pointer_table ? result.tail_calls : result.tables)[site] = std::move(resolution.targets);
}

// What resolving one jump works with.
struct Site {
    std::uint64_t address = 0;               // the jump instruction
    llvm::Value *target = nullptr;           // the target expression
    Slice slice;                             // the target's input
    std::vector<GuardClause> guard_clauses;  // DNF of reaching branch conditions
};

// A value whose small range bounds the jump's index.
struct Candidate {
    llvm::Value *value;
    // false: enumerated by assigning the leaf (a low_bits_values() value);
    // true: pinned itself in the evaluation (any other value of the target).
    bool pinned;
    llvm::ConstantRange range;
};

// The bounded values to enumerate, smallest range first. Candidates come
// only from a State-field input: values derived from it that keep its low
// bits (evaluated by fixing the input), and any bounded value inside the
// target (evaluated with that value pinned, e.g. an index InstCombine turned
// into `and (shl x, 2), 4`). Without an input the target is a constant
// expression or an opaque memory-indexed table (left to the extent scan and
// the constant fallback).
std::vector<Candidate> gather_candidates(const Site &site, const JumpTableOptions &options) {
    std::vector<Candidate> candidates;
    const Slice &slice = site.slice;
    if (slice.leaf == nullptr) return candidates;
    auto consider = [&](llvm::Value *value, bool pinned) {
        if (!value->getType()->isIntegerTy() || value->getType()->getIntegerBitWidth() > 64) return;
        llvm::ConstantRange range = bound(value, site.guard_clauses);
        if (range.isFullSet() || range.isEmptySet() || range.isWrappedSet()) return;
        std::uint64_t size = (range.getUpper() - range.getLower()).getLimitedValue();
        const bool has_guards = std::ranges::any_of(site.guard_clauses, [](const GuardClause &c) { return !c.empty(); });
        if (size > options.max_cases && (!has_guards || size > kMaxFilteredDomain)) return;
        candidates.push_back({value, pinned, range});
    };

    // The values the target is computed from, in walk order.
    std::vector<llvm::Instruction *> operands;
    std::set<llvm::Value *> visited;
    std::vector<llvm::Value *> work{site.target};
    while (!work.empty()) {
        llvm::Value *v = work.back();
        work.pop_back();
        auto *inst = llvm::dyn_cast<llvm::Instruction>(v);
        if (inst == nullptr || !visited.insert(inst).second || inst == slice.leaf) continue;
        if (inst != site.target) operands.push_back(inst);
        for (llvm::Value *op : inst->operands()) work.push_back(op);
    }
    // Every bounded value derived from the leaf is a candidate, including
    // ones the target is not computed from: the guard that bounds a switch
    // index is often checked on a sibling of it (a re-extended or re-masked
    // copy), so requiring a data dependency loses ordinary switches. A wrong
    // candidate is rejected when one of its targets is not valid code.
    for (llvm::Value *value : low_bits_values(slice.leaf, site.target)) consider(value, false);
    for (llvm::Instruction *inst : operands) consider(inst, true);

    std::ranges::stable_sort(candidates, [](const Candidate &a, const Candidate &b) {
        return (a.range.getUpper() - a.range.getLower()).ult(b.range.getUpper() - b.range.getLower());
    });
    return candidates;
}

// The values of the candidate's range its known bits allow (`and x, 4` is 0
// or 4).
std::vector<llvm::APInt> small_domain(const Candidate &candidate, const llvm::KnownBits &known) {
    std::vector<llvm::APInt> out;
    for (llvm::APInt b = candidate.range.getLower(); b != candidate.range.getUpper(); ++b)
        if ((b & known.Zero) == 0 && (~b & known.One) == 0) out.push_back(b);
    return out;
}

// A domain past max_cases: the values its known bits allow that at least one
// deciding guard clause, compiled once to a FastProgram over `input` and run
// per value, lets through. Nullopt when the guards do not compile or more than
// max_cases values pass.
std::optional<std::vector<llvm::APInt>> filtered_domain(const Candidate &candidate, const llvm::KnownBits &known,
                                                        const std::vector<GuardClause> &deciding_clauses,
                                                        llvm::Value *input, unsigned leaf_bits,
                                                        std::uint64_t max_cases) {
    FastProgram program;
    std::vector<llvm::Value *> conditions;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    spans.reserve(deciding_clauses.size());
    for (const GuardClause &clause : deciding_clauses) {
        const std::size_t start = conditions.size();
        for (const auto &guard : clause) conditions.push_back(guard.first);
        spans.emplace_back(start, conditions.size());
    }
    if (!program.compile(conditions, input)) return std::nullopt;
    std::vector<llvm::APInt> out;
    for (llvm::APInt b = candidate.range.getLower(); b != candidate.range.getUpper(); ++b) {
        if ((b & known.Zero) != 0 || (~b & known.One) != 0) continue;
        auto values = program.run(candidate.pinned ? b : b.zextOrTrunc(leaf_bits));
        bool reaches = false;
        for (std::size_t ci = 0; ci < deciding_clauses.size() && !reaches; ++ci) {
            const auto [start, end] = spans[ci];
            bool clause_ok = true;
            for (std::size_t k = start; k < end && clause_ok; ++k)
                if (values[k] && values[k]->isOne() != deciding_clauses[ci][k - start].second) clause_ok = false;
            if (clause_ok) reaches = true;
        }
        if (reaches) out.push_back(b);
        if (out.size() > max_cases) return std::nullopt;
    }
    return out;
}

// Enumerates the candidate's values that reach the jump and evaluates the
// target for each. Resolved only when every value gives executable code.
std::optional<Resolution> try_candidate(const Site &site, const Candidate &candidate,
                                        const llvm::DataLayout &layout, const image::BinaryImage &image,
                                        const JumpTableOptions &options) {
    const Slice &slice = site.slice;
    Evaluator evaluator(layout, image, slice.leaf);
    // Unpinned candidates (the only users of leaf_bits) exist only for an
    // integer leaf: low_bits_values follows trunc / and / zext.
    unsigned leaf_bits = slice.leaf != nullptr && slice.leaf->getType()->isIntegerTy()
                             ? slice.leaf->getType()->getIntegerBitWidth()
                             : 0;
    auto evaluate_at = [&](llvm::Value *v, const llvm::APInt &b) -> llvm::Constant * {
        if (candidate.pinned)
            return evaluator.eval_pinned(v, candidate.value, llvm::ConstantInt::get(candidate.value->getType(), b));
        // A leaf value that makes the bounded value `b`: the low bits.
        return evaluator.eval(v, llvm::ConstantInt::get(slice.leaf->getType(), b.zextOrTrunc(leaf_bits)));
    };

    // For each reaching clause, keep the guards this candidate decides. A
    // domain past max_cases is only worth filtering if every clause has at
    // least one deciding guard (an unconstrained clause lets everything pass).
    std::vector<GuardClause> deciding_clauses;
    deciding_clauses.reserve(site.guard_clauses.size());
    bool all_clauses_decided = !site.guard_clauses.empty();
    for (const GuardClause &clause : site.guard_clauses) {
        GuardClause decided;
        for (const Guard &guard : clause)
            if (llvm::isa_and_nonnull<llvm::ConstantInt>(evaluate_at(guard.first, candidate.range.getLower())))
                decided.push_back(guard);
        if (decided.empty()) all_clauses_decided = false;
        deciding_clauses.push_back(std::move(decided));
    }
    const bool large = (candidate.range.getUpper() - candidate.range.getLower()).ugt(options.max_cases);
    if (!all_clauses_decided && large) return std::nullopt;

    llvm::KnownBits known = llvm::computeKnownBits(candidate.value, layout);
    std::vector<llvm::APInt> domain;
    if (large) {
        llvm::Value *input = candidate.pinned ? candidate.value : static_cast<llvm::Value *>(slice.leaf);
        auto filtered = filtered_domain(candidate, known, deciding_clauses, input, leaf_bits, options.max_cases);
        if (!filtered) return std::nullopt;
        domain = std::move(*filtered);
    } else {
        domain = small_domain(candidate, known);
    }

    std::set<std::uint64_t> targets;
    std::uint64_t feasible = 0;
    for (const llvm::APInt &b : domain) {
        // A value reaches the jump if at least one reaching clause is not
        // ruled out by its decided guards.
        bool reaches = deciding_clauses.empty();
        for (const GuardClause &clause : deciding_clauses) {
            bool clause_ok = true;
            for (const auto &[condition, holds] : clause)
                if (auto *c = llvm::dyn_cast_or_null<llvm::ConstantInt>(evaluate_at(condition, b));
                    c != nullptr && c->isOne() != holds) {
                    clause_ok = false;
                    break;
                }
            if (clause_ok) {
                reaches = true;
                break;
            }
        }
        if (!reaches) continue;
        if (++feasible > options.max_cases) return std::nullopt;
        auto *out = llvm::dyn_cast_or_null<llvm::ConstantInt>(evaluate_at(site.target, b));
        if (out == nullptr || !image.is_executable(out->getZExtValue())) return std::nullopt;
        targets.insert(out->getZExtValue());
    }
    if (targets.empty()) return std::nullopt;
    return Resolution{{targets.begin(), targets.end()}, reads_only_code_pointers(evaluator, image)};
}

// The table load of a jump target, with its width: a guest read whose
// address is not constant (an indexed table access). Its presence means a
// genuine memory-indexed table, not a constant / GOT jump.
std::pair<llvm::CallInst *, unsigned> find_table_read(llvm::Value *target) {
    std::vector<llvm::Value *> work{target};
    std::set<llvm::Value *> visited;
    while (!work.empty()) {
        llvm::Value *v = work.back();
        work.pop_back();
        auto *inst = llvm::dyn_cast<llvm::Instruction>(v);
        if (inst == nullptr || !visited.insert(inst).second) continue;
        unsigned bits = 0;
        if (auto *c = llvm::dyn_cast<llvm::CallInst>(inst);
            c && is_guest_read(c, &bits) && !llvm::isa<llvm::ConstantInt>(c->getArgOperand(1)))
            return {c, bits};
        for (llvm::Value *op : inst->operands()) work.push_back(op);
    }
    return {nullptr, 0};
}

// Table-extent scan. Bounding the index statically covers only what is
// known where the jump is (a flattening dispatcher's index is an opaque loop
// variable; its known bits may reach only the first few states). Instead read
// the table memory directly: from the table load's base address, read
// consecutive slots, computing the target from each entry, until one is not
// valid code. The table's extent is where its entries stop being code. Only
// used when the bounded methods left the site unresolved, so a normal switch,
// already resolved to its exact case set, is never over-extended into an
// adjacent table of code addresses. Unsound (it assumes the index stays
// within the table), hence opt-in.
std::optional<Resolution> extent_scan(const Site &site, llvm::CallInst *table_read, unsigned width,
                                      const llvm::DataLayout &layout, const image::BinaryImage &image,
                                      const JumpTableOptions &options) {
    Evaluator evaluator(layout, image, site.slice.leaf);
    llvm::Value *addr = table_read->getArgOperand(1);
    // The table base: the address at index 0 (the leaf and any opaque input
    // read as 0 / their file bytes). Evaluating the whole target first also
    // records its reads for the classification below.
    llvm::Constant *zero = site.slice.leaf ? llvm::Constant::getNullValue(site.slice.leaf->getType()) : nullptr;
    evaluator.eval(site.target, zero);
    auto *base = llvm::dyn_cast_or_null<llvm::ConstantInt>(evaluator.eval(addr, zero));
    if (base == nullptr) return std::nullopt;
    std::uint64_t stride = width / 8;
    std::set<std::uint64_t> targets;
    for (std::uint64_t j = 0; j <= options.max_cases; ++j) {
        std::uint64_t slot = base->getZExtValue() + j * stride;
        auto *out = llvm::dyn_cast_or_null<llvm::ConstantInt>(
            evaluator.eval_pinned(site.target, addr, llvm::ConstantInt::get(addr->getType(), slot)));
        if (out == nullptr || !image.is_executable(out->getZExtValue())) break;
        // The pin must actually route through the table slot.
        if (evaluator.last_reads().count({slot, width}) == 0) break;
        targets.insert(out->getZExtValue());
    }
    if (targets.size() < 2) return std::nullopt;
    if (debug_flags().trace)
        std::fputs(std::format("site 0x{:x}: extent scan found {} targets from base 0x{:x} stride {}\n",
                               site.address, targets.size(), base->getZExtValue(), stride)
                       .c_str(),
                   stderr);
    return Resolution{{targets.begin(), targets.end()}, reads_only_code_pointers(evaluator, image)};
}

// A single constant target: a direct or computed jump to one place (a GOT /
// PLT tail call, or a jump whose only inputs are the image bytes).
std::optional<Resolution> constant_target(const Site &site, const llvm::DataLayout &layout,
                                          const image::BinaryImage &image) {
    Evaluator evaluator(layout, image, nullptr);
    auto *out = llvm::dyn_cast_or_null<llvm::ConstantInt>(evaluator.eval(site.target, nullptr));
    if (out == nullptr || !image.is_executable(out->getZExtValue())) return std::nullopt;
    return Resolution{{out->getZExtValue()}, reads_only_code_pointers(evaluator, image)};
}

// The import slot a jump reads its target from (`jmp [__imp_X]`), when the
// target is exactly that read.
std::optional<std::uint64_t> import_slot(const Site &site, const image::BinaryImage &image) {
    if (site.slice.leaf != nullptr) return std::nullopt;
    auto *read = llvm::dyn_cast<llvm::CallInst>(site.target);
    if (read == nullptr || !is_guest_read(read, nullptr)) return std::nullopt;
    auto *slot = llvm::dyn_cast<llvm::ConstantInt>(read->getArgOperand(1));
    if (slot == nullptr || image.import_at_slot(slot->getZExtValue()) == nullptr) return std::nullopt;
    return slot->getZExtValue();
}

void trace_slice(const Site &site) {
    std::string text;
    llvm::raw_string_ostream stream(text);
    site.target->print(stream);
    std::fputs(std::format("site 0x{:x}: slice {} leaf {} target {}{}", site.address, site.slice.ok,
                           site.slice.leaf != nullptr, text, '\n')
                   .c_str(),
               stderr);
}

} // namespace

Result<ResolvedJumps> resolve_jump_tables(const sem::Function &function,
                                          const image::BinaryImage &image, const JumpTargets &known,
                                          const JumpTableOptions &options) {
    const DebugFlags &debug = debug_flags();
    llvm::LLVMContext context;
    auto module = lift::create_module(context, "jump_tables", image.arch());
    lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
    lift::FunctionOptions fn_options;
    // Flags dead at calls and returns: their computation does not clutter
    // the target expressions.
    fn_options.abi_flags_dead = true;
    // Calls stay calls (to declarations): stopping at them would make every
    // jump after a call unreachable.
    fn_options.stop_at_calls = false;
    // Each indirect jump calls the __jump_site marker, so its target
    // expression survives optimization.
    fn_options.mark_indirect_jumps = true;
    // Sites already resolved become switches, so tables behind them are
    // reachable.
    fn_options.jump_targets = &known;
    auto fn = lift::translate_function(*module, layout, function, fn_options, "analyze");
    if (!fn) {
        if (debug.dump)
            std::fputs(("jump tables: translation failed: " + fn.error().message + '\n').c_str(), stderr);
        return std::unexpected(fn.error());
    }
    lift::optimize(*module, lift::OptLevel::O2);

    llvm::Function *analyzed = module->getFunction("analyze");
    llvm::Function *marker = module->getFunction(std::string(lift::runtime::kJumpSite));
    ResolvedJumps result;
    if (analyzed == nullptr || marker == nullptr) return result;

    if (debug.dump) {
        std::string text;
        llvm::raw_string_ostream stream(text);
        module->print(stream, nullptr);
        std::fputs(text.c_str(), stderr);
    }
    llvm::DominatorTree dominators(*analyzed);
    const llvm::DataLayout &data_layout = module->getDataLayout();
    llvm::Argument *state = analyzed->getArg(0);

    for (llvm::User *user : marker->users()) {
        auto *call = llvm::dyn_cast<llvm::CallInst>(user);
        if (call == nullptr || call->getFunction() != analyzed) continue;
        auto *site_constant = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
        if (site_constant == nullptr) continue;
        Site site;
        site.address = site_constant->getZExtValue();
        site.target = call->getArgOperand(1);

        std::set<llvm::Value *> seen;
        collect(site.target, state, site.slice, seen);
        if (debug.trace) trace_slice(site);
        if (!site.slice.ok) continue;

        // A jump through an import slot is a tail call to the import.
        if (auto slot = import_slot(site, image)) {
            result.import_tail_calls[site.address] = *slot;
            continue;
        }

        // The branch conditions on the way to the jump: they bound the
        // candidates' ranges and filter the values each enumerates.
        site.guard_clauses = reaching_guard_clauses(call->getParent(), dominators);
        for (const Candidate &candidate : gather_candidates(site, options))
            if (auto resolution = try_candidate(site, candidate, data_layout, image, options)) {
                record(result, site.address, std::move(*resolution));
                break;
            }

        auto resolved = [&] {
            return result.tables.contains(site.address) || result.tail_calls.contains(site.address);
        };
        auto [table_read, width] = find_table_read(site.target);
        if (options.extent_scan && table_read != nullptr && (width == 32 || width == 64) && !resolved())
            if (auto resolution = extent_scan(site, table_read, width, data_layout, image, options))
                record(result, site.address, std::move(*resolution));

        // Only for a genuine constant jump: a memory-indexed table's one entry
        // that the file bytes happen to select would be an incomplete
        // resolution (that stays unresolved, or is the extent scan's job).
        if (site.slice.leaf == nullptr && table_read == nullptr && !resolved())
            if (auto resolution = constant_target(site, data_layout, image))
                record(result, site.address, std::move(*resolution));
    }
    return result;
}

} // namespace taroo::discover
