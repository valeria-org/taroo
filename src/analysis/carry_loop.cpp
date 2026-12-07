// Carry-loop folding, a peephole the devirtualizer runs on lifted handler
// regions (devirt/lift.cpp): a single-block loop that adds two 64-bit values
// one carry at a time is replaced by an `add`. LLVM cannot do this itself,
// since it would have to prove that the loop terminates and what it computes.

#include "taroo/analysis/carry_loop.hpp"

#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>

#include <optional>

namespace taroo::analysis {
namespace {

// The exact block shape a carry loop must have: two phis, xor, and, shl,
// icmp, br.
constexpr std::size_t kCarryLoopInstructions = 7;

// `op` is `a <opcode> b` or `b <opcode> a`.
bool is_commutative_op(const llvm::BinaryOperator *op, unsigned opcode, llvm::Value *a, llvm::Value *b) {
    return op != nullptr && op->getOpcode() == opcode &&
        ((op->getOperand(0) == a && op->getOperand(1) == b) ||
         (op->getOperand(0) == b && op->getOperand(1) == a));
}

// The parts of a matched carry loop:
//
//   loop:
//     %v      = phi i64 [ %init_v, %pre ], [ %sum, %loop ]    ; value
//     %c      = phi i64 [ %init_c, %pre ], [ %carry, %loop ]  ; carry
//     %sum    = xor i64 %v, %c                                ; escapes
//     %and_vc = and i64 %v, %c
//     %carry  = shl i64 %and_vc, 1
//     %done   = icmp eq i64 %carry, 0
//     br i1 %done, label %exit, label %loop
//
// (the phis in either order, operands of the commutative ops either way).
struct CarryLoop {
    llvm::PHINode *value = nullptr;
    llvm::PHINode *carry = nullptr;
    llvm::BinaryOperator *sum = nullptr; // the only value used outside the loop
    llvm::Value *initial_value = nullptr;
    llvm::Value *initial_carry = nullptr;
    llvm::BranchInst *branch = nullptr;
    llvm::BasicBlock *exit = nullptr;
};

// The carry loop `block` is, if it is exactly one: two phis, xor/and, shift,
// compare, branch; no memory, flags or escaped carry state.
std::optional<CarryLoop> match(llvm::BasicBlock &block) {
    if (block.size() != kCarryLoopInstructions) return std::nullopt;
    auto *branch = llvm::dyn_cast<llvm::BranchInst>(block.getTerminator());
    if (branch == nullptr || !branch->isConditional() || branch->getSuccessor(1) != &block ||
        branch->getSuccessor(0) == &block) return std::nullopt;
    auto *compare = llvm::dyn_cast<llvm::ICmpInst>(branch->getCondition());
    if (compare == nullptr || compare->getPredicate() != llvm::CmpInst::ICMP_EQ) return std::nullopt;
    llvm::Value *next_carry = nullptr;
    if (auto *zero = llvm::dyn_cast<llvm::ConstantInt>(compare->getOperand(1)); zero && zero->isZero())
        next_carry = compare->getOperand(0);
    else if (auto *zero = llvm::dyn_cast<llvm::ConstantInt>(compare->getOperand(0)); zero && zero->isZero())
        next_carry = compare->getOperand(1);
    auto *shift = llvm::dyn_cast_or_null<llvm::BinaryOperator>(next_carry);
    if (shift == nullptr || shift->getOpcode() != llvm::Instruction::Shl ||
        !shift->getType()->isIntegerTy(64) || shift->hasNoUnsignedWrap() || shift->hasNoSignedWrap())
        return std::nullopt;
    auto *one = llvm::dyn_cast<llvm::ConstantInt>(shift->getOperand(1));
    if (one == nullptr || !one->isOne()) return std::nullopt;
    auto *and_vc = llvm::dyn_cast<llvm::BinaryOperator>(shift->getOperand(0));
    if (and_vc == nullptr || and_vc->getOpcode() != llvm::Instruction::And) return std::nullopt;
    auto *first = llvm::dyn_cast<llvm::PHINode>(&block.front());
    auto *second = first ? llvm::dyn_cast<llvm::PHINode>(first->getNextNode()) : nullptr;
    if (first == nullptr || second == nullptr || !first->getType()->isIntegerTy(64) ||
        second->getType() != first->getType() || first->getNumIncomingValues() != 2 ||
        second->getNumIncomingValues() != 2 || !is_commutative_op(and_vc, llvm::Instruction::And, first, second))
        return std::nullopt;

    // The carry phi is the one fed back by the shift; the other is the value.
    CarryLoop loop;
    for (auto *phi : {first, second}) {
        const int back = phi->getBasicBlockIndex(&block);
        if (back >= 0 && phi->getIncomingValue(back) == shift) loop.carry = phi;
    }
    if (loop.carry == nullptr) return std::nullopt;
    loop.value = loop.carry == first ? second : first;
    const int value_back = loop.value->getBasicBlockIndex(&block);
    const int carry_back = loop.carry->getBasicBlockIndex(&block);
    if (value_back < 0 || carry_back < 0) return std::nullopt;
    loop.sum = llvm::dyn_cast<llvm::BinaryOperator>(loop.value->getIncomingValue(value_back));
    if (!is_commutative_op(loop.sum, llvm::Instruction::Xor, first, second)) return std::nullopt;

    // Entered from one preheader, which both phis take their initial values from.
    auto *preheader = loop.carry->getIncomingBlock(1 - carry_back);
    if (preheader == &block || loop.value->getIncomingBlock(1 - value_back) != preheader) return std::nullopt;
    llvm::SmallVector<llvm::BasicBlock *, 2> predecessors(llvm::predecessors(&block));
    if (predecessors.size() != 2 ||
        !((predecessors[0] == &block && predecessors[1] == preheader) ||
          (predecessors[1] == &block && predecessors[0] == preheader))) return std::nullopt;
    loop.initial_value = loop.value->getIncomingValue(1 - value_back);
    loop.initial_carry = loop.carry->getIncomingValue(1 - carry_back);
    for (auto *input : {loop.initial_value, loop.initial_carry})
        if (auto *inst = llvm::dyn_cast<llvm::Instruction>(input); inst && inst->getParent() == &block)
            return std::nullopt;

    // Nothing else in the block, and nothing but the sum used outside it.
    for (auto &inst : block) {
        if (&inst != first && &inst != second && &inst != loop.sum && &inst != and_vc && &inst != shift &&
            &inst != compare && &inst != branch) return std::nullopt;
        if (&inst == loop.sum || &inst == branch) continue;
        for (auto *user : inst.users()) {
            auto *use = llvm::dyn_cast<llvm::Instruction>(user);
            if (use == nullptr || use->getParent() != &block) return std::nullopt;
        }
    }
    loop.branch = branch;
    loop.exit = branch->getSuccessor(0);
    return loop;
}

// Replaces the loop with `initial_value + initial_carry` and a branch to the
// exit. value + carry is invariant modulo 2^64, and each iteration zeroes
// one more low carry bit, so the loop ends within 64 iterations and the
// escaping xor equals the initial modular sum.
void rewrite(llvm::BasicBlock &block, const CarryLoop &loop) {
    llvm::SmallVector<llvm::Instruction *, kCarryLoopInstructions> old;
    for (auto &inst : block) old.push_back(&inst);
    llvm::IRBuilder<> builder(loop.branch);
    auto *sum = builder.CreateAdd(loop.initial_value, loop.initial_carry, "carry.sum");
    loop.sum->replaceAllUsesWith(sum);
    builder.CreateBr(loop.exit);
    for (auto *inst : old) inst->dropAllReferences();
    for (auto *inst : old) inst->eraseFromParent();
}

} // namespace

std::size_t simplify_carry_loops(llvm::Function &function) {
    std::size_t changed = 0;
    for (auto &block : function)
        if (std::optional<CarryLoop> loop = match(block)) {
            rewrite(block, *loop);
            ++changed;
        }
    return changed;
}
} // namespace taroo::analysis
