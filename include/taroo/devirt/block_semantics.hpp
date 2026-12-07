#pragma once

// Symbolic transfer functions for one recovered guest basic block (stage 5).
//
// Given the handlers of a GuestBlock (guest_cfg.hpp) and an entry state,
// recover_block_semantics replays them from a symbolic entry
// (ByteStore::begin_semantic_block), forking at every data-dependent branch
// or indexed read, and records one BlockOutcome per path: the guards that
// select it, the final value of every byte it wrote, and how it left the
// block.

#include "taroo/devirt/guest_cfg.hpp"

namespace taroo::devirt {

// One path through a block.
struct BlockOutcome {
    EvalStop stop = EvalStop::Budget;
    std::optional<std::uint64_t> next;        // the handler it dispatched to
    std::optional<BytecodeDispatch> dispatch; // the guest instruction it dispatched to
    // The successor block, when the caller resolved `next` against its CFG.
    // recover_block_semantics leaves this unset.
    std::optional<std::size_t> target_block;
    std::vector<SemanticExpression> guards; // conjunction, all must hold
    std::vector<SemanticWrite> effects; // final values of the bytes written
    std::vector<SemanticMemoryAccess> memory_accesses; // actual ordered accesses
    // Every access the path made is in memory_accesses (needs `exact` and
    // BlockSemanticOptions::capture_memory_effects).
    bool memory_trace_complete = false;
    // Why the path is not exact, one reason each; empty when it is.
    std::vector<std::string> gaps;
    // No gaps, and every guard and effect is a complete expression over the
    // block's entry inputs: the outcome states the path's full semantics.
    bool exact = false;
    std::string fault; // EvalStop::Fault: its architectural name
    SemanticExpression fault_divisor_zero; // "#DE": the divisor was zero
};

// Every outcome of one block, plus the entry state it was recovered under.
struct BlockSemantics {
    std::vector<BlockOutcome> outcomes;
    // The concrete entry bytes the outcomes assume, by address.
    std::map<std::uint64_t, std::uint8_t> entry_constants;
    std::uint64_t evaluations = 0;
    // Every outcome is exact and ends in a dispatch with a target, a return,
    // or (with fault_exits) a fault.
    bool complete = false;
};

struct BlockSemanticOptions {
    EvalOptions eval;
    bool capture_memory_effects = false;
    std::uint64_t max_evaluations = 30000;
    std::size_t max_paths = 64;
    // Entry finite domains retain full membership guards; range 1..256.
    unsigned finite_word_values = 16;
    // A fault is a complete terminal outcome (see GuestRecoveryOptions).
    bool fault_exits = false;
};
// Recover local transfer functions under the supplied entry-state constants
// and bit facts. Bounded finite word domains become explicit outcome guards.
// Unknown entry words become independent local inputs. If that
// abstraction loses required VM correlations, recovery is explicitly partial.
Result<BlockSemantics> recover_block_semantics(const HandlerEvaluator &evaluate_handler,
    const image::BinaryImage &image, std::span<const std::uint64_t> handlers,
    ByteStore entry, const BlockSemanticOptions &options = {});
// Legacy self-contained v1 is the default. Shared mode emits v2 with a
// row-local expression_table of complete v1 DAGs and ref.v1/index values.
std::string block_semantics_json(const BlockSemantics &semantics, bool shared_expressions = false);
void write_block_semantics_json(const BlockSemantics &semantics, llvm::json::OStream &json,
                               bool shared_expressions = false);
} // namespace taroo::devirt
