#pragma once

// The guest program's control-flow graph, recovered from a VM's handlers.
//
// A guest instruction is one handler executed at one bytecode location
// (BytecodeDispatch names it); its edges lead to the guest instructions that
// can run next. Blocks group instructions into maximal straight runs.
// recover_guest_cfg builds the graph by abstract interpretation over the
// handlers (or, in its trace-projection overload, from an exploration path
// tree). See export.hpp for DOT, summary, and lightweight JSON formatting.

#include "taroo/devirt/explore.hpp"
#include <span>

namespace taroo::devirt {

// Evidence for the next virtual instruction: an image byte contributes to a
// relative dispatch-table lookup whose loaded displacement reaches `handler`.
struct BytecodeDispatch {
    std::uint64_t bytecode = 0; // address of the opcode byte
    std::uint64_t table = 0;    // base of the int32 displacement table
    std::uint64_t handler = 0;  // the handler the lookup dispatched to
    unsigned opcode = 0;        // the table index
    auto operator<=>(const BytecodeDispatch &) const = default;
};

// The bytecode dispatch a handler evaluation ended in, recognised from its
// dispatch dependencies (EvalOptions::trace_dispatch_dependencies): the
// target is `table + int32 table[opcode]` with the opcode read from an image
// byte. Nothing when there is no such evidence, or it is ambiguous.
std::optional<BytecodeDispatch> identify_bytecode_dispatch(
    const EvalResult &result, const image::BinaryImage &image);

// One handler evaluation observed along an exploration path, the input of
// the trace-projection overload of recover_guest_cfg.
struct GuestObservation {
    // The ExploreResult node (path-tree segment) the evaluation belongs to.
    std::size_t segment = 0;
    std::uint64_t handler = 0;
    EvalStop stop = EvalStop::Budget;
    std::optional<std::uint64_t> next;
    std::optional<BytecodeDispatch> dispatch;
};

// A possible successor of a guest instruction.
struct GuestEdge {
    std::size_t target = 0; // index into GuestCfg::instructions
    // Tree segments witnessing this edge. Keep evidence across joins instead
    // of claiming all combinations of incoming/outgoing paths are feasible.
    std::vector<std::size_t> segments;
};

// One handler at one guest location. Identity is (handler, location,
// context), the context set only when there is no location.
struct GuestInstruction {
    std::uint64_t handler = 0;
    // The bytecode dispatch that selected this handler; unset for native code
    // with no bytecode of its own (VM entry/exit, interpreter helpers).
    std::optional<BytecodeDispatch> location;
    // Native continuations retain the last known bytecode context, so an
    // interpreter helper reached from different guest instructions is distinct.
    std::optional<BytecodeDispatch> context;
    bool returned = false; // some path returned from the VM here
    // Some path through this instruction raises an architectural fault that
    // recovery keeps as a terminal outcome (GuestRecoveryOptions::fault_exits).
    bool faults = false;
    std::vector<GuestEdge> edges;
    // At least one replay selected a finite indexed read/write/dispatch arm.
    bool indexed_fork = false;
    // Its evaluation ended in a modeled external call (EvalOptions::
    // model_external_calls): the call is its block's last event.
    bool external_call = false;
};

// A maximal straight run of guest instructions.
struct GuestBlock {
    std::vector<std::size_t> instructions; // indices into GuestCfg::instructions, in order
    std::vector<std::size_t> successors;   // indices into GuestCfg::blocks
};

// The fixed-point state a block is entered with
// (GuestRecoveryOptions::retain_block_entries), for recover_block_semantics.
struct GuestBlockEntry {
    std::size_t block = 0;
    ByteStore memory;
};

// A recovered guest CFG. The graph is `instructions` (with their edges) and
// `blocks`; the rest reports completeness and work counts.
struct GuestCfg {
    std::size_t entry = 0; // the entry instruction
    std::vector<GuestInstruction> instructions;
    std::vector<GuestBlock> blocks;
    std::size_t entry_block = 0;
    std::size_t observations = 0; // handler outcomes folded into the graph
    // Every path was followed to its end: nothing was cut off by a budget or
    // left unresolved (for the abstract worklist, `unresolved` is empty).
    bool exploration_complete = false;
    std::uint64_t evaluations = 0; // handler evaluations, replays included
    std::size_t widened_states = 0;
    std::optional<std::size_t> state_partitions; // abstract worklist: states kept
    // Why recovery is incomplete, one human-readable reason per problem
    // (a handler that failed to evaluate, an unresolved dispatch, a budget).
    std::vector<std::string> unresolved;
    std::string method = "trace_projection"; // or "abstract_worklist"
    bool split_indexed_forks = false;
    bool partition_image_rvas = false;
    // Optional fixed-point entry states, retained only for semantic recovery.
    std::vector<GuestBlockEntry> block_entries;
};

// Budgets and partitioning options for abstract-worklist recovery.
struct GuestRecoveryOptions {
    EvalOptions eval;
    RegionOptions region;
    std::uint64_t max_evaluations = 30000;
    std::size_t max_states = 16384;
    std::size_t max_cached_handlers = 1024;
    std::size_t max_handler_paths = 64;
    // Zero preserves exact pointer-context partitioning. Otherwise retain N
    // exact contexts and one stable whole-memory overflow join per location
    // and concrete native stack pointer. Unknown stack pointers share a bucket;
    // distinct known frames never widen together under this cap.
    std::size_t max_pointer_contexts_per_location = 0;
    // Optional exact merge-key refinement for concrete aligned 32-bit values
    // whose image-base-relative address is mapped.
    bool partition_image_rvas = false;
    bool retain_block_entries = false;
    // Maximum retained alternatives per aligned word; overflow becomes bit
    // facts without truncating the domain. Valid range 1..256.
    unsigned finite_word_values = 16;
    // On a loop's back edge (the joined instruction already reaches the
    // predecessor), a word whose values are not all pointer-like (mapped
    // image or near the entry stack) keeps at most this many; 0 disables the
    // cap. Pointer alternatives and acyclic merges keep the full domain.
    unsigned loop_data_word_values = 1;
    // Optional semantic replay boundary; instruction/edge recovery is unchanged.
    bool split_indexed_forks = false;
    // Keep architectural faults (#DE, ...) as terminal outcomes of the guest
    // program rather than recovery failures: the fault is its behavior there.
    bool fault_exits = false;
    std::function<void(std::uint64_t evaluations, std::size_t states,
                       std::size_t instructions, std::size_t widened)> progress;
};

// Worklist abstract interpretation over recovered bytecode locations. Revisits
// join/widen memory and re-evaluate until stable; an address match alone never
// closes a loop. Unknown effects and exhausted budgets remain explicit.
Result<GuestCfg> recover_guest_cfg(const sem::Lifter &lifter,
    const image::BinaryImage &image, std::uint64_t entry, ByteStore memory,
    const GuestRecoveryOptions &options = {});
Result<GuestCfg> recover_guest_cfg(const HandlerEvaluator &evaluate_handler,
    const image::BinaryImage &image, std::uint64_t entry, ByteStore memory,
    const GuestRecoveryOptions &options = {});

// Project complete dispatch observations onto bytecode locations, retaining
// native entry/exit/helper nodes, join shared guest locations, then split into
// maximal basic blocks. No evaluator state is merged or execution skipped.
// Budget/unknown leaves keep exploration_complete false even if cycles appear.
Result<GuestCfg> recover_guest_cfg(const ExploreResult &exploration,
                                  std::span<const GuestObservation> observations);

} // namespace taroo::devirt
