#pragma once

// The guest program's control-flow graph, recovered from a VM's handlers.
//
// A guest instruction is one handler executed at one bytecode location
// (BytecodeDispatch names it); its edges lead to the guest instructions that
// can run next. Blocks group instructions into maximal straight runs.
// recover_guest_cfg builds the graph by abstract interpretation over the
// handlers (or, in its trace-projection overload, from an exploration path
// tree); guest_cfg_json / guest_cfg_dot serialize it. Most of GuestCfg past
// the graph itself is optional diagnostics and profiling.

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

// Optional diagnostics; never used to choose or merge a recovery state.
struct GuestPointerProfile {
    std::size_t partitions_present = 0;
    std::set<std::uint64_t> value_sample;
    bool values_truncated = false;
};
struct GuestStateProfile {
    std::size_t partitions = 0, epochs = 0, evaluations = 0, widenings = 0;
    std::size_t overflow_merges = 0;
    std::size_t max_pointer_words = 0;
    double evaluation_seconds = 0;
    std::map<std::uint64_t, GuestPointerProfile> pointer_words;
    std::size_t max_image_rva_words = 0;
    std::map<std::uint64_t, GuestPointerProfile> image_rva_words;
};

struct GuestJoinAllocationRecord {
    std::size_t instruction = 0, partition = 0;
    std::uint64_t epoch = 0, evaluation = 0, handler = 0;
    std::optional<std::size_t> predecessor;
    ByteStoreAllocationDiagnostic allocation;
};

struct GuestHandlerAllocationRecord {
    std::size_t instruction = 0, partition = 0;
    std::uint64_t epoch = 0, evaluation = 0, handler = 0;
    bool replay_inputs = false;
    EvalAllocationDiagnostic allocation;
    double wall_seconds = 0;
};
struct GuestHandlerAllocationTotals {
    std::array<EvalAllocationDiagnostic::Counter, EvalAllocationDiagnostic::Count> stages{};
    std::uint64_t replay_input_calls = 0, replay_input_nodes = 0;
    std::uint64_t handler_calls = 0, handler_nodes = 0, cache_hits = 0, cache_misses = 0;
    double replay_input_seconds = 0, callback_seconds = 0, region_seconds = 0, lift_seconds = 0, evaluation_seconds = 0;
    double snapshot_copy_seconds = 0, schedule_seconds = 0;
};

// A recovered guest CFG. The graph is `instructions` (with their edges) and
// `blocks`; the rest reports how complete it is and, when asked for,
// diagnostics and profiles.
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
    std::vector<GuestStateProfile> state_profile; // indexed by instruction ID when enabled
    // Why recovery is incomplete, one human-readable reason per problem
    // (a handler that failed to evaluate, an unresolved dispatch, a budget).
    std::vector<std::string> unresolved;
    // Bounded read-only failure evidence, independently serialized diagnostic
    // objects. Expression IDs are meaningful only within each recorded arena.
    std::vector<std::string> failure_diagnostics;
    bool failure_diagnostics_enabled = false, failure_diagnostics_truncated = false;
    std::vector<std::string> join_diagnostics;
    std::size_t join_diagnostics_observed = 0;
    bool join_diagnostics_enabled = false, join_diagnostics_truncated = false;
    bool join_allocations_enabled = false, join_allocations_truncated = false;
    std::uint64_t join_allocations_observed = 0;
    std::array<ByteStoreAllocationDiagnostic::Counter, ByteStoreAllocationDiagnostic::Count> join_allocation_totals{};
    // Top 32 allocation joins, with a failed join retained even if it allocates
    // less than earlier joins. No expression handles or extra queries.
    std::vector<GuestJoinAllocationRecord> join_allocations;
    bool handler_allocations_enabled = false, handler_allocations_truncated = false;
    std::uint64_t handler_allocations_observed = 0;
    GuestHandlerAllocationTotals handler_allocation_totals;
    // Top 32 callbacks/preparations by node growth; failures always retained.
    // Each callback contains at most 32 existing LLVM instruction observations.
    std::vector<GuestHandlerAllocationRecord> handler_allocations;
    std::string method = "trace_projection"; // or "abstract_worklist"
    bool split_indexed_forks = false;
    bool partition_image_rvas = false;
    // Optional fixed-point entry states, retained only for semantic recovery.
    std::vector<GuestBlockEntry> block_entries;
    // Structural recovery does not prove predicates or candidate feasibility.
};

// Budgets, heuristics and diagnostics for the abstract-worklist recovery.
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
    // Correlation loss can make recovery explicitly incomplete.
    std::size_t max_pointer_contexts_per_location = 0;
    // Optional exact merge-key refinement for concrete aligned 32-bit values
    // whose image-base-relative address is mapped. This is a partitioning
    // heuristic, never a proof of pointer identity or candidate feasibility.
    bool partition_image_rvas = false;
    bool retain_block_entries = false;
    bool profile_states = false;
    bool profile_join_allocations = false;
    bool profile_handler_allocations = false;
    // Maximum retained alternatives per aligned word; overflow becomes bit
    // facts without truncating the domain. Valid range 1..256.
    unsigned finite_word_values = 16;
    // On a loop's back edge (the joined instruction already reaches the
    // predecessor), a word whose values are not all pointer-like (mapped
    // image or near the entry stack) keeps at most this many; 0 disables the
    // cap. Pointer alternatives and acyclic merges keep the full domain.
    unsigned loop_data_word_values = 1;
    // At most 16 failures, 256 existing DAG nodes and 128 operand addresses
    // per failure. Never allocates symbolic nodes or changes replay choices.
    bool capture_failure_diagnostics = false;
    // Observe existing widening computations for this optional memory span.
    // Retain at most 32 changed-word records, prioritizing information loss.
    std::optional<std::uint64_t> diagnostic_join_address;
    unsigned diagnostic_join_bytes = 8;
    // Up to 16 distinct aligned 8-byte companions from both original stores,
    // captured before any widening write, without symbolic materialization.
    std::vector<std::uint64_t> diagnostic_join_related_addresses;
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
// The CFG as JSON (instructions, edges, blocks and any diagnostics) and as
// Graphviz DOT (blocks and their successors).
std::string guest_cfg_json(const GuestCfg &cfg);
std::string guest_cfg_dot(const GuestCfg &cfg);

} // namespace taroo::devirt
