#pragma once

// Bounded path exploration over a VM's handlers.
//
// explore_paths evaluates handler after handler from a guest entry (each
// handler's dispatch names the next), and forks whenever the evaluator stops
// on guest data: a branch it cannot decide, or a read from a finite set of
// addresses. Each arm is replayed from the forking handler's saved entry
// state. The result is a path tree (ExploreResult) of native handler runs,
// not yet a guest CFG; guest_cfg.hpp builds that.
//
// Handlers are evaluated through a HandlerEvaluator. NativeHandlerCache is
// the real one: it recovers, lifts and caches each handler's native code.
// Tests substitute their own.

#include "taroo/devirt/eval.hpp"
#include "taroo/devirt/region.hpp"
#include <functional>

namespace taroo::devirt {

// Leaves of a bounded path exploration, not a recovered guest CFG. Candidate
// feasibility is not proved, and equal handler addresses never merge states.
struct ExploredPath {
    std::size_t node = 0;
    std::uint64_t address = 0;
    std::uint64_t handlers = 0; // includes the final evaluated handler
    std::vector<bool> branch_choices;
    std::vector<unsigned> indexed_choices;
    EvalResult result;
    ByteStore memory;
};

// Limits and observers for explore_paths.
struct ExploreOptions {
    EvalOptions eval; // per-handler evaluation, including the initial choices
    std::uint64_t max_evaluations = 20000; // includes handler replays
    std::uint64_t max_handlers_per_path = 4096;
    std::size_t max_paths = 64; // terminal plus pending leaves
    std::size_t max_cached_handlers = 512; // native-image overload only
    RegionOptions region;
    // Called synchronously for each terminal or unresolved leaf.
    std::function<void(const ExploredPath &)> on_path;
    // Observe committed handlers only; partial fork replays are excluded.
    // node identifies the path-tree segment. before/options are the saved
    // handler-entry state; after includes this handler's writes.
    std::function<void(std::size_t node, std::uint64_t handler,
        const ByteStore &before, const EvalOptions &, const EvalResult &,
        const ByteStore &after)> on_step;
    // State layout for callbacks whose ByteStore has no image. Native-image
    // exploration supplies this automatically; otherwise memory.image() is
    // used when available. Enables stable register identities across replays.
    std::optional<Arch> state_arch;
};

// One arm of a fork: the child node and the choice that leads to it.
struct ExploreEdge {
    std::size_t target = 0; // index into ExploreResult::nodes
    unsigned choice = 0; // native false/true, or indexed-read candidate index
    std::optional<std::uint64_t> read_address;
};

// Each node ends a straight sequence of handler evaluations at a fork or leaf.
// Node IDs are vector indices. These are native handler/branch addresses, not
// recovered guest instruction addresses. Repeated addresses remain distinct.
struct ExploreNode {
    std::uint64_t handler = 0;  // the handler the segment ended in
    std::uint64_t handlers = 0; // handlers evaluated from the root to here
    EvalStop stop = EvalStop::Budget;
    std::optional<std::uint64_t> branch_address; // a native data branch fork
    std::vector<std::uint64_t> read_choices;     // an indexed-read fork's candidates
    std::vector<ExploreEdge> edges;              // empty for a leaf
    std::optional<std::size_t> path;             // a leaf's index into ExploreResult::paths
    std::string detail;
};

// The path tree explore_paths built, with its leaves and work counters.
struct ExploreResult {
    std::uint64_t entry = 0;
    std::vector<ExploreNode> nodes; // root is node 0
    std::vector<ExploredPath> paths;
    std::uint64_t evaluations = 0;
    std::uint64_t forks = 0;
    std::size_t cached_handlers = 0;
    bool truncated = false;
};

// Evaluates the handler at an address against `memory` (updated in place)
// and reports how it stopped. The seam between exploration and lifting.
using HandlerEvaluator = std::function<Result<EvalResult>(
    std::uint64_t, ByteStore &, const EvalOptions &)>;

// Work counters of a NativeHandlerCache (see NativeHandlerCache::statistics).
struct NativeHandlerStatistics {
    std::uint64_t lifted_instruction_instances = 0;
    std::uint64_t fragment_hits = 0, fragment_misses = 0;
    std::size_t retained_fragments = 0;
    std::uint64_t shared_native_entries = 0;
    std::uint64_t reuse_rejected_budget = 0, reuse_rejected_setup = 0;
    std::uint64_t reuse_rejected_dependencies = 0;
};

// Reuse immutable lifted code across independent input states. The lifter and
// image must outlive the cache. Memory and expressions remain owned by each
// caller's ByteStore; nothing from an evaluation is baked into cached IR.
class NativeHandlerCache {
public:
    NativeHandlerCache(const sem::Lifter &lifter, const image::BinaryImage &image,
                       const RegionOptions &region = {}, std::size_t capacity = 512);
    ~NativeHandlerCache();
    NativeHandlerCache(const NativeHandlerCache &) = delete;
    NativeHandlerCache &operator=(const NativeHandlerCache &) = delete;
    Result<EvalResult> evaluate(std::uint64_t entry, ByteStore &memory,
                                const EvalOptions &options = {});
    std::size_t size() const noexcept;
    NativeHandlerStatistics statistics() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Replay only the forking handler from its entry snapshot, retaining every
// earlier choice in that handler. A successful dispatch commits the snapshot
// and consumes its choices. Work proceeds depth first, lowest candidate first.
// The image referenced by memory must outlive the returned snapshots. The
// evaluator must be deterministic for the same snapshot/options and report
// choices used. Set eval.fork_indexed_reads to explore bounded indexed reads;
// otherwise they retain the evaluator's default joining behavior.
Result<ExploreResult> explore_paths(const HandlerEvaluator &evaluate_handler,
                                    std::uint64_t entry, ByteStore memory,
                                    const ExploreOptions &options = {});

// Recovers/lifts each native handler once per call. The cache owns all LLVM
// contexts and is used only for immutable code; no state is baked into the IR.
Result<ExploreResult> explore_paths(const sem::Lifter &lifter,
                                    const image::BinaryImage &image,
                                    std::uint64_t entry, ByteStore memory,
                                    const ExploreOptions &options = {});

} // namespace taroo::devirt
