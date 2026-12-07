#pragma once

// A partial evaluator over a region's LLVM IR, with a byte-addressable store.
//
// The optimizer takes a region a long way once the VM's bookkeeping is
// concrete, but not all the way: a protector reads its stack at unaligned,
// overlapping offsets (`mov eax, [rsp+3]` across two 8-byte pushes), and
// neither SROA nor GVN forwards those. An evaluator does not care -- memory
// is bytes, a read is a read, and every address the bookkeeping determines is
// a number.
//
// Values retain known zero/one bits and, with bitwright enabled, expressions
// owned by the ByteStore. The VM's bookkeeping can become concrete while the
// guest's input remains symbolic, including through indexed stack reads.
// A branch the evaluator cannot decide is therefore a branch on *guest* data, which is
// exactly the guest's own conditional -- a result, not a failure.
//
// The main pieces:
//   - ByteStore: guest memory and the CPU State as layered byte tables, plus
//     the path's facts. Copying one is a cheap snapshot.
//   - evaluate(): runs one lifted region over a ByteStore and returns an
//     EvalResult: why it stopped (EvalStop), the next guest PC, and what the
//     path read, wrote and assumed.
//   - EvalOptions: replay choices for the forks a previous run stopped at,
//     budgets, and what to capture.
//   - The ByteStoreJoin* and *AllocationDiagnostic structs only observe work
//     the evaluator and the CFG join already do; they never change results.

#include "taroo/core/error.hpp"
#include "taroo/devirt/expression.hpp"
#include "taroo/devirt/paged_byte_map.hpp"
#include "taroo/image/image.hpp"
#include "taroo/lift/state.hpp"
#include <llvm/Support/KnownBits.h>

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llvm {
class Function;
class Value;
} // namespace llvm

namespace taroo::devirt {

struct SymbolicArena;
class Evaluator;
// Whether this build includes the optional expression backend.
bool symbolic_evaluation_available() noexcept;
// Node capacity of symbolic arenas created from now on (default 2^20).
void set_symbolic_arena_capacity(std::uint32_t nodes) noexcept;

// Passive observations only: all node counts refer to operations evaluation
// already performs. The caller owns this object so errors retain partial data.
struct EvalAllocationDiagnostic {
    enum Stage : unsigned { Initialize, Instruction, Finalize, Count };
    enum Category : unsigned { Ordinary, Read, Write, Intrinsic, Call, Branch, Return };
    struct Counter {
        std::uint64_t calls = 0, nodes = 0, peak_call_nodes = 0;
        double seconds = 0;
    };
    struct InstructionRecord {
        std::uint64_t step = 0, nodes_before = 0, nodes_after = 0;
        std::optional<std::uint64_t> native_pc;
        const char *opcode = ""; // LLVM's immutable opcode name, never an IR pointer
        Category category = Ordinary;
        bool failed = false;
    };
    std::array<Counter, Count> stages{};
    std::uint64_t nodes_before = 0, nodes_after = 0, instructions_observed = 0;
    Stage last_stage = Initialize;
    std::optional<InstructionRecord> last_instruction;
    std::vector<InstructionRecord> instructions; // top 32; failed instruction retained
    bool failed = false, instructions_truncated = false;
    bool cache_used = false, cache_hit = false;
    double region_seconds = 0, lift_seconds = 0, evaluation_seconds = 0;

    void retain(InstructionRecord record) noexcept;
    void mark_failed() noexcept;
};

// Optional read-only observations of computations widening already performs
// (ByteStore::widen_with with a ByteStoreJoinWatch). Raw expressions are
// specialized by the existing path facts, before simplification. A missing
// finite set means the existing analysis found no bounded set: observers
// never rerun finite analysis, and the raw/normalized/effective sets report
// only the computations recovery performed, with explicit evaluation flags.
//
// One byte of a watched word, as one side of the join held it.
struct ByteStoreJoinByte {
    std::optional<std::uint64_t> value;
    unsigned known_zero = 0, known_one = 0, offset = 0;
    std::string source;
    SemanticExpression expression;
};
// Another word the watch asked about, as both sides held it before the join.
struct ByteStoreJoinRelatedWord {
    std::uint64_t address = 0;
    llvm::KnownBits left{64}, right{64};
    std::array<ByteStoreJoinByte, 8> left_bytes, right_bytes;
    std::vector<std::uint64_t> left_joined_values, right_joined_values;
    std::size_t left_joined_values_count = 0, right_joined_values_count = 0;
};
// What the join saw and decided for one watched word.
struct ByteStoreJoinObservation {
    std::uint64_t address = 0;
    llvm::KnownBits left{64}, right{64}, joined{64};
    SemanticExpression left_raw, left_normalized, right_raw, right_normalized, result;
    std::array<ByteStoreJoinByte, 8> left_bytes, right_bytes;
    std::optional<std::vector<std::uint64_t>> left_values, right_values;
    std::optional<std::vector<std::uint64_t>> left_normalized_values, right_normalized_values;
    std::optional<std::vector<std::uint64_t>> left_raw_values, right_raw_values;
    // Live whole-word certificates, invalidated by every overlapping write.
    std::optional<std::vector<std::uint64_t>> left_stored_values, right_stored_values;
    bool left_raw_finite_evaluated = false, right_raw_finite_evaluated = false;
    std::vector<std::uint64_t> result_values;
    // Original stores, before any widening word write; never materialized.
    std::vector<ByteStoreJoinRelatedWord> related_words;
    bool related_words_truncated = false;
    bool drop_bindings = false, left_expression_dropped = false, finite_domain_dropped = false;
    std::string_view decision;
};
// Which word to observe during a join, and where to report it.
struct ByteStoreJoinWatch {
    std::uint64_t address = 0;
    unsigned bytes = 8; // callers bound to 1..64 and reject wrapping ranges
    // At most 16 distinct aligned 8-byte words. Direct users are defensively
    // truncated; guest recovery validates these before any replay.
    std::vector<std::uint64_t> related_addresses;
    std::function<void(const ByteStoreJoinObservation &)> observe;
};

// Allocation observations of existing widening computations only. Stages are
// disjoint; counters also retain allocations made before a symbolic exception.
struct ByteStoreAllocationDiagnostic {
    enum Stage : unsigned { Reconstruct, Specialize, Simplify, Finite, Choice, Count };
    struct Counter {
        std::uint64_t calls = 0, nodes = 0;
        std::uint64_t peak_call_nodes = 0, peak_word_address = 0;
    };
    std::array<Counter, Count> stages{};
    std::uint64_t nodes_before = 0, nodes_after = 0, word_address = 0;
    enum Operand : unsigned { Left, Right, Merged };
    Operand last_operand = Left;
    Stage last_stage = Reconstruct;
    bool failed = false;

    // Size reads observe a monotonically growing arena; they create no nodes.
    // Factored out so partial allocations on exceptions can be tested without
    // exhausting the production arena or changing its capacity.
    template<class Size, class Operation>
    auto measure(Stage stage, Size &&size, Operation &&operation) {
        last_stage = stage;
        auto &counter = stages[stage];
        ++counter.calls;
        const auto before = size();
        auto finish = [&] {
            nodes_after = size();
            const auto delta = nodes_after - before;
            counter.nodes += delta;
            if (delta > counter.peak_call_nodes) {
                counter.peak_call_nodes = delta;
                counter.peak_word_address = word_address;
            }
        };
        try {
            auto result = operation();
            finish();
            return result;
        } catch (...) {
            finish();
            failed = true;
            throw;
        }
    }
};

// Guest memory as bytes: those written, over those the image maps. A byte
// nothing wrote and the image does not map reads as unknown.
class ByteStore {
public:
    using ConcreteBytes = detail::PagedByteMap<std::uint8_t>;
    explicit ByteStore(const image::BinaryImage *image = nullptr);

    // The little-endian value of `bytes` (1..8) bytes at `address`, if every
    // one of them is known.
    std::optional<std::uint64_t> read(std::uint64_t address, unsigned bytes) const;
    // Stores the low `bytes` (at most 8) bytes of `value`, little-endian, and
    // drops every other fact about those bytes. Wider data uses write_bits.
    void write(std::uint64_t address, unsigned bytes, std::uint64_t value);
    // Marks the range unknown, remembering where the guest's data came
    // from. The provenance is a description, not an IR pointer: a store
    // outlives the module that filled it (a walk lifts each handler in its
    // own context), so a pointer into that module would dangle.
    void forget(std::uint64_t address, unsigned bytes, std::string_view source = {});

    // Preserve bit facts through overlapping, unaligned stack traffic. An
    // unknown flag packed into a word must not erase its other known bits.
    llvm::KnownBits read_bits(std::uint64_t address, unsigned bytes) const;
    void write_bits(std::uint64_t address, const llvm::KnownBits &value,
                    std::string_view source = {});

    const image::BinaryImage *image() const noexcept { return image_; }
    // Does not initialize an arena or materialize an expression.
    std::uint64_t symbolic_node_count() const noexcept;
    // Where the data at `address` came from, empty if it is not unknown.
    std::string_view source(std::uint64_t address) const;
    // The bytes written with a concrete value, over the image. Bytes the
    // image supplies and nothing overwrote are not included.
    const ConcreteBytes &written() const noexcept { return written_; }
    // Monotone widening for a revisited program location: preserve bit facts
    // and bounded whole-word alternatives (default sixteen), then bit facts.
    // Returns whether this state became less precise. Never copies constraints
    // from only one incoming path into the union.
    // `pointer_like`, given on a loop's back edge, caps a finite union whose
    // values are not all pointer-like at `data_word_values`: loop data widens
    // to bit facts at once while pointer alternatives stay exact.
    bool widen_with(const ByteStore &other, const ByteStoreJoinWatch *watch = nullptr,
                    ByteStoreAllocationDiagnostic *allocations = nullptr,
                    unsigned finite_word_values = 16,
                    const std::function<bool(std::uint64_t)> *pointer_like = nullptr,
                    unsigned data_word_values = 1);
    // Exact expression of the current bytes, subject to this snapshot's path
    // choices. Reading allocates stable leaves for previously unknown inputs.
    SemanticExpression semantic_value(std::uint64_t address, unsigned bytes) { return semantic_value(address, bytes, true); }
    // `specialize` false: as stored, before substituting the path's facts.
    SemanticExpression semantic_value(std::uint64_t address, unsigned bytes, bool specialize);
    // Seed missing byte expressions exactly as semantic_value would, without
    // rebuilding or specializing a discarded root when all bytes are already
    // represented. This does not return the value under current path facts.
    void ensure_semantic_inputs(std::uint64_t address, unsigned bytes);
    // Start a local transfer function: retain concrete bytes and bit facts,
    // replace unknown memory by independent block-entry words, drop incoming
    // path substitutions. This may lose precision, never invent correlations.
    // Optional finite-domain retention returns exact membership guards which
    // callers MUST enforce on every outcome. Without them the rebased finite
    // expression is not equivalent outside its declared entry domain.
    // Finite limits must be in 1..256; invalid direct API limits throw
    // std::invalid_argument before changing memory.
    std::vector<SemanticExpression> begin_semantic_block(bool retain_finite_domains = false,
                                                       unsigned finite_word_values = 16);

private:
    friend class Evaluator;
    friend struct GuestFailureDiagnosticBuilder;
    void invalidate_imports(std::uint64_t address, unsigned bytes);
    // Drops the symbolic facts a write over the range invalidates: the
    // bytes' expression slices and the joined domains of the touched words.
    void drop_symbolic_facts(std::uint64_t address, unsigned bytes);
    // Slots still containing their initial loader binding. A later write,
    // including an unknown write, must not acquire import-pointer identity.
    std::set<std::uint64_t> loader_imports_;
    struct SymbolicByte {
        std::uint64_t expression;
        unsigned offset;
    };
    // The arena owns expressions independently of any handler's LLVMContext.
    // Copies share immutable nodes but retain separate memory snapshots.
    std::shared_ptr<SymbolicArena> symbolic_arena_;
    // Snapshots share immutable byte pages; writes clone only a touched page.
    // No iterator survives a table mutation or exposes a mutable page reference.
    detail::PagedByteMap<SymbolicByte> symbolic_bytes_;
    // Independent finite word domains created by CFG joins. Writes invalidate
    // the containing word, so subset checks never mistake a correlated
    // expression for a Cartesian finite-value domain.
    std::map<std::uint64_t, std::vector<std::uint64_t>> joined_words_;
    // Finite value sets of index expressions (expression ID to its values).
    std::map<std::uint64_t, std::vector<std::uint64_t>> symbolic_indices_;
    // Path facts "expression == constant", by expression ID, in path order.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> symbolic_bindings_;
    // Equalities whose original LLVM expressions were proved exact and nonpoison.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> symbolic_checked_predicates_;
    // Path-local expression bit constraints implied by a selected indexed address. Never
    // declare these as arena-global facts: sibling paths share that arena.
    std::map<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>> symbolic_masks_;
    ConcreteBytes written_;
    // Written with something the evaluator could not name: an index into
    // `sources_`, plus one so that zero means "no description".
    detail::PagedByteMap<std::uint32_t> unknown_;
    // Known (zero, one) bit masks of bytes whose value is not fully known.
    detail::PagedByteMap<std::pair<std::uint8_t, std::uint8_t>> partial_;
    // Snapshots share immutable provenance strings, not byte-to-source maps.
    // Pool appends retain source() views and never change an existing index.
    struct SourcePool;
    std::shared_ptr<SourcePool> sources_;
    const image::BinaryImage *image_ = nullptr;
    // Time-stamp reads (rdtsc/rdtscp) this path has made so far, across every
    // handler evaluated on it. Part of each read's identity, so a handler that
    // runs again later on the path reads a fresh input, while a replay from
    // the same snapshot meets the same one. Not a memory fact: it takes no
    // part in any comparison or in the join's change detection.
    std::uint64_t timestamp_reads_ = 0;
};

enum class EvalStop : std::uint8_t {
    Dispatch,    // reached the region's exit with a target
    Import,      // control transfers to an unresolved loader-bound import
    Returned,    // the dispatch went to `return_address`: the VM is done and
                 // the function it virtualized has returned
    DataBranch,  // a branch on a value the guest supplies: the guest's own
    Fault,       // the region's fault path
    Unknown,     // an address or a dispatch target that is not determined
    Unsupported, // an instruction the evaluator does not model
    Budget,      // a budget ran out: EvalOptions::max_steps here (e.g. a loop
                 // the path never leaves), or a caller's path, evaluation or
                 // cache budget (explore reuses it for its own limits). Also
                 // the default `stop` value while evaluation is still running.
};

std::string_view to_string(EvalStop stop) noexcept;

// A store the evaluated path made: where, how wide, and what -- or, when the
// value is the guest's, a provenance description.
struct EvalWrite {
    std::uint64_t address = 0;
    unsigned bytes = 0;
    std::optional<std::uint64_t> value;
    std::string symbolic; // where the guest data came from, when `value` is unset
    std::uint64_t order = 0;               // the step that made it
};

// A read or write whose address was one of a finite set (a table or stack index).
struct EvalIndexedRead {
    unsigned bytes = 0;
    // A conservative set: bit facts need not retain correlations between
    // address bits. These are alternatives, not a sequence of actual reads.
    std::vector<std::uint64_t> addresses;
    // The index into `addresses` an EvalOptions::indexed_choices entry chose.
    std::optional<unsigned> selected;
};

// A store always selects one actual address; its alternatives are diagnostics,
// never multiple writes. Uses the same bounded address-choice replay as reads.
using EvalIndexedWrite = EvalIndexedRead;

// One input read the dispatch target depends on (EvalResult::dispatch_sources).
struct EvalReadOrigin {
    std::uint64_t address = 0;
    unsigned bytes = 0;
    std::optional<std::uint64_t> value;
    std::optional<std::uint64_t> instruction;
    bool state = false;
    bool image = false;
    // Image reads contributing to this read's address (not its loaded value).
    std::vector<std::pair<std::uint64_t, unsigned>> address_image_reads;
};

// One write, of a register or guest memory, as an expression over the
// path's inputs (EvalResult::semantic_writes).
struct SemanticWrite {
    std::uint64_t address = 0;
    unsigned bytes = 0;
    SemanticExpression value;
};

// A call to an import the evaluator modeled under a library contract
// (EvalOptions::model_external_calls): the Win64 call the guest made, kept
// as a call. Its result and the volatile registers it leaves are fresh call
// values, exact by construction; the contract states which bytes it reads and
// writes, and how the written bytes follow from its arguments.
struct SemanticExternalCall {
    std::string function;              // module!name
    std::string contract;
    std::uint64_t slot = 0;            // the import's IAT slot
    std::uint64_t stack_pointer = 0;   // at the callee's entry; [rsp] is the return address
    std::uint64_t return_address = 0;
    std::vector<std::pair<std::string, SemanticExpression>> arguments;  // rcx, rdx, r8, r9
    SemanticExpression result;         // rax afterwards
    std::vector<std::pair<std::string, SemanticExpression>> clobbered;  // other volatile registers afterwards
    std::vector<std::pair<std::uint64_t, std::uint64_t>> reads, writes; // [address, +bytes)
    // An environment read (x86.cpuid): no call, no memory; `arguments` are
    // its inputs (eax, ecx) and `clobbered` its outputs (eax, ebx, ecx, edx).
    bool environment = false;
};

// Actual guest-memory operations, in execution order. Unlike final byte
// effects, these retain unused reads and overwritten writes. State-structure
// loads/stores are evaluator register accesses, not guest-memory operations.
// Native PC identifies the originating instruction; source volatility cannot
// be inferred from an ordinary native load and must be established separately.
struct SemanticMemoryAccess {
    bool write = false;
    std::uint64_t address = 0;
    unsigned bytes = 0;
    SemanticExpression value;
    std::optional<std::uint64_t> instruction;
    std::uint64_t step = 0;
    std::uint64_t handler = 0; // supplied by block composition
    // Set for an external call event (address/bytes/value then unused).
    std::shared_ptr<const SemanticExternalCall> call;
};

// One dynamic visit of a traced conditional branch
// (EvalOptions::trace_branch_addresses): whether its condition was decided,
// supplied by a replay choice, and which arm it took.
struct ConditionalBranchTrace {
    std::uint64_t instruction = 0, visit = 0, step = 0;
    std::optional<bool> resolved, supplied, taken;
    std::optional<std::uint64_t> guard_index;
    SemanticExpression condition;
};

struct EvalResult {
    EvalStop stop = EvalStop::Budget;
    // The guest address control goes to next (EvalStop::Dispatch).
    std::optional<std::uint64_t> next;
    // Binding identity on Import; this is a slot, never an executable target.
    std::optional<std::uint64_t> import_slot;
    // Guest memory the path wrote, in order, excluding the State itself.
    std::vector<EvalWrite> writes;
    // Guest memory the path read, by address and width.
    std::vector<std::pair<std::uint64_t, unsigned>> reads;
    std::vector<EvalIndexedRead> indexed_reads;
    std::vector<EvalIndexedWrite> indexed_writes;
    // The register file afterwards, by parent register index; absent means
    // the path left it unknown.
    std::map<std::uint32_t, std::uint64_t> registers;
    // Registers the path left holding the guest's data, and where it came
    // from.
    std::map<std::uint32_t, std::string> symbolic_registers;
    // On DataBranch / Unknown / Unsupported: what stopped it.
    std::string detail;
    // EvalStop::Fault: the architecture's name for it ("#DE", "#GP", ...),
    // when the lifted code states one.
    std::string fault;
    // "#DE": true exactly when the divisor was zero (false: quotient
    // overflow), the two causes Windows reports with different codes.
    SemanticExpression fault_divisor_zero;
    // Environment reads (rdtsc, cpuid, ...) the run passed with unknown results.
    std::vector<std::string> environment_reads;
    // Where the guest's data first entered the path, each once: the reason a
    // value is not a number. Capped; diagnostics, not a contract.
    std::vector<std::string> unknown_roots;
    // Branches on guest data this path went through, and whether another arm
    // was left unexplored at the end (EvalStop::DataBranch).
    std::uint32_t branches_taken = 0;
    // Address-specific replay assumptions, separate from positional choices.
    std::vector<std::pair<std::uint64_t, bool>> address_choices_taken;
    // Explicit indirect-target replay choices. Each contributes an equality
    // guard; supplying a target does not prove that equality or reachability.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> dispatch_choices_taken;
    // Explicit scalar guest-memory address assumptions, with equality guards.
    std::vector<std::pair<std::uint64_t, std::uint64_t>> memory_choices_taken;
    std::uint32_t indexed_choices_taken = 0;
    // On a forked indexed read/write or indirect dispatch, sorted conservative
    // address candidates. Historical name for the shared address-choice protocol.
    // Feasibility of each candidate is not established by finite-set analysis.
    std::vector<std::uint64_t> read_choices;
    // Native instruction that caused an unresolved fork, when metadata exists.
    std::optional<std::uint64_t> branch_address;
    // Per-region dynamic visits, including branches resolved without a guard.
    std::optional<std::uint64_t> branch_visit;
    std::map<std::uint64_t,std::uint64_t> conditional_branch_visits;
    std::vector<ConditionalBranchTrace> conditional_branch_trace;
    bool conditional_branch_trace_truncated = false;
    // Input memory/register reads that contribute to the returned native
    // target, including address and executed branch dependencies. Populated
    // only with trace_dispatch_dependencies. Conservative, not a minimal slice.
    std::vector<EvalReadOrigin> dispatch_sources;
    // Present only when capture_semantics is enabled. Guards describe the
    // selected path BEFORE indexed-address substitution specializes it.
    std::vector<SemanticExpression> guards;
    SemanticExpression fork_expression;
    // Diagnostic expression for an unresolved scalar memory address.
    SemanticExpression unresolved_address;
    // Raw scalar target at an unresolved, replayable indirect dispatch.
    // Separate from a finite-address/conditional fork and its native PC.
    SemanticExpression unresolved_target;
    std::optional<std::uint64_t> dispatch_address;
    std::map<std::uint32_t, SemanticExpression> register_expressions;
    // Ordered writes, including registers, for composing block effects.
    std::vector<SemanticWrite> semantic_writes;
    std::vector<SemanticMemoryAccess> memory_accesses;
    bool memory_trace_complete = false;
    std::vector<std::string> semantic_gaps;
    std::uint64_t steps = 0;
};

struct EvalOptions {
    // Disabled by default. Never changes symbolic operations or their order.
    EvalAllocationDiagnostic *allocation_profile = nullptr;
    // Requires capture_semantics. Records actual runtime memory operations,
    // never a finite set of alternative addresses as multiple real reads.
    bool capture_memory_effects = false;
    // Register values on entry, by parent register index. A register not
    // named here starts unknown.
    std::map<std::uint32_t, std::uint64_t> registers;
    // Written at the entry stack pointer before the run, standing for the
    // caller's return address: a dispatch to it is the function returning,
    // which is a protected function's terminal state and otherwise looks
    // like a target nothing determined.
    std::optional<std::uint64_t> return_address = 0xfeed'0000'0000;
    // Put it at the entry stack pointer. A walk seeds it once, at the start,
    // and then only recognises it: writing it again would overwrite whatever
    // the VM has since put at the current stack pointer.
    bool seed_return_address = true;
    // What to do at a branch on the guest's data: the arm to take at the
    // first such branch, then at the second, and so on. A branch beyond the
    // list ends the run (EvalStop::DataBranch), so a caller enumerates the
    // guest's paths by extending this -- the condition is never needed, only
    // the two arms, which are ordinary addresses.
    std::vector<bool> branch_choices;
    // Used only after positional choices are exhausted and only at a matching
    // native instruction address. Every use is still an explicit path guard.
    std::map<std::uint64_t, bool> branch_choices_at;
    // Region-local dynamic visit, counted across concrete and symbolic visits.
    // Applied after positional choices and before address-wide choices.
    std::map<std::pair<std::uint64_t,std::uint64_t>,bool> branch_choices_at_visit;
    // Diagnostic only. Includes concrete visits and ignored supplied choices.
    // Condition expressions are included when capture_semantics is enabled.
    std::set<std::uint64_t> trace_branch_addresses;
    // Replay choices by native instruction address: the target an indirect
    // dispatch takes, and the address a scalar guest-memory access uses,
    // where the run cannot determine them. Each use adds an equality guard.
    std::map<std::uint64_t, std::uint64_t> dispatch_choices_at;
    std::map<std::uint64_t, std::uint64_t> memory_choices_at;
    std::uint64_t max_steps = 1u << 20;
    // Bound finite indexed reads, writes, and indirect dispatches. Reads may
    // join values; writes and dispatches require one selected address.
    unsigned max_read_addresses = 16;
    // Stop at an indexed read/write or dispatch until a candidate index is
    // supplied (indexed_choices). Despite the name it also covers indexed
    // writes and indirect dispatches. The chosen address equality is
    // retained across handlers and memory snapshots.
    // Requires bitwright; candidate feasibility is not proved.
    bool fork_indexed_reads = false;
    // Normalize a difficult computed target through pure LLVM arithmetic.
    // Does not optimize native memory events or assume concrete guest inputs.
    bool normalize_expressions = false;
    // At completed dispatch/return boundaries, retain normalized register
    // expressions in the carried state. No guest stores or new assumptions.
    // Off by default; useful for long native call chains with saved SIMD state.
    bool normalize_state_at_boundaries = false;
    // Requires the optional Z3 backend; no guards or known-bit assumptions.
    // A bounded timeout leaves the expression symbolic.
    bool prove_constants = false;
    // Optional additional LLVM/solver rounds after proved substitutions.
    // Bounds affect effort only: every installed constant still needs UNSAT.
    unsigned constant_proof_rounds = 1;
    unsigned constant_root_timeout_ms = 5000;
    std::vector<ConstantProof> *constant_proofs = nullptr;
    const ConstantProofCache *constant_proof_cache = nullptr;
    bool trace_dispatch_dependencies = false;
    // At an import with a known library contract (memset, memcpy, memmove,
    // memcmp, and read-only string functions: strlen, strcmp, strchr, ...), model the Win64 call and continue at its return
    // address instead of stopping (EvalStop::Import). Assumes the callee
    // touches only the memory its contract names and returns normally.
    bool model_external_calls = false;
    // Requires bitwright. Record guards, semantic writes and register
    // expressions in EvalResult, so a caller can compose the path's effects.
    bool capture_semantics = false;
    // With capture_semantics, include scalar register expression snapshots in
    // EvalResult. Block replay only needs guards, writes and ordered accesses.
    // Concrete register outputs and return-time constant processing always run.
    bool capture_register_expressions = true;
    // The candidate to take at the first indexed fork (an index into
    // EvalResult::read_choices of the run that stopped there), then at the
    // second, and so on: the indexed counterpart of branch_choices.
    std::vector<unsigned> indexed_choices;
    // Where to put the State in the evaluator's address space; it only has
    // to be somewhere the guest does not use.
    std::uint64_t state_base = 0xdead'0000'0000;
};

// Evaluates `fn`, a function lift_region built (`i64 @(ptr state, ptr mem)`).
// Build it with optimization off: the evaluator resolves the memory traffic
// itself, and wants to see all of it.
Result<EvalResult> evaluate(const llvm::Function &fn, const lift::StateLayout &layout,
                            ByteStore &memory, const EvalOptions &options = {});

} // namespace taroo::devirt
