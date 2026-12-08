#pragma once

// The native extent of one VM handler.
//
// A handler of a virtualizing protector is not a function: its control flow
// is a chain of direct jumps and of `call`/`ret` pairs whose return address
// was pushed as a constant, padded with junk arithmetic and opaque
// predicates. Nothing about it fits discover_program's idea of a function, so
// a handler is recovered as a *region* instead: every instruction reachable
// from an entry through flow whose target is statically known, up to the
// point where the VM itself decides where to go next.
//
// A region is not a trace. Both arms of a conditional branch are followed,
// because an opaque predicate cannot be resolved by looking at the branch:
// it folds later, once the region is lifted and the VM's own bookkeeping
// (the stack pointer, the bytecode pointer, the rolling key) is concrete.
//
// The walk ends at a computed transfer — the dispatch, where the next
// handler address is a value rather than an address — or where a `ret` has
// no pushed return address to go back to, which is the VM leaving.

#include "taroo/core/arch.hpp"
#include "taroo/core/error.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace archsem {
class Fragment;
}
namespace taroo::image {
class BinaryImage;
}
namespace taroo::sem {
using archsem::Fragment;
class Lifter;
}

namespace taroo::devirt {

struct RegionOptions {
    // Instructions decoded before the walk gives up.
    std::uint64_t max_instructions = 8192;
    // Distinct addresses reached before giving up.
    std::uint64_t max_states = 16384;
    // Read `call` and `ret` as the obfuscated flow they are rather than as a
    // calling convention: a `call` is a jump to its target (what it pushed is
    // dropped by an explicit stack adjustment, not by a `ret`), and a `ret`
    // is a computed transfer. Off: the ordinary function view, where a call
    // returns and a `ret` leaves.
    bool obfuscated_flow = true;
    // Keep the immutable semantic fragments until this region is translated.
    // Off for callers that only inspect regions; NativeHandlerCache opts in
    // for a single cache miss to avoid lifting every instruction twice.
    bool retain_fragments = false;
};

// Why the walk stopped at a given instruction.
enum class RegionExit : std::uint8_t {
    Dispatch,   // a computed transfer: the VM decides the next handler
    Leave,      // the VM leaves (obfuscated_flow off: a plain `ret`)
    Trap,       // a trap / stop / unreachable terminator
    Undecoded,  // the instruction would not decode or lift
    Unmapped,   // the target is not mapped, or not executable
    Budget,     // a limit in RegionOptions was reached
};

std::string_view to_string(RegionExit exit) noexcept;

// A lifted instruction kept alongside its step so translation need not lift
// it again. Reuse is valid only while the instruction bytes, architecture and
// fragment optimization mode still match what it was lifted from.
struct RetainedRegionFragment {
    std::shared_ptr<const sem::Fragment> fragment; // immutable, shared with caches
    std::vector<std::uint8_t> encoding;            // the bytes it was lifted from
    Arch arch;
    bool optimized; // sem::Lifter::optimizes_fragments() at lift time
};

// One decoded instruction of a region.
struct RegionStep {
    std::uint64_t address = 0;
    std::uint32_t length = 0;
    std::string disassembly;
    // Where control goes next, as far as it is statically known. Empty when
    // the walk stopped here (see `exits`).
    std::vector<std::uint64_t> successors;
    // A `call` whose target was followed, or a `ret` that went back to a
    // pushed address: the flow is ordinary, the mnemonic is not.
    bool synthetic_flow = false;
    // Set when RegionOptions::retain_fragments was on.
    std::optional<RetainedRegionFragment> retained;
};

// The native extent of one handler: its instructions and where the walk
// stopped.
struct Region {
    std::uint64_t entry = 0;
    // By address, so the region reads in address order and an instruction
    // reached along several paths appears once.
    std::map<std::uint64_t, RegionStep> steps;
    // Where the walk stopped, by the address of the instruction that ended
    // it. A region normally has one Dispatch exit; several mean the handler
    // dispatches from more than one place.
    std::map<std::uint64_t, RegionExit> exits;

    bool complete() const noexcept;  // no Budget / Undecoded / Unmapped exit
    std::size_t size() const noexcept { return steps.size(); }
    // Addresses of the computed transfers (RegionExit::Dispatch).
    std::vector<std::uint64_t> dispatches() const;
};

// Caller-owned preparation cache. Reuse requires the same native address,
// architecture, optimization mode and current instruction bytes. It stores
// immutable instruction semantics and their static control decoding, never a
// region's visited set, budget outcome, or guest state.
// A cache is confined to one recovery thread; copies of retained fragments
// remain valid after the cache is destroyed. Saturation only disables inserts.
class RegionFragmentCache {
public:
    explicit RegionFragmentCache(std::size_t capacity = 32768) : capacity_(capacity) {}
    std::size_t size() const noexcept { return fragments_.size(); }
    std::uint64_t hits() const noexcept { return hits_; }
    std::uint64_t misses() const noexcept { return misses_; }
private:
    friend Result<Region> recover_region(const sem::Lifter &, const image::BinaryImage &,
                                         std::uint64_t, const RegionOptions &, RegionFragmentCache *);
    std::size_t capacity_;
    struct StaticControl {
        // Preserve FFI encounter order, including duplicates: the bounded
        // recovery worklist must see exactly the same insertion sequence.
        std::vector<std::uint64_t> targets;
        bool synthetic_flow = false;
        std::optional<RegionExit> terminal;
    };
    struct CachedFragment {
        RetainedRegionFragment retained;
        std::optional<std::string> disassembly;
        // Call/return interpretation is independent of all recovery budgets.
        std::array<std::optional<StaticControl>, 2> control;
    };
    std::map<std::uint64_t, CachedFragment> fragments_;
    std::uint64_t hits_ = 0, misses_ = 0;
};

// Recovers the region at `entry`. Fails only when nothing could be decoded
// at `entry`; a walk that runs into a limit returns the region it has, with
// the limit recorded in `exits`.
Result<Region> recover_region(const sem::Lifter &lifter, const image::BinaryImage &image,
                              std::uint64_t entry, const RegionOptions &options = {},
                              RegionFragmentCache *fragments = nullptr);

// Include direct-call continuations as potential native entries. Returns still
// dispatch through their actual loaded target; discovery never assumes that a
// callee returns normally. Intended for native obfuscation helpers, bounded by
// the same total instruction/state limits as an ordinary region.
Result<Region> recover_call_region(const sem::Lifter &lifter, const image::BinaryImage &image,
                                   std::uint64_t entry, const RegionOptions &options = {});

} // namespace taroo::devirt
