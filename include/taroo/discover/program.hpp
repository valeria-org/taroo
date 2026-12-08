#pragma once

// Program-wide function discovery: a worklist over function entries that
// starts from the image's seeds (and exception handlers), follows direct
// calls and tail jumps, resolves jump tables (re-discovering functions with
// the new block entries), adds functions only taken by address (code
// references and relocated code pointers), bounds functions that ran into a
// neighbour, and infers noreturn functions. The result, a Program, is what
// lifting and the analyses work from.

#include "taroo/core/error.hpp"
#include "taroo/discover/exceptions.hpp"
#include "taroo/discover/jump_tables.hpp"
#include "taroo/sem/lifter.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace taroo::image {
class BinaryImage;
}

namespace taroo::discover {

// Why an address is believed to start a function, beyond image seeds.
enum class FoundBy : std::uint32_t {
    Seed = 1u << 0,        // image seed (see FunctionInfo::seed_sources)
    Call = 1u << 1,        // target of a direct call
    TailJump = 1u << 2,    // direct jump out of another function
    CodePointer = 1u << 3, // relocated pointer slot into executable memory
    CodeReference = 1u << 4, // a constant in lifted code (lea of a function)
    ExceptionHandler = 1u << 5, // filter / termination handler / funclet from unwind data
};

// Everything discovery knows about one function. Addresses are guest
// virtual addresses; "site" keys are the address of the jump or call
// instruction.
struct FunctionInfo {
    std::uint64_t entry = 0;
    std::uint32_t found_by = 0;     // FoundBy bits (why this is a function)
    std::uint32_t seed_sources = 0; // image::SeedSource bits, for FoundBy::Seed
    // The recovered CFG; empty when discovery failed (see `error`).
    std::optional<sem::Function> cfg;
    std::string error; // when discovery failed (or a later rediscovery did)
    JumpTargets jump_tables; // resolved jump tables: targets are blocks of this function
    std::set<std::uint64_t> callees;      // direct call targets
    // Calls through an import slot (`call [__imp_X]`): call site → slot.
    std::map<std::uint64_t, std::uint64_t> import_calls;
    std::set<std::uint64_t> tail_targets; // direct jumps out of the function
    JumpTargets pointer_tail_calls;       // jumps through code-pointer tables
    std::map<std::uint64_t, std::uint64_t> import_tail_calls; // jump site → import slot
    std::vector<std::uint64_t> unresolved_indirect_jumps; // jump instruction addresses
    // The jump-table targets agree with a re-derivation on the final CFG
    // (false: the closure check gave up after a few rediscoveries).
    bool closure_stable = true;
    // Handlers the function's unwind data names; the in_function() ones are
    // additional block entries of its CFG.
    std::vector<ExceptionHandler> handlers;
    bool noreturn = false;
    // Discovery was bounded to [entry, scope_end) because the unbounded CFG
    // ran into another function.
    std::optional<std::uint64_t> scope_end;

    // Whether a CFG was recovered.
    bool ok() const { return cfg.has_value(); }
};

// What discover_program follows, and how far.
struct DiscoveryOptions {
    // Which image seeds to start from (image::SeedSource bits). Dropping
    // Symbol / ExceptionTable simulates a stripped binary.
    std::uint32_t seed_sources = ~0u;
    bool follow_calls = true;
    bool follow_tail_jumps = true;
    bool code_pointers = true;
    bool code_references = true; // constants in code that address executable memory
    bool resolve_jump_tables = true;
    // Handlers from unwind data (see exception_handlers): handler functions
    // as seeds, in-function handlers as additional block entries.
    bool exception_handlers = true;
    // Cap on the number of functions; addresses found past it are dropped.
    std::size_t max_functions = 100000;
    unsigned threads = 0; // CFG recovery threads (0: one per hardware thread)
    JumpTableOptions jump_tables;
};

// The discovered functions of one image, by entry address. Built only by
// discover_program; keeps a pointer to the image, which must outlive it.
class Program {
public:
    const image::BinaryImage &image() const noexcept { return *image_; }
    const std::map<std::uint64_t, FunctionInfo> &functions() const noexcept { return functions_; }
    // The function starting at `entry`, if discovered (with or without a CFG).
    const FunctionInfo *function(std::uint64_t entry) const;
    // The function whose blocks contain `address`, if any.
    const FunctionInfo *containing(std::uint64_t address) const;

private:
    friend Result<Program> discover_program(const image::BinaryImage &, const DiscoveryOptions &);

    // The rest of a block's extent, keyed by its start in block_ranges_.
    struct BlockRange {
        std::uint64_t end = 0;      // one past the block's last instruction
        std::uint64_t function = 0; // entry of the function the block belongs to
    };

    const image::BinaryImage *image_ = nullptr;
    std::map<std::uint64_t, FunctionInfo> functions_;
    // Block start → its end and function, for containing().
    std::map<std::uint64_t, BlockRange> block_ranges_;
};

// Discovers the functions of `image`. Fails only when no lifter exists for
// the image's architecture; a function whose CFG could not be recovered is
// still listed, with ok() false and an error. The Program refers to `image`,
// which must outlive it.
Result<Program> discover_program(const image::BinaryImage &image,
                                 const DiscoveryOptions &options = {});

// Whether an imported function named `name` never returns (exit, abort,
// __cxa_throw, _CxxThrowException, ...). The name matches as given, or with
// one leading '_' removed (the underscore Mach-O prepends to C symbols).
bool is_noreturn_import(std::string_view name) noexcept;

} // namespace taroo::discover
