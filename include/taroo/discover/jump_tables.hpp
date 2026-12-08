#pragma once

// Jump-table resolution: bounds the index of an indirect jump from the lifted
// and optimized function, then evaluates the target expression for every
// index value against the image.

#include "taroo/core/error.hpp"

#include <cstdint>
#include <map>
#include <vector>

namespace archsem {
class Function;
}
namespace taroo::image {
class BinaryImage;
}
namespace taroo::sem {
using archsem::Function;
}

namespace taroo::discover {

struct JumpTableOptions {
    std::uint64_t max_cases = 1024; // larger index ranges are left unresolved
    // Table-extent scanning: for an indirect jump whose index has no static
    // bound, read consecutive table slots from the base until an entry is not
    // valid code, and take those as the cases. This recovers control-flow
    // flattening dispatchers (an opaque state index), but it is UNSOUND — it
    // assumes the index never exceeds the table, which a program may violate
    // (see the stale-bound closure test) — so it is off by default and meant
    // for deobfuscating hostile binaries, not for sound analysis.
    bool extent_scan = false;
};

// Jump instruction address → its possible targets (sorted, unique,
// executable). Indirect jumps that do not resolve are absent.
using JumpTargets = std::map<std::uint64_t, std::vector<std::uint64_t>>;

struct ResolvedJumps {
    // Jump tables: targets are blocks of this function.
    JumpTargets tables;
    // Jumps through tables of relocated code pointers (tail calls through
    // function-pointer arrays): targets are other functions.
    JumpTargets tail_calls;
    // Jumps through an import slot (IAT / GOT entry of an undefined symbol):
    // jump site → slot address.
    std::map<std::uint64_t, std::uint64_t> import_tail_calls;
};

// Resolves the indirect jumps of `function`. Already-resolved sites in
// `known` are translated as switches first, so tables nested behind
// resolved ones are reachable.
Result<ResolvedJumps> resolve_jump_tables(const sem::Function &function,
                                          const image::BinaryImage &image,
                                          const JumpTargets &known = {},
                                          const JumpTableOptions &options = {});

} // namespace taroo::discover
