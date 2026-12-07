#pragma once

// Facade over bitwright (bit-vector expressions, verified simplification,
// LLVM IR translation validation). bitwright.hpp throws; this layer returns
// taroo::Result. When taroo is configured with TAROO_WITH_BITWRIGHT=OFF every
// call fails with ErrorCode::Unsupported.

#include "taroo/core/error.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace taroo::expr {

// True when taroo was built with bitwright (TAROO_HAS_BITWRIGHT).
bool bitwright_available() noexcept;
// The linked bitwright library's version string, or "disabled".
std::string bitwright_version();

// Which bitwright engine simplify() runs.
enum class SimplifyPreset {
    Standard,
    Deobfuscate, // adds MBA / equality-saturation passes
};

// Parses `text` in bitwright's expression syntax (untyped symbols default to
// `width` bits), simplifies it, and prints the result.
Result<std::string> simplify(std::string_view text, std::uint16_t width,
                             SimplifyPreset preset = SimplifyPreset::Standard);

// The outcome of validate_llvm(), counted per function.
struct ValidationReport {
    std::string text;            // bitwright's human-readable report
    std::uint32_t valid = 0;     // refinement proved
    std::uint32_t invalid = 0;   // counterexample found
    std::uint32_t undecided = 0; // neither proved nor refuted

    // Every function validated, and there was at least one: an empty module
    // is not "all valid".
    bool all_valid() const { return invalid == 0 && undecided == 0 && valid > 0; }
};

// Translation validation of LLVM IR: checks that each function in `target`
// refines the same-named function in `source`. With `target` empty, checks
// @tgt against @src within `source`.
Result<ValidationReport> validate_llvm(std::string_view source, std::string_view target = {});

} // namespace taroo::expr
