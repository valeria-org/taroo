#pragma once

// The instruction set architectures taroo can load, lift and devirtualize.
// Every stage of the pipeline (loader, lifter, discovery) is parameterized
// by one of these.

#include <optional>
#include <string_view>

namespace taroo {

// A supported ISA. Both are 64-bit and little-endian.
enum class Arch {
    X86_64,
    AArch64,
};

// Canonical spelling: "x86-64" or "aarch64".
std::string_view to_string(Arch arch) noexcept;

// Parses an architecture name as a user types it on the command line.
// Accepts common spellings, case-insensitively: x86-64, x86_64, x64, amd64,
// aarch64, arm64. nullopt for anything else.
std::optional<Arch> parse_arch(std::string_view name) noexcept;

} // namespace taroo
