#pragma once

// Entry points that turn a file (or bytes in memory) into a BinaryImage: the
// first step of every taroo command. The format is detected from the
// contents; src/image/{coff,elf,macho}.cpp hold the per-format loaders.

#include "taroo/core/error.hpp"
#include "taroo/image/image.hpp"

#include <filesystem>
#include <optional>
#include <vector>

namespace taroo::image {

struct LoadOptions {
    // Selects the slice of a universal Mach-O. Must match the file otherwise.
    std::optional<Arch> arch;
    // Parse ELF / Mach-O .eh_frame for function seeds and LSDA unwind
    // handlers. When false (parsing can be slow on very large binaries) the
    // image has no UnwindTable seeds and no unwind_handlers() from .eh_frame,
    // so exception-handler discovery finds nothing there.
    bool unwind_seeds = true;
};

// Loads PE/COFF, ELF (64-bit little-endian) and Mach-O (64-bit, including
// universal) executables and shared libraries for x86-64 and AArch64.
// Segment data points into the file, which the image keeps mapped.
Result<BinaryImage> load_file(const std::filesystem::path &path, const LoadOptions &options = {});
// The same, for a file already in memory; `name` is used in messages.
Result<BinaryImage> load_memory(std::vector<std::uint8_t> bytes, std::string name,
                                const LoadOptions &options = {});

// A flat blob mapped RWX at `base`, with an Entry seed at `entry` if given.
// For shellcode and tests; cannot fail.
BinaryImage load_raw(std::vector<std::uint8_t> bytes, Arch arch, std::uint64_t base,
                     std::optional<std::uint64_t> entry = std::nullopt);

} // namespace taroo::image
