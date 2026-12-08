#pragma once

// Shared exercise routine for the ELF, PE/COFF, and Mach-O libFuzzer harnesses.
//
// Feeds mutated bytes to taroo::image::load_memory() and, whenever an image
// loads successfully, queries every public accessor (segments, reads at
// boundary/wrapping addresses, symbols, imports, exports, pointers, seeds,
// unwind handlers) so any out-of-bounds read, integer overflow, or crash in
// loader or BinaryImage surfaces immediately under libFuzzer + ASan.

#include "taroo/image/loader.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace taroo::fuzz {

inline void exercise_image(const taroo::image::BinaryImage &img) {
    (void)img.format();
    (void)img.arch();
    (void)img.image_base();
    (void)img.entry_point();

    std::array<std::uint8_t, 16> scratch{};
    for (const auto &seg : img.segments()) {
        (void)img.read(seg.address, scratch);
        if (seg.size > 0) {
            const std::uint64_t end = seg.address + (seg.size - 1);
            (void)img.read(end, scratch);
        }
        (void)img.is_mapped(seg.address);
        (void)img.is_executable(seg.address);
        (void)img.segment_at(seg.address);
    }
    // Boundary / overflow probe reads.
    (void)img.read(0, scratch);
    (void)img.read(std::numeric_limits<std::uint64_t>::max() - 4, scratch);

    for (const auto &imp : img.imports()) {
        (void)img.import_at_slot(imp.slot);
        if (imp.stub) (void)img.import_at_stub(*imp.stub);
    }
    for (const auto &exp : img.exports()) (void)img.is_mapped(exp.address);
    for (const auto &sym : img.symbols()) (void)img.is_mapped(sym.address);
    for (const auto &[slot, target] : img.pointers()) {
        (void)img.is_mapped(slot);
        (void)img.is_mapped(target);
    }
    for (const auto &seed : img.seeds()) (void)img.is_mapped(seed.address);
    for (const auto &uh : img.unwind_handlers()) (void)img.is_mapped(uh.begin);
}

inline void fuzz_load(const std::uint8_t *data, std::size_t size, const char *name,
                      taroo::image::LoadOptions options = {}) {
    if (size > (1u << 20)) return; // cap single fuzz input at 1 MiB to avoid OOM noise
    std::vector<std::uint8_t> bytes(data, data + size);
    if (auto img = taroo::image::load_memory(std::move(bytes), name, options))
        exercise_image(*img);
}

} // namespace taroo::fuzz
