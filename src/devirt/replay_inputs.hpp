#pragma once

// Seeding a saved entry state before handler replays.
//
// When explore_paths, recover_guest_cfg or recover_block_semantics replay one
// handler once per fork arm, every replay starts from a copy of the same
// saved entry. prepare_replay_inputs writes the options' register values and
// return address into that entry, and creates its symbolic inputs once, so
// all sibling replays share them.

#include "taroo/devirt/eval.hpp"
#include "taroo/lift/state.hpp"
#include <algorithm>
#include <format>
#if TAROO_HAS_BITWRIGHT
#include <bitwright.hpp>
#endif

namespace taroo::devirt::detail {

// Materialize inputs in the saved entry, before disposable evaluations are
// cloned. A fresh symbol created only in a discarded replay cannot be reused
// by its siblings, even though their arenas share immutable expression nodes.
inline Result<void> prepare_replay_inputs(ByteStore &memory, const lift::StateLayout &layout,
                                  const EvalOptions &options) {
#if TAROO_HAS_BITWRIGHT
    try {
#endif
    for (const auto &[reg, value] : options.registers)
        memory.write(options.state_base + layout.offset_of(reg),
            static_cast<unsigned>(std::min<std::uint64_t>(8, layout.store_size_of(reg))), value);
    if (options.seed_return_address && options.return_address)
        if (auto sp = memory.read(options.state_base + layout.offset_of(layout.registers().stack_pointer()), 8))
            memory.write(*sp, 8, *options.return_address);
    if (!symbolic_evaluation_available()) return {};
    auto materialize = [&](std::uint64_t at, std::uint64_t bytes) {
        for (std::uint64_t offset = 0; offset < bytes; offset += 64)
            memory.ensure_semantic_inputs(at + offset,
                static_cast<unsigned>(std::min<std::uint64_t>(64, bytes - offset)));
    };
    std::uint64_t cursor = 0;
    for (std::uint32_t reg = 0; reg < layout.registers().registers().size(); ++reg) {
        const auto offset = layout.offset_of(reg);
        const auto bytes = layout.store_size_of(reg);
        // Joins inspect aligned eight-byte words. Missing padding beside a
        // flag or an x87 field would make even identical entries look changed.
        materialize(options.state_base + cursor, offset - cursor);
        // Some architectures expose fields wider than the semantic API's
        // 512-bit limit. Preserve their byte correlation within each chunk.
        materialize(options.state_base + offset, bytes);
        cursor = offset + bytes;
    }
    materialize(options.state_base + cursor, layout.size() - cursor);
    // Also cover the surrounding join words for an unaligned state base.
    const auto prefix = options.state_base & 7;
    if (prefix) materialize(options.state_base - prefix, prefix);
    const auto end = options.state_base + layout.size();
    if (end & 7) materialize(end, 8 - (end & 7));
    return {};
#if TAROO_HAS_BITWRIGHT
    } catch (const bitwright::Error &error) {
        return make_error(ErrorCode::Incomplete, std::format("replay input materialization: {}", error.what()));
    }
#endif
}

} // namespace taroo::devirt::detail
