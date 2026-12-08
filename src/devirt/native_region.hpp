#pragma once

// The shared, append-only native function behind NativeHandlerCache.
//
// Handlers of one VM overlap heavily: they share decode tails and dispatch
// code. Rather than lift each handler on its own, append_native_region adds
// a handler's instructions to one unoptimized function, one block per native
// instruction, reusing blocks already there. Each append is a transaction:
// if any new instruction cannot be appended safely, nothing is changed.

#include "taroo/devirt/lift.hpp"
#include <map>
#include <optional>
#include <vector>

namespace llvm { class BasicBlock; }

namespace taroo::devirt::detail {

// Internal, append-only cache body. The bound module/layout/lifter/image must
// outlive this storage and remain unchanged. No guest state is retained.
struct NativeRegionStorage {
    llvm::Function *function = nullptr;
    llvm::BasicBlock *unreached = nullptr;
    std::map<std::uint64_t, llvm::BasicBlock *> blocks;
    struct Shape {
        std::uint32_t length = 0;
        std::vector<std::uint64_t> successors;
        bool synthetic_flow = false;
        std::optional<RegionExit> exit;
        std::vector<std::uint8_t> encoding;
        std::vector<bool> successor_present;
    };
    std::map<std::uint64_t, Shape> shapes;
    const llvm::Module *module = nullptr;
    const lift::StateLayout *layout = nullptr;
    const sem::Lifter *lifter = nullptr;
    const image::BinaryImage *image = nullptr;
};

struct NativeRegionAppend {
    llvm::Function *function = nullptr;
    llvm::BasicBlock *entry = nullptr;
    std::size_t new_native_instructions = 0;
};

// Budget-free regions only, with exactly the ordinary unoptimized translator
// (no concrete stores, optimization, image folding, or stack rewriting). Reuse
// requires identical encoding and static edges. New blocks must have no setup
// allocation or cross-native SSA dependency. On rejection, the existing body
// and its maps are unchanged; callers may use ordinary lift_region instead.
Result<NativeRegionAppend> append_native_region(
    llvm::Module &module, const lift::StateLayout &layout,
    const sem::Lifter &lifter, const image::BinaryImage &image,
    const Region &region, std::string_view name, NativeRegionStorage &storage);

} // namespace taroo::devirt::detail
