#pragma once

// A VM handler region as LLVM IR, with the VM's own bookkeeping concrete.
//
// Inside a region every edge is statically known (that is what ends one), so
// the region lifts to a plain LLVM function over the State: one block per
// guest instruction, wired by the region's own successor edges, no runtime
// dispatch on the program counter. The function returns the guest address
// control goes to next, which at the region's dispatch is the value the VM
// computed -- the one number the next stage needs.
//
// Registers named in `concrete` are stored before the body runs. A handler's
// bytecode pointer, rolling key and stack pointer are path-determined, so
// giving them their values is what makes the rest fold: the decode and key
// arithmetic becomes constants, the slot addresses become constants, and the
// protector's opaque predicates and junk arithmetic go with them. What
// survives optimization is the handler's actual effect on symbolic slot
// values.

#include "taroo/core/error.hpp"
#include "taroo/devirt/region.hpp"
#include "taroo/image/image.hpp"
#include "taroo/lift/state.hpp"
#include "taroo/sem/lifter.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <string_view>

namespace llvm {
class Function;
class Module;
} // namespace llvm

namespace taroo::devirt {

struct RegionLiftDiagnostics {
    std::uint64_t reused_fragments = 0;
    std::uint64_t fresh_fragment_lifts = 0;
};

struct RegionLiftOptions {
    // Register values to store before the body, by parent register index.
    std::map<std::uint32_t, std::uint64_t> concrete;
    // Fold loads from non-writable image memory to what the image holds, so
    // reads of the bytecode stream become constants. The protector cannot
    // write there, and a region is lifted to be read, not run.
    bool fold_image_reads = true;
    // Give the stack real LLVM memory: an alloca standing for the window
    // around the concrete stack pointer, with the runtime read/write calls at
    // constant addresses inside it rewritten to loads and stores on it.
    // Without this the addresses are constants but the accesses are still
    // opaque calls, so nothing forwards a store to the load that reads it
    // back and the decode chain cannot fold. Needs the stack pointer in
    // `concrete`. The window is seeded from runtime memory at entry, and
    // its stores are private to the region: they are not written back.
    // Accesses move onto it only while no runtime write has an address that
    // has not folded yet (see StackWindow in src/devirt/lift.cpp).
    bool stack_memory = true;
    std::uint64_t stack_below = 4096; // bytes below the stack pointer the window covers
    std::uint64_t stack_above = 1024; // and above (the caller's frame)
    // -O2 and MBA folding after building (the point of the exercise).
    bool optimize = true;
    bool deobfuscate = true;
    // Optional exact loop summary; independent of MBA/bitwright support.
    bool fold_carry_loops = false;
    // Exact internal dispatch: if a computed target names a supplied native
    // entry in this region, continue there. Every other target is returned
    // unchanged to the caller, including unexpected or modified return PCs.
    std::vector<std::uint64_t> internal_dispatch_targets;
    // Lift bounded leaf helpers separately and inline their exact native
    // semantics at direct call sites. Unexpected return PCs remain exits.
    bool inline_small_calls = false;
    // A known static successor beyond discovery is a continuation, not a
    // proved machine fault. Return its exact PC so a native walk can resume.
    bool preserve_static_frontiers = false;
    // Passive counters; no instructions or symbolic state are inspected.
    RegionLiftDiagnostics *fragment_diagnostics = nullptr;
};

// `i64 @<name>(ptr %state, ptr %mem)`: runs the region and returns the guest
// address control goes to next. A region may have several dispatches; the
// return is whichever one this path reached. A path that faults returns
// `kRegionFault`.
constexpr std::uint64_t kRegionFault = ~0ull;

Result<llvm::Function *> lift_region(llvm::Module &module, const lift::StateLayout &layout,
                                     const sem::Lifter &lifter, const image::BinaryImage &image,
                                     const Region &region, std::string_view name,
                                     const RegionLiftOptions &options = {});

// Convenience: the registers a protector keeps its bookkeeping in, by name,
// resolved against the layout's register file. Unknown names are ignored.
std::map<std::uint32_t, std::uint64_t> concrete_registers(
    const lift::StateLayout &layout, const std::map<std::string, std::uint64_t> &by_name);

// `registers` plus the control state a thread starts with
// (arch::user_mode_environment: SSE/AVX enabled in CR0/CR4/XCR0, default
// MXCSR and x87 control word) where `registers` does not set it. Without
// it, archsem's SSE and AVX semantics take their #UD/#NM paths.
std::map<std::uint32_t, std::uint64_t> with_user_environment(
    const lift::StateLayout &layout, std::map<std::uint32_t, std::uint64_t> registers);

} // namespace taroo::devirt
