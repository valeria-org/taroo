#pragma once

// Host implementation of taroo's runtime ABI (taroo/lift/runtime.hpp) for
// running lifted code under ORC JIT in tests: a sparse byte memory, fault /
// stop recording, an exclusive monitor and a block budget.
//
// Lifted state-passing functions take (State *, mem token). Under the JIT the
// mem token points to a JitMemory: define_runtime() binds every __taroo_*
// callback to a host routine that reads, writes or records into it. The
// difftests (difftest.hpp, clean_difftest.hpp) read the recorded flags after
// each call to decide whether a run can be compared.

#include "taroo/image/image.hpp"

#include <llvm/ExecutionEngine/Orc/LLJIT.h>

#include <cstdint>
#include <optional>
#include <set>
#include <vector>
#include <span>
#include <string_view>
#include <string>
#include <unordered_map>
#include <utility>

namespace taroo::testing {

// Guest memory and run-time flags behind the `mem` token. Tests preset
// `bytes`, `image`, `zeros` and `ticks_left` before a call and read the flags
// afterwards.
struct JitMemory {
    // Bytes the test preset or the lifted code stored (read and write
    // callbacks).
    std::unordered_map<std::uint64_t, std::uint8_t> bytes;
    // Addresses the lifted code stored to (put); the difftest compares these.
    std::set<std::uint64_t> written;
    const image::BinaryImage *image = nullptr; // contents behind unwritten bytes
    // [begin, end) ranges that read as zeros when unwritten (scratch buffers).
    std::vector<std::pair<std::uint64_t, std::uint64_t>> zeros;
    // Blocks the code may still enter (__taroo_tick, with block_budget lifts).
    std::uint64_t ticks_left = ~0ull;
    bool budget_out = false; // __taroo_tick found ticks_left at zero
    bool faulted = false;    // __taroo_fault: an architectural fault (#GP, #DE, ...)
    bool stopped = false;    // __taroo_stop: the lift cannot continue (a noreturn call returned, ...)
    bool opaque = false;     // an opaque intrinsic without a model or an indirect call ran
    std::optional<std::uint64_t> unresolved; // __taroo_unresolved: the dispatcher found no function there
    std::optional<std::uint64_t> stop_site;  // the first fault or stop's guest address
    std::optional<std::pair<std::uint64_t, std::uint64_t>> monitor; // exclusive monitor: address, size
    // Some read touched memory nothing wrote and the image does not map
    // (an address made up from an argument). Set by get().
    mutable bool wild = false;
    std::string reason; // why the run faulted, stopped or went opaque

    // One byte: written or preset, else the image's, else zero (and `wild`
    // unless inside `zeros`).
    std::uint8_t get(std::uint64_t address) const;
    // Stores one byte and records it in `written`.
    void put(std::uint64_t address, std::uint8_t value);

    // Backs unwritten memory with `image`, with relocated pointer slots
    // holding their relocated values (as a loader would leave them).
    void attach(const image::BinaryImage &image);
};

// Hint intrinsics without architectural effect (pause, prefetch): the
// translator lowers them to nothing.
bool is_hint_intrinsic(std::string_view name);

// A deterministic host model of the opaque intrinsics tests can compare
// (x86.cpuid, x86.xgetbv): one 64-bit limb per argument and result. Shared by
// the JIT runtime and the difftest's reference machine so both sides agree.
// False for intrinsics without a model.
bool has_opaque_model(std::string_view name);
bool emulate_opaque(std::string_view name, std::span<const std::uint64_t> args,
                    std::span<std::uint64_t> results);

// Defines the runtime symbols (and the libm / compiler-rt entry points
// codegen may call) in `jit`'s main dylib. The `mem` token lifted code
// receives must point to a JitMemory.
llvm::Error define_runtime(llvm::orc::LLJIT &jit);

// The libm / compiler-rt / libc entry points codegen may call (i128
// division, fmod, memcpy, ...), by name, with their host addresses. The JIT's
// process-symbol search cannot find them under a static CRT.
// define_compiler_support defines those not in `skip` (names a module
// defines itself).
std::vector<std::pair<std::string, std::uint64_t>> compiler_support_symbols();
llvm::Error define_compiler_support(llvm::orc::LLJIT &jit, const std::set<std::string> &skip = {});

} // namespace taroo::testing
