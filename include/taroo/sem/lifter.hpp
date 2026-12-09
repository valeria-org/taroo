#pragma once

// Thin C++23 facade over Architectura's archsem.hpp, the first stage of the
// lifting pipeline: machine code -> archsem RTL.
//
// archsem decodes an instruction into a Fragment: a list of typed RTL Nodes
// (register reads/writes, arithmetic, memory accesses, intrinsics) plus a
// Control describing where execution continues. Discovery strings Fragments
// into Blocks and Blocks into a Function (a CFG). lift/translator.cpp then
// turns each Node into LLVM IR.
//
// archsem.hpp reports failures with exceptions; this layer converts them to
// taroo::Result so no exception escapes into code that may sit under LLVM
// frames. archsem's view types (Node, Register, FragmentRef, ...) are
// non-owning and cheap, so they are re-exported unchanged. Note that
// sem::Register (an archsem register *access descriptor*: name, identity,
// slice) is not arch::Register (an entry of taroo's register table).

#include "taroo/core/arch.hpp"
#include "taroo/core/error.hpp"
#include "taroo/image/image.hpp"

#include <archsem.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace taroo::sem {

using archsem::Control;
using archsem::Fragment;
using archsem::FragmentRef;
using archsem::Memory;
using archsem::Node;
using archsem::NodeKind;
using archsem::Register;
using archsem::RegisterRole;
using archsem::ValueId;

using archsem::BitAnalysis;
using archsem::BitDemand;
using archsem::BitEffects;
using archsem::Block;
using archsem::Function;
using archsem::Terminator;
using archsem::TerminatorKind;

// Options for Lifter::create().
struct LiftOptions {
    // Run archsem's typed simplifier/optimizer over the lifted RTL.
    bool optimize = true;
};

// Options for Lifter::discover(); translated to archsem::DiscoveryOptions.
struct DiscoverOptions {
    // Decode only instructions starting in [first, second).
    std::optional<std::pair<std::uint64_t, std::uint64_t>> scope;
    // Further ranges decoding may enter when `scope` is set (out-of-line
    // chunks of the function).
    std::vector<std::pair<std::uint64_t, std::uint64_t>> extra_scopes;
    // Block entries no normal edge reaches (exception handlers, ...).
    std::vector<std::uint64_t> additional_entries;
    // Return the partial CFG when discovery stops early (the function then
    // reports !complete()).
    bool keep_partial = true;
    // Only let archsem read executable memory.
    bool executable_only = true;
    std::uint64_t max_instructions = 0; // 0: archsem default
    std::uint64_t max_blocks = 0;       // 0: archsem default
};

// True when the linked archsem library speaks the ABI archsem.h was built for.
bool abi_compatible() noexcept;

// taroo's architecture enum in archsem's terms.
archsem::Arch to_archsem(Arch arch) noexcept;

// The archsem decoder extensions taroo enables for `arch`. Unset options
// enable every extension a library declares, so a newer Architectura would
// silently change how ordinary code lifts (architectura#22 added GCS, Apple
// and range-prefetch to AArch64's set: BL/RET then lift as guarded-stack
// operations and scalar FP takes Apple AFP rules). taroo targets generic
// guest code and supplies none of those guest bindings, so AArch64 is pinned
// to the extensions it was validated with. x86-64 keeps every extension.
std::optional<std::vector<std::string>> archsem_extensions(Arch arch);

// LifterOptions for `arch` with archsem_extensions(arch) and `optimize`.
// Every archsem::Lifter taroo builds goes through this.
archsem::LifterOptions archsem_lifter_options(Arch arch, bool optimize = false);

// Exception-free wrappers around archsem's register and repeat bit-fact
// analyses (C ABI 4.12+): demanded input bits, known-zero/known-one output
// bits, and unsigned output value ranges.
Result<BitAnalysis> bit_analysis(const FragmentRef &fragment);
Result<BitEffects> bit_effects(const FragmentRef &fragment, const BitDemand &demand = {});
Result<BitEffects> bit_effects(const BitAnalysis &analysis, const BitDemand &demand = {});
Result<BitAnalysis> repeat_bit_analysis(const FragmentRef &root, const FragmentRef &body,
                                        const FragmentRef &latch);
Result<BitEffects> repeat_bit_effects(const FragmentRef &root, const FragmentRef &body,
                                      const FragmentRef &latch, const BitDemand &demand = {});

// Owns an archsem lifter. Immutable after creation and safe to share across
// threads (archsem guarantees this for lifters).
class Lifter {
public:
    // Fails when the archsem library's ABI does not match the header or
    // archsem cannot build a lifter for `arch`.
    static Result<Lifter> create(Arch arch, const LiftOptions &options = {});

    Arch arch() const noexcept { return arch_; }
    bool optimizes_fragments() const noexcept { return optimize_; }

    // Decode and lift the first instruction of `bytes` at `address`.
    Result<Fragment> lift_instruction(std::span<const std::uint8_t> bytes,
                                      std::uint64_t address) const;

    // Lift a REP-prefixed instruction into its reusable repeat bit-fact analysis.
    Result<BitAnalysis> repeat_bit_analysis(std::span<const std::uint8_t> bytes,
                                            std::uint64_t address) const;

    // Recover the CFG of the function at `entry` from `image`. With
    // options.keep_partial, a failure part-way still returns the function
    // (which then reports !complete()) instead of an error.
    Result<Function> discover(const image::BinaryImage &image, std::uint64_t entry,
                              const DiscoverOptions &options = {}) const;

private:
    Lifter(Arch arch, std::unique_ptr<archsem::Lifter> raw,
           std::unique_ptr<archsem::Lifter> unoptimized, bool optimize)
        : arch_(arch), optimize_(optimize), raw_(std::move(raw)), unoptimized_(std::move(unoptimized)) {}

    Arch arch_;
    bool optimize_;
    std::unique_ptr<archsem::Lifter> raw_;
    // Set when raw_ optimizes. When archsem's function-level optimizer fails
    // (Status::LiftFailed) and returns no function, discovery retries with
    // this lifter. That only happens without keep_partial: with it, archsem
    // already returns the function as the passes before the failing one left
    // it, which is complete and correct, only less optimized.
    std::unique_ptr<archsem::Lifter> unoptimized_;
};

} // namespace taroo::sem
