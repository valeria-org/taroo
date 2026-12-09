// sem::Lifter: taroo's entry point into Architectura's archsem.
//
// This file turns machine code into archsem RTL: lift_instruction() lifts a
// single instruction into a Fragment, and discover() recovers a whole
// function's CFG (a Function of Blocks of Fragments) from a BinaryImage. Every
// archsem failure, thrown or returned, becomes a taroo::Result here, so no
// exception escapes into callers that may sit under LLVM frames.

#include "taroo/sem/lifter.hpp"

#include <format>
#include <string>

namespace taroo::sem {
namespace {

ErrorCode to_error_code(archsem::Status status) noexcept {
    switch (status) {
    case archsem::Status::InvalidArgument: return ErrorCode::InvalidArgument;
    case archsem::Status::DecodeFailed: return ErrorCode::DecodeFailed;
    case archsem::Status::Unsupported: return ErrorCode::Unsupported;
    case archsem::Status::LiftFailed: return ErrorCode::LiftFailed;
    case archsem::Status::Incomplete: return ErrorCode::Incomplete;
    default: return ErrorCode::Internal;
    }
}

// The taroo error for a failed archsem call at `address`: "0x<address>: <message>",
// falling back to the status name when archsem gave no message.
template <class T>
std::unexpected<Error> error_from(const archsem::Result<T> &result, std::uint64_t address) {
    std::string message =
        result.message.empty() ? std::string(archsem::to_string(result.status)) : result.message;
    return make_error(to_error_code(result.status), std::format("0x{:x}: {}", address, message));
}

// True when every byte of [address, address + len) lies in an executable
// segment. Walks the segments with a count of remaining bytes, so a span
// that runs past 2^64 is rejected instead of wrapping to low addresses.
bool executable_range(const image::BinaryImage &image, std::uint64_t address, std::uint64_t len) {
    while (len != 0) {
        const image::Segment *segment = image.segment_at(address);
        if (segment == nullptr || !image::has(segment->perms, image::Perm::Execute)) return false;
        std::uint64_t available = segment->size - (address - segment->address); // > 0: contains()
        if (available >= len) return true;
        if (address + available < address) return false; // the span wraps past 2^64
        address += available;
        len -= available;
    }
    return true;
}

// An archsem code source reading from `image`, which must outlive it. With
// `executable_only`, a read fails unless every requested byte is executable.
archsem::Image make_archsem_image(const image::BinaryImage &image, bool executable_only) {
    return archsem::Image::reader(
        [&image, executable_only](std::uint64_t address, std::uint8_t *out, std::size_t len) {
            if (executable_only && !executable_range(image, address, len)) return false;
            return image.read(address, std::span<std::uint8_t>(out, len));
        });
}

archsem::DiscoveryOptions to_discovery_options(const DiscoverOptions &options) {
    archsem::DiscoveryOptions raw;
    raw.keep_partial = options.keep_partial;
    raw.additional_entries = options.additional_entries;
    raw.scope = options.scope;
    raw.extra_scopes = options.extra_scopes;
    raw.max_instructions = options.max_instructions;
    raw.max_blocks = options.max_blocks;
    return raw;
}

} // namespace

bool abi_compatible() noexcept { return archsem::abi_current(); }

archsem::Arch to_archsem(Arch arch) noexcept {
    switch (arch) {
    case Arch::X86_64: return archsem::Arch::X86_64;
    case Arch::AArch64: return archsem::Arch::AArch64;
    }
    return archsem::Arch::X86_64;
}

std::optional<std::vector<std::string>> archsem_extensions(Arch arch) {
    switch (arch) {
    case Arch::X86_64: return std::nullopt;
    case Arch::AArch64:
        // AArch64's set before architectura#22. Leave out gcs, apple_* and
        // rprfm until taroo models guarded control stacks, Apple CPUs and
        // range prefetch.
        return std::vector<std::string>{
            "neon", "fp", "lse", "flagm", "flagm2", "hinte", "pauth_lr", "lsc64b",
            "cflt", "sve_lrcpc", "xs", "tlbios", "tlbirange", "tlbiw", "tlbid", "d128",
            "rme", "lrcpc", "lrcpc2", "lrcpc3", "lscp", "cpa", "pcdphint"};
    }
    return std::nullopt;
}

archsem::LifterOptions archsem_lifter_options(Arch arch, bool optimize) {
    archsem::LifterOptions options(optimize);
    options.extensions = archsem_extensions(arch);
    return options;
}

Result<BitAnalysis> bit_analysis(const FragmentRef &fragment) {
    try {
        return fragment.bit_analysis();
    } catch (const archsem::Error &error) {
        return make_error(to_error_code(error.status()), error.what());
    }
}

Result<BitEffects> bit_effects(const FragmentRef &fragment, const BitDemand &demand) {
    try {
        return fragment.bit_effects(demand);
    } catch (const archsem::Error &error) {
        return make_error(to_error_code(error.status()), error.what());
    }
}

Result<BitEffects> bit_effects(const BitAnalysis &analysis, const BitDemand &demand) {
    try {
        return analysis.effects(demand);
    } catch (const archsem::Error &error) {
        return make_error(to_error_code(error.status()), error.what());
    }
}

Result<BitAnalysis> repeat_bit_analysis(const FragmentRef &root, const FragmentRef &body,
                                        const FragmentRef &latch) {
    try {
        return archsem::repeat_bit_analysis(root, body, latch);
    } catch (const archsem::Error &error) {
        return make_error(to_error_code(error.status()), error.what());
    }
}

Result<BitEffects> repeat_bit_effects(const FragmentRef &root, const FragmentRef &body,
                                      const FragmentRef &latch, const BitDemand &demand) {
    try {
        return archsem::repeat_bit_effects(root, body, latch, demand);
    } catch (const archsem::Error &error) {
        return make_error(to_error_code(error.status()), error.what());
    }
}

Result<Lifter> Lifter::create(Arch arch, const LiftOptions &options) {
    if (!abi_compatible())
        return make_error(ErrorCode::Internal,
                          std::format("archsem ABI mismatch: header {}.{}, library {}.{}",
                                      ARCHSEM_ABI_VERSION, ARCHSEM_ABI_MINOR_VERSION,
                                      archsem_abi_version(), archsem_abi_minor_version()));
    try {
        auto raw = std::make_unique<archsem::Lifter>(to_archsem(arch),
                                                     archsem_lifter_options(arch, options.optimize));
        std::unique_ptr<archsem::Lifter> unoptimized;
        if (options.optimize)
            unoptimized = std::make_unique<archsem::Lifter>(to_archsem(arch),
                                                            archsem_lifter_options(arch, false));
        return Lifter(arch, std::move(raw), std::move(unoptimized), options.optimize);
    } catch (const archsem::Error &error) {
        return make_error(to_error_code(error.status()), error.what());
    }
}

Result<Fragment> Lifter::lift_instruction(std::span<const std::uint8_t> bytes,
                                          std::uint64_t address) const {
    if (bytes.empty()) return make_error(ErrorCode::InvalidArgument, "no bytes to lift");
    archsem::Result<Fragment> result = raw_->try_lift(bytes.data(), bytes.size(), address);
    // Match discover()'s fallback: when archsem's fragment optimizer fails
    // (e.g. AArch64 2048-bit SVE register writes exceeding MAX_BITS=512;
    // valeria-org/architectura#19), retry with the unoptimized lifter.
    if ((!result || !result.value) && unoptimized_ && result.status == archsem::Status::LiftFailed)
        result = unoptimized_->try_lift(bytes.data(), bytes.size(), address);
    if (!result || !result.value) return error_from(result, address);
    return std::move(*result.value);
}

Result<BitAnalysis> Lifter::repeat_bit_analysis(std::span<const std::uint8_t> bytes,
                                                std::uint64_t address) const {
    if (bytes.empty()) return make_error(ErrorCode::InvalidArgument, "no bytes to lift");
    try {
        return raw_->repeat_bit_analysis(bytes.data(), bytes.size(), address);
    } catch (const archsem::Error &error) {
        return make_error(to_error_code(error.status()),
                          std::format("0x{:x}: {}", address, error.what()));
    }
}

Result<Function> Lifter::discover(const image::BinaryImage &image, std::uint64_t entry,
                                  const DiscoverOptions &options) const {
    if (image.arch() != arch_)
        return make_error(ErrorCode::InvalidArgument,
                          std::format("image is {}, lifter is {}", to_string(image.arch()),
                                      to_string(arch_)));
    archsem::DiscoveryOptions raw = to_discovery_options(options);
    try {
        archsem::Image source = make_archsem_image(image, options.executable_only);
        archsem::Result<Function> result = raw_->try_discover(source, entry, raw);
        // Without keep_partial an optimizer failure returns no function at
        // all; retry without the optimizer (see unoptimized_).
        if (!result.value && unoptimized_ && result.status == archsem::Status::LiftFailed)
            result = unoptimized_->try_discover(source, entry, raw);
        if (result.value) return std::move(*result.value);
        return error_from(result, entry);
    } catch (const archsem::Error &error) {
        return make_error(to_error_code(error.status()), error.what());
    }
}

} // namespace taroo::sem
