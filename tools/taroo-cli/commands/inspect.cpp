// Inspection subcommands for the taroo CLI: version, info, disasm, cfg, state,
// regcheck, and simplify.

#include "args.hpp"
#include "commands.hpp"

#include "taroo/arch/register_file.hpp"
#include "taroo/expr/bitwright.hpp"
#include "taroo/image/loader.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/lift/state.hpp"
#include "taroo/sem/dump.hpp"
#include "taroo/sem/lifter.hpp"
#include "taroo/sem/registers.hpp"
#include "taroo/testing/difftest.hpp"

#include <llvm/Config/llvm-config.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <format>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace taroo::cli {

namespace {

// Bytes regcheck sweeps from a seed whose symbol carries no size.
constexpr std::uint64_t kSeedSweepBytes = 256;

} // namespace

int cmd_version(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo version\n"
        "\n"
        "Print taroo, LLVM, archsem, and bitwright versions and run a module self-check.";
    auto parsed = parse_args(raw_args);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.error.empty()) return usage_error(kUsage, parsed.error);
    if (!parsed.positionals.empty())
        return usage_error(kUsage, std::format("unexpected argument '{}'", parsed.positionals.front()));

    std::println("taroo 0.1.0");
    std::println("  LLVM        {}", LLVM_VERSION_STRING);
    std::println("  archsem ABI header v{}, library v{} ({})", ARCHSEM_ABI_VERSION,
                 archsem_abi_version(), taroo::sem::abi_compatible() ? "compatible" : "MISMATCH");
    std::println("  bitwright   {}", taroo::expr::bitwright_version());

    llvm::LLVMContext context;
    auto module = taroo::lift::create_module(context, "self-check", taroo::Arch::X86_64);
    const bool broken = llvm::verifyModule(*module, &llvm::errs());
    std::println("  LLVM module self-check: {}", broken ? "FAILED" : "ok");
    return broken || !taroo::sem::abi_compatible() ? 1 : 0;
}

int cmd_info(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo info <file> [--arch <arch>] [--no-eh-frame]\n"
        "                         [--seeds] [--imports] [--exports] [--all]\n"
        "\n"
        "Inspect binary format, segments, symbols, imports, exports, and seeds.";
    constexpr std::array<OptionSpec, 4> kOptions = {{
        {"--seeds", OptionKind::Flag},
        {"--imports", OptionKind::Flag},
        {"--exports", OptionKind::Flag},
        {"--all", OptionKind::Flag},
    }};
    auto parsed = parse_file_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.args) return usage_error(kUsage, parsed.error);
    if (!parsed.args->rest.empty())
        return usage_error(kUsage, std::format("unexpected argument '{}'", parsed.args->rest.front()));

    auto image = load_or_report(*parsed.args);
    if (!image) return 1;
    const bool all = parsed.args->has("--all");

    std::println("{}: {} {}", image->name(), taroo::image::to_string(image->format()),
                 taroo::to_string(image->arch()));
    std::println("  base   0x{:x}", image->image_base());
    if (auto entry = image->entry_point()) std::println("  entry  0x{:x}", *entry);
    std::println("  segments:");
    for (const auto &segment : image->segments())
        std::println("    {:<12} 0x{:012x}-0x{:012x} {} file=0x{:x}", segment.name,
                     segment.address, segment.end(), taroo::image::perm_string(segment.perms),
                     segment.data.size());
    std::println("  symbols {}, imports {}, exports {}, pointer slots {}, seeds {}, unwind handlers {}, "
                 "function chunks {}",
                 image->symbols().size(), image->imports().size(), image->exports().size(),
                 image->pointer_slots().size(), image->seeds().size(), image->unwind_handlers().size(),
                 image->function_chunks().size());
    if (!image->needed_libraries().empty()) {
        auto needed = image->needed_libraries();
        const std::size_t shown = all ? needed.size() : std::min<std::size_t>(needed.size(), 8);
        std::print("  needs:");
        for (std::size_t i = 0; i < shown; ++i) std::print(" {}", needed[i]);
        if (shown < needed.size()) std::print(" ... (+{})", needed.size() - shown);
        std::println("");
    }

    if (all || parsed.args->has("--imports")) {
        std::println("  imports:");
        for (const auto &import : image->imports()) {
            std::string name = import.name.empty() && import.ordinal
                                   ? std::format("#{}", *import.ordinal)
                                   : import.name;
            std::print("    slot 0x{:x}", import.slot);
            if (import.stub) std::print(" stub 0x{:x}", *import.stub);
            std::println("  {}!{}{}", import.module, name, import.delay_loaded ? " (delay)" : "");
        }
    }
    if (all || parsed.args->has("--exports")) {
        std::println("  exports:");
        for (const auto &exp : image->exports())
            std::println("    0x{:x} {}{}", exp.address, exp.name,
                         exp.forwarder.empty() ? "" : " -> " + exp.forwarder);
    }
    if (all || parsed.args->has("--seeds")) {
        std::println("  seeds:");
        for (const auto &seed : image->seeds())
            std::println("    0x{:x}{} [{}] {}", seed.address,
                         seed.size ? std::format(" +0x{:x}", *seed.size) : "",
                         taroo::image::seed_sources_string(seed.sources),
                         image->name_for(seed.address).value_or(""));
    } else {
        std::uint32_t counts[32] = {};
        for (const auto &seed : image->seeds())
            for (unsigned bit = 0; bit < 32; ++bit)
                if (seed.sources & (1u << bit)) ++counts[bit];
        std::print("  seed sources:");
        for (unsigned bit = 0; bit < 32; ++bit)
            if (counts[bit])
                std::print(" {}={}", taroo::image::seed_sources_string(1u << bit), counts[bit]);
        std::println("");
    }
    return 0;
}

int cmd_disasm(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo disasm [--raw] [--addr <hex>] [--bit-facts] [--drop-flags]\n"
        "                    <x86-64|aarch64> <hex bytes...>\n"
        "\n"
        "Decode raw instruction bytes into archsem semantic RTL.";
    constexpr std::array<OptionSpec, 4> kOptions = {{
        {"--raw", OptionKind::Flag},
        {"--bit-facts", OptionKind::Flag},
        {"--drop-flags", OptionKind::Flag},
        {"--addr", OptionKind::Value},
    }};
    auto parsed = parse_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.error.empty()) return usage_error(kUsage, parsed.error);

    std::uint64_t address = 0x1000;
    if (auto addr_str = parsed.value("--addr")) {
        auto value = parse_hex(*addr_str);
        if (!value) return usage_error(kUsage, std::format("invalid hex address '{}'", *addr_str));
        address = *value;
    }
    if (parsed.positionals.size() < 2)
        return usage_error(kUsage, "architecture and hex bytes are required");

    auto arch = parse_arch(parsed.positionals[0]);
    if (!arch)
        return usage_error(kUsage, std::format("unknown architecture '{}'", parsed.positionals[0]));

    std::vector<std::uint8_t> bytes;
    for (std::size_t i = 1; i < parsed.positionals.size(); ++i)
        if (!append_bytes(parsed.positionals[i], bytes))
            return usage_error(kUsage, std::format("invalid hex bytes '{}'", parsed.positionals[i]));

    const bool optimize = !parsed.has("--raw");
    const bool bit_facts = parsed.has("--bit-facts");
    const bool drop_flags = parsed.has("--drop-flags");

    auto lifter = taroo::sem::Lifter::create(*arch, {.optimize = optimize});
    if (!lifter) {
        std::println(stderr, "error: {}: {}", taroo::to_string(lifter.error().code),
                     lifter.error().message);
        return 1;
    }

    // Lift sequentially until the bytes run out.
    std::span<const std::uint8_t> rest(bytes);
    while (!rest.empty()) {
        auto fragment = lifter->lift_instruction(rest, address);
        if (!fragment) {
            std::println(stderr, "error: {}: {}", taroo::to_string(fragment.error().code),
                         fragment.error().message);
            return 1;
        }
        std::print("{}", taroo::sem::dump(*fragment));
        if (bit_facts) {
            auto demand = drop_flags ? taroo::sem::BitDemand::drop_flags() : taroo::sem::BitDemand::all();
            if (auto fx = taroo::sem::bit_effects(*fragment, demand))
                std::print("{}", taroo::sem::dump_bit_effects(*fx));
            else
                std::println("  bit-facts: unavailable ({})", fx.error().message);
        }
        const std::uint32_t length = fragment->length();
        if (length == 0 || length > rest.size()) break;
        rest = rest.subspan(length);
        address += length;
    }
    return 0;
}

int cmd_cfg(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo cfg <file> [<hex address|symbol>] [--arch <arch>] [--no-eh-frame]\n"
        "                        [--raw] [--nodes]\n"
        "\n"
        "Discover and print one native function's control-flow graph.";
    constexpr std::array<OptionSpec, 2> kOptions = {{
        {"--raw", OptionKind::Flag},
        {"--nodes", OptionKind::Flag},
    }};
    auto parsed = parse_file_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.args) return usage_error(kUsage, parsed.error);
    if (parsed.args->rest.size() > 1)
        return usage_error(kUsage, std::format("unexpected argument '{}'", parsed.args->rest[1]));

    auto image = load_or_report(*parsed.args);
    if (!image) return 1;

    std::optional<std::uint64_t> entry = image->entry_point();
    if (!parsed.args->rest.empty()) entry = resolve_address(*image, parsed.args->rest.front());
    if (!entry) {
        std::println(stderr, "error: no such address or symbol");
        return 1;
    }

    auto lifter =
        taroo::sem::Lifter::create(image->arch(), {.optimize = !parsed.args->has("--raw")});
    if (!lifter) {
        std::println(stderr, "error: {}", lifter.error().message);
        return 1;
    }
    auto function = lifter->discover(*image, *entry);
    if (!function) {
        std::println(stderr, "error: {}: {}", taroo::to_string(function.error().code),
                     function.error().message);
        return 1;
    }

    const bool verbose = parsed.args->has("--nodes");
    std::size_t instructions = 0;
    for (taroo::sem::Block block : function->blocks()) {
        std::println("block {} @ 0x{:x} -> {}", block.id(), block.start_address(),
                     archsem::to_string(block.terminator().kind()));
        for (taroo::sem::FragmentRef fragment : block.fragments()) {
            ++instructions;
            if (verbose)
                std::print("{}", taroo::sem::dump(fragment));
            else
                std::println("  0x{:x}  {}", fragment.address().value_or(0),
                             fragment.disassembly());
        }
    }
    std::println("{} blocks, {} instructions, complete: {}", function->blocks().size(),
                 instructions, function->complete() ? "yes" : "no");
    return 0;
}

int cmd_state(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo state <x86-64|aarch64>\n"
        "\n"
        "Print the LLVM State struct layout for an architecture.";
    auto parsed = parse_args(raw_args);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.error.empty()) return usage_error(kUsage, parsed.error);
    if (parsed.positionals.size() != 1)
        return usage_error(kUsage, "expected exactly one architecture argument");

    auto arch = parse_arch(parsed.positionals[0]);
    if (!arch)
        return usage_error(kUsage, std::format("unknown architecture '{}'", parsed.positionals[0]));

    const auto &file = taroo::arch::RegisterFile::get(*arch);
    llvm::LLVMContext context;
    taroo::lift::StateLayout layout(context, file);
    std::println("{}: {} registers, {} bytes", layout.type()->getName().str(),
                 file.registers().size(), layout.size());
    for (std::uint32_t i = 0; i < file.registers().size(); ++i) {
        const auto &reg = file.at(i);
        std::println("  [{:3}] +0x{:04x} {:<16} i{:<5} {:<12} bank={} role={} cid=0x{:x}", i,
                     layout.offset_of(i), reg.name, reg.bits, taroo::arch::to_string(reg.cls),
                     reg.key.bank, static_cast<unsigned>(reg.key.role), reg.key.cid);
    }
    return 0;
}

// Register-coverage sweep: lifts random encodings (and, with --file, every
// seed of a binary) and checks each fragment's register accesses against the
// register file.
int cmd_regcheck(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo regcheck <x86-64|aarch64> [--random <n>] [--seed <s>]\n"
        "                                       [--file <path>] [--raw]\n"
        "\n"
        "Audit lifted instruction register accesses against the register file.";
    constexpr std::array<OptionSpec, 4> kOptions = {{
        {"--random", OptionKind::Value},
        {"--seed", OptionKind::Value},
        {"--file", OptionKind::Value},
        {"--raw", OptionKind::Flag},
    }};
    auto parsed = parse_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.error.empty()) return usage_error(kUsage, parsed.error);
    if (parsed.positionals.size() != 1)
        return usage_error(kUsage, "expected exactly one architecture argument");

    auto arch = parse_arch(parsed.positionals[0]);
    if (!arch)
        return usage_error(kUsage, std::format("unknown architecture '{}'", parsed.positionals[0]));

    std::uint64_t random = 0;
    std::uint64_t seed = 1;
    std::string path;
    if (auto v = parsed.value("--random")) {
        auto n = parse_decimal<std::uint64_t>(*v);
        if (!n) return usage_error(kUsage, std::format("invalid --random value '{}'", *v));
        random = *n;
    }
    if (auto v = parsed.value("--seed")) {
        auto s = parse_decimal<std::uint64_t>(*v);
        if (!s) return usage_error(kUsage, std::format("invalid --seed value '{}'", *v));
        seed = *s;
    }
    if (auto v = parsed.value("--file")) path = std::string(*v);
    const bool optimize = !parsed.has("--raw");
    if (random == 0 && path.empty()) random = 100000;

    auto lifter = taroo::sem::Lifter::create(*arch, {.optimize = optimize});
    if (!lifter) {
        std::println(stderr, "error: {}", lifter.error().message);
        return 1;
    }
    const auto &file = taroo::arch::RegisterFile::get(*arch);
    taroo::sem::RegisterSweep sweep(file);
    std::size_t attempted = 0;

    std::mt19937_64 rng(seed);
    for (std::uint64_t n = 0; n < random; ++n) {
        std::array<std::uint8_t, taroo::testing::kMaxX86InstructionBytes> bytes{};
        std::size_t len = bytes.size();
        if (*arch == taroo::Arch::X86_64) {
            taroo::testing::random_x86_encoding(rng, bytes);
        } else {
            const std::uint32_t word = static_cast<std::uint32_t>(rng());
            std::memcpy(bytes.data(), &word, 4);
            len = 4;
        }
        ++attempted;
        if (auto fragment = lifter->lift_instruction({bytes.data(), len}, 0x100000))
            sweep.add(*fragment);
    }

    if (!path.empty()) {
        auto image = taroo::image::load_file(path, {.arch = *arch});
        if (!image) {
            std::println(stderr, "error: {}", image.error().message);
            return 1;
        }
        for (const auto &seed_entry : image->seeds()) {
            std::uint64_t address = seed_entry.address;
            // Bytes left to sweep, counted rather than compared against an
            // end address: a seed near 2^64 (or a huge symbol size) would
            // make that end wrap. 0 - address is the room left below 2^64.
            std::uint64_t remaining = seed_entry.size.value_or(kSeedSweepBytes);
            if (address != 0) remaining = std::min<std::uint64_t>(remaining, 0 - address);
            while (remaining > 0) {
                std::array<std::uint8_t, 16> bytes{};
                const std::size_t len =
                    static_cast<std::size_t>(std::min<std::uint64_t>(bytes.size(), remaining));
                if (!image->read(address, {bytes.data(), len})) break;
                ++attempted;
                auto fragment = lifter->lift_instruction({bytes.data(), len}, address);
                if (!fragment || fragment->length() == 0 || fragment->length() > remaining) break;
                sweep.add(*fragment);
                address += fragment->length();
                remaining -= fragment->length();
            }
        }
    }

    const std::size_t touched = static_cast<std::size_t>(std::ranges::count(sweep.touched(), true));
    std::println("{}: {} candidates, {} lifted, {} register accesses, {}/{} registers touched",
                 taroo::to_string(*arch), attempted, sweep.fragments(), sweep.accesses_checked(),
                 touched, file.registers().size());
    std::print("  untouched:");
    for (std::uint32_t i = 0; i < file.registers().size(); ++i)
        if (!sweep.touched()[i]) std::print(" {}", file.at(i).name);
    std::println("");
    std::println("  issues: {}", sweep.issues().size());
    for (const auto &[issue, entry] : sweep.issues())
        std::println("    {:>7}x {}   (e.g. {})", entry.count, issue, entry.example);
    return sweep.issues().empty() ? 0 : 1;
}

int cmd_simplify(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo simplify [--width <bits>] [--deobfuscate] <expression...>\n"
        "\n"
        "Simplify a bit-vector expression with bitwright.";
    constexpr std::array<OptionSpec, 2> kOptions = {{
        {"--width", OptionKind::Value},
        {"--deobfuscate", OptionKind::Flag},
    }};
    // Allow tokens like -x or -1 inside expressions without treating them as unknown options.
    auto parsed = parse_args(raw_args, kOptions, /*unknown_as_positional=*/true);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.error.empty()) return usage_error(kUsage, parsed.error);

    std::uint16_t width = 64;
    if (auto v = parsed.value("--width")) {
        auto parsed_width = parse_decimal<std::uint16_t>(*v);
        if (!parsed_width || *parsed_width == 0)
            return usage_error(kUsage, std::format("invalid --width value '{}'", *v));
        width = *parsed_width;
    }
    const auto preset = parsed.has("--deobfuscate") ? taroo::expr::SimplifyPreset::Deobfuscate
                                                    : taroo::expr::SimplifyPreset::Standard;

    std::string text;
    for (std::string_view token : parsed.positionals) {
        if (!text.empty()) text += ' ';
        text += token;
    }
    if (text.empty()) return usage_error(kUsage, "an expression is required");

    auto result = taroo::expr::simplify(text, width, preset);
    if (!result) {
        std::println(stderr, "error: {}: {}", taroo::to_string(result.error().code),
                     result.error().message);
        return 1;
    }
    std::println("{}", *result);
    return 0;
}

} // namespace taroo::cli
