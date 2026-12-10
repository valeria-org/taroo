// Differential testing subcommands for the taroo CLI: difftest, fndifftest,
// cleantest, and analysis-difftest.

#include "args.hpp"
#include "commands.hpp"

#include "taroo/analysis/facts.hpp"
#include "taroo/analysis/program_module.hpp"
#include "taroo/testing/analysis_difftest.hpp"
#include "taroo/testing/clean_difftest.hpp"
#include "taroo/testing/difftest.hpp"

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace taroo::cli {

// Single instructions against archsem's reference machine: random encodings
// (--random <n>) or the given hex encodings.
int cmd_difftest(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo difftest <x86-64|aarch64> [--random <n>] [--seed <s>]\n"
        "                                       [--raw] [--states <n>] [<hex bytes>...]\n"
        "\n"
        "Differential-test lifted single instructions against archsem's reference machine.";
    constexpr std::array<OptionSpec, 4> kOptions = {{
        {"--random", OptionKind::Value},
        {"--seed", OptionKind::Value},
        {"--states", OptionKind::Value},
        {"--raw", OptionKind::Flag},
    }};
    auto parsed = parse_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.error.empty()) return usage_error(kUsage, parsed.error);
    if (parsed.positionals.empty()) return usage_error(kUsage, "architecture is required");

    auto arch = parse_arch(parsed.positionals[0]);
    if (!arch)
        return usage_error(kUsage, std::format("unknown architecture '{}'", parsed.positionals[0]));

    taroo::testing::DiffOptions options;
    options.arch = *arch;
    options.optimize = !parsed.has("--raw");

    std::uint64_t random = 0;
    if (auto v = parsed.value("--random")) {
        auto n = parse_decimal<std::uint64_t>(*v);
        if (!n) return usage_error(kUsage, std::format("invalid --random value '{}'", *v));
        random = *n;
    }
    if (auto v = parsed.value("--seed")) {
        auto s = parse_decimal<std::uint64_t>(*v);
        if (!s) return usage_error(kUsage, std::format("invalid --seed value '{}'", *v));
        options.seed = *s;
    }
    if (auto v = parsed.value("--states")) {
        auto n = parse_decimal<std::size_t>(*v);
        if (!n) return usage_error(kUsage, std::format("invalid --states value '{}'", *v));
        options.states = *n;
    }

    std::vector<std::vector<std::uint8_t>> fixed;
    for (std::size_t i = 1; i < parsed.positionals.size(); ++i) {
        std::vector<std::uint8_t> bytes;
        if (!append_bytes(parsed.positionals[i], bytes))
            return usage_error(kUsage, std::format("invalid hex bytes '{}'", parsed.positionals[i]));
        fixed.push_back(std::move(bytes));
    }

    if (random == 0 && fixed.empty()) random = 10000;
    auto source = fixed.empty() ? taroo::testing::random_candidates(*arch, options.seed, random)
                                : taroo::testing::fixed_candidates(std::move(fixed));
    auto report = taroo::testing::run_difftest(options, source);
    if (!report) {
        std::println(stderr, "error: {}", report.error().message);
        return 1;
    }
    std::print("{}", taroo::testing::format_report(*report));
    return report->failed == 0 ? 0 : 1;
}

// Whole functions of a binary against archsem's reference machine: the named
// functions, or the first --limit <n> seeds.
int cmd_fndifftest(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo fndifftest <file> [<address|symbol>...] [--arch <arch>] [--no-eh-frame]\n"
        "                               [--opt] [--abi] [--raw] [--limit <n>] [--states <n>]\n"
        "\n"
        "Differential-test lifted functions against archsem's reference machine.";
    constexpr std::array<OptionSpec, 5> kOptions = {{
        {"--opt", OptionKind::Flag},
        {"--abi", OptionKind::Flag},
        {"--raw", OptionKind::Flag},
        {"--limit", OptionKind::Value},
        {"--states", OptionKind::Value},
    }};
    auto parsed = parse_file_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.args) return usage_error(kUsage, parsed.error);

    std::size_t limit = 200;
    if (auto v = parsed.args->value("--limit")) {
        auto n = parse_decimal<std::size_t>(*v);
        if (!n) return usage_error(kUsage, std::format("invalid --limit value '{}'", *v));
        limit = *n;
    }
    std::optional<std::size_t> states;
    if (auto v = parsed.args->value("--states")) {
        auto n = parse_decimal<std::size_t>(*v);
        if (!n) return usage_error(kUsage, std::format("invalid --states value '{}'", *v));
        states = *n;
    }

    auto image = load_or_report(*parsed.args);
    if (!image) return 1;

    taroo::testing::DiffOptions options;
    options.arch = image->arch();
    options.optimize = !parsed.args->has("--raw");
    options.optimize_ir = parsed.args->has("--opt");
    options.abi_flags_dead = parsed.args->has("--abi");
    if (states) options.states = *states;

    std::vector<std::uint64_t> entries;
    if (!parsed.args->rest.empty()) {
        // Every name must resolve (a typo must not pass as an empty run), and
        // each function is tested once: two candidates of one entry would
        // share a JIT symbol in one module.
        for (std::string_view name : parsed.args->rest) {
            auto address = resolve_address(*image, name);
            if (!address) {
                std::println(stderr, "error: no such address or symbol: {}", name);
                return 1;
            }
            if (std::ranges::find(entries, *address) == entries.end()) entries.push_back(*address);
        }
    } else {
        for (const auto &seed : image->seeds())
            if (entries.size() < limit) entries.push_back(seed.address);
    }

    auto report = taroo::testing::run_function_difftest(options, *image, entries);
    if (!report) {
        std::println(stderr, "error: {}", report.error().message);
        return 1;
    }
    std::print("{}", taroo::testing::format_report(*report));
    return report->failed == 0 ? 0 : 1;
}

// Clean IR against the state-passing lift, called with the same arguments.
int cmd_cleantest(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo cleantest <file> [--arch <arch>] [--no-eh-frame] [--extent-scan]\n"
        "                       [--c [--clang <path>] [--keep-c <out.c>]]\n"
        "\n"
        "Differential-test clean native IR against the state-passing lift.\n"
        "--c tests the clean IR's C translation (recompile --c) instead, compiled by clang.";
    constexpr std::array<OptionSpec, 4> kOptions = {{
        {"--extent-scan", OptionKind::Flag},
        {"--c", OptionKind::Flag},
        {"--clang", OptionKind::Value},
        {"--keep-c", OptionKind::Value},
    }};
    auto parsed = parse_file_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.args) return usage_error(kUsage, parsed.error);
    if (!parsed.args->rest.empty())
        return usage_error(kUsage, std::format("unexpected argument '{}'", parsed.args->rest.front()));

    auto image = load_or_report(*parsed.args);
    if (!image) return 1;
    auto program = discover_or_report(*image, *parsed.args);
    if (!program) return 1;

    llvm::LLVMContext context;
    taroo::analysis::ProgramLiftOptions options;
    options.analysis_markers = true;
    auto analysis = taroo::analysis::lift_program(context, *program, options);
    if (!analysis) {
        std::println(stderr, "error: {}", analysis.error().message);
        return 1;
    }
    auto facts = taroo::analysis::analyze(*program, *analysis->module);
    taroo::testing::CleanDiffOptions test_options;
    test_options.through_c = parsed.args->has("--c");
    if (auto clang = parsed.args->value("--clang")) test_options.clang_path = std::string(*clang);
    if (auto keep = parsed.args->value("--keep-c")) test_options.keep_c = std::string(*keep);
    auto report = taroo::testing::run_clean_difftest(*program, facts, test_options);
    if (!report) {
        std::println(stderr, "error: {}", report.error().message);
        return 1;
    }
    std::print("{}", taroo::testing::format_report(*report));
    std::fflush(stdout);
    return report->failed == 0 ? 0 : 1;
}

// Randomized C differential test of signature recovery, lift_clean, and
// stack promotion against archsem's reference machine.
int cmd_analysis_difftest(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo analysis-difftest [--seed <s>] [--cases <n>] [--runs <n>]\n"
        "                               [--target <abi>] [--opt <0,1,2>]\n"
        "                               [--clang <path>] [--lld-dir <dir>] [--keep <dir>]\n"
        "\n"
        "Differential-test signature recovery, clean IR, and stack promotion on generated C.";
    constexpr std::array<OptionSpec, 8> kOptions = {{
        {"--seed", OptionKind::Value},
        {"--cases", OptionKind::Value},
        {"--runs", OptionKind::Value},
        {"--target", OptionKind::Value},
        {"--opt", OptionKind::Value},
        {"--clang", OptionKind::Value},
        {"--lld-dir", OptionKind::Value},
        {"--keep", OptionKind::Value},
    }};
    auto parsed = parse_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.error.empty()) return usage_error(kUsage, parsed.error);
    if (!parsed.positionals.empty())
        return usage_error(kUsage, std::format("unexpected argument '{}'", parsed.positionals.front()));

    using taroo::testing::TargetAbi;
    taroo::testing::AnalysisDiffOptions options;
    options.cases = 5;
    options.runs_per_function = 4;

    if (auto v = parsed.value("--seed")) {
        auto n = parse_decimal<std::uint64_t>(*v);
        if (!n) return usage_error(kUsage, std::format("invalid --seed value '{}'", *v));
        options.seed = *n;
    }
    if (auto v = parsed.value("--cases")) {
        auto n = parse_decimal<std::size_t>(*v);
        if (!n || *n == 0)
            return usage_error(kUsage, std::format("invalid --cases value '{}'", *v));
        options.cases = *n;
    }
    if (auto v = parsed.value("--runs")) {
        auto n = parse_decimal<std::size_t>(*v);
        if (!n) return usage_error(kUsage, std::format("invalid --runs value '{}'", *v));
        options.runs_per_function = *n;
    }
    if (auto v = parsed.value("--clang")) options.clang_path = std::string(*v);
    for (std::string_view dir : parsed.values("--lld-dir")) options.lld_dirs.emplace_back(dir);
    if (auto v = parsed.value("--keep")) {
        options.keep_failures = true;
        options.work_dir = std::string(*v);
    }
    if (auto v = parsed.value("--target")) {
        options.targets.clear();
        if (*v == "all") {
            options.targets = {TargetAbi::X64SysV, TargetAbi::X64Win64, TargetAbi::AArch64SysV};
        } else if (*v == "x86_64-sysv" || *v == "sysv") {
            options.targets.push_back(TargetAbi::X64SysV);
        } else if (*v == "x86_64-win64" || *v == "win64") {
            options.targets.push_back(TargetAbi::X64Win64);
        } else if (*v == "aarch64-sysv" || *v == "aarch64") {
            options.targets.push_back(TargetAbi::AArch64SysV);
        } else {
            return usage_error(kUsage, std::format("unknown --target '{}'", *v));
        }
    }
    if (auto v = parsed.value("--opt")) {
        if (v->empty()) return usage_error(kUsage, "invalid --opt value");
        options.opt_levels.clear();
        std::string_view rest = *v;
        while (!rest.empty()) {
            const std::size_t comma = rest.find(',');
            const std::string_view part =
                comma == std::string_view::npos ? rest : rest.substr(0, comma);
            auto level = parse_decimal<int>(part);
            if (!level || *level < 0 || *level > 3)
                return usage_error(kUsage, std::format("invalid optimization level '{}'", part));
            options.opt_levels.push_back(*level);
            if (comma == std::string_view::npos) break;
            rest.remove_prefix(comma + 1);
        }
    }

    auto report = taroo::testing::run_analysis_difftest(options);
    if (!report) {
        std::println(stderr, "error: {}", report.error().message);
        return 1;
    }
    std::print("{}", taroo::testing::format_report(*report));
    return (report->signature_mismatches == 0 && report->execution_failed == 0 &&
            report->stack_promo_failed == 0)
               ? 0
               : 1;
}

} // namespace taroo::cli
