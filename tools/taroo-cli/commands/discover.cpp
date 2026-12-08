// Whole-program discovery and static analysis subcommands for the taroo CLI:
// discover and analyze.

#include "args.hpp"
#include "commands.hpp"

#include "taroo/analysis/export.hpp"
#include "taroo/analysis/facts.hpp"
#include "taroo/analysis/program_module.hpp"
#include "taroo/arch/register_file.hpp"
#include "taroo/discover/program.hpp"

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#include <optional>
#include <print>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace taroo::cli {

// Program-wide discovery. --stripped drops symbol / exception-table /
// unwind seeds and then scores the result against them as ground truth.
int cmd_discover(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo discover <file> [--arch <arch>] [--no-eh-frame]\n"
        "                             [--stripped] [--list] [--no-jump-tables] [--extent-scan]\n"
        "\n"
        "Discover functions, CFGs, jump tables, and exception handlers across a binary.";
    constexpr std::array<OptionSpec, 4> kOptions = {{
        {"--stripped", OptionKind::Flag},
        {"--list", OptionKind::Flag},
        {"--no-jump-tables", OptionKind::Flag},
        {"--extent-scan", OptionKind::Flag},
    }};
    auto parsed = parse_file_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.args) return usage_error(kUsage, parsed.error);
    if (!parsed.args->rest.empty())
        return usage_error(kUsage, std::format("unexpected argument '{}'", parsed.args->rest.front()));

    auto image = load_or_report(*parsed.args);
    if (!image) return 1;

    using taroo::image::SeedSource;
    constexpr std::uint32_t truth_sources = static_cast<std::uint32_t>(SeedSource::Symbol) |
                                            static_cast<std::uint32_t>(SeedSource::ExceptionTable) |
                                            static_cast<std::uint32_t>(SeedSource::UnwindTable);
    const bool stripped = parsed.args->has("--stripped");
    const bool list = parsed.args->has("--list");
    taroo::discover::DiscoveryOptions options;
    if (stripped) options.seed_sources = ~truth_sources;
    options.resolve_jump_tables = !parsed.args->has("--no-jump-tables");
    options.jump_tables.extent_scan = parsed.args->has("--extent-scan");

    auto program = taroo::discover::discover_program(*image, options);
    if (!program) {
        std::println(stderr, "error: {}", program.error().message);
        return 1;
    }

    std::size_t ok = 0, failed = 0, tables = 0, unresolved = 0, noreturn = 0, handlers = 0;
    for (const auto &[entry, info] : program->functions()) {
        if (info.ok())
            ++ok;
        else
            ++failed;
        handlers += info.handlers.size();
        tables += info.jump_tables.size();
        unresolved += info.unresolved_indirect_jumps.size();
        noreturn += info.noreturn ? 1 : 0;
        if (!list) continue;
        std::string by;
        using taroo::discover::FoundBy;
        auto add = [&](FoundBy bit, std::string_view name) {
            if (info.found_by & static_cast<std::uint32_t>(bit))
                by += (by.empty() ? "" : "|") + std::string(name);
        };
        add(FoundBy::Seed, "seed");
        add(FoundBy::Call, "call");
        add(FoundBy::TailJump, "tail");
        add(FoundBy::CodePointer, "pointer");
        add(FoundBy::CodeReference, "ref");
        add(FoundBy::ExceptionHandler, "handler");
        std::println("  0x{:x} {:<24} [{}] blocks={} callees={} tables={}{}{}", entry,
                     image->name_for(entry).value_or(""), by,
                     info.ok() ? info.cfg->blocks().size() : 0, info.callees.size(),
                     info.jump_tables.size(), info.noreturn ? " noreturn" : "",
                     info.ok() ? "" : " error: " + info.error.substr(0, 60));
        for (std::uint64_t site : info.unresolved_indirect_jumps)
            std::println("      unresolved indirect jump at 0x{:x}", site);
        for (const auto &[site, targets] : info.jump_tables)
            std::println("      jump table at 0x{:x}: {} targets", site, targets.size());
        for (const auto &[site, targets] : info.pointer_tail_calls)
            std::println("      pointer tail call at 0x{:x}: {} targets", site, targets.size());
        for (const auto &h : info.handlers) {
            std::string range =
                h.try_end ? std::format(" try 0x{:x}-0x{:x}", h.try_begin, h.try_end) : "";
            std::println("      {} {} 0x{:x}{}", taroo::discover::to_string(h.scheme),
                         taroo::discover::to_string(h.kind), h.target, range);
        }
    }
    std::println("{}: {} functions ({} lifted, {} failed), {} jump tables, {} unresolved indirect "
                 "jumps, {} noreturn, {} exception handlers",
                 image->name(), program->functions().size(), ok, failed, tables, unresolved,
                 noreturn, handlers);

    if (stripped) {
        std::set<std::uint64_t> truth;
        for (const auto &seed : image->seeds())
            if (seed.sources & truth_sources) truth.insert(seed.address);
        std::size_t found = 0;
        std::vector<std::uint64_t> missed, extra;
        for (std::uint64_t address : truth) {
            if (program->function(address))
                ++found;
            else
                missed.push_back(address);
        }
        for (const auto &[entry, info] : program->functions())
            if (!truth.contains(entry)) extra.push_back(entry);
        std::println("  ground truth {}: recall {:.1f}% ({} missed), {} not in truth", truth.size(),
                     truth.empty() ? 100.0 : 100.0 * double(found) / double(truth.size()),
                     missed.size(), extra.size());
        for (std::uint64_t a : missed)
            std::println("    missed 0x{:x} {}", a, image->name_for(a).value_or(""));
        for (std::uint64_t a : extra)
            std::println("    extra  0x{:x} {}", a, image->name_for(a).value_or(""));
    }
    return 0;
}

// Program facts: summary, or --json <path>, --dot <path> (call graph),
// --cfg <function>@<path>.
int cmd_analyze(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo analyze <file> [--arch <arch>] [--no-eh-frame] [--extent-scan]\n"
        "                            [--json <path>] [--dot <path>] [--cfg <fn>@<path>]\n"
        "\n"
        "Recover function signatures, stack frames, xrefs, strings, and call graphs.";
    constexpr std::array<OptionSpec, 4> kOptions = {{
        {"--json", OptionKind::Value},
        {"--dot", OptionKind::Value},
        {"--cfg", OptionKind::Value},
        {"--extent-scan", OptionKind::Flag},
    }};
    auto parsed = parse_file_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.args) return usage_error(kUsage, parsed.error);
    if (!parsed.args->rest.empty())
        return usage_error(kUsage, std::format("unexpected argument '{}'", parsed.args->rest.front()));

    std::optional<std::pair<std::string, std::string>> cfg_export;
    if (auto spec = parsed.args->value("--cfg")) {
        const std::size_t at_pos = spec->find('@');
        if (at_pos == std::string_view::npos || at_pos == 0 || at_pos + 1 >= spec->size())
            return usage_error(kUsage, "--cfg requires <function>@<path>");
        cfg_export.emplace(std::string(spec->substr(0, at_pos)),
                           std::string(spec->substr(at_pos + 1)));
    }

    auto image = load_or_report(*parsed.args);
    if (!image) return 1;
    auto program = discover_or_report(*image, *parsed.args);
    if (!program) return 1;

    llvm::LLVMContext context;
    taroo::analysis::ProgramLiftOptions lift_options;
    lift_options.analysis_markers = true;
    auto lifted = taroo::analysis::lift_program(context, *program, lift_options);
    if (!lifted) {
        std::println(stderr, "error: {}", lifted.error().message);
        return 1;
    }
    taroo::analysis::ProgramFacts facts = taroo::analysis::analyze(*program, *lifted->module);

    if (auto path = parsed.args->value("--json"))
        if (!write_file(std::string(*path), taroo::analysis::to_json(*program, facts))) return 1;
    if (auto path = parsed.args->value("--dot"))
        if (!write_file(std::string(*path), taroo::analysis::callgraph_dot(*program, facts)))
            return 1;
    if (cfg_export) {
        auto entry = resolve_address(*image, cfg_export->first);
        const auto *info = entry ? program->function(*entry) : nullptr;
        if (info == nullptr) {
            std::println(stderr, "error: no function {}", cfg_export->first);
            return 1;
        }
        if (!write_file(cfg_export->second, taroo::analysis::cfg_dot(*info, *image))) return 1;
    }

    std::println("{}: {} functions, {} strings", image->name(), facts.functions.size(),
                 facts.strings.size());
    for (const auto &[entry, f] : facts.functions) {
        std::size_t data_refs = 0;
        for (const auto &x : f.xrefs)
            data_refs += (x.kind == taroo::analysis::XrefKind::Read ||
                          x.kind == taroo::analysis::XrefKind::Write ||
                          x.kind == taroo::analysis::XrefKind::Address)
                             ? 1
                             : 0;
        std::println("  0x{:x} {:<20} insns={:<4} sp_delta={:<4} frame={:<4} callees={} callers={} "
                     "imports={} data_refs={}{}",
                     entry, f.name, f.instructions,
                     f.sp_delta ? std::to_string(*f.sp_delta) : "?", f.frame_bytes,
                     f.callees.size(), facts.callers(entry).size(), f.imports.size(), data_refs,
                     f.noreturn ? " noreturn" : "");
        if (!f.prototype.empty()) {
            std::string abi = "abi ok";
            if (f.helper != taroo::analysis::FunctionFacts::Helper::None) {
                abi = std::format("helper: {}", taroo::analysis::helper_name(f.helper));
            } else if (!f.abi_conforming) {
                abi = "abi:";
                for (const std::string &d : f.abi_deviations) abi += " " + d + ";";
            }
            std::println("      {}   [{}]", f.prototype, abi);
        }
        if (f.signature) {
            const auto &file = taroo::arch::RegisterFile::get(image->arch());
            for (const auto &p : f.signature->params)
                if (p.pointer && !p.fields.empty())
                    std::println("        {} -> {}", file.at(p.reg).name,
                                 taroo::analysis::format_fields(p.fields));
        }
    }
    if (!facts.import_prototypes.empty())
        std::println("  imports (from {} call-site prototypes):", facts.import_prototypes.size());
    for (const auto &[name, prototype] : facts.import_prototypes)
        std::println("      {}   [{} calls]", prototype,
                     facts.import_signatures.at(name).call_sites);
    for (const auto &s : facts.strings) {
        auto [first, last] = facts.xrefs_to.equal_range(s.address);
        if (first == last) continue;
        std::print("  string 0x{:x} \"{}\" <-", s.address, s.text);
        for (auto it = first; it != last; ++it) std::print(" 0x{:x}", it->second.from);
        std::println("");
    }
    return 0;
}

} // namespace taroo::cli
