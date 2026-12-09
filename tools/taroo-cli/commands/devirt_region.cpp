// Region-level VM devirtualization CLI subcommands: vmregion and vmlift.
// Compiled only when TAROO_BUILD_DEVIRT is enabled.

#include "args.hpp"
#include "commands.hpp"

#include "taroo/arch/register_file.hpp"
#include "taroo/devirt/block_semantics.hpp"
#include "taroo/devirt/eval.hpp"
#include "taroo/devirt/explore.hpp"
#include "taroo/devirt/export.hpp"
#include "taroo/devirt/expression.hpp"
#include "taroo/devirt/guest_cfg.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/devirt/region.hpp"
#include "taroo/devirt/summary.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/lift/optimize.hpp"
#include "taroo/lift/state.hpp"
#include "taroo/sem/lifter.hpp"

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <print>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace taroo::cli {


// The native extent of one VM handler: every instruction reachable from an
// entry through statically known flow, up to the VM's own dispatch.
int cmd_vmregion(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo vmregion <file> <hex address|symbol> [<hex instruction budget>]\n"
        "                      [--arch <arch>] [--no-eh-frame] [--no-calls] [--summary] [--raw]\n"
        "\n"
        "Recover the bounded static native CFG of a VM handler region.";
    constexpr std::array<OptionSpec, 3> kOptions = {{
        {"--no-calls", OptionKind::Flag},
        {"--summary", OptionKind::Flag},
        {"--raw", OptionKind::Flag},
    }};
    auto parsed = parse_file_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.args) return usage_error(kUsage, parsed.error);
    if (parsed.args->rest.empty())
        return usage_error(kUsage, "an entry address or symbol is required");
    if (parsed.args->rest.size() > 2)
        return usage_error(kUsage, std::format("unexpected argument '{}'", parsed.args->rest[2]));

    taroo::devirt::RegionOptions options;
    if (parsed.args->has("--no-calls")) options.obfuscated_flow = false;
    if (parsed.args->rest.size() == 2) {
        auto limit = parse_hex(parsed.args->rest[1]);
        if (!limit)
            return usage_error(kUsage,
                               std::format("invalid hex instruction budget '{}'", parsed.args->rest[1]));
        options.max_instructions = *limit;
    }

    auto image = load_or_report(*parsed.args);
    if (!image) return 1;
    auto entry = resolve_address(*image, parsed.args->rest.front());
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
    auto region = taroo::devirt::recover_region(*lifter, *image, *entry, options);
    if (!region) {
        std::println(stderr, "error: {}: {}", taroo::to_string(region.error().code),
                     region.error().message);
        return 1;
    }

    const bool quiet = parsed.args->has("--summary");
    if (!quiet) {
        for (const auto &[address, step] : region->steps) {
            std::string edges;
            for (std::uint64_t successor : step.successors)
                edges += std::format(" {:#x}", successor);
            if (auto exit = region->exits.find(address); exit != region->exits.end())
                edges += std::format(" [{}]", taroo::devirt::to_string(exit->second));
            std::println("  {:#x}  {:<36}{}{}", address, step.disassembly,
                         step.synthetic_flow ? " *" : "", edges);
        }
    }
    std::println("{} instructions, {} exits, complete: {}", region->size(), region->exits.size(),
                 region->complete() ? "yes" : "no");
    std::map<std::string_view, std::size_t> reasons;
    for (const auto &[address, exit] : region->exits) ++reasons[taroo::devirt::to_string(exit)];
    for (const auto &[reason, count] : reasons) std::println("  {:>5}  {}", count, reason);
    for (std::uint64_t dispatch : region->dispatches()) std::println("  dispatch at {:#x}", dispatch);
    // An exit with no instruction of its own: nothing decoded there.
    for (const auto &[address, exit] : region->exits)
        if (!region->steps.contains(address))
            std::println("  {} at {:#x} (no instruction)", taroo::devirt::to_string(exit), address);
    return 0;
}

// A VM handler region as LLVM IR, with the VM's bookkeeping concrete:
// --set rsp=0x...,r9=0x... stores those registers before the body, which is
// what makes the decode arithmetic and the opaque predicates fold.
int cmd_vmlift(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo vmlift <file> <hex address|symbol> [--arch <arch>] [--no-eh-frame]\n"
        "                    [--set <reg>=<hex>[,...]] [--no-opt] [--no-deobfuscate]\n"
        "                    [--stats] [--module] [--close-calls|--inline-helpers]\n"
        "                    [--fold-carry-loops]\n"
        "\n"
        "Lift a recovered VM handler region to LLVM IR with optional concrete registers.";
    constexpr std::array<OptionSpec, 8> kOptions = {{
        {"--set", OptionKind::Value},
        {"--no-opt", OptionKind::Flag},
        {"--no-deobfuscate", OptionKind::Flag},
        {"--stats", OptionKind::Flag},
        {"--module", OptionKind::Flag},
        {"--close-calls", OptionKind::Flag},
        {"--inline-helpers", OptionKind::Flag},
        {"--fold-carry-loops", OptionKind::Flag},
    }};
    auto parsed = parse_file_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.args) return usage_error(kUsage, parsed.error);
    if (parsed.args->rest.empty())
        return usage_error(kUsage, "an entry address or symbol is required");
    if (parsed.args->rest.size() > 1)
        return usage_error(kUsage, std::format("unexpected argument '{}'", parsed.args->rest[1]));

    auto image = load_or_report(*parsed.args);
    if (!image) return 1;
    auto entry = resolve_address(*image, parsed.args->rest.front());
    if (!entry) {
        std::println(stderr, "error: no such address or symbol");
        return 1;
    }
    const std::map<std::string, std::uint64_t> by_name = parse_register_assignments(*parsed.args);

    auto lifter = taroo::sem::Lifter::create(image->arch());
    if (!lifter) {
        std::println(stderr, "error: {}", lifter.error().message);
        return 1;
    }
    taroo::devirt::RegionOptions region_options;
    const bool inline_helpers = parsed.args->has("--inline-helpers");
    const bool close_calls = parsed.args->has("--close-calls");
    region_options.retain_fragments = close_calls || inline_helpers;
    auto region = region_options.retain_fragments
                      ? taroo::devirt::recover_call_region(*lifter, *image, *entry, region_options)
                      : taroo::devirt::recover_region(*lifter, *image, *entry, region_options);
    if (!region) {
        std::println(stderr, "error: {}: {}", taroo::to_string(region.error().code),
                     region.error().message);
        return 1;
    }

    if (region_options.retain_fragments)
        std::println(stderr,
                     "native call closure: {} instructions, {} dispatch sites, decode complete: {}",
                     region->size(), region->dispatches().size(), region->complete());

    llvm::LLVMContext context;
    auto module = taroo::lift::create_module(context, image->name(), image->arch());
    taroo::lift::StateLayout layout(context, taroo::arch::RegisterFile::get(image->arch()));
    taroo::devirt::RegionLiftOptions options;
    options.concrete = taroo::devirt::with_user_environment(layout, taroo::devirt::concrete_registers(layout, by_name));
    options.optimize = !parsed.args->has("--no-opt");
    options.deobfuscate = !parsed.args->has("--no-deobfuscate");
    options.fold_carry_loops = parsed.args->has("--fold-carry-loops");
    options.inline_small_calls = close_calls || inline_helpers;
    options.preserve_static_frontiers = options.inline_small_calls;
    // The caller's return slot and arguments are live memory the callee may
    // write, and stack-window stores are never written back to guest memory,
    // so keep them out of the window.
    if (options.inline_small_calls) options.stack_above = 0;
    if (close_calls)
        for (const auto &[at, step] : region->steps)
            if (step.synthetic_flow && step.retained &&
                step.retained->fragment->control().kind() == archsem::ControlKind::Call)
                options.internal_dispatch_targets.push_back(at + step.length);

    const std::string name = std::format("region_{:x}", *entry);
    auto fn = taroo::devirt::lift_region(*module, layout, *lifter, *image, *region, name, options);
    if (!fn) {
        std::println(stderr, "error: {}: {}", taroo::to_string(fn.error().code), fn.error().message);
        return 1;
    }
    if (llvm::verifyModule(*module, &llvm::errs())) return 1;
    if (parsed.args->has("--stats")) {
        auto stats = taroo::lift::ir_stats(**fn);
        std::println("{}: region {} instructions, {} dispatches; LLVM {} instructions, {} blocks, "
                     "stores {}, loads {}",
                     name, region->size(), region->dispatches().size(), stats.instructions,
                     stats.blocks, stats.stores, stats.loads);
        return 0;
    }
    std::string text;
    llvm::raw_string_ostream stream(text);
    if (parsed.args->has("--module"))
        module->print(stream, nullptr);
    else
        (*fn)->print(stream);
    std::print("{}", text);
    return 0;
}


} // namespace taroo::cli
