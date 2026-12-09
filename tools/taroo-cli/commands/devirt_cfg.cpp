// Guest-CFG recovery and block-semantics verification CLI subcommand: vmcfg.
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


namespace {

// ─── vmcfg helpers ──────────────────────────────────────────────────────────

constexpr std::uint64_t kDefaultEntryRsp = 0x7ffe0008;
constexpr std::uint64_t kThreadTeb = 0x7ff000000000;
constexpr std::uint64_t kThreadTlsArray = 0x7ff000100000;
constexpr std::uint64_t kThreadTlsBlock = 0x7ff000200000;
constexpr std::uint64_t kThreadTlsSlots = 64;
constexpr std::uint64_t kTebStackLimit = 0x10;
constexpr std::uint64_t kTebSelf = 0x30;
constexpr std::uint64_t kTebTlsPointer = 0x58;
constexpr std::uint64_t kSyntheticStackReserve = 0x100000;
constexpr std::uint64_t kPageMask = 0xfff;

std::uint64_t synthetic_stack_limit(std::uint64_t entry_rsp) {
    return entry_rsp > kSyntheticStackReserve ? (entry_rsp - kSyntheticStackReserve) & ~kPageMask
                                              : 0;
}

struct VmcfgOptions {
    std::uint64_t entry_rsp = kDefaultEntryRsp;
    bool semantics = false;
    bool memory_semantics = false;
    bool raw_native_fragments = false;
    bool thread_environment = false;
    std::optional<std::uint32_t> arena_nodes;
    taroo::devirt::GuestRecoveryOptions recovery;
};

bool parse_vmcfg_options(const FileArgs &args, VmcfgOptions &options, std::string &error) {
    auto &recovery = options.recovery;
    options.raw_native_fragments = args.has("--raw-native-fragments");
    recovery.eval.model_external_calls = args.has("--external-calls");
    options.thread_environment = args.has("--thread-environment");
    recovery.fault_exits = args.has("--fault-exits");
    recovery.split_indexed_forks = args.has("--split-indexed-forks");
    recovery.partition_image_rvas = args.has("--partition-image-rvas");
    if (args.has("--semantics")) {
        options.semantics = true;
        recovery.retain_block_entries = true;
    }
    if (args.has("--memory-semantics")) {
        options.semantics = true;
        options.memory_semantics = true;
        recovery.retain_block_entries = true;
    }

    for (std::string_view val : args.values("--entry-rsp")) {
        auto address = parse_u64(val, true);
        if (!address) {
            error = std::format("invalid uint64 stack pointer: {}", val);
            return false;
        }
        options.entry_rsp = *address;
    }

    auto parse_limit = [&](std::string_view opt_name, bool allow_zero,
                           std::optional<std::uint64_t> &out) {
        out.reset();
        for (std::string_view val : args.values(opt_name)) {
            auto parsed = parse_u64(val, false);
            if (!parsed || (!*parsed && !allow_zero)) {
                error = std::format("invalid {} limit: {}", opt_name, val);
                return false;
            }
            out = *parsed;
        }
        return true;
    };

    std::optional<std::uint64_t> limit;
    if (!parse_limit("--max-evals", false, limit)) return false;
    if (limit) recovery.max_evaluations = *limit;

    if (!parse_limit("--max-states", false, limit)) return false;
    if (limit) recovery.max_states = static_cast<std::size_t>(*limit);

    if (!parse_limit("--max-paths", false, limit)) return false;
    if (limit) recovery.max_handler_paths = static_cast<std::size_t>(*limit);

    if (!parse_limit("--max-cached-handlers", false, limit)) return false;
    if (limit) recovery.max_cached_handlers = static_cast<std::size_t>(*limit);

    if (!parse_limit("--max-pointer-contexts", true, limit)) return false;
    if (limit) recovery.max_pointer_contexts_per_location = static_cast<std::size_t>(*limit);

    if (!parse_limit("--arena-nodes", false, limit)) return false;
    if (limit) {
        if (*limit > (1ull << 26)) {
            error = std::format("arena node limit exceeds 2^26: {}", *limit);
            return false;
        }
        options.arena_nodes = static_cast<std::uint32_t>(*limit);
    }

    if (!parse_limit("--finite-word-values", false, limit)) return false;
    if (limit) {
        if (*limit > 256) {
            error = std::format("finite-word limit exceeds 256: {}", *limit);
            return false;
        }
        recovery.finite_word_values = static_cast<unsigned>(*limit);
    }

    if (!parse_limit("--loop-data-word-values", true, limit)) return false;
    if (limit) {
        if (*limit > 256) {
            error = std::format("loop data word limit exceeds 256: {}", *limit);
            return false;
        }
        recovery.loop_data_word_values = static_cast<unsigned>(*limit);
    }

    if (!parse_limit("--max-read-addresses", false, limit)) return false;
    if (limit) {
        if (*limit > std::numeric_limits<std::uint32_t>::max()) {
            error = std::format("read-address limit exceeds uint32: {}", *limit);
            return false;
        }
        recovery.eval.max_read_addresses = static_cast<unsigned>(*limit);
    }

    return true;
}

bool seed_thread_environment(const taroo::image::BinaryImage &image,
                             const taroo::lift::StateLayout &layout, std::uint64_t entry_rsp,
                             taroo::devirt::GuestRecoveryOptions &recovery,
                             taroo::devirt::ByteStore &entry_memory) {
    if (image.arch() != taroo::Arch::X86_64) {
        std::println(stderr, "--thread-environment requires x86-64");
        return false;
    }
    const auto gs = layout.registers().find("gs_base");
    if (!gs) {
        std::println(stderr, "register file has no gs_base");
        return false;
    }
    recovery.eval.registers.emplace(*gs, kThreadTeb);
    entry_memory.write(kThreadTeb + kTebSelf, 8, kThreadTeb);
    entry_memory.write(kThreadTeb + kTebStackLimit, 8, synthetic_stack_limit(entry_rsp));
    entry_memory.write(kThreadTeb + kTebTlsPointer, 8, kThreadTlsArray);
    for (std::uint64_t slot = 0; slot < kThreadTlsSlots; ++slot)
        entry_memory.write(kThreadTlsArray + 8 * slot, 8, kThreadTlsBlock);
    return true;
}

int verify_block_semantics(const taroo::image::BinaryImage &image, const VmcfgOptions &options,
                           taroo::devirt::GuestCfg &cfg,
                           taroo::devirt::NativeHandlerCache &cache) {
    const auto &recovery = options.recovery;
    std::map<std::size_t, std::size_t> owner;
    for (std::size_t block = 0; block < cfg.blocks.size(); ++block)
        for (auto instruction : cfg.blocks[block].instructions) owner[instruction] = block;

    taroo::devirt::BlockSemanticOptions semantic_options;
    semantic_options.finite_word_values = recovery.finite_word_values;
    semantic_options.eval.model_external_calls = recovery.eval.model_external_calls;
    semantic_options.fault_exits = recovery.fault_exits;
    semantic_options.capture_memory_effects = options.memory_semantics;
    semantic_options.eval.max_read_addresses = recovery.eval.max_read_addresses;
    semantic_options.max_paths = recovery.max_handler_paths;
    semantic_options.max_evaluations = recovery.max_evaluations;

    std::size_t complete = 0;
    for (auto &entry_state : cfg.block_entries) {
        const auto &block = cfg.blocks[entry_state.block];
        std::vector<std::uint64_t> handlers;
        for (auto id : block.instructions) handlers.push_back(cfg.instructions[id].handler);
        auto recovered = taroo::devirt::recover_block_semantics(
            [&](auto at, auto &state, const auto &eval) { return cache.evaluate(at, state, eval); },
            image, handlers, std::move(entry_state.memory), semantic_options);
        if (!recovered) {
            std::println(stderr, "block {}: {}", entry_state.block, recovered.error().message);
            return 1;
        }
        for (auto &outcome : recovered->outcomes) {
            if (outcome.stop != taroo::devirt::EvalStop::Dispatch) continue;
            for (const auto &edge : cfg.instructions[block.instructions.back()].edges) {
                const auto &target = cfg.instructions[edge.target];
                if (target.handler == outcome.next && target.location == outcome.dispatch)
                    outcome.target_block = owner[edge.target];
            }
            if (!outcome.target_block) {
                outcome.gaps.push_back("semantic transfer has no matching recovered CFG edge");
                outcome.exact = false;
                recovered->complete = false;
            }
        }
        complete += recovered->complete ? 1 : 0;
        std::println("block {}: {} outcomes, {} evaluations, semantics {}", entry_state.block,
                     recovered->outcomes.size(), recovered->evaluations,
                     recovered->complete ? "complete" : "partial");
        std::fflush(stdout);
    }
    std::println("{}/{} block entry variants have complete semantics", complete,
                 cfg.block_entries.size());
    return complete == cfg.block_entries.size() ? 0 : 2;
}

} // namespace

// Guest-CFG recovery and optional per-block semantic verification.
int cmd_vmcfg(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo vmcfg <image> <export|0xADDR> <output-prefix> [--arch <arch>] [--no-eh-frame]\n"
        "                   [--semantics|--memory-semantics] [--max-evals <N>] [--max-states <N>]\n"
        "                   [--max-paths <N>] [--max-read-addresses <N>] [--max-cached-handlers <N>]\n"
        "                   [--finite-word-values <1..256>] [--loop-data-word-values <0..256>]\n"
        "                   [--partition-image-rvas] [--entry-rsp <N|0xHEX>]\n"
        "                   [--max-pointer-contexts <N>] [--split-indexed-forks]\n"
        "                   [--arena-nodes <N>] [--external-calls] [--thread-environment]\n"
        "                   [--fault-exits] [--raw-native-fragments]\n"
        "\n"
        "Recover a VM-protected function's guest CFG and optional block semantics.";
    constexpr std::array<OptionSpec, 18> kOptions = {{
        {"--semantics", OptionKind::Flag},
        {"--memory-semantics", OptionKind::Flag},
        {"--raw-native-fragments", OptionKind::Flag},
        {"--external-calls", OptionKind::Flag},
        {"--thread-environment", OptionKind::Flag},
        {"--fault-exits", OptionKind::Flag},
        {"--split-indexed-forks", OptionKind::Flag},
        {"--partition-image-rvas", OptionKind::Flag},
        {"--entry-rsp", OptionKind::Value},
        {"--max-evals", OptionKind::Value},
        {"--max-states", OptionKind::Value},
        {"--max-paths", OptionKind::Value},
        {"--max-read-addresses", OptionKind::Value},
        {"--max-cached-handlers", OptionKind::Value},
        {"--finite-word-values", OptionKind::Value},
        {"--loop-data-word-values", OptionKind::Value},
        {"--max-pointer-contexts", OptionKind::Value},
        {"--arena-nodes", OptionKind::Value},
    }};
    auto parsed = parse_file_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.args) return usage_error(kUsage, parsed.error);
    if (parsed.args->rest.size() != 2)
        return usage_error(kUsage, "expected <image> <export|0xADDR> <output-prefix>");

    VmcfgOptions options;
    std::string opt_error;
    if (!parse_vmcfg_options(*parsed.args, options, opt_error))
        return usage_error(kUsage, opt_error);

    auto image = load_or_report(*parsed.args);
    if (!image) return 1;

    const auto entry = resolve_address(*image, parsed.args->rest[0]);
    if (!entry || *entry == 0) {
        std::println(stderr, "export or 0x-address not found: {}", parsed.args->rest[0]);
        return 1;
    }

    if (options.arena_nodes) taroo::devirt::set_symbolic_arena_capacity(*options.arena_nodes);

    taroo::sem::LiftOptions lifter_options;
    lifter_options.optimize = !options.raw_native_fragments;
    auto lifter = taroo::sem::Lifter::create(image->arch(), lifter_options);
    if (!lifter) {
        std::println(stderr, "{}", lifter.error().message);
        return 1;
    }

    llvm::LLVMContext context;
    const auto &registers = taroo::arch::RegisterFile::get(image->arch());
    taroo::lift::StateLayout layout(context, registers);

    auto &recovery = options.recovery;
    recovery.eval.registers = taroo::devirt::with_user_environment(
        layout, taroo::devirt::concrete_registers(layout, {{"rsp", options.entry_rsp}}));
    taroo::devirt::ByteStore entry_memory(&*image);
    if (options.thread_environment &&
        !seed_thread_environment(*image, layout, options.entry_rsp, recovery, entry_memory))
        return 1;
    recovery.progress = [](auto evaluations, auto states, auto instructions, auto widened) {
        std::println("{} evaluations, {} states, {} instructions, {} state widenings", evaluations,
                     states, instructions, widened);
        std::fflush(stdout);
    };

    taroo::devirt::NativeHandlerCache cache(*lifter, *image, recovery.region,
                                            recovery.max_cached_handlers);
    auto cfg = taroo::devirt::recover_guest_cfg(
        [&](auto at, auto &state, const auto &eval) { return cache.evaluate(at, state, eval); },
        *image, *entry, std::move(entry_memory), recovery);
    if (!cfg) {
        std::println(stderr, "{}", cfg.error().message);
        return 1;
    }

    const std::string prefix(parsed.args->rest[1]);
    if (!write_file(prefix + ".cfg.json", taroo::devirt::guest_cfg_json(*cfg)) ||
        !write_file(prefix + ".cfg.dot", taroo::devirt::guest_cfg_dot(*cfg))) {
        std::println(stderr, "CFG output write failed");
        return 1;
    }

    std::print("{}", taroo::devirt::guest_cfg_summary(*cfg));
    std::fflush(stdout);

    if (options.semantics && cfg->exploration_complete)
        return verify_block_semantics(*image, options, *cfg, cache);
    return cfg->exploration_complete ? 0 : 2;
}

} // namespace taroo::cli
