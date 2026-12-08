// taroo-vmcfg: guest-CFG recovery and optional per-block semantic verification.
//
// Lifts a VM-protected function's native handlers, recovers the guest
// control-flow graph via abstract worklist interpretation, and writes
// <output-prefix>.cfg.dot and <output-prefix>.cfg.json.

#include "taroo/devirt/block_semantics.hpp"
#include "taroo/devirt/explore.hpp"
#include "taroo/devirt/export.hpp"
#include "taroo/devirt/guest_cfg.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/image/loader.hpp"

#include <llvm/IR/LLVMContext.h>

#include <charconv>
#include <cstdio>
#include <format>
#include <fstream>
#include <map>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <vector>

namespace {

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
    return entry_rsp > kSyntheticStackReserve ? (entry_rsp - kSyntheticStackReserve) & ~kPageMask : 0;
}

std::optional<std::uint64_t> parse_u64(std::string_view text, bool allow_hex) {
    int base = 10;
    if (allow_hex && (text.starts_with("0x") || text.starts_with("0X"))) {
        text.remove_prefix(2);
        base = 16;
    }
    std::uint64_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
    if (text.empty() || error != std::errc{} || end != text.data() + text.size()) return std::nullopt;
    return value;
}

struct VmcfgOptions {
    std::uint64_t entry_rsp = kDefaultEntryRsp;
    bool semantics = false;
    bool memory_semantics = false;
    bool raw_native_fragments = false;
    bool thread_environment = false;
    taroo::devirt::GuestRecoveryOptions recovery;
};

void print_usage() {
    std::println(stderr, "usage: taroo-vmcfg <image> <export|0xADDR> <output-prefix> [--semantics|--memory-semantics]");
    std::println(stderr, "    [--max-evals=N] [--max-states=N] [--max-paths=N] [--max-read-addresses=N] [--max-cached-handlers=N]");
    std::println(stderr, "    [--finite-word-values=1..256] [--loop-data-word-values=0..256] [--partition-image-rvas]");
    std::println(stderr, "    [--entry-rsp=N|0xHEX] [--max-pointer-contexts=N] [--split-indexed-forks] [--arena-nodes=N]");
    std::println(stderr, "    [--external-calls] [--thread-environment] [--fault-exits] [--raw-native-fragments]");
}

bool parse_options(int argc, char **argv, VmcfgOptions &options) {
    auto &recovery = options.recovery;
    for (int i = 4; i < argc; ++i) {
        std::string_view flag(argv[i]);
        if (flag == "--raw-native-fragments") { options.raw_native_fragments = true; continue; }
        if (flag == "--external-calls") { recovery.eval.model_external_calls = true; continue; }
        if (flag == "--thread-environment") { options.thread_environment = true; continue; }
        if (flag == "--fault-exits") { recovery.fault_exits = true; continue; }
        if (flag == "--split-indexed-forks") { recovery.split_indexed_forks = true; continue; }
        if (flag == "--partition-image-rvas") { recovery.partition_image_rvas = true; continue; }
        if (flag == "--semantics") { options.semantics = true; recovery.retain_block_entries = true; continue; }
        if (flag == "--memory-semantics") {
            options.semantics = options.memory_semantics = true;
            recovery.retain_block_entries = true;
            continue;
        }
        const auto equal = flag.find('=');
        const auto name = flag.substr(0, equal);
        if (name == "--entry-rsp" && equal != std::string_view::npos) {
            const auto address = parse_u64(flag.substr(equal + 1), true);
            if (!address) { std::println(stderr, "invalid uint64 stack pointer: {}", flag); return false; }
            options.entry_rsp = *address;
            continue;
        }
        if (equal == std::string_view::npos ||
            (name != "--max-evals" && name != "--max-states" && name != "--arena-nodes" &&
             name != "--max-cached-handlers" && name != "--max-paths" && name != "--max-read-addresses" &&
             name != "--max-pointer-contexts" && name != "--finite-word-values" &&
             name != "--loop-data-word-values")) {
            std::println(stderr, "unknown option: {}", flag);
            return false;
        }
        const auto parsed = parse_u64(flag.substr(equal + 1), false);
        if (!parsed || (!*parsed && name != "--max-pointer-contexts" && name != "--loop-data-word-values")) {
            std::println(stderr, "invalid positive limit: {}", flag);
            return false;
        }
        const auto limit = *parsed;
        if (name == "--max-pointer-contexts") recovery.max_pointer_contexts_per_location = limit;
        else if (name == "--arena-nodes") {
            if (limit > (1ull << 26)) { std::println(stderr, "arena node limit exceeds 2^26: {}", flag); return false; }
            taroo::devirt::set_symbolic_arena_capacity(static_cast<std::uint32_t>(limit));
        } else if (name == "--max-cached-handlers") recovery.max_cached_handlers = limit;
        else if (name == "--finite-word-values") {
            if (limit > 256) { std::println(stderr, "finite-word limit exceeds 256: {}", flag); return false; }
            recovery.finite_word_values = static_cast<unsigned>(limit);
        } else if (name == "--loop-data-word-values") {
            if (limit > 256) { std::println(stderr, "loop data word limit exceeds 256: {}", flag); return false; }
            recovery.loop_data_word_values = static_cast<unsigned>(limit);
        } else if (name == "--max-evals") recovery.max_evaluations = limit;
        else if (name == "--max-read-addresses") {
            if (limit > UINT32_MAX) { std::println(stderr, "read-address limit exceeds uint32: {}", flag); return false; }
            recovery.eval.max_read_addresses = static_cast<unsigned>(limit);
        } else if (name == "--max-paths") recovery.max_handler_paths = limit;
        else recovery.max_states = limit;
    }
    return true;
}

std::uint64_t resolve_entry(const taroo::image::BinaryImage &image, std::string_view name) {
    for (const auto &symbol : image.exports())
        if (symbol.name == name) return symbol.address;
    if (name.starts_with("0x") || name.starts_with("0X")) return parse_u64(name, true).value_or(0);
    return 0;
}

bool seed_thread_environment(const taroo::image::BinaryImage &image, const taroo::lift::StateLayout &layout,
                             std::uint64_t entry_rsp, taroo::devirt::GuestRecoveryOptions &recovery,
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
                           taroo::devirt::GuestCfg &cfg, taroo::devirt::NativeHandlerCache &cache) {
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
        complete += recovered->complete;
        std::println("block {}: {} outcomes, {} evaluations, semantics {}", entry_state.block,
            recovered->outcomes.size(), recovered->evaluations, recovered->complete ? "complete" : "partial");
        std::fflush(stdout);
    }
    std::println("{}/{} block entry variants have complete semantics", complete, cfg.block_entries.size());
    return complete == cfg.block_entries.size() ? 0 : 2;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 4) { print_usage(); return 1; }
    VmcfgOptions options;
    if (!parse_options(argc, argv, options)) return 1;

    auto image = taroo::image::load_file(argv[1]);
    if (!image) { std::println(stderr, "{}", image.error().message); return 1; }
    const std::uint64_t entry = resolve_entry(*image, argv[2]);
    if (!entry) { std::println(stderr, "export or 0x-address not found: {}", argv[2]); return 1; }

    taroo::sem::LiftOptions lifter_options;
    lifter_options.optimize = !options.raw_native_fragments;
    auto lifter = taroo::sem::Lifter::create(image->arch(), lifter_options);
    if (!lifter) { std::println(stderr, "{}", lifter.error().message); return 1; }

    llvm::LLVMContext context;
    const auto &registers = taroo::arch::RegisterFile::get(image->arch());
    taroo::lift::StateLayout layout(context, registers);

    auto &recovery = options.recovery;
    recovery.eval.registers = taroo::devirt::concrete_registers(layout, {{"rsp", options.entry_rsp}});
    taroo::devirt::ByteStore entry_memory(&*image);
    if (options.thread_environment &&
        !seed_thread_environment(*image, layout, options.entry_rsp, recovery, entry_memory))
        return 1;
    recovery.progress = [](auto evaluations, auto states, auto instructions, auto widened) {
        std::println("{} evaluations, {} states, {} instructions, {} state widenings",
                     evaluations, states, instructions, widened);
        std::fflush(stdout);
    };

    taroo::devirt::NativeHandlerCache cache(*lifter, *image, recovery.region, recovery.max_cached_handlers);
    auto cfg = taroo::devirt::recover_guest_cfg(
        [&](auto at, auto &state, const auto &eval) { return cache.evaluate(at, state, eval); },
        *image, entry, std::move(entry_memory), recovery);
    if (!cfg) { std::println(stderr, "{}", cfg.error().message); return 1; }

    const std::string prefix = argv[3];
    std::ofstream graph(prefix + ".cfg.json"), dot(prefix + ".cfg.dot");
    graph << taroo::devirt::guest_cfg_json(*cfg);
    dot << taroo::devirt::guest_cfg_dot(*cfg);
    graph.flush();
    dot.flush();
    if (!graph || !dot) { std::println(stderr, "CFG output write failed"); return 1; }

    std::print("{}", taroo::devirt::guest_cfg_summary(*cfg));
    std::fflush(stdout);

    if (options.semantics && cfg->exploration_complete)
        return verify_block_semantics(*image, options, *cfg, cache);
    return cfg->exploration_complete ? 0 : 2;
}
