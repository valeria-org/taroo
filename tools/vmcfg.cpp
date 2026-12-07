// Guest-CFG recovery driver. Dispatch observations retain the bytecode-fetch
// evidence needed to distinguish guest locations from shared native handlers.
#include "taroo/devirt/explore.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/devirt/guest_cfg.hpp"
#include "taroo/devirt/block_semantics.hpp"
#include "taroo/devirt/summary.hpp"
#include "taroo/image/loader.hpp"
#include <llvm/IR/LLVMContext.h>
#include <llvm/Support/JSON.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Support/raw_os_ostream.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SHA256.h>
#include <llvm/ADT/StringExtras.h>
#include <fstream>
#include <charconv>
#include <filesystem>
#include <format>
#include <print>
#include <chrono>
#include <set>

namespace {
// Synthetic thread environment for --thread-environment: a page-aligned TEB,
// its TLS pointer array and this module's TLS block, far from image and stack.
constexpr std::uint64_t kThreadTeb = 0x7ff000000000, kThreadTlsArray = 0x7ff000100000,
    kThreadTlsBlock = 0x7ff000200000, kThreadRegionBytes = 0x100000, kThreadTlsSlots = 64;
// Machine-readable stage timings survive ordinary incomplete/error exits.
// An external timeout is reported by the corpus driver, not as a completed run.
struct Timings {
    using Clock = std::chrono::steady_clock;
    std::string prefix;
    std::uint64_t entry_rsp = 0x7ffe0008;
    std::size_t pointer_context_limit = 0;
    bool split_indexed_forks = false;
    bool failure_diagnostics = false;
    std::optional<std::uint64_t> watch_join_address;
    unsigned watch_join_bytes = 8;
    std::vector<std::uint64_t> watch_join_related_addresses;
    bool profile_join_allocations = false;
    unsigned finite_word_values = 16;
    bool partition_image_rvas = false;
    bool profile_handler_allocations = false;
    bool raw_native_fragments = false;
    bool shared_expressions = false;
    unsigned loop_data_word_values = 1;
    Clock::time_point started = Clock::now();
    double setup = 0, cfg = 0, semantics = 0;
    double semantic_replay = 0, semantic_export = 0;
    bool cfg_complete = false, semantics_attempted = false;
    std::size_t semantic_variants = 0, complete_variants = 0, memory_variants = 0;
    std::string cache_load{}, cache_save{}, cache_producer{}, cache_input_sha256{};
    std::size_t cache_loaded = 0;
    double cache_load_seconds = 0, cache_save_seconds = 0;
    bool cache_saved = false;
    taroo::devirt::NativeHandlerStatistics native_handlers;
    static double elapsed(Clock::time_point since) {
        return std::chrono::duration<double>(Clock::now() - since).count();
    }
    ~Timings() {
        std::ofstream file(prefix + ".timing.json");
        std::string text;
        llvm::raw_string_ostream out(text);
        llvm::json::Array related;
        for (auto at : watch_join_related_addresses) related.push_back(std::format("{:#x}", at));
        out << llvm::json::Value(llvm::json::Object{
            {"schema", "taroo.recovery_timing.v1"}, {"entry_rsp", std::format("{:#x}", entry_rsp)}, {"max_pointer_contexts_per_location", pointer_context_limit}, {"total_seconds", elapsed(started)},
            {"pointer_context_partition", pointer_context_limit ? "native_rsp" : "disabled"},
            {"split_indexed_forks", split_indexed_forks},
            {"failure_diagnostics", failure_diagnostics},
            {"profile_join_allocations", profile_join_allocations},
            {"profile_handler_allocations", profile_handler_allocations},
            {"native_fragments_optimized", !raw_native_fragments},
            {"shared_expressions", shared_expressions},
            {"native_handlers", llvm::json::Object{
                {"lifted_instruction_instances", native_handlers.lifted_instruction_instances},
                {"fragment_hits", native_handlers.fragment_hits},
                {"fragment_misses", native_handlers.fragment_misses},
                {"retained_fragments", native_handlers.retained_fragments},
                {"shared_native_entries", native_handlers.shared_native_entries},
                {"reuse_rejected_budget", native_handlers.reuse_rejected_budget},
                {"reuse_rejected_setup", native_handlers.reuse_rejected_setup},
                {"reuse_rejected_dependencies", native_handlers.reuse_rejected_dependencies}}},
            {"finite_word_values", finite_word_values},
            {"loop_data_word_values", loop_data_word_values},
            {"partition_image_rvas", partition_image_rvas},
            {"watch_join_address", watch_join_address ? llvm::json::Value(std::format("{:#x}", *watch_join_address)) : llvm::json::Value(nullptr)},
            {"watch_join_bytes", watch_join_bytes},
            {"watch_join_related_addresses", std::move(related)},
            {"setup_seconds", setup}, {"cfg_seconds", cfg}, {"semantics_seconds", semantics},
            {"semantic_replay_seconds", semantic_replay}, {"semantic_export_seconds", semantic_export},
            {"cfg_complete", cfg_complete}, {"semantics_attempted", semantics_attempted},
            {"semantic_variants", semantic_variants}, {"complete_variants", complete_variants},
            {"memory_complete_variants", memory_variants},
            {"prepared_handlers", llvm::json::Object{
                {"load", cache_load}, {"save", cache_save}, {"producer_sha256", cache_producer},
                {"input_manifest_sha256", cache_input_sha256}, {"loaded", cache_loaded},
                {"load_seconds", cache_load_seconds}, {"save_seconds", cache_save_seconds},
                {"saved", cache_saved}}}});
        file << text;
    }
};
}

int main(int argc, char **argv) {
    if (argc < 4) {
        std::println(stderr, "usage: taroo-vmcfg <image> <export> <output-prefix> [--trace|--semantics|--memory-semantics] [--max-evals=N] [--max-states=N] [--max-paths=N] [--max-read-addresses=N] [--finite-word-values=1..256] [--partition-image-rvas] [--entry-rsp=N|0xHEX] [--profile-states] [--profile-join-allocations] [--profile-handler-allocations] [--max-pointer-contexts=N] [--split-indexed-forks] [--failure-diagnostics] [--watch-join-address=N|0xHEX] [--watch-join-bytes=1..64] [--watch-join-related-address=N|0xHEX] [--external-calls] [--thread-environment] [--fault-exits] [--arena-nodes=N] [--max-cached-handlers=N]");
        std::println(stderr, "optional worklist preparation: --load-handler-cache=DIR --save-handler-cache=NEW_DIR (trusted local snapshots, exact image/build binding)");
        std::println(stderr, "optional native preparation: --raw-native-fragments (skip instruction-local RTL optimization; incompatible with optimized handler snapshots)");
        std::println(stderr, "optional semantic export: --shared-expressions (row-local expression table; requires --semantics or --memory-semantics)");
        return 1;
    }
    // A Windows x64 function starts after CALL has pushed an eight-byte return.
    // Keep the seed configurable: every recovered artifact is specialized to it.
    std::uint64_t entry_rsp = 0x7ffe0008;
    bool tracing = false;
    bool semantics = false;
    bool memory_semantics = false;
    bool watch_bytes_specified = false;
    bool raw_native_fragments = false;
    bool shared_expressions = false;
    bool thread_environment = false;
    bool max_states_specified = false;
    bool loop_data_specified = false;
    std::string cache_load, cache_save;
    taroo::devirt::GuestRecoveryOptions recovery;
    for (int i = 4; i < argc; ++i) {
        std::string_view flag(argv[i]);
        if (flag == "--raw-native-fragments") { raw_native_fragments = true; continue; }
        if (flag == "--external-calls") { recovery.eval.model_external_calls = true; continue; }
        if (flag == "--thread-environment") { thread_environment = true; continue; }
        if (flag == "--fault-exits") { recovery.fault_exits = true; continue; }
        if (flag == "--shared-expressions") { shared_expressions = true; continue; }
        if (flag == "--split-indexed-forks") { recovery.split_indexed_forks = true; continue; }
        if (flag == "--failure-diagnostics") { recovery.capture_failure_diagnostics = true; continue; }
        if (flag == "--profile-states") { recovery.profile_states = true; continue; }
        if (flag == "--profile-handler-allocations") { recovery.profile_handler_allocations = true; continue; }
        if (flag == "--profile-join-allocations") { recovery.profile_join_allocations = true; continue; }
        if (flag == "--partition-image-rvas") { recovery.partition_image_rvas = true; continue; }
        if (flag == "--trace") { tracing = true; continue; }
        if (flag == "--semantics") { semantics = true; recovery.retain_block_entries = true; continue; }
        if (flag == "--memory-semantics") { semantics = memory_semantics = true; recovery.retain_block_entries = true; continue; }
        const auto equal = flag.find('=');
        const auto name = flag.substr(0, equal);
        if ((name == "--load-handler-cache" || name == "--save-handler-cache") && equal != std::string_view::npos) {
            auto value = flag.substr(equal + 1);
            auto &destination = name == "--load-handler-cache" ? cache_load : cache_save;
            if (value.empty() || !destination.empty()) { std::println(stderr, "empty or duplicate cache option: {}", flag); return 1; }
            destination = value;
            continue;
        }
        if ((name == "--entry-rsp" || name == "--watch-join-address" || name == "--watch-join-related-address") && equal != std::string_view::npos) {
            auto value = flag.substr(equal + 1);
            int base = 10;
            if (value.starts_with("0x") || value.starts_with("0X")) { value.remove_prefix(2); base = 16; }
            std::uint64_t address = 0;
            auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), address, base);
            if (error != std::errc{} || end != value.data() + value.size() || value.empty()) {
                std::println(stderr, "invalid uint64 {}: {}", name == "--entry-rsp" ? "stack pointer" : "join address", flag); return 1;
            }
            if (name == "--entry-rsp") entry_rsp = address;
            else if (name == "--watch-join-related-address") recovery.diagnostic_join_related_addresses.push_back(address);
            else recovery.diagnostic_join_address = address;
            continue;
        }
        if (equal == std::string_view::npos || (name != "--max-evals" && name != "--max-states" && name != "--arena-nodes" && name != "--max-cached-handlers" && name != "--max-paths" && name != "--max-read-addresses" && name != "--max-pointer-contexts" && name != "--watch-join-bytes" && name != "--finite-word-values" && name != "--loop-data-word-values")) {
            std::println(stderr, "unknown option: {}", flag); return 1;
        }
        const auto value = flag.substr(equal + 1);
        std::uint64_t limit = 0;
        auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), limit);
        if (error != std::errc{} || end != value.data() + value.size() || (!limit && name != "--max-pointer-contexts" && name != "--loop-data-word-values")) {
            std::println(stderr, "invalid positive limit: {}", flag); return 1;
        }
        if (name == "--max-pointer-contexts") recovery.max_pointer_contexts_per_location = limit;
        else if (name == "--arena-nodes") {
            if (limit > (1ull << 26)) { std::println(stderr, "arena node limit exceeds 2^26: {}", flag); return 1; }
            taroo::devirt::set_symbolic_arena_capacity(static_cast<std::uint32_t>(limit));
        }
        else if (name == "--max-cached-handlers") recovery.max_cached_handlers = limit;
        else if (name == "--finite-word-values") {
            if (limit > 256) { std::println(stderr, "finite-word limit exceeds 256: {}", flag); return 1; }
            recovery.finite_word_values = static_cast<unsigned>(limit);
        }
        else if (name == "--loop-data-word-values") {
            if (limit > 256) { std::println(stderr, "loop data word limit exceeds 256: {}", flag); return 1; }
            recovery.loop_data_word_values = static_cast<unsigned>(limit);
            loop_data_specified = true;
        }
        else if (name == "--watch-join-bytes") {
            if (limit > 64) { std::println(stderr, "watched join span exceeds 64 bytes: {}", flag); return 1; }
            recovery.diagnostic_join_bytes = static_cast<unsigned>(limit);
            watch_bytes_specified = true;
        }
        else if (name == "--max-evals") recovery.max_evaluations = limit;
        else if (name == "--max-read-addresses") {
            if (limit > UINT32_MAX) { std::println(stderr, "read-address limit exceeds uint32: {}", flag); return 1; }
            recovery.eval.max_read_addresses = static_cast<unsigned>(limit);
        }
        else if (name == "--max-paths") recovery.max_handler_paths = limit;
        else { recovery.max_states = limit; max_states_specified = true; }
    }
    if (!recovery.diagnostic_join_related_addresses.empty() && !recovery.diagnostic_join_address) { std::println(stderr, "related join addresses require --watch-join-address"); return 1; }
    if (recovery.diagnostic_join_related_addresses.size() > 16) { std::println(stderr, "at most 16 related join addresses"); return 1; }
    std::set<std::uint64_t> related_words;
    for (auto at : recovery.diagnostic_join_related_addresses)
        if ((at & 7) || !related_words.insert(at).second) { std::println(stderr, "related join addresses must be distinct aligned words"); return 1; }
    if (watch_bytes_specified && !recovery.diagnostic_join_address) { std::println(stderr, "--watch-join-bytes requires --watch-join-address"); return 1; }
    if (recovery.diagnostic_join_address && *recovery.diagnostic_join_address > UINT64_MAX - (recovery.diagnostic_join_bytes - 1)) { std::println(stderr, "watched join span wraps uint64"); return 1; }
    if (tracing && recovery.diagnostic_join_address) { std::println(stderr, "--watch-join-address requires worklist CFG recovery"); return 1; }
    if (tracing && recovery.profile_states) { std::println(stderr, "--profile-states requires worklist CFG recovery"); return 1; }
    if (tracing && recovery.profile_handler_allocations) { std::println(stderr, "--profile-handler-allocations requires worklist CFG recovery"); return 1; }
    if (tracing && recovery.profile_join_allocations) { std::println(stderr, "--profile-join-allocations requires worklist CFG recovery"); return 1; }
    if (tracing && recovery.finite_word_values != 16) { std::println(stderr, "--finite-word-values requires worklist CFG recovery"); return 1; }
    if (tracing && recovery.partition_image_rvas) { std::println(stderr, "--partition-image-rvas requires worklist CFG recovery"); return 1; }
    if (tracing && recovery.capture_failure_diagnostics) { std::println(stderr, "--failure-diagnostics requires worklist CFG recovery"); return 1; }
    if (tracing && recovery.split_indexed_forks) { std::println(stderr, "--split-indexed-forks requires worklist CFG recovery"); return 1; }
    if (tracing && recovery.max_pointer_contexts_per_location) { std::println(stderr, "--max-pointer-contexts requires worklist CFG recovery"); return 1; }
    if (tracing && thread_environment) { std::println(stderr, "--thread-environment requires worklist CFG recovery"); return 1; }
    if (tracing && recovery.eval.model_external_calls) { std::println(stderr, "--external-calls requires worklist CFG recovery"); return 1; }
    if (tracing && recovery.fault_exits) { std::println(stderr, "--fault-exits requires worklist CFG recovery"); return 1; }
    if (tracing && max_states_specified) { std::println(stderr, "--max-states requires worklist CFG recovery"); return 1; }
    if (tracing && loop_data_specified) { std::println(stderr, "--loop-data-word-values requires worklist CFG recovery"); return 1; }
    if (tracing && semantics) { std::println(stderr, "--semantics requires worklist CFG recovery"); return 1; }
    if (shared_expressions && !semantics) { std::println(stderr, "--shared-expressions requires semantic export"); return 1; }
    if (tracing && (!cache_load.empty() || !cache_save.empty())) { std::println(stderr, "handler snapshots require worklist CFG recovery"); return 1; }
    Timings timing{argv[3], entry_rsp, recovery.max_pointer_contexts_per_location, recovery.split_indexed_forks, recovery.capture_failure_diagnostics, recovery.diagnostic_join_address, recovery.diagnostic_join_bytes, recovery.diagnostic_join_related_addresses, recovery.profile_join_allocations, recovery.finite_word_values, recovery.partition_image_rvas, recovery.profile_handler_allocations};
    timing.loop_data_word_values = recovery.loop_data_word_values;
    timing.raw_native_fragments = raw_native_fragments;
    timing.shared_expressions = shared_expressions;
    auto image = taroo::image::load_file(argv[1]);
    if (!image) { std::println(stderr, "{}", image.error().message); return 1; }
    auto lifter = taroo::sem::Lifter::create(image->arch(), taroo::sem::LiftOptions{!raw_native_fragments});
    if (!lifter) { std::println(stderr, "{}", lifter.error().message); return 1; }
    std::uint64_t entry = 0;
    for (const auto &symbol : image->exports()) if (symbol.name == argv[2]) entry = symbol.address;
    if (!entry) {
        std::string_view address(argv[2]);
        // Require an explicit prefix so a misspelled export cannot silently
        // become an address. This also supports images without any exports.
        if (address.starts_with("0x") || address.starts_with("0X")) {
            address.remove_prefix(2);
            const auto [end, error] = std::from_chars(address.data(), address.data() + address.size(), entry, 16);
            if (error != std::errc{} || end != address.data() + address.size()) entry = 0;
        }
    }
    if (!entry || !image->is_executable(entry)) {
        std::println(stderr, "executable export or 0x-prefixed address not found: {}", argv[2]); return 1;
    }
    llvm::LLVMContext context;
    const auto &registers = taroo::arch::RegisterFile::get(image->arch());
    taroo::lift::StateLayout layout(context, registers);
    const std::string prefix(argv[3]);
    // A synthetic TEB stack limit 1 MiB below the entry RSP, saturating at 0
    // so a small --entry-rsp cannot wrap it above the stack.
    const std::uint64_t thread_stack_limit = entry_rsp > 0x100000 ? (entry_rsp - 0x100000) & ~0xfffull : 0;
    if (!tracing) {
        recovery.eval.registers = taroo::devirt::concrete_registers(layout, {{"rsp", entry_rsp}});
        taroo::devirt::ByteStore entry_memory(&*image);
        if (thread_environment) {
            // The thread environment is guest-visible state: gs-relative
            // reads stay reads of the running thread's TEB and TLS. Recovery
            // places them at synthetic addresses so pointer chains resolve;
            // the lowering maps those regions back to gs: and the module's
            // TLS slot. Only the links of the chain are fixed, plus a stack
            // limit below any recovered frame (the stack is committed).
            if (image->arch() != taroo::Arch::X86_64) { std::println(stderr, "--thread-environment requires x86-64"); return 1; }
            const auto gs = layout.registers().find("gs_base");
            if (!gs) { std::println(stderr, "register file has no gs_base"); return 1; }
            recovery.eval.registers.emplace(*gs, kThreadTeb);
            entry_memory.write(kThreadTeb + 0x30, 8, kThreadTeb);
            entry_memory.write(kThreadTeb + 0x10, 8, thread_stack_limit);
            entry_memory.write(kThreadTeb + 0x58, 8, kThreadTlsArray);
            for (std::uint64_t slot = 0; slot < kThreadTlsSlots; ++slot)
                entry_memory.write(kThreadTlsArray + 8 * slot, 8, kThreadTlsBlock);
        }
        recovery.progress = [](auto evaluations, auto states, auto instructions, auto widened) {
            std::println("{} evaluations, {} states, {} instructions, {} state widenings",
                         evaluations, states, instructions, widened);
            std::fflush(stdout);
        };
        taroo::devirt::NativeHandlerCache cache(*lifter, *image, recovery.region, recovery.max_cached_handlers);
        timing.cache_load = cache_load; timing.cache_save = cache_save;
        if (!cache_load.empty() || !cache_save.empty()) {
            auto executable = llvm::sys::fs::getMainExecutable(argv[0], reinterpret_cast<void *>(&main));
            auto bytes = llvm::MemoryBuffer::getFile(executable);
            if (!bytes) { std::println(stderr, "cannot fingerprint cache producer"); return 1; }
            llvm::SHA256 hash; hash.update((*bytes)->getBuffer());
            timing.cache_producer = llvm::toHex(hash.final(), true);
        }
        if (!cache_save.empty()) {
            std::error_code error;
            if (std::filesystem::exists(cache_save, error) || error) {
                std::println(stderr, "handler cache output must be a new directory"); return 1;
            }
        }
        if (!cache_load.empty()) {
            const auto started = Timings::Clock::now();
            auto loaded = cache.load_prepared(cache_load, timing.cache_producer, &timing.cache_input_sha256);
            timing.cache_load_seconds = Timings::elapsed(started);
            if (!loaded) { std::println(stderr, "{}", loaded.error().message); return 1; }
            timing.cache_loaded = *loaded;
            std::println("loaded {} prepared native handlers", *loaded);
        }
        auto save_cache = [&] {
            if (cache_save.empty()) return true;
            const auto started = Timings::Clock::now();
            auto saved = cache.save_prepared(cache_save, timing.cache_producer);
            timing.cache_save_seconds = Timings::elapsed(started);
            timing.cache_saved = saved.has_value();
            if (!saved) std::println(stderr, "{}", saved.error().message);
            return saved.has_value();
        };
        timing.setup = Timings::elapsed(timing.started);
        const auto cfg_started = Timings::Clock::now();
        auto cfg = taroo::devirt::recover_guest_cfg(
            [&](auto at, auto &state, const auto &eval) { return cache.evaluate(at, state, eval); }, *image, entry,
            std::move(entry_memory), recovery);
        timing.cfg = Timings::elapsed(cfg_started);
        timing.native_handlers = cache.statistics();
        if (!cfg) { std::println(stderr, "{}", cfg.error().message); return 1; }
        timing.cfg_complete = cfg->exploration_complete;
        std::ofstream graph(prefix + ".cfg.json"), dot(prefix + ".cfg.dot");
        graph << taroo::devirt::guest_cfg_json(*cfg);
        dot << taroo::devirt::guest_cfg_dot(*cfg);
        graph.flush();
        dot.flush();
        if (!graph || !dot) { std::println(stderr, "CFG output write failed"); return 1; }
        std::println("{} guest/native instructions in {} blocks; exploration {}; {} unresolved",
            cfg->instructions.size(), cfg->blocks.size(), cfg->exploration_complete ? "complete" : "incomplete",
            cfg->unresolved.size());
        for (const auto &detail : cfg->unresolved) std::println("    {}", detail);
        std::fflush(stdout);
        if (semantics && cfg->exploration_complete) {
            timing.semantics_attempted = true;
            const auto semantics_started = Timings::Clock::now();
            std::ofstream output(prefix + ".blocks.jsonl");
            if (!output) { std::println(stderr, "cannot write block semantics"); return 1; }
            std::string metadata;
            llvm::raw_string_ostream metadata_stream(metadata);
            llvm::json::OStream metadata_json(metadata_stream);
            metadata_json.object([&] {
                metadata_json.attribute("schema", "taroo.block_program.v1");
                metadata_json.attribute("function", argv[2]);
                metadata_json.attribute("entry_block", cfg->entry_block);
                metadata_json.attribute("ordered_memory_accesses", memory_semantics);
                if (shared_expressions) metadata_json.attribute("expression_encoding", "row-local-root-table-v1");
                metadata_json.attribute("entry_rsp", std::format("{:#x}", entry_rsp));
                metadata_json.attribute("finite_word_values", recovery.finite_word_values);
                // Replay budgets, so taroo-vm-memory replays under the same limits.
                metadata_json.attribute("max_handler_paths", recovery.max_handler_paths);
                metadata_json.attribute("max_evaluations", recovery.max_evaluations);
                metadata_json.attribute("max_read_addresses", recovery.eval.max_read_addresses);
                metadata_json.attribute("profile_handler_allocations", recovery.profile_handler_allocations);
                metadata_json.attribute("partition_image_rvas", recovery.partition_image_rvas);
                if (recovery.eval.model_external_calls) {
                    metadata_json.attribute("external_calls", "win64 library contracts: memset memcpy memmove memcmp; read-only string functions");
                    // Library models read the image's immutable bytes (a string
                    // argument in .rdata); the checker maps them from this file.
                    metadata_json.attribute("image_path", std::filesystem::absolute(argv[1]).string());
                }
                if (recovery.fault_exits) metadata_json.attribute("fault_exits", "architectural faults are terminal outcomes");
                if (thread_environment) metadata_json.attributeObject("thread_environment", [&] {
                    metadata_json.attribute("teb", std::format("{:#x}", kThreadTeb));
                    metadata_json.attribute("tls_array", std::format("{:#x}", kThreadTlsArray));
                    metadata_json.attribute("tls_block", std::format("{:#x}", kThreadTlsBlock));
                    metadata_json.attribute("region_bytes", kThreadRegionBytes);
                    metadata_json.attribute("stack_limit", std::format("{:#x}", thread_stack_limit));
                });
                metadata_json.attribute("state_base", std::format("{:#x}", recovery.eval.state_base));
                metadata_json.attribute("state_bytes", layout.size());
                metadata_json.attributeArray("image_segments", [&] {
                    for (const auto &segment : image->segments()) metadata_json.object([&] {
                        metadata_json.attribute("name", segment.name);
                        metadata_json.attribute("address", std::format("{:#x}", segment.address));
                        metadata_json.attribute("bytes", segment.size);
                        metadata_json.attribute("permissions", taroo::image::perm_string(segment.perms));
                    });
                });
                metadata_json.attributeObject("registers", [&] {
                    for (std::uint32_t reg = 0; reg < registers.registers().size(); ++reg)
                        if (registers.at(reg).cls == taroo::arch::RegClass::Gpr)
                            metadata_json.attribute(registers.at(reg).name,
                                std::format("{:#x}", recovery.eval.state_base + layout.offset_of(reg)));
                });
            });
            std::ofstream metadata_file(prefix + ".blocks.meta.json");
            metadata_file << metadata;
            metadata_file.flush();
            if (!metadata_file) { std::println(stderr, "cannot write block metadata"); return 1; }
            std::map<std::size_t, std::size_t> owner;
            for (std::size_t block = 0; block < cfg->blocks.size(); ++block)
                for (auto instruction : cfg->blocks[block].instructions) owner[instruction] = block;
            std::size_t complete = 0, variant = 0;
            for (auto &entry_state : cfg->block_entries) {
                const auto &block = cfg->blocks[entry_state.block];
                std::vector<std::uint64_t> handlers;
                for (auto id : block.instructions) handlers.push_back(cfg->instructions[id].handler);
                taroo::devirt::BlockSemanticOptions semantic_options;
                semantic_options.finite_word_values = recovery.finite_word_values;
                semantic_options.eval.model_external_calls = recovery.eval.model_external_calls;
                semantic_options.fault_exits = recovery.fault_exits;
                semantic_options.capture_memory_effects = memory_semantics;
                semantic_options.eval.max_read_addresses = recovery.eval.max_read_addresses;
                semantic_options.max_paths = recovery.max_handler_paths;
                semantic_options.max_evaluations = recovery.max_evaluations;
                const auto replay_started = Timings::Clock::now();
                auto recovered = taroo::devirt::recover_block_semantics(
                    [&](auto at, auto &state, const auto &eval) { return cache.evaluate(at, state, eval); },
                    *image, handlers, std::move(entry_state.memory), semantic_options);
                timing.semantic_replay += Timings::elapsed(replay_started);
                timing.native_handlers = cache.statistics();
                if (!recovered) { std::println(stderr, "block {}: {}", entry_state.block, recovered.error().message); return 1; }
                for (auto &outcome : recovered->outcomes) if (outcome.stop == taroo::devirt::EvalStop::Dispatch) {
                    for (const auto &edge : cfg->instructions[block.instructions.back()].edges) {
                        const auto &target = cfg->instructions[edge.target];
                        if (target.handler == outcome.next && target.location == outcome.dispatch)
                            outcome.target_block = owner[edge.target];
                    }
                    if (!outcome.target_block) {
                        outcome.gaps.push_back("semantic transfer has no matching recovered CFG edge");
                        outcome.exact = false;
                        recovered->complete = false;
                    }
                }
                const auto export_started = Timings::Clock::now();
                llvm::raw_os_ostream stream(output);
                llvm::json::OStream json(stream);
                json.object([&] {
                    json.attribute("block", entry_state.block);
                    json.attribute("variant", variant++);
                    json.attributeBegin("semantics");
                    taroo::devirt::write_block_semantics_json(*recovered, json, shared_expressions);
                    json.attributeEnd();
                });
                stream << '\n'; stream.flush(); output.flush();
                timing.semantic_export += Timings::elapsed(export_started);
                if (!output) { std::println(stderr, "block semantics write failed"); return 1; }
                complete += recovered->complete;
                ++timing.semantic_variants;
                timing.complete_variants += recovered->complete;
                timing.memory_variants += recovered->complete && std::all_of(recovered->outcomes.begin(), recovered->outcomes.end(),
                    [](const auto &outcome) { return outcome.memory_trace_complete; });
                timing.semantics = Timings::elapsed(semantics_started);
                std::println("block {}: {} outcomes, {} evaluations, semantics {}", entry_state.block,
                    recovered->outcomes.size(), recovered->evaluations, recovered->complete ? "complete" : "partial");
                std::fflush(stdout);
            }
            std::println("{}/{} block entry variants have complete semantics", complete, cfg->block_entries.size());
            if (complete != cfg->block_entries.size()) return save_cache() ? 2 : 1;
        }
        if (!save_cache()) return 1;
        return cfg->exploration_complete ? 0 : 2;
    }
    std::ofstream trace(prefix + ".trace.jsonl");
    if (!trace) { std::println(stderr, "cannot write trace"); return 1; }
    taroo::devirt::ExploreOptions options;
    options.eval.max_read_addresses = recovery.eval.max_read_addresses;
    options.eval.registers = taroo::devirt::concrete_registers(layout, {{"rsp", entry_rsp}});
    options.eval.fork_indexed_reads = true;
    options.eval.trace_dispatch_dependencies = true;
    options.max_paths = recovery.max_handler_paths;
    options.max_handlers_per_path = recovery.max_evaluations;
    options.max_evaluations = recovery.max_evaluations;
    options.max_cached_handlers = recovery.max_cached_handlers;
    std::size_t step = 0;
    std::vector<taroo::devirt::GuestObservation> observations;
    options.on_step = [&](auto node, auto handler, const auto &before, const auto &eval,
                          const auto &result, const auto &) {
        observations.push_back({node, handler, result.stop, result.next,
            taroo::devirt::identify_bytecode_dispatch(result, *image)});
        std::map<std::uint32_t, std::uint64_t> values;
        for (std::uint32_t reg = 0; reg < registers.registers().size(); ++reg) {
            if (registers.at(reg).cls != taroo::arch::RegClass::Gpr) continue;
            if (auto value = before.read(eval.state_base + layout.offset_of(reg), 8)) values[reg] = *value;
        }
        for (const auto &[reg, value] : eval.registers) values[reg] = value;
        auto summary = taroo::devirt::summarize_handler(registers, handler, values, result, nullptr, &*image);
        std::string text;
        llvm::raw_string_ostream stream(text);
        llvm::json::OStream json(stream);
        auto hex = [](auto value) { return std::format("{:#x}", value); };
        json.object([&] {
            json.attribute("step", step++);
            json.attribute("segment", node);
            json.attribute("handler", hex(handler));
            json.attribute("stop", std::string(taroo::devirt::to_string(result.stop)));
            if (result.next) json.attribute("next", hex(*result.next));
            if (result.unresolved_address) {
                auto expression = llvm::json::parse(result.unresolved_address.json());
                if (expression) json.attribute("unresolved_address", *expression);
                else llvm::consumeError(expression.takeError());
            }
            if (summary.vip) json.attribute("vip_register", registers.at(*summary.vip).name);
            if (summary.vip_at) json.attribute("vip", hex(*summary.vip_at));
            json.attributeObject("before", [&] {
                for (auto [reg, value] : values) json.attribute(registers.at(reg).name, hex(value));
            });
            json.attributeObject("after", [&] {
                for (auto [reg, value] : result.registers)
                    if (registers.at(reg).cls == taroo::arch::RegClass::Gpr)
                        json.attribute(registers.at(reg).name, hex(value));
            });
            json.attributeArray("image_reads", [&] {
                for (auto [address, bytes] : result.reads) if (image->is_mapped(address))
                    json.object([&] { json.attribute("address", hex(address)); json.attribute("bytes", bytes); });
            });
            json.attributeArray("dispatch_sources", [&] {
                for (const auto &source : result.dispatch_sources) json.object([&] {
                    json.attribute("address", hex(source.address));
                    json.attribute("bytes", source.bytes);
                    json.attribute("image", source.image);
                    json.attribute("state", source.state);
                    if (source.value) json.attribute("value", hex(*source.value));
                    json.attributeArray("address_image_reads", [&] {
                        for (auto [at, bytes] : source.address_image_reads)
                            json.object([&] { json.attribute("address", hex(at)); json.attribute("bytes", bytes); });
                    });
                });
            });
        });
        trace << text << '\n';
    };
    options.on_path = [](const auto &path) {
        std::println("segment {}: {} handlers, {}", path.node, path.handlers,
            taroo::devirt::to_string(path.result.stop));
        std::fflush(stdout);
    };
    auto result = taroo::devirt::explore_paths(*lifter, *image, entry,
        taroo::devirt::ByteStore(&*image), options);
    if (!result) { std::println(stderr, "{}", result.error().message); return 1; }
    std::ofstream tree(prefix + ".tree.json");
    tree << taroo::devirt::exploration_json(*result);
    trace.flush();
    tree.flush();
    if (!trace || !tree) { std::println(stderr, "output write failed"); return 1; }
    std::println("{} dispatch observations; {} forks", step, result->forks);
    auto cfg = taroo::devirt::recover_guest_cfg(*result, observations);
    if (!cfg) { std::println(stderr, "{}", cfg.error().message); return 1; }
    std::ofstream graph(prefix + ".cfg.json"), dot(prefix + ".cfg.dot");
    graph << taroo::devirt::guest_cfg_json(*cfg);
    dot << taroo::devirt::guest_cfg_dot(*cfg);
    graph.flush();
    dot.flush();
    if (!graph || !dot) { std::println(stderr, "CFG output write failed"); return 1; }
    std::println("{} guest/native instructions in {} blocks; exploration {}",
        cfg->instructions.size(), cfg->blocks.size(), cfg->exploration_complete ? "complete" : "incomplete");
    return cfg->exploration_complete ? 0 : 2;
}
