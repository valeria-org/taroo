// taroo-vmcfg: first stage of the devirtualization pipeline.
//
// Lifts a VM-protected function's native handlers and recovers the guest
// (bytecode) control-flow graph. Dispatch observations retain the
// bytecode-fetch evidence needed to distinguish guest locations from shared
// native handlers. Outputs share the <output-prefix>:
//   .cfg.json / .cfg.dot     the recovered guest CFG (taroo.guest_cfg.v1)
//   .blocks.jsonl            with --semantics/--memory-semantics: one exact
//                            bit-vector transfer function per block variant
//   .blocks.meta.json        state/register addresses, segments, configuration
//   .timing.json             stage timings plus a configuration echo
// With --trace, the older path explorer runs instead and writes .trace.jsonl
// and .tree.json; the CFG is then rebuilt from its observations.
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
// A Windows x64 function starts after CALL has pushed an eight-byte return,
// so RSP is 8 mod 16. Keep the seed configurable (--entry-rsp): every
// recovered artifact is specialized to it.
constexpr std::uint64_t kDefaultEntryRsp = 0x7ffe0008;

// Synthetic thread environment for --thread-environment: a page-aligned TEB,
// its TLS pointer array and this module's TLS block, far from image and stack.
constexpr std::uint64_t kThreadTeb = 0x7ff000000000, kThreadTlsArray = 0x7ff000100000,
    kThreadTlsBlock = 0x7ff000200000, kThreadRegionBytes = 0x100000, kThreadTlsSlots = 64;
// Windows x64 TEB (NT_TIB) field offsets that recovery seeds.
constexpr std::uint64_t kTebStackLimit = 0x10;   // NT_TIB.StackLimit
constexpr std::uint64_t kTebSelf = 0x30;         // NT_TIB.Self, the TEB's own address
constexpr std::uint64_t kTebTlsPointer = 0x58;   // ThreadLocalStoragePointer
// The synthetic StackLimit sits this far below the entry RSP, page aligned.
constexpr std::uint64_t kSyntheticStackReserve = 0x100000;
constexpr std::uint64_t kPageMask = 0xfff;

// StackLimit for the synthetic TEB: below any recovered frame. It saturates
// at 0 so a small --entry-rsp cannot wrap it above the stack.
std::uint64_t synthetic_stack_limit(std::uint64_t entry_rsp) {
    return entry_rsp > kSyntheticStackReserve ? (entry_rsp - kSyntheticStackReserve) & ~kPageMask : 0;
}

// Parse a whole string as an unsigned 64-bit number: decimal, or with
// allow_hex also 0x-prefixed hexadecimal. Rejects empty or partial input.
std::optional<std::uint64_t> parse_u64(std::string_view text, bool allow_hex) {
    int base = 10;
    if (allow_hex && (text.starts_with("0x") || text.starts_with("0X"))) { text.remove_prefix(2); base = 16; }
    std::uint64_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value, base);
    if (text.empty() || error != std::errc{} || end != text.data() + text.size()) return std::nullopt;
    return value;
}

// Machine-readable stage timings survive ordinary incomplete/error exits: the
// destructor writes <prefix>.timing.json on every exit after argument
// parsing. Besides timings, it echoes the run's configuration, which the
// corpus sweep records. An external timeout is reported by the corpus driver,
// not as a completed run.
struct Timings {
    using Clock = std::chrono::steady_clock;
    std::string prefix;
    // Configuration echo; set in full before the first fallible step.
    std::uint64_t entry_rsp = kDefaultEntryRsp;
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
    // Measurements.
    Clock::time_point started = Clock::now();
    double setup = 0, cfg = 0, semantics = 0;
    double semantic_replay = 0, semantic_export = 0;
    bool cfg_complete = false, semantics_attempted = false;
    std::size_t semantic_variants = 0, complete_variants = 0, memory_variants = 0;
    std::string cache_load{}, cache_save{}, cache_producer{}, cache_input_sha256{};
    std::size_t cache_loaded = 0;
    double cache_load_seconds = 0, cache_save_seconds = 0;
    bool cache_saved = false;
    taroo::devirt::NativeHandlerStatistics native_handlers{};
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

// Everything the command line configures. Most settings go straight into
// GuestRecoveryOptions; the rest select the mode and the outputs.
struct VmcfgOptions {
    std::uint64_t entry_rsp = kDefaultEntryRsp;
    bool tracing = false;
    bool semantics = false;
    bool memory_semantics = false;
    bool raw_native_fragments = false;
    bool shared_expressions = false;
    bool thread_environment = false;
    // Options whose defaults are valid values, so validation needs to know
    // whether they were given explicitly.
    bool watch_bytes_specified = false;
    bool max_states_specified = false;
    bool loop_data_specified = false;
    std::string cache_load, cache_save;
    taroo::devirt::GuestRecoveryOptions recovery;
};

void print_usage() {
    std::println(stderr, "usage: taroo-vmcfg <image> <export> <output-prefix> [--trace|--semantics|--memory-semantics]");
    std::println(stderr, "    [--max-evals=N] [--max-states=N] [--max-paths=N] [--max-read-addresses=N] [--max-cached-handlers=N]");
    std::println(stderr, "    [--finite-word-values=1..256] [--loop-data-word-values=0..256] [--partition-image-rvas]");
    std::println(stderr, "    [--entry-rsp=N|0xHEX] [--max-pointer-contexts=N] [--split-indexed-forks] [--arena-nodes=N]");
    std::println(stderr, "    [--profile-states] [--profile-join-allocations] [--profile-handler-allocations] [--failure-diagnostics]");
    std::println(stderr, "    [--watch-join-address=N|0xHEX] [--watch-join-bytes=1..64] [--watch-join-related-address=N|0xHEX]");
    std::println(stderr, "    [--external-calls] [--thread-environment] [--fault-exits]");
    std::println(stderr, "optional worklist preparation: --load-handler-cache=DIR --save-handler-cache=NEW_DIR (trusted local snapshots, exact image/build binding)");
    std::println(stderr, "optional native preparation: --raw-native-fragments (skip instruction-local RTL optimization; incompatible with optimized handler snapshots)");
    std::println(stderr, "optional semantic export: --shared-expressions (row-local expression table; requires --semantics or --memory-semantics)");
}

// Parse argv[4..]. Prints the error and returns false on an invalid option.
bool parse_options(int argc, char **argv, VmcfgOptions &options) {
    auto &recovery = options.recovery;
    for (int i = 4; i < argc; ++i) {
        std::string_view flag(argv[i]);
        if (flag == "--raw-native-fragments") { options.raw_native_fragments = true; continue; }
        if (flag == "--external-calls") { recovery.eval.model_external_calls = true; continue; }
        if (flag == "--thread-environment") { options.thread_environment = true; continue; }
        if (flag == "--fault-exits") { recovery.fault_exits = true; continue; }
        if (flag == "--shared-expressions") { options.shared_expressions = true; continue; }
        if (flag == "--split-indexed-forks") { recovery.split_indexed_forks = true; continue; }
        if (flag == "--failure-diagnostics") { recovery.capture_failure_diagnostics = true; continue; }
        if (flag == "--profile-states") { recovery.profile_states = true; continue; }
        if (flag == "--profile-handler-allocations") { recovery.profile_handler_allocations = true; continue; }
        if (flag == "--profile-join-allocations") { recovery.profile_join_allocations = true; continue; }
        if (flag == "--partition-image-rvas") { recovery.partition_image_rvas = true; continue; }
        if (flag == "--trace") { options.tracing = true; continue; }
        if (flag == "--semantics") { options.semantics = true; recovery.retain_block_entries = true; continue; }
        if (flag == "--memory-semantics") { options.semantics = options.memory_semantics = true; recovery.retain_block_entries = true; continue; }
        const auto equal = flag.find('=');
        const auto name = flag.substr(0, equal);
        if ((name == "--load-handler-cache" || name == "--save-handler-cache") && equal != std::string_view::npos) {
            auto value = flag.substr(equal + 1);
            auto &destination = name == "--load-handler-cache" ? options.cache_load : options.cache_save;
            if (value.empty() || !destination.empty()) { std::println(stderr, "empty or duplicate cache option: {}", flag); return false; }
            destination = value;
            continue;
        }
        if ((name == "--entry-rsp" || name == "--watch-join-address" || name == "--watch-join-related-address") && equal != std::string_view::npos) {
            const auto address = parse_u64(flag.substr(equal + 1), true);
            if (!address) {
                std::println(stderr, "invalid uint64 {}: {}", name == "--entry-rsp" ? "stack pointer" : "join address", flag); return false;
            }
            if (name == "--entry-rsp") options.entry_rsp = *address;
            else if (name == "--watch-join-related-address") recovery.diagnostic_join_related_addresses.push_back(*address);
            else recovery.diagnostic_join_address = *address;
            continue;
        }
        if (equal == std::string_view::npos || (name != "--max-evals" && name != "--max-states" && name != "--arena-nodes" && name != "--max-cached-handlers" && name != "--max-paths" && name != "--max-read-addresses" && name != "--max-pointer-contexts" && name != "--watch-join-bytes" && name != "--finite-word-values" && name != "--loop-data-word-values")) {
            std::println(stderr, "unknown option: {}", flag); return false;
        }
        // Numeric limits are decimal and positive, except the two options
        // where 0 disables the feature.
        const auto parsed = parse_u64(flag.substr(equal + 1), false);
        if (!parsed || (!*parsed && name != "--max-pointer-contexts" && name != "--loop-data-word-values")) {
            std::println(stderr, "invalid positive limit: {}", flag); return false;
        }
        const auto limit = *parsed;
        if (name == "--max-pointer-contexts") recovery.max_pointer_contexts_per_location = limit;
        else if (name == "--arena-nodes") {
            if (limit > (1ull << 26)) { std::println(stderr, "arena node limit exceeds 2^26: {}", flag); return false; }
            taroo::devirt::set_symbolic_arena_capacity(static_cast<std::uint32_t>(limit));
        }
        else if (name == "--max-cached-handlers") recovery.max_cached_handlers = limit;
        else if (name == "--finite-word-values") {
            if (limit > 256) { std::println(stderr, "finite-word limit exceeds 256: {}", flag); return false; }
            recovery.finite_word_values = static_cast<unsigned>(limit);
        }
        else if (name == "--loop-data-word-values") {
            if (limit > 256) { std::println(stderr, "loop data word limit exceeds 256: {}", flag); return false; }
            recovery.loop_data_word_values = static_cast<unsigned>(limit);
            options.loop_data_specified = true;
        }
        else if (name == "--watch-join-bytes") {
            if (limit > 64) { std::println(stderr, "watched join span exceeds 64 bytes: {}", flag); return false; }
            recovery.diagnostic_join_bytes = static_cast<unsigned>(limit);
            options.watch_bytes_specified = true;
        }
        else if (name == "--max-evals") recovery.max_evaluations = limit;
        else if (name == "--max-read-addresses") {
            if (limit > UINT32_MAX) { std::println(stderr, "read-address limit exceeds uint32: {}", flag); return false; }
            recovery.eval.max_read_addresses = static_cast<unsigned>(limit);
        }
        else if (name == "--max-paths") recovery.max_handler_paths = limit;
        else { recovery.max_states = limit; options.max_states_specified = true; }
    }
    return true;
}

// Cross-option checks. Prints the first violation and returns false.
bool validate_options(const VmcfgOptions &options) {
    const auto &recovery = options.recovery;
    if (!recovery.diagnostic_join_related_addresses.empty() && !recovery.diagnostic_join_address) { std::println(stderr, "related join addresses require --watch-join-address"); return false; }
    if (recovery.diagnostic_join_related_addresses.size() > 16) { std::println(stderr, "at most 16 related join addresses"); return false; }
    std::set<std::uint64_t> related_words;
    for (auto at : recovery.diagnostic_join_related_addresses)
        if ((at & 7) || !related_words.insert(at).second) { std::println(stderr, "related join addresses must be distinct aligned words"); return false; }
    if (options.watch_bytes_specified && !recovery.diagnostic_join_address) { std::println(stderr, "--watch-join-bytes requires --watch-join-address"); return false; }
    if (recovery.diagnostic_join_address && *recovery.diagnostic_join_address > UINT64_MAX - (recovery.diagnostic_join_bytes - 1)) { std::println(stderr, "watched join span wraps uint64"); return false; }
    // The legacy --trace explorer implements none of the worklist-only options:
    // reject them rather than silently produce a different CFG.
    if (options.tracing) {
        const std::pair<bool, const char *> worklist_only[] = {
            {recovery.diagnostic_join_address.has_value(), "--watch-join-address"},
            {recovery.profile_states, "--profile-states"},
            {recovery.profile_handler_allocations, "--profile-handler-allocations"},
            {recovery.profile_join_allocations, "--profile-join-allocations"},
            {recovery.finite_word_values != 16, "--finite-word-values"},
            {recovery.partition_image_rvas, "--partition-image-rvas"},
            {recovery.capture_failure_diagnostics, "--failure-diagnostics"},
            {recovery.split_indexed_forks, "--split-indexed-forks"},
            {recovery.max_pointer_contexts_per_location != 0, "--max-pointer-contexts"},
            {options.thread_environment, "--thread-environment"},
            {recovery.eval.model_external_calls, "--external-calls"},
            {recovery.fault_exits, "--fault-exits"},
            {options.max_states_specified, "--max-states"},
            {options.loop_data_specified, "--loop-data-word-values"},
            {options.semantics, "--semantics"},
        };
        for (const auto &[given, flag] : worklist_only)
            if (given) { std::println(stderr, "{} requires worklist CFG recovery", flag); return false; }
    }
    if (options.shared_expressions && !options.semantics) { std::println(stderr, "--shared-expressions requires semantic export"); return false; }
    if (options.tracing && (!options.cache_load.empty() || !options.cache_save.empty())) { std::println(stderr, "handler snapshots require worklist CFG recovery"); return false; }
    return true;
}

// Resolve <export>: an exported symbol name, or an explicit 0x-prefixed
// address. Returns 0 when neither names an address.
std::uint64_t resolve_entry(const taroo::image::BinaryImage &image, std::string_view name) {
    std::uint64_t entry = 0;
    for (const auto &symbol : image.exports()) if (symbol.name == name) entry = symbol.address;
    // Require an explicit prefix so a misspelled export cannot silently
    // become an address. This also supports images without any exports.
    if (!entry && (name.starts_with("0x") || name.starts_with("0X"))) entry = parse_u64(name, true).value_or(0);
    return entry;
}

// The loaded inputs both recovery modes share.
struct Session {
    char **argv;  // argv[1] image path, argv[2] export, argv[0] this tool
    const taroo::image::BinaryImage &image;
    const taroo::sem::Lifter &lifter;
    const taroo::arch::RegisterFile &registers;
    const taroo::lift::StateLayout &layout;
    std::uint64_t entry;
    std::string prefix;
};

// Seed the synthetic thread environment for --thread-environment.
// The thread environment is guest-visible state: gs-relative reads stay
// reads of the running thread's TEB and TLS. Recovery places them at
// synthetic addresses so pointer chains resolve; the lowering maps those
// regions back to gs: and the module's TLS slot. Only the links of the chain
// are fixed, plus a stack limit below any recovered frame (the stack is
// committed).
bool seed_thread_environment(const Session &session, std::uint64_t entry_rsp,
                             taroo::devirt::GuestRecoveryOptions &recovery, taroo::devirt::ByteStore &entry_memory) {
    if (session.image.arch() != taroo::Arch::X86_64) { std::println(stderr, "--thread-environment requires x86-64"); return false; }
    const auto gs = session.layout.registers().find("gs_base");
    if (!gs) { std::println(stderr, "register file has no gs_base"); return false; }
    recovery.eval.registers.emplace(*gs, kThreadTeb);
    entry_memory.write(kThreadTeb + kTebSelf, 8, kThreadTeb);
    entry_memory.write(kThreadTeb + kTebStackLimit, 8, synthetic_stack_limit(entry_rsp));
    entry_memory.write(kThreadTeb + kTebTlsPointer, 8, kThreadTlsArray);
    for (std::uint64_t slot = 0; slot < kThreadTlsSlots; ++slot)
        entry_memory.write(kThreadTlsArray + 8 * slot, 8, kThreadTlsBlock);
    return true;
}

// <prefix>.blocks.meta.json: everything the checker and lowerer need to
// interpret the block DAGs, plus the configuration taroo-vm-memory replays.
std::string block_metadata_json(const Session &session, const VmcfgOptions &options, const taroo::devirt::GuestCfg &cfg) {
    const auto &recovery = options.recovery;
    std::string metadata;
    llvm::raw_string_ostream metadata_stream(metadata);
    llvm::json::OStream metadata_json(metadata_stream);
    metadata_json.object([&] {
        metadata_json.attribute("schema", "taroo.block_program.v1");
        metadata_json.attribute("function", session.argv[2]);
        metadata_json.attribute("entry_block", cfg.entry_block);
        metadata_json.attribute("ordered_memory_accesses", options.memory_semantics);
        if (options.shared_expressions) metadata_json.attribute("expression_encoding", "row-local-root-table-v1");
        metadata_json.attribute("entry_rsp", std::format("{:#x}", options.entry_rsp));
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
            metadata_json.attribute("image_path", std::filesystem::absolute(session.argv[1]).string());
        }
        if (recovery.fault_exits) metadata_json.attribute("fault_exits", "architectural faults are terminal outcomes");
        if (options.thread_environment) metadata_json.attributeObject("thread_environment", [&] {
            metadata_json.attribute("teb", std::format("{:#x}", kThreadTeb));
            metadata_json.attribute("tls_array", std::format("{:#x}", kThreadTlsArray));
            metadata_json.attribute("tls_block", std::format("{:#x}", kThreadTlsBlock));
            metadata_json.attribute("region_bytes", kThreadRegionBytes);
            metadata_json.attribute("stack_limit", std::format("{:#x}", synthetic_stack_limit(options.entry_rsp)));
        });
        metadata_json.attribute("state_base", std::format("{:#x}", recovery.eval.state_base));
        metadata_json.attribute("state_bytes", session.layout.size());
        metadata_json.attributeArray("image_segments", [&] {
            for (const auto &segment : session.image.segments()) metadata_json.object([&] {
                metadata_json.attribute("name", segment.name);
                metadata_json.attribute("address", std::format("{:#x}", segment.address));
                metadata_json.attribute("bytes", segment.size);
                metadata_json.attribute("permissions", taroo::image::perm_string(segment.perms));
            });
        });
        metadata_json.attributeObject("registers", [&] {
            for (std::uint32_t reg = 0; reg < session.registers.registers().size(); ++reg)
                if (session.registers.at(reg).cls == taroo::arch::RegClass::Gpr)
                    metadata_json.attribute(session.registers.at(reg).name,
                        std::format("{:#x}", recovery.eval.state_base + session.layout.offset_of(reg)));
        });
    });
    return metadata;
}

// Replay every retained block-entry state and write one semantics row per
// variant to <prefix>.blocks.jsonl. Returns the process exit code, or
// nullopt when every variant has complete semantics.
std::optional<int> export_block_semantics(const Session &session, const VmcfgOptions &options, taroo::devirt::GuestCfg &cfg,
                                          taroo::devirt::NativeHandlerCache &cache, Timings &timing) {
    const auto &recovery = options.recovery;
    timing.semantics_attempted = true;
    const auto semantics_started = Timings::Clock::now();
    std::ofstream output(session.prefix + ".blocks.jsonl");
    if (!output) { std::println(stderr, "cannot write block semantics"); return 1; }
    std::ofstream metadata_file(session.prefix + ".blocks.meta.json");
    metadata_file << block_metadata_json(session, options, cfg);
    metadata_file.flush();
    if (!metadata_file) { std::println(stderr, "cannot write block metadata"); return 1; }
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
    std::size_t complete = 0, variant = 0;
    for (auto &entry_state : cfg.block_entries) {
        const auto &block = cfg.blocks[entry_state.block];
        std::vector<std::uint64_t> handlers;
        for (auto id : block.instructions) handlers.push_back(cfg.instructions[id].handler);
        const auto replay_started = Timings::Clock::now();
        auto recovered = taroo::devirt::recover_block_semantics(
            [&](auto at, auto &state, const auto &eval) { return cache.evaluate(at, state, eval); },
            session.image, handlers, std::move(entry_state.memory), semantic_options);
        timing.semantic_replay += Timings::elapsed(replay_started);
        timing.native_handlers = cache.statistics();
        if (!recovered) { std::println(stderr, "block {}: {}", entry_state.block, recovered.error().message); return 1; }
        // Bind each dispatch to the CFG block it enters, through the edges
        // of the block's last instruction.
        for (auto &outcome : recovered->outcomes) if (outcome.stop == taroo::devirt::EvalStop::Dispatch) {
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
        const auto export_started = Timings::Clock::now();
        llvm::raw_os_ostream stream(output);
        llvm::json::OStream json(stream);
        json.object([&] {
            json.attribute("block", entry_state.block);
            json.attribute("variant", variant++);
            json.attributeBegin("semantics");
            taroo::devirt::write_block_semantics_json(*recovered, json, options.shared_expressions);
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
    std::println("{}/{} block entry variants have complete semantics", complete, cfg.block_entries.size());
    if (complete != cfg.block_entries.size()) return 2;
    return std::nullopt;
}

// Worklist guest-CFG recovery (the default mode), with optional prepared
// handler snapshots and semantic export. Returns the process exit code:
// 0 complete, 2 incomplete CFG or semantics, 1 error.
int run_worklist(const Session &session, VmcfgOptions &options, Timings &timing) {
    auto &recovery = options.recovery;
    const auto &cache_load = options.cache_load, &cache_save = options.cache_save;
    recovery.eval.registers = taroo::devirt::concrete_registers(session.layout, {{"rsp", options.entry_rsp}});
    taroo::devirt::ByteStore entry_memory(&session.image);
    if (options.thread_environment && !seed_thread_environment(session, options.entry_rsp, recovery, entry_memory)) return 1;
    recovery.progress = [](auto evaluations, auto states, auto instructions, auto widened) {
        std::println("{} evaluations, {} states, {} instructions, {} state widenings",
                     evaluations, states, instructions, widened);
        std::fflush(stdout);
    };
    taroo::devirt::NativeHandlerCache cache(session.lifter, session.image, recovery.region, recovery.max_cached_handlers);
    if (!cache_load.empty() || !cache_save.empty()) {
        // Snapshots are bound to the exact producing binary.
        static int executable_anchor;
        auto executable = llvm::sys::fs::getMainExecutable(session.argv[0], &executable_anchor);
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
        [&](auto at, auto &state, const auto &eval) { return cache.evaluate(at, state, eval); }, session.image, session.entry,
        std::move(entry_memory), recovery);
    timing.cfg = Timings::elapsed(cfg_started);
    timing.native_handlers = cache.statistics();
    if (!cfg) { std::println(stderr, "{}", cfg.error().message); return 1; }
    timing.cfg_complete = cfg->exploration_complete;
    std::ofstream graph(session.prefix + ".cfg.json"), dot(session.prefix + ".cfg.dot");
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
    if (options.semantics && cfg->exploration_complete) {
        if (auto code = export_block_semantics(session, options, *cfg, cache, timing)) {
            if (*code != 2) return *code;
            return save_cache() ? 2 : 1;
        }
    }
    if (!save_cache()) return 1;
    return cfg->exploration_complete ? 0 : 2;
}

// --trace: the legacy path explorer. Every handler step is written to
// <prefix>.trace.jsonl and the guest CFG is rebuilt from the observations.
int run_trace(const Session &session, const VmcfgOptions &options) {
    const auto &recovery = options.recovery;
    const auto &image = session.image;
    const auto &registers = session.registers;
    const auto &layout = session.layout;
    std::ofstream trace(session.prefix + ".trace.jsonl");
    if (!trace) { std::println(stderr, "cannot write trace"); return 1; }
    taroo::devirt::ExploreOptions explore;
    explore.eval.max_read_addresses = recovery.eval.max_read_addresses;
    explore.eval.registers = taroo::devirt::concrete_registers(layout, {{"rsp", options.entry_rsp}});
    explore.eval.fork_indexed_reads = true;
    explore.eval.trace_dispatch_dependencies = true;
    explore.max_paths = recovery.max_handler_paths;
    explore.max_handlers_per_path = recovery.max_evaluations;
    explore.max_evaluations = recovery.max_evaluations;
    explore.max_cached_handlers = recovery.max_cached_handlers;
    std::size_t step = 0;
    std::vector<taroo::devirt::GuestObservation> observations;
    explore.on_step = [&](auto node, auto handler, const auto &before, const auto &eval,
                          const auto &result, const auto &) {
        observations.push_back({node, handler, result.stop, result.next,
            taroo::devirt::identify_bytecode_dispatch(result, image)});
        std::map<std::uint32_t, std::uint64_t> values;
        for (std::uint32_t reg = 0; reg < registers.registers().size(); ++reg) {
            if (registers.at(reg).cls != taroo::arch::RegClass::Gpr) continue;
            if (auto value = before.read(eval.state_base + layout.offset_of(reg), 8)) values[reg] = *value;
        }
        for (const auto &[reg, value] : eval.registers) values[reg] = value;
        auto summary = taroo::devirt::summarize_handler(registers, handler, values, result, nullptr, &image);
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
                for (auto [address, bytes] : result.reads) if (image.is_mapped(address))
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
    explore.on_path = [](const auto &path) {
        std::println("segment {}: {} handlers, {}", path.node, path.handlers,
            taroo::devirt::to_string(path.result.stop));
        std::fflush(stdout);
    };
    auto result = taroo::devirt::explore_paths(session.lifter, image, session.entry,
        taroo::devirt::ByteStore(&image), explore);
    if (!result) { std::println(stderr, "{}", result.error().message); return 1; }
    std::ofstream tree(session.prefix + ".tree.json");
    tree << taroo::devirt::exploration_json(*result);
    // Flush before checking: buffered write errors are otherwise lost.
    trace.flush();
    tree.flush();
    if (!trace || !tree) { std::println(stderr, "output write failed"); return 1; }
    std::println("{} dispatch observations; {} forks", step, result->forks);
    auto cfg = taroo::devirt::recover_guest_cfg(*result, observations);
    if (!cfg) { std::println(stderr, "{}", cfg.error().message); return 1; }
    std::ofstream graph(session.prefix + ".cfg.json"), dot(session.prefix + ".cfg.dot");
    graph << taroo::devirt::guest_cfg_json(*cfg);
    dot << taroo::devirt::guest_cfg_dot(*cfg);
    graph.flush();
    dot.flush();
    if (!graph || !dot) { std::println(stderr, "CFG output write failed"); return 1; }
    std::println("{} guest/native instructions in {} blocks; exploration {}",
        cfg->instructions.size(), cfg->blocks.size(), cfg->exploration_complete ? "complete" : "incomplete");
    return cfg->exploration_complete ? 0 : 2;
}
}

// Exit codes: 0 complete, 2 recovered but incomplete, 1 error.
int main(int argc, char **argv) {
    if (argc < 4) { print_usage(); return 1; }
    VmcfgOptions options;
    if (!parse_options(argc, argv, options) || !validate_options(options)) return 1;
    const auto &recovery = options.recovery;
    // From here on every exit writes <prefix>.timing.json.
    Timings timing{
        .prefix = argv[3],
        .entry_rsp = options.entry_rsp,
        .pointer_context_limit = recovery.max_pointer_contexts_per_location,
        .split_indexed_forks = recovery.split_indexed_forks,
        .failure_diagnostics = recovery.capture_failure_diagnostics,
        .watch_join_address = recovery.diagnostic_join_address,
        .watch_join_bytes = recovery.diagnostic_join_bytes,
        .watch_join_related_addresses = recovery.diagnostic_join_related_addresses,
        .profile_join_allocations = recovery.profile_join_allocations,
        .finite_word_values = recovery.finite_word_values,
        .partition_image_rvas = recovery.partition_image_rvas,
        .profile_handler_allocations = recovery.profile_handler_allocations,
        .raw_native_fragments = options.raw_native_fragments,
        .shared_expressions = options.shared_expressions,
        .loop_data_word_values = recovery.loop_data_word_values,
        .cache_load = options.cache_load,
        .cache_save = options.cache_save,
    };
    auto image = taroo::image::load_file(argv[1]);
    if (!image) { std::println(stderr, "{}", image.error().message); return 1; }
    auto lifter = taroo::sem::Lifter::create(image->arch(), taroo::sem::LiftOptions{!options.raw_native_fragments});
    if (!lifter) { std::println(stderr, "{}", lifter.error().message); return 1; }
    const auto entry = resolve_entry(*image, argv[2]);
    if (!entry || !image->is_executable(entry)) {
        std::println(stderr, "executable export or 0x-prefixed address not found: {}", argv[2]); return 1;
    }
    llvm::LLVMContext context;
    const auto &registers = taroo::arch::RegisterFile::get(image->arch());
    taroo::lift::StateLayout layout(context, registers);
    const Session session{argv, *image, *lifter, registers, layout, entry, argv[3]};
    return options.tracing ? run_trace(session, options) : run_worklist(session, options, timing);
}
