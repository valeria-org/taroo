// taroo-vm-memory: second pipeline stage after taroo-vmcfg.
//
// Replays native handlers under saved block-entry constraints to enrich an
// existing CFG export (<saved>.cfg.json, .blocks.meta.json, .blocks.jsonl)
// with ordered memory effects. No source expressions are used: every block
// variant is re-derived from the native handler chain under the entry
// constants and known-bit facts that the saved export recorded. The replay
// uses the recovery configuration recorded in the saved metadata, so it
// models the same external calls, fault exits and finite word domains.
#include "taroo/devirt/block_semantics.hpp"
#include "taroo/devirt/guest_cfg.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/image/loader.hpp"
#include <llvm/IR/LLVMContext.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/JSON.h>
#include <llvm/Support/raw_ostream.h>
#include <filesystem>
#include <fstream>
#include <format>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>
// Last: on Windows this pulls in <windows.h> for BCrypt. It hashes with the
// system SHA-256 provider, because LLVM 21's SHA256 is wrong at 512 MiB.
#include "taroo-cli/frontier_hash.hpp"

namespace {
// Files are hashed in chunks of this size, so a large .blocks.jsonl is never
// held in memory just to fingerprint it.
constexpr std::size_t kHashChunkBytes = std::size_t{1} << 20;
// Saved entry constants are single bytes (block_semantics.cpp writes them
// from a std::map<std::uint64_t, std::uint8_t>).
constexpr std::uint64_t kMaxByteValue = 0xff;

std::string read_file(const std::string &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot read " + path);
    return {std::istreambuf_iterator<char>(input), {}};
}
// {path, sha256} of a file, hashed as prove_abi_memory.py recomputes it.
llvm::json::Object fingerprint(const std::string &path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot read " + path);
    taroo::cli::FrontierHasher hash;
    std::vector<char> chunk(kHashChunkBytes);
    while (input) {
        input.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
        const auto count = static_cast<std::size_t>(input.gcount());
        if (count && !hash.update(std::string_view(chunk.data(), count)))
            throw std::runtime_error("cannot hash " + path + " (no SHA-256 provider for files of 512 MiB or more?)");
    }
    if (input.bad()) throw std::runtime_error("cannot read " + path);
    auto digest = hash.finish();
    if (!digest) throw std::runtime_error("cannot hash " + path);
    return llvm::json::Object{{"path", std::filesystem::absolute(path).make_preferred().string()},
            {"sha256", std::move(*digest)}};
}
llvm::json::Value parse(const std::string &text) {
    auto value = llvm::json::parse(text);
    if (!value) throw std::runtime_error(llvm::toString(value.takeError()));
    return std::move(*value);
}
std::uint64_t hex(const llvm::json::Object &object, llvm::StringRef key) {
    auto value = object.getString(key);
    if (!value) throw std::runtime_error("missing address " + key.str());
    return std::stoull(value->str(), nullptr, 0);
}
std::string json(const llvm::json::Value &value) {
    std::string text;
    llvm::raw_string_ostream out(text);
    out << value;
    return text;
}

// Checked accessors for the saved export. The files are user-supplied and
// may be hand-edited or from another schema version, so every required field
// is validated before use and reported by name.
[[noreturn]] void invalid_saved(llvm::StringRef what) {
    throw std::runtime_error("invalid saved data: " + what.str());
}
const llvm::json::Object &require_object(const llvm::json::Value &value, llvm::StringRef what) {
    const auto *object = value.getAsObject();
    if (!object) invalid_saved(what);
    return *object;
}
const llvm::json::Object &require_child(const llvm::json::Object &object, llvm::StringRef key) {
    const auto *child = object.getObject(key);
    if (!child) invalid_saved(key);
    return *child;
}
const llvm::json::Array &require_array(const llvm::json::Object &object, llvm::StringRef key) {
    const auto *array = object.getArray(key);
    if (!array) invalid_saved(key);
    return *array;
}
std::uint64_t require_u64(const llvm::json::Value &value, llvm::StringRef what) {
    const auto number = value.getAsUINT64();
    if (!number) invalid_saved(what);
    return *number;
}
std::uint64_t require_field_u64(const llvm::json::Object &object, llvm::StringRef key) {
    const auto *value = object.get(key);
    if (!value) invalid_saved(key);
    return require_u64(*value, key);
}
std::int64_t require_integer(const llvm::json::Object &object, llvm::StringRef key) {
    const auto number = object.getInteger(key);
    if (!number) invalid_saved(key);
    return *number;
}
const llvm::json::Value &require_element(const llvm::json::Array &array, std::uint64_t index, llvm::StringRef what) {
    if (index >= array.size()) invalid_saved(what);
    return array[static_cast<std::size_t>(index)];
}

// Handler chain (native handler addresses) of every saved CFG block, by id.
std::map<std::size_t, std::vector<std::uint64_t>> block_handlers(const llvm::json::Object &graph) {
    const auto &blocks = require_array(graph, "blocks");
    const auto &instructions = require_array(graph, "instructions");
    std::map<std::size_t, std::vector<std::uint64_t>> handlers;
    for (const auto &value : blocks) {
        const auto &block = require_object(value, "block");
        auto &chain = handlers[static_cast<std::size_t>(require_field_u64(block, "id"))];
        for (const auto &id : require_array(block, "instructions")) {
            const auto &instruction = require_element(instructions, require_u64(id, "instruction id"), "instruction id");
            chain.push_back(hex(require_object(instruction, "instruction"), "handler"));
        }
    }
    return handlers;
}

// The recovery configuration taroo-vmcfg recorded in .blocks.meta.json. The
// replay must use it, or it would model a different program than the export.
taroo::devirt::BlockSemanticOptions saved_semantic_options(const llvm::json::Object &meta) {
    taroo::devirt::BlockSemanticOptions options;
    options.capture_memory_effects = true;
    options.eval.model_external_calls = meta.get("external_calls") != nullptr;
    options.fault_exits = meta.get("fault_exits") != nullptr;
    if (const auto *value = meta.get("finite_word_values")) {
        const auto words = require_u64(*value, "finite_word_values");
        if (words < 1 || words > 256) invalid_saved("finite_word_values");
        options.finite_word_values = static_cast<unsigned>(words);
    }
    // Budgets are recorded by newer exports; older ones used the defaults.
    if (const auto *value = meta.get("max_handler_paths"))
        options.max_paths = static_cast<std::size_t>(require_u64(*value, "max_handler_paths"));
    if (const auto *value = meta.get("max_evaluations"))
        options.max_evaluations = require_u64(*value, "max_evaluations");
    if (const auto *value = meta.get("max_read_addresses")) {
        const auto limit = require_u64(*value, "max_read_addresses");
        if (limit > UINT32_MAX) invalid_saved("max_read_addresses");
        options.eval.max_read_addresses = static_cast<unsigned>(limit);
    }
    return options;
}
}

int main(int argc, char **argv) try {
    if (argc < 4 || argc > 5) {
        std::cerr << "usage: taroo-vm-memory <image> <saved-prefix> <output-prefix> [symbolic-read-address-8bytes]\n";
        return 1;
    }
    const std::string saved(argv[2]), output(argv[3]);
    if (saved == output) throw std::runtime_error("use a separate output prefix");
    auto image = taroo::image::load_file(argv[1]);
    if (!image) throw std::runtime_error(image.error().message);
    auto lifter = taroo::sem::Lifter::create(image->arch());
    if (!lifter) throw std::runtime_error(lifter.error().message);
    llvm::LLVMContext context;
    const auto &registers = taroo::arch::RegisterFile::get(image->arch());
    taroo::lift::StateLayout layout(context, registers);
    taroo::devirt::GuestRecoveryOptions recovery;
    taroo::devirt::NativeHandlerCache cache(*lifter, *image, recovery.region, recovery.max_cached_handlers);
    auto cfg = parse(read_file(saved + ".cfg.json"));
    auto metadata = parse(read_file(saved + ".blocks.meta.json"));
    auto *graph = cfg.getAsObject();
    if (!graph || !graph->getBoolean("exploration_complete").value_or(false)) throw std::runtime_error("incomplete saved CFG");
    const auto handlers = block_handlers(*graph);
    auto *meta_object = metadata.getAsObject();
    if (!meta_object) invalid_saved("block metadata");
    auto &meta = *meta_object;
    // Read the saved configuration before the metadata is rewritten below.
    const auto base_options = saved_semantic_options(meta);
    meta["ordered_memory_accesses"] = true;
    meta["state_base"] = std::format("{:#x}", recovery.eval.state_base);
    meta["state_bytes"] = layout.size();
    meta["recovery"] = "native handler replay under saved block constraints; constraints remain proof obligations";
    meta["saved_prefix"] = saved;
    // Absolute, like taroo-vmcfg writes it: the checker maps image bytes from
    // this path, possibly from another working directory.
    meta["image_path"] = std::filesystem::absolute(argv[1]).string();
    meta["image_fingerprint"] = fingerprint(argv[1]);
    // argv[0] is only what the caller typed (no directory after a PATH lookup,
    // and usually no .exe on Windows), so fingerprint the running executable.
    static int executable_anchor;
    auto tool_path = llvm::sys::fs::getMainExecutable(argv[0], &executable_anchor);
    if (tool_path.empty()) tool_path = argv[0];
    meta["recovery_tool"] = fingerprint(tool_path);
    meta["memory_trace_model"] = "ordered native memory; unmodeled fences, atomics, calls and direct non-state memory reject completeness";
    llvm::json::Array saved_exports;
    for (const auto *suffix : {".cfg.json", ".blocks.meta.json", ".blocks.jsonl"})
        saved_exports.push_back(fingerprint(saved + suffix));
    meta["saved_exports"] = std::move(saved_exports);
    llvm::json::Array segments, storage;
    for (const auto &segment : image->segments()) segments.push_back(llvm::json::Object{
        {"name", segment.name}, {"address", std::format("{:#x}", segment.address)},
        {"bytes", segment.size}, {"permissions", taroo::image::perm_string(segment.perms)}});
    for (std::uint32_t reg = 0; reg < registers.registers().size(); ++reg) storage.push_back(llvm::json::Object{
        {"name", registers.at(reg).name}, {"address", std::format("{:#x}", recovery.eval.state_base + layout.offset_of(reg))},
        {"bytes", layout.store_size_of(reg)}});
    meta["image_segments"] = std::move(segments);
    meta["register_storage"] = std::move(storage);
    std::optional<std::uint64_t> symbolic;
    if (argc == 5) {
        symbolic = std::stoull(argv[4], nullptr, 0);
        if (!image->is_mapped(*symbolic) || !image->is_mapped(*symbolic + 7)) throw std::runtime_error("symbolic read must be mapped");
        meta["symbolic_memory"] = llvm::json::Array{llvm::json::Object{{"address", std::format("{:#x}", *symbolic)}, {"bytes", 8}}};
    }
    std::ofstream output_blocks(output + ".blocks.jsonl");
    if (!output_blocks) throw std::runtime_error("cannot open output");
    std::ifstream input(saved + ".blocks.jsonl");
    std::string line;
    std::size_t variants = 0;
    while (std::getline(input, line)) {
        auto record = parse(line);
        auto *row_object = record.getAsObject();
        if (!row_object) invalid_saved("block row");
        auto &row = *row_object;
        const auto block = static_cast<std::size_t>(require_field_u64(row, "block"));
        const auto &old = require_child(row, "semantics");
        if (!old.getBoolean("complete").value_or(false)) throw std::runtime_error("incomplete saved block");
        const auto schema = old.getString("schema");
        const bool shared_expressions = schema && *schema == "taroo.block_semantics.v2";
        if (!schema || (!shared_expressions && *schema != "taroo.block_semantics.v1"))
            throw std::runtime_error("unsupported saved block schema");
        const auto *expression_table = old.getArray("expression_table");
        if (shared_expressions && !expression_table) throw std::runtime_error("missing expression table");
        auto resolve_expression = [&](const llvm::json::Value &value, bool require_exact = true) -> const llvm::json::Object & {
            const auto *expr = value.getAsObject();
            if (!expr) throw std::runtime_error("missing saved expression");
            if (shared_expressions) {
                const auto ref_schema = expr->getString("schema");
                const auto *raw_index = expr->get("index");
                const auto index = raw_index ? raw_index->getAsUINT64() : std::nullopt;
                if (expr->size() != 2 || !ref_schema || *ref_schema != "taroo.bitvector.ref.v1" || !index ||
                    *index >= expression_table->size())
                    throw std::runtime_error("invalid saved expression reference");
                expr = (*expression_table)[static_cast<std::size_t>(*index)].getAsObject();
            }
            if (!expr || expr->getString("schema") != "taroo.bitvector.v1" ||
                (require_exact && !expr->getBoolean("exact").value_or(false)) || !expr->getArray("nodes") || !expr->getArray("inputs"))
                throw std::runtime_error("invalid saved expression graph");
            return *expr;
        };
        taroo::devirt::ByteStore state(&*image);
        std::set<std::uint64_t> constants;
        for (const auto &[address, value] : require_child(old, "entry_constants")) {
            const auto at = std::stoull(address.str(), nullptr, 0);
            const auto byte = require_u64(value, "entry constant");
            if (byte > kMaxByteValue) invalid_saved("entry constant above 0xff");
            state.write(at, 1, byte);
            constants.insert(at);
        }
        // Intersect facts across every use of a byte. Never union constraints
        // from alternative paths, which could silently narrow the input domain.
        std::map<std::uint64_t, std::pair<unsigned, unsigned>> facts;
        auto expression = [&](const llvm::json::Object &expr) {
            std::map<std::int64_t, unsigned> widths;
            for (const auto &n : require_array(expr, "nodes")) {
                const auto &node = require_object(n, "expression node");
                widths[require_integer(node, "id")] = static_cast<unsigned>(require_field_u64(node, "width"));
            }
            for (const auto &v : require_array(expr, "inputs")) {
                const auto &item = require_object(v, "expression input");
                const auto at = hex(item, "address"), zero = hex(item, "known_zero"), one = hex(item, "known_one");
                const auto width = widths.find(require_integer(item, "id"));
                if (width == widths.end()) invalid_saved("expression input id");
                if (width->second > 64) throw std::runtime_error("wide saved input unsupported");
                for (unsigned i = 0; i < (width->second + 7) / 8; ++i) {
                    auto mask = std::pair<unsigned,unsigned>{static_cast<unsigned>((zero >> (8*i)) & 255), static_cast<unsigned>((one >> (8*i)) & 255)};
                    auto [it, inserted] = facts.emplace(at + i, mask);
                    if (!inserted) { it->second.first &= mask.first; it->second.second &= mask.second; }
                }
            }
        };
        const auto &saved_outcomes = require_array(old, "outcomes");
        for (const auto &v : saved_outcomes) {
            const auto &outcome = require_object(v, "outcome");
            if (shared_expressions) if (const auto *accesses = outcome.getArray("memory_accesses")) {
                const bool complete_trace = outcome.getBoolean("memory_trace_complete").value_or(false);
                for (const auto &access : *accesses) {
                    const auto *event = access.getAsObject();
                    const auto *saved_value = event ? event->get("value") : nullptr;
                    if (!saved_value) throw std::runtime_error("missing saved memory event expression");
                    if (!complete_trace && saved_value->kind() == llvm::json::Value::Null) continue;
                    resolve_expression(*saved_value, complete_trace);
                }
            }
            for (const auto &guard : require_array(outcome, "guards")) expression(resolve_expression(guard));
            for (const auto &effect : require_array(outcome, "effects")) {
                const auto *saved_value = require_object(effect, "effect").get("value");
                if (!saved_value) throw std::runtime_error("missing saved effect value");
                expression(resolve_expression(*saved_value));
            }
        }
        for (auto [at, mask] : facts) if (!constants.contains(at)) {
            llvm::KnownBits bits(8);
            bits.Zero = llvm::APInt(8, mask.first); bits.One = llvm::APInt(8, mask.second);
            state.write_bits(at, bits, "saved block input");
        }
        if (symbolic) state.forget(*symbolic, 8, "arbitrary caller-visible memory");
        const auto chain = handlers.find(block);
        if (chain == handlers.end()) throw std::runtime_error(std::format("saved block {} is not in the saved CFG", block));
        auto recovered = taroo::devirt::recover_block_semantics(
            [&](auto at, auto &memory, const auto &eval) { return cache.evaluate(at, memory, eval); }, *image, chain->second, state,
            base_options);
        if (!recovered) throw std::runtime_error(recovered.error().message);
        if (!recovered->complete) throw std::runtime_error(std::format("incomplete replay of block {}", block));
        for (auto &outcome : recovered->outcomes) {
            if (!outcome.memory_trace_complete) throw std::runtime_error(std::format("incomplete memory trace of block {}", block));
            // Returns and (with fault exits) faults are terminal: no CFG target.
            if (outcome.stop == taroo::devirt::EvalStop::Returned) continue;
            if (base_options.fault_exits && outcome.stop == taroo::devirt::EvalStop::Fault) continue;
            std::set<std::size_t> targets;
            for (const auto &v : saved_outcomes) {
                const auto &candidate = require_object(v, "outcome");
                if (!candidate.getString("next") || hex(candidate, "next") != outcome.next) continue;
                if (candidate.getString("bytecode") && (!outcome.dispatch || hex(candidate, "bytecode") != outcome.dispatch->bytecode)) continue;
                if (auto target = candidate.getInteger("target_block")) targets.insert(static_cast<std::size_t>(*target));
            }
            if (targets.size() != 1) throw std::runtime_error("replayed transfer has no unique saved CFG target");
            outcome.target_block = *targets.begin();
        }
        row["semantics"] = parse(taroo::devirt::block_semantics_json(*recovered, shared_expressions));
        output_blocks << json(record) << '\n'; output_blocks.flush();
        if (!output_blocks) throw std::runtime_error("block output write failed");
        std::cout << "block " << block << ": " << recovered->outcomes.size() << " ordered memory traces\n" << std::flush;
        ++variants;
    }
    if (!variants || !input.eof()) throw std::runtime_error("invalid/empty block input");
    for (const auto &[suffix, contents] : std::vector<std::pair<std::string, std::string>>{
             {".cfg.json", json(cfg)}, {".blocks.meta.json", json(metadata)}}) {
        std::ofstream file(output + suffix);
        file << contents;
        file.close();
        if (!file) throw std::runtime_error("output write failed: " + output + suffix);
    }
    std::cout << variants << " block variants replayed from native handlers\n";
    return 0;
} catch (const std::exception &error) { std::cerr << error.what() << '\n'; return 1; }
