// Example 06: Build a complete static binary audit report from taroo::Pipeline
// and taroo::analysis (function inventory, discovery provenance, ABI checks,
// string cross-references, and optional JSON + Graphviz DOT artifacts).
//
// Usage: 06_binary_audit_report <binary-path> [--out-dir <dir>]

#include "taroo/analysis/export.hpp"
#include "taroo/discover/program.hpp"
#include "taroo/pipeline.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <print>
#include <string>
#include <string_view>

namespace {

std::string format_found_by(std::uint32_t mask) {
    using taroo::discover::FoundBy;
    std::string out;
    auto add = [&](FoundBy flag, std::string_view label) {
        if ((mask & static_cast<std::uint32_t>(flag)) == 0) return;
        if (!out.empty()) out += '|';
        out += label;
    };
    add(FoundBy::Seed, "seed");
    add(FoundBy::Call, "call");
    add(FoundBy::TailJump, "tail");
    add(FoundBy::CodePointer, "ptr");
    add(FoundBy::CodeReference, "ref");
    add(FoundBy::ExceptionHandler, "eh");
    return out.empty() ? "-" : out;
}

bool write_text(const std::filesystem::path &path, const std::string &contents) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    return out.good();
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::println(stderr, "usage: {} <binary-path> [--out-dir <dir>]", argv[0]);
        return 2;
    }

    const std::filesystem::path binary_path = argv[1];
    std::optional<std::filesystem::path> out_dir;
    for (int i = 2; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--out-dir" && i + 1 < argc) {
            out_dir = std::filesystem::path(argv[++i]);
        } else {
            std::println(stderr, "unknown or incomplete argument: {}", argv[i]);
            return 2;
        }
    }

    auto pipe = taroo::Pipeline::load_file(binary_path);
    if (!pipe) {
        std::println(stderr, "load failed: {}", pipe.error().message);
        return 1;
    }
    auto program = pipe->discover();
    if (!program) {
        std::println(stderr, "discover failed: {}", program.error().message);
        return 1;
    }
    auto facts = pipe->analyze();
    if (!facts) {
        std::println(stderr, "analyze failed: {}", facts.error().message);
        return 1;
    }

    const taroo::image::BinaryImage &img = pipe->image();
    std::println("=== Image Header ===");
    std::println("name={} format={} arch={} base={:#x} entry={:#x} segments={} exports={} imports={}",
                 img.name(), taroo::image::to_string(img.format()), taroo::to_string(img.arch()),
                 img.image_base(), img.entry_point().value_or(0), img.segments().size(),
                 img.exports().size(), img.imports().size());

    std::size_t total_tables = 0;
    std::size_t total_ptr_tails = 0;
    std::size_t total_handlers = 0;
    std::size_t noreturn_count = 0;
    std::size_t unresolved_jumps = 0;
    for (const auto &[entry, info] : (*program)->functions()) {
        total_tables += info.jump_tables.size();
        total_ptr_tails += info.pointer_tail_calls.size();
        total_handlers += info.handlers.size();
        if (info.noreturn) ++noreturn_count;
        unresolved_jumps += info.unresolved_indirect_jumps.size();
    }

    std::println("\n=== Discovery Metrics ===");
    std::println("functions={} jump_tables={} pointer_tail_calls={} handlers={} noreturn={} unresolved_jumps={}",
                 (*program)->functions().size(), total_tables, total_ptr_tails, total_handlers,
                 noreturn_count, unresolved_jumps);

    std::println("\n=== Function Inventory ===");
    std::println("{:<12}  {:<18}  {:<12}  {:>4}  {:>5}  {:>5}  {:>4}  {:<7}  {}",
                 "entry", "name", "found_by", "blks", "insns", "frame", "jtbl", "abi", "prototype");
    for (const auto &[entry, fn] : (*facts)->functions) {
        const auto *info = (*program)->function(entry);
        const std::string found = info ? format_found_by(info->found_by) : "-";
        const std::size_t jtbl = info ? info->jump_tables.size() : 0;
        std::string abi = fn.abi_conforming ? "ok" : "deviates";
        if (!fn.abi_conforming && !fn.abi_deviations.empty()) {
            abi = fn.abi_deviations.front();
        }
        std::println("{:#010x}    {:<18}  {:<12}  {:>4}  {:>5}  {:>5}  {:>4}  {:<7}  {}",
                     entry, fn.name, found, fn.blocks, fn.instructions, fn.frame_bytes,
                     jtbl, abi, fn.prototype);
    }

    std::println("\n=== Strings & Cross-References ({} strings) ===", (*facts)->strings.size());
    for (const auto &s : (*facts)->strings) {
        auto [begin, end] = (*facts)->xrefs_to.equal_range(s.address);
        std::string refs;
        for (auto it = begin; it != end; ++it) {
            if (!refs.empty()) refs += ", ";
            refs += std::format("{:#x}", it->second.from);
        }
        std::println("  {:#010x}  {:>5}  \"{}\"  refs=[{}]",
                     s.address, s.wide ? "utf16" : "ascii", s.text, refs);
    }

    if (out_dir) {
        std::error_code ec;
        std::filesystem::create_directories(*out_dir, ec);
        if (ec) {
            std::println(stderr, "failed to create {}: {}", out_dir->string(), ec.message());
            return 1;
        }
        const auto json_path = *out_dir / "report.json";
        const auto cg_path = *out_dir / "callgraph.dot";
        const std::string json = taroo::analysis::to_json(**program, **facts);
        const std::string cg = taroo::analysis::callgraph_dot(**program, **facts);
        if (!write_text(json_path, json) || !write_text(cg_path, cg)) {
            std::println(stderr, "failed writing audit outputs to {}", out_dir->string());
            return 1;
        }
        std::println("\n=== Written Artifacts ===");
        std::println("  {} ({} bytes)", json_path.string(), json.size());
        std::println("  {} ({} bytes)", cg_path.string(), cg.size());

        const taroo::discover::FunctionInfo *best = nullptr;
        for (const auto &[entry, info] : (*program)->functions()) {
            if (!info.ok()) continue;
            if (!best || info.cfg->blocks().size() > best->cfg->blocks().size()) best = &info;
        }
        if (best) {
            const auto cfg_path = *out_dir / "largest.cfg.dot";
            const std::string dot = taroo::analysis::cfg_dot(*best, img);
            if (!write_text(cfg_path, dot)) {
                std::println(stderr, "failed writing {}", cfg_path.string());
                return 1;
            }
            std::println("  {} ({} bytes, function {:#x})", cfg_path.string(), dot.size(),
                         best->entry);
        }
    }

    return 0;
}
