// Lightweight, schema-free formatting helpers for devirtualizer graphs:
// Graphviz DOT, concise text summary, and compact flat JSON.

#include "taroo/devirt/export.hpp"
#include <llvm/Support/JSON.h>
#include <llvm/Support/raw_ostream.h>
#include <format>

namespace taroo::devirt {

std::string exploration_dot(const ExploreResult &result) {
    std::string text = "digraph exploration {\n  label=\"Candidate path tree; feasibility unchecked\";\n";
    for (std::size_t id = 0; id < result.nodes.size(); ++id) {
        const auto &node = result.nodes[id];
        text += std::format("  n{} [shape={},label=\"{}\\nhandler {:#x}\\n{} handlers",
            id, node.path ? "box" : "diamond", to_string(node.stop), node.handler, node.handlers);
        if (node.branch_address) text += std::format("\\nfork {:#x}", *node.branch_address);
        if (node.path) text += std::format("\\npath {}", *node.path);
        text += "\"];\n";
        for (const auto &edge : node.edges) {
            const auto label = edge.read_address
                ? std::format("choice {}: {:#x}", edge.choice, *edge.read_address)
                : std::string(edge.choice ? "true" : "false");
            text += std::format("  n{} -> n{} [label=\"{}\"];\n", id, edge.target, label);
        }
    }
    return text + "}\n";
}

std::string guest_cfg_dot(const GuestCfg &cfg) {
    std::string text = "digraph guest_cfg {\n  node [shape=box];\n";
    for (std::size_t id = 0; id < cfg.blocks.size(); ++id) {
        const auto &block = cfg.blocks[id];
        const auto &first = cfg.instructions[block.instructions.front()];
        auto label = first.location ? std::format("bytecode {:#x}", first.location->bytecode)
                                    : std::format("native {:#x}", first.handler);
        text += std::format("  b{} [label=\"block {}\\n{}\\n{} instructions{}\"];\n", id, id,
            label, block.instructions.size(), cfg.instructions[block.instructions.back()].returned ? "\\nreturn" : "");
        for (auto next : block.successors) text += std::format("  b{} -> b{};\n", id, next);
    }
    return text + "}\n";
}

std::string guest_cfg_summary(const GuestCfg &cfg) {
    std::string out = std::format("{} instructions, {} blocks, entry block {}, {}",
        cfg.instructions.size(), cfg.blocks.size(), cfg.entry_block,
        cfg.exploration_complete ? "complete" : "incomplete");
    if (cfg.state_partitions) out += std::format(", {} state partitions", *cfg.state_partitions);
    out += std::format(" ({} evaluations, {} widenings)\n", cfg.evaluations, cfg.widened_states);
    for (const auto &reason : cfg.unresolved) out += std::format("  unresolved: {}\n", reason);
    return out;
}

std::string guest_cfg_json(const GuestCfg &cfg) {
    std::string text;
    llvm::raw_string_ostream stream(text);
    llvm::json::OStream json(stream, 2);
    json.object([&] {
        json.attribute("method", cfg.method);
        json.attribute("entry", cfg.entry);
        json.attribute("entry_block", cfg.entry_block);
        json.attribute("complete", cfg.exploration_complete);
        json.attribute("split_indexed_forks", cfg.split_indexed_forks);
        json.attribute("partition_image_rvas", cfg.partition_image_rvas);
        json.attribute("observations", cfg.observations);
        json.attribute("evaluations", cfg.evaluations);
        json.attribute("widened_states", cfg.widened_states);
        if (cfg.state_partitions) json.attribute("state_partitions", *cfg.state_partitions);
        json.attributeArray("unresolved", [&] {
            for (const auto &detail : cfg.unresolved) json.value(detail);
        });
        json.attributeArray("instructions", [&] {
            for (std::size_t id = 0; id < cfg.instructions.size(); ++id) {
                const auto &inst = cfg.instructions[id];
                json.object([&] {
                    json.attribute("id", id);
                    json.attribute("kind", inst.location ? "bytecode" : "native");
                    json.attribute("handler", std::format("{:#x}", inst.handler));
                    auto write_loc = [&](const BytecodeDispatch &loc) {
                        json.attribute("bytecode", std::format("{:#x}", loc.bytecode));
                        json.attribute("table", std::format("{:#x}", loc.table));
                        json.attribute("opcode", loc.opcode);
                    };
                    if (inst.location) json.attributeObject("location", [&] { write_loc(*inst.location); });
                    if (inst.context) json.attributeObject("context", [&] { write_loc(*inst.context); });
                    json.attribute("returned", inst.returned);
                    json.attribute("indexed_fork", inst.indexed_fork);
                    if (inst.external_call) json.attribute("external_call", true);
                    if (inst.faults) json.attribute("faults", true);
                    json.attributeArray("edges", [&] {
                        for (const auto &edge : inst.edges) json.object([&] {
                            json.attribute("target", edge.target);
                            if (!edge.segments.empty()) json.attributeArray("segments", [&] {
                                for (auto segment : edge.segments) json.value(segment);
                            });
                        });
                    });
                });
            }
        });
        json.attributeArray("blocks", [&] {
            for (std::size_t id = 0; id < cfg.blocks.size(); ++id) json.object([&] {
                json.attribute("id", id);
                json.attributeArray("instructions", [&] { for (auto inst : cfg.blocks[id].instructions) json.value(inst); });
                json.attributeArray("successors", [&] { for (auto target : cfg.blocks[id].successors) json.value(target); });
            });
        });
    });
    return text;
}

} // namespace taroo::devirt
