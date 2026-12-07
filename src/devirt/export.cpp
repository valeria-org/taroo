// Serializing an exploration path tree (explore.hpp) for people and tools.
//
// exploration_json writes the ExploreResult tree as schema
// taroo.exploration.v1: every node (a straight run of handlers ending in a
// fork or a leaf), its outgoing choices, and each leaf's final evaluation.
// exploration_dot draws the same tree for Graphviz. Neither checks that a
// path is feasible; the tree records what the evaluator was asked to try.

#include "taroo/devirt/explore.hpp"
#include <llvm/Support/JSON.h>
#include <llvm/Support/raw_ostream.h>
#include <format>

namespace taroo::devirt {

std::string exploration_json(const ExploreResult &result) {
    std::string text;
    llvm::raw_string_ostream stream(text);
    llvm::json::OStream json(stream, 2);
    json.object([&] {
        json.attribute("schema", "taroo.exploration.v1");
        json.attribute("kind", "path_tree");
        json.attribute("feasibility", "unchecked");
        json.attribute("entry", std::format("{:#x}", result.entry));
        json.attribute("root", 0);
        json.attribute("evaluations", result.evaluations);
        json.attribute("forks", result.forks);
        json.attribute("cached_handlers", result.cached_handlers);
        json.attribute("truncated", result.truncated);
        json.attributeArray("nodes", [&] {
            for (std::size_t id = 0; id < result.nodes.size(); ++id) {
                const auto &node = result.nodes[id];
                json.object([&] {
                    json.attribute("id", id);
                    json.attribute("handler", std::format("{:#x}", node.handler));
                    json.attribute("handlers", node.handlers);
                    json.attribute("stop", std::string(to_string(node.stop)));
                    json.attribute("detail", node.detail);
                    if (node.branch_address)
                        json.attribute("branch_address", std::format("{:#x}", *node.branch_address));
                    if (node.path) json.attribute("path", *node.path);
                    json.attributeArray("read_choices", [&] {
                        for (auto address : node.read_choices) json.value(std::format("{:#x}", address));
                    });
                    json.attributeArray("edges", [&] {
                        for (const auto &edge : node.edges) json.object([&] {
                            json.attribute("target", edge.target);
                            json.attribute("choice", edge.choice);
                            if (edge.read_address)
                                json.attribute("read_address", std::format("{:#x}", *edge.read_address));
                        });
                    });
                });
            }
        });
        json.attributeArray("paths", [&] {
            for (const auto &path : result.paths) json.object([&] {
                json.attribute("node", path.node);
                json.attributeArray("branch_choices", [&] {
                    for (bool choice : path.branch_choices) json.value(choice);
                });
                json.attributeArray("indexed_choices", [&] {
                    for (auto choice : path.indexed_choices) json.value(choice);
                });
            });
        });
    });
    return text;
}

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

} // namespace taroo::devirt
