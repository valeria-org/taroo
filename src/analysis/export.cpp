// Fact exporters, the last stop of `taroo analyze`. They render the
// ProgramFacts that analyze() derived from the lifted program module as JSON
// (functions, signatures, stack slots, call-graph edges, jump tables, xrefs,
// strings), as a Graphviz call graph, and as a per-function Graphviz CFG
// built straight from discovery's control-flow graph. Nothing here looks at
// LLVM IR.

#include "taroo/analysis/export.hpp"

#include "taroo/lift/function.hpp"

#include <llvm/Support/JSON.h>
#include <llvm/Support/raw_ostream.h>

#include <format>
#include <set>

namespace taroo::analysis {

namespace {

std::string hex(std::uint64_t v) { return std::format("0x{:x}", v); }

std::string escape_dot(std::string_view text) {
    std::string out;
    for (char c : text) {
        if (c == '"' || c == '\\' || c == '{' || c == '}' || c == '<' || c == '>' || c == '|')
            out += '\\';
        out += c;
    }
    return out;
}

// "int", "pointer", "float" or "vector": how a parameter is used.
const char *param_kind_name(const Param &p) {
    switch (p.kind) {
    case ParamKind::Int: return p.pointer ? "pointer" : "int";
    case ParamKind::Float: return "float";
    case ParamKind::Vector: return "vector";
    }
    return "int";
}

// One parameter: where it is passed (a register, or an offset from the entry
// stack pointer), its kind and width, and for a pointer the struct fields
// accessed through it.
void write_param(llvm::json::OStream &json, const arch::RegisterFile &file, const Param &p) {
    json.object([&] {
        // A stack parameter's `reg` is unused (left at 0); naming it would
        // report register 0 instead of the slot.
        if (p.stack_offset)
            json.attribute("stack_offset", *p.stack_offset);
        else
            json.attribute("register", file.at(p.reg).name);
        json.attribute("kind", param_kind_name(p));
        json.attribute("bits", p.bits);
        if (p.pointer)
            json.attributeArray("fields", [&] {
                for (const FieldAccess &a : p.fields)
                    json.object([&] {
                        json.attribute("offset", a.offset);
                        json.attribute("bits", a.bits);
                        json.attribute("read", a.read);
                        json.attribute("write", a.write);
                    });
            });
    });
}

// The recovered prototype, its calling convention, ABI conformance and
// parameters, as attributes of the enclosing function object.
void write_signature(llvm::json::OStream &json, const arch::RegisterFile &file, const FunctionFacts &f) {
    json.attribute("prototype", f.prototype);
    json.attribute("calling_convention", std::string(to_string(f.signature->cc)));
    json.attribute("abi_conforming", f.abi_conforming);
    json.attributeArray("abi_deviations", [&] {
        for (const std::string &d : f.abi_deviations) json.value(d);
    });
    json.attributeArray("params", [&] {
        for (const Param &p : f.signature->params) write_param(json, file, p);
    });
}

void write_function(llvm::json::OStream &json, const discover::Program &program, const ProgramFacts &facts,
                    const arch::RegisterFile &file, std::uint64_t entry, const FunctionFacts &f) {
    const discover::FunctionInfo *info = program.function(entry);
    json.object([&] {
        json.attribute("entry", hex(entry));
        json.attribute("name", f.name);
        json.attribute("blocks", static_cast<std::int64_t>(f.blocks));
        json.attribute("instructions", static_cast<std::int64_t>(f.instructions));
        json.attribute("noreturn", f.noreturn);
        if (f.sp_delta) json.attribute("sp_delta", *f.sp_delta);
        json.attribute("frame_bytes", f.frame_bytes);
        if (!f.prototype.empty()) write_signature(json, file, f);
        json.attributeArray("stack_slots", [&] {
            for (const auto &[offset, slot] : f.stack_slots)
                json.object([&] {
                    json.attribute("offset", offset);
                    json.attribute("bits", slot.bits);
                    json.attribute("reads", static_cast<std::int64_t>(slot.reads));
                    json.attribute("writes", static_cast<std::int64_t>(slot.writes));
                });
        });
        json.attributeArray("callees", [&] {
            for (std::uint64_t c : f.callees) json.value(hex(c));
        });
        json.attributeArray("callers", [&] {
            for (std::uint64_t c : facts.callers(entry)) json.value(hex(c));
        });
        json.attributeArray("imports", [&] {
            for (const std::string &i : f.imports) json.value(i);
        });
        if (info != nullptr)
            json.attributeArray("jump_tables", [&] {
                for (const auto &[site, targets] : info->jump_tables)
                    json.object([&] {
                        json.attribute("site", hex(site));
                        json.attributeArray("targets", [&] {
                            for (std::uint64_t t : targets) json.value(hex(t));
                        });
                    });
            });
        json.attributeArray("xrefs", [&] {
            for (const Xref &x : f.xrefs)
                json.object([&] {
                    json.attribute("from", hex(x.from));
                    json.attribute("kind", std::string(to_string(x.kind)));
                    if (x.to != 0) json.attribute("to", hex(x.to));
                    if (x.bits != 0) json.attribute("bits", x.bits);
                    if (!x.target_name.empty()) json.attribute("target", x.target_name);
                });
        });
    });
}

} // namespace

std::string to_json(const discover::Program &program, const ProgramFacts &facts) {
    const image::BinaryImage &image = program.image();
    const arch::RegisterFile &file = arch::RegisterFile::get(image.arch());
    std::string text;
    llvm::raw_string_ostream stream(text);
    llvm::json::OStream json(stream, 2);

    json.object([&] {
        json.attributeObject("image", [&] {
            json.attribute("name", image.name());
            json.attribute("format", std::string(image::to_string(image.format())));
            json.attribute("arch", std::string(to_string(image.arch())));
            json.attribute("base", hex(image.image_base()));
            if (auto entry = image.entry_point()) json.attribute("entry", hex(*entry));
        });

        json.attributeArray("functions", [&] {
            for (const auto &[entry, f] : facts.functions) write_function(json, program, facts, file, entry, f);
        });

        json.attributeArray("import_prototypes", [&] {
            for (const auto &[name, prototype] : facts.import_prototypes)
                json.object([&] {
                    const Signature &sig = facts.import_signatures.at(name);
                    json.attribute("import", name);
                    json.attribute("prototype", prototype);
                    json.attribute("call_sites", static_cast<std::int64_t>(sig.call_sites));
                    json.attribute("variadic", sig.variadic);
                });
        });
        json.attributeArray("strings", [&] {
            for (const StringInfo &s : facts.strings)
                json.object([&] {
                    json.attribute("address", hex(s.address));
                    json.attribute("text", s.text);
                    if (s.wide) json.attribute("wide", true);
                    json.attributeArray("referenced_from", [&] {
                        auto [first, last] = facts.xrefs_to.equal_range(s.address);
                        for (auto it = first; it != last; ++it) json.value(hex(it->second.from));
                    });
                });
        });
    });
    return text;
}

std::string callgraph_dot(const discover::Program &program, const ProgramFacts &facts) {
    (void)program; // the facts carry everything the graph needs
    std::string out = "digraph callgraph {\n  node [shape=box, fontname=monospace];\n";
    for (const auto &[entry, f] : facts.functions)
        out += std::format("  \"{}\" [label=\"{}\\n{}\"{}];\n", hex(entry), escape_dot(f.name), hex(entry),
                           f.noreturn ? ", style=dashed" : "");
    std::set<std::string> imports;
    for (const auto &[entry, f] : facts.functions) {
        for (std::uint64_t callee : f.callees)
            if (facts.functions.contains(callee))
                out += std::format("  \"{}\" -> \"{}\";\n", hex(entry), hex(callee));
        for (const std::string &import : f.imports) {
            imports.insert(import);
            out += std::format("  \"{}\" -> \"{}\";\n", hex(entry), escape_dot(import));
        }
    }
    for (const std::string &import : imports)
        out += std::format("  \"{}\" [shape=ellipse, style=filled, fillcolor=lightgrey];\n",
                           escape_dot(import));
    out += "}\n";
    return out;
}

std::string cfg_dot(const discover::FunctionInfo &function, const image::BinaryImage &image) {
    std::string out = std::format("digraph \"{}\" {{\n  node [shape=record, fontname=monospace];\n",
                                  lift::function_name(function.entry));
    if (!function.cfg) return out + "}\n";
    for (sem::Block block : function.cfg->blocks()) {
        std::string label = hex(block.start_address()) + ":\\l";
        for (sem::FragmentRef fragment : block.fragments())
            label += escape_dot(std::format("{:x}  {}", fragment.address().value_or(0),
                                            fragment.disassembly())) +
                     "\\l";
        out += std::format("  b{} [label=\"{}\"];\n", block.id(), label);
        sem::Terminator term = block.terminator();
        for (archsem::CfgTarget target : term.targets()) {
            if (auto id = target.block()) out += std::format("  b{} -> b{};\n", block.id(), *id);
            else if (auto address = target.address())
                out += std::format("  b{} -> \"{}\" [style=dashed];\n", block.id(),
                                   escape_dot(image.name_for(*address).value_or(hex(*address))));
        }
    }
    out += "}\n";
    return out;
}

} // namespace taroo::analysis
