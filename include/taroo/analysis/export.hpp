#pragma once

// Exporters for ProgramFacts (see facts.hpp): machine-readable JSON and
// Graphviz renderings, used by `taroo analyze`.

#include "taroo/analysis/facts.hpp"

#include <string>

namespace taroo::analysis {

// Program facts as JSON: image summary, functions (with callees, imports,
// stack facts, jump tables and xrefs), strings with their referrers. Each
// signature parameter carries either "register" (its register's name) or
// "stack_offset" (its offset from the entry stack pointer).
std::string to_json(const discover::Program &program, const ProgramFacts &facts);

// Graphviz call graph: lifted functions and the imports they call.
std::string callgraph_dot(const discover::Program &program, const ProgramFacts &facts);

// Graphviz CFG of one function: blocks with their instructions.
std::string cfg_dot(const discover::FunctionInfo &function, const image::BinaryImage &image);

} // namespace taroo::analysis
