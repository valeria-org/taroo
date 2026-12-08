#pragma once

// Fail-closed C23 backend for scalar recovered LLVM SSA.
//
// Translates defined functions of a clean scalar LLVM module into portable C23
// (preserving the recovered CFG as labels and lowering phi nodes with parallel
// copies). Refuses modules that still carry memory, vector, or floating-point
// values rather than silently guessing semantics.

#include "taroo/core/error.hpp"

#include <string>

namespace llvm {
class Module;
} // namespace llvm

namespace taroo::analysis {

Result<std::string> emit_c(const llvm::Module &module);

} // namespace taroo::analysis
