#pragma once

// Optimizing lifted code with LLVM's standard pipeline, and simple IR size
// counters to measure what optimization (or deobfuscation) achieved.

#include <cstddef>

namespace llvm {
class Function;
class Module;
} // namespace llvm

namespace taroo::lift {

// LLVM's -O1 / -O2 / -O3 default pipelines.
enum class OptLevel { O1, O2, O3 };

// Runs LLVM's default per-module pipeline at `level` over lifted code.
void optimize(llvm::Module &module, OptLevel level = OptLevel::O2);

// Instruction counts of one function.
struct IrStats {
    std::size_t instructions = 0;
    std::size_t blocks = 0;
    std::size_t loads = 0;
    std::size_t stores = 0;
    std::size_t calls = 0;
};

// Counts `function`'s blocks and instructions, and among them its loads,
// stores and calls.
IrStats ir_stats(const llvm::Function &function);

} // namespace taroo::lift
