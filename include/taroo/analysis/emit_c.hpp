#pragma once

// LLVM IR to C23 (Clang dialect, GNU extensions).
//
// Translates a module (in practice lift_clean's output) into one C file that
// compiles on its own with clang -std=c23: globals become byte arrays (address
// words in their initializers become address-sized fields), memory goes
// through memcpy-based LOAD/STORE (any alignment, any aliasing), iN becomes
// unsigned _BitInt(N) or uint32_t/uint64_t so arithmetic wraps at the IR
// width, and a reducible CFG becomes if/else, for (;;) loops with break and
// continue, and switch, with phi nodes assigned on their edges. An irreducible
// CFG (or one nested too deep) stays as labels and gotos.
// Symbols keep their names (an asm label where the C name has to differ).
//
// Covers integer, floating-point, pointer, vector and aggregate values,
// atomics, direct and indirect calls, and the intrinsics lift_clean leaves.
// Refuses, with ErrorCode::Unsupported, what it cannot translate faithfully
// (inline asm calls, exception handling, indirectbr, static rounding modes,
// ...) rather than guess.

#include "taroo/core/error.hpp"

#include <string>

namespace llvm {
class Module;
} // namespace llvm

namespace taroo::analysis {

Result<std::string> emit_c(const llvm::Module &module);

} // namespace taroo::analysis
