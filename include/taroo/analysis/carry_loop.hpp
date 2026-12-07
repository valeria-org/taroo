#pragma once

// Carry-propagation loops: the bitwise addition `while (c) { t = v ^ c;
// c = (v & c) << 1; v = t; }` that obfuscators (and some VM handlers) use
// in place of `v + c`. simplify_carry_loops recognizes the pure 64-bit form
// and replaces it with one `add`. It does not need bitwright.

#include <cstddef>

namespace llvm {
class Function;
} // namespace llvm

namespace taroo::analysis {

// Recognizes each pure 64-bit xor/and carry-propagation loop in `function`
// (a single block: two phis, xor, and, shl by 1, compare with 0, branch) and
// replaces its escaping result with modular addition of the initial value
// and carry. Loops touching memory, with side effects or with escaping
// intermediate state are left alone; termination is bounded by 64
// iterations. Returns the number of loops replaced.
std::size_t simplify_carry_loops(llvm::Function &function);

} // namespace taroo::analysis
