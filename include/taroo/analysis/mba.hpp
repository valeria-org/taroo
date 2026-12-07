#pragma once

// Mixed boolean-arithmetic (MBA) simplification of LLVM IR, backed by
// bitwright's verified bit-vector simplifier. Each integer SSA value is
// lowered to a bit-vector expression over opaque leaves (arguments, loads,
// calls, phis, unsupported ops), simplified with the deobfuscate engine,
// and rewritten in place when the result is a smaller expression. Every
// rewrite preserves the value at every input: shifts and divisions are
// emitted so that they keep bitwright's total semantics (an oversized shift
// or a division LLVM would make poison or UB is guarded or not emitted).
// Integer min/max intrinsics and equal-input funnel shifts (rotations) are
// modeled, and wide integer constants retain every bit of their value.
//
// It folds the additive MBA identities obfuscators emit —
// (a ^ b) + 2*(a & b) => a + b, (a | b) - (a & b) => a ^ b, ... — that
// LLVM's InstCombine leaves untouched. Without bitwright (TAROO_WITH_BITWRIGHT
// off) every function here is a no-op.

#include "taroo/analysis/carry_loop.hpp" // simplify_carry_loops, historically declared here
#include "taroo/core/error.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace llvm {
class Function;
class Module;
} // namespace llvm

namespace taroo::analysis {

struct MbaOptions {
    // Only rewrite when the simplified expression has at least this many
    // fewer distinct nodes than the original (avoids churn on a tie).
    unsigned min_savings = 1;
    // Skip values wider than this (bitwright handles up to 512 bits, but
    // very wide vectors-as-integers are rarely obfuscation).
    unsigned max_bits = 128;
};

// Simplifies every function of `module` (or one function). Returns the
// number of values rewritten. A bitwright error (such as its node cap
// overflowing on a huge function) stops the rewriting of that function and
// keeps the rewrites already made, each sound on its own; it is not
// reported as an error.
Result<std::size_t> simplify_mba(llvm::Module &module, const MbaOptions &options = {});
Result<std::size_t> simplify_mba(llvm::Function &function, const MbaOptions &options = {});

// One replaced predicate: the function, and the bitwright expressions of the
// original and of its proved-equivalent replacement.
struct PredicateProof {
    std::string function;
    std::string before;
    std::string after;
};

// Bounded synthesis of small single-input predicates: an icmp over one
// variable is replaced by `variable <op> constant` (or variable ± 1) when
// bitwright proves the two equivalent for all bit-vector inputs, without
// source or path assumptions. Returns one proof per replacement; running
// out of resources only skips candidates.
Result<std::vector<PredicateProof>> simplify_predicates(llvm::Module &module);

} // namespace taroo::analysis
