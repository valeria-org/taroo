#pragma once

// Evaluating a shared native function from one of its instruction blocks.
// NativeHandlerCache (explore.cpp) appends handlers into one function
// (native_region.hpp); a later handler that starts inside it is evaluated by
// entering that function at the handler's block instead of lifting it again.
// Implemented by the evaluator (eval.cpp).
#include "taroo/devirt/eval.hpp"
namespace llvm { class BasicBlock; }
namespace taroo::devirt::detail {
// Internal cache path. The caller has checked that native fragment boundaries
// are independent and that the synthetic entry contains only its branch.
Result<EvalResult> evaluate_native_entry(const llvm::Function &, const lift::StateLayout &,
    ByteStore &, const EvalOptions &, const llvm::BasicBlock *);
}
