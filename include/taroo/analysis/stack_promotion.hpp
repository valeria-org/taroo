#pragma once

// Stack promotion: rewrites a lifted function's accesses to its own stack
// frame (guest memory below the entry stack pointer) into accesses to a
// local alloca named `frame`, which SROA / mem2reg then turn into SSA values.
// Pushes and pops of saved registers and spills disappear; locals become
// values. It runs on the optimized program module, after lifting, and uses
// StackPointerAnalysis (stack_pointer.hpp) to resolve addresses.
//
// Sound only when the frame does not escape. A function is promoted when
// every value derived from the stack pointer is used as a guest memory
// access address at a constant offset from the entry stack pointer, as more
// stack arithmetic, or written back to the SP or a frame-pointer register.
// Nothing may be stored to memory, passed to a call, compared, or indexed.
// Kept in guest memory:
//   - everything at or above the entry SP (return address, incoming
//     arguments, home space);
//   - at each guest call, the area its callee reaches above the SP at the
//     call: the return-address slot and home space, and the stack arguments
//     it (or a callee it forwards them to) reads. Only accesses above the
//     highest such area are promoted. A callee not lifted in the module (an
//     import, an indirect call) is assumed to read its first 16 stack
//     arguments. A tail call at or above the entry SP sets no such limit:
//     its area is above the frame, which is dead once it is made.

#include "taroo/analysis/signature.hpp"
#include "taroo/discover/program.hpp"

#include <cstddef>

namespace llvm {
class Module;
}

namespace taroo::analysis {

struct StackPromotionStats {
    std::size_t functions = 0; // lifted functions examined
    std::size_t promoted = 0;  // functions whose frame was (partly) promoted
    std::size_t accesses = 0;  // guest memory accesses rewritten
    // Rejection breakdown for functions whose frames stayed in guest memory.
    std::size_t rejected_escape = 0;               // stack address escapes or used at unknown offset
    std::size_t rejected_unknown_call_sp = 0;      // SP is unknown at a guest call site
    std::size_t rejected_callee_unknown_reach = 0; // a callee accesses the stack at an unknown offset
    std::size_t rejected_callees_reach_entry = 0;  // callee stack reach covers the entry SP
    std::size_t rejected_straddle = 0;             // an access straddles the promotable window
    std::size_t rejected_no_window_accesses = 0;   // no frame accesses fall inside the window
    std::size_t rejected_too_large = 0;            // frame exceeds the 16 MiB alloca cap
};

// Promotes the frames of every function of `program` lifted into `module`
// (named sub_<entry>), with `cc` deciding the home space (Win64) above each
// call's return address.
StackPromotionStats promote_stack(llvm::Module &module, const discover::Program &program,
                                  CallingConv cc);

} // namespace taroo::analysis
