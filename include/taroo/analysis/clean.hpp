#pragma once

// Clean LLVM IR: the lifted program with the State and the memory token
// gone. Every lifted function gets a native definition `@<name>(params)` from
// its recovered signature; functions that follow the calling convention
// (FunctionFacts::abi_conforming) are defined natively outright, the others
// keep their state-passing body (sub_<entry>) behind the native entry.
//
//   - Calls between lifted functions and to imports become native calls: the
//     argument registers and stack slots become arguments, the result goes
//     to the result register, volatile registers become undefined.
//     Indirect calls go through @taroo.icall, a switch over the functions'
//     guest entries (unknown targets are called as native code).
//   - Each native function has its own stack: an alloca holding its frame,
//     the frames of the state-passing functions it calls, the
//     return-address slot, home space and stack arguments.
//   - The image becomes one packed global, @image, holding every segment at
//     its offset from the lowest one, initialised from the file. Relocated
//     pointer slots hold their relocated value; when the image sits away
//     from address 0, those pointing at data hold its host address and
//     those pointing at a native function hold that function's address.
//     Images spanning more than 2 GiB are rejected.
//   - Guest memory accesses become loads and stores: off the stack alloca,
//     off @image for constant addresses, off a pointer parameter, or else
//     through @taroo.guest (image addresses into @image, other values used
//     as host addresses).
//   - Register values stay guest addresses; the stack and pointer parameters
//     are host pointers.

#include "taroo/analysis/facts.hpp"
#include "taroo/core/error.hpp"
#include "taroo/discover/program.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace llvm {
class LLVMContext;
class Module;
} // namespace llvm

namespace taroo::analysis {

struct CleanOptions {
    bool optimize = true;    // -O2 and read-only load folding at the end
    bool deobfuscate = true; // fold MBA with bitwright after memory lowering
    // Extra stack below the deepest frame access the analysis saw (for the
    // function and the state-passing functions it calls).
    std::uint64_t stack_slack = 512;
    // Testing: an indirect call to an address that is no lifted function
    // calls `i64 __taroo_foreign_call(i64 target)` (the host defines it)
    // instead of calling the address as native code.
    bool trap_foreign_calls = false;
    // Testing: a fault or stop the state lift would record (a noreturn call
    // that returned, #DE, ...) calls `void __taroo_test_stop(i64 site)`
    // before trapping.
    bool report_stops = false;
};

// The result of lift_clean.
struct CleanProgram {
    std::unique_ptr<llvm::Module> module; // owned by the context given to lift_clean
    std::vector<std::uint64_t> native;     // defined natively (conforming)
    std::vector<std::uint64_t> state_kept; // native entry over the state-passing body
    std::vector<std::pair<std::uint64_t, std::string>> failed; // not lifted: entry, reason
    // Native function name per lifted function.
    std::map<std::uint64_t, std::string> names;
};

// Guest stack reserved below a native entry's frame when the state-passing
// callees it reaches recurse. The depth is unknown statically, so this is a
// budget on top of one activation of each function on the deepest path:
// native entries nest (each has its own alloca), so it stays small next to
// the default 1 MiB Windows thread stack.
inline constexpr std::uint64_t kRecursionStackBytes = 16 * 1024;

// What the state-passing callees reachable from one function need below its
// frame: the deepest path counting one activation of each function on it,
// and whether a path leads back into a function already on it.
struct CalleeStack {
    std::uint64_t bounded = 0;
    bool recursive = false;
};

// Stack bytes below `entry`'s own frame used by the state-passing callees it
// reaches (transitively): per callee `per_call_bytes` (return address, home
// space), its frame and its own callees' need. Recursion adds
// kRecursionStackBytes to that bounded need. `memo` caches the walk across
// entries of one program. Used by lift_clean to size each native stack.
std::uint64_t state_callee_stack(const ProgramFacts &facts, std::uint64_t entry,
                                 const std::function<bool(std::uint64_t)> &stays_state_passing,
                                 std::uint64_t per_call_bytes, std::map<std::uint64_t, CalleeStack> &memo);

// Lifts `program` into `context` with the options the cleaner needs and
// rewrites it into native-signature functions. `facts` must come from
// analyze() over the same program (lifted with analysis_markers).
Result<CleanProgram> lift_clean(llvm::LLVMContext &context, const discover::Program &program,
                                const ProgramFacts &facts, const CleanOptions &options = {});

} // namespace taroo::analysis
