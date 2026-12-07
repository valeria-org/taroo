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
//     the return-address slot, home space and stack arguments.
//   - The image's segments become globals initialised from the file (with
//     relocated pointer slots holding their relocated guest values).
//   - Guest memory accesses become loads and stores: off the stack alloca,
//     off a segment global for constant addresses, off a pointer parameter,
//     or else through @taroo.guest (image addresses to their globals, other
//     values used as host addresses).
//   - Register values stay guest addresses; the stack and pointer parameters
//     are host pointers.

#include "taroo/analysis/facts.hpp"
#include "taroo/core/error.hpp"
#include "taroo/discover/program.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace llvm {
class LLVMContext;
class Module;
} // namespace llvm

namespace taroo::analysis {

struct CleanOptions {
    bool optimize = true;    // -O2 at the end (the State only disappears then)
    bool deobfuscate = true; // fold MBA with bitwright between the two opt runs
    // Extra stack below the deepest frame access the analysis saw.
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

struct CleanProgram {
    std::unique_ptr<llvm::Module> module;
    std::vector<std::uint64_t> native;     // defined natively (conforming)
    std::vector<std::uint64_t> state_kept; // native entry over the state-passing body
    std::vector<std::pair<std::uint64_t, std::string>> failed;
    // Native function name per lifted function.
    std::map<std::uint64_t, std::string> names;
};

// Lifts `program` into `context` with the options the cleaner needs and
// rewrites it into native-signature functions. `facts` must come from
// analyze() over the same program (lifted with analysis_markers).
Result<CleanProgram> lift_clean(llvm::LLVMContext &context, const discover::Program &program,
                                const ProgramFacts &facts, const CleanOptions &options = {});

} // namespace taroo::analysis
