#pragma once

// archsem Function (a recovered CFG) → one LLVM function
//
//   ptr @sub_<address>(ptr noalias %state, ptr %mem)
//
// The registers the function touches are copied from %state into a local
// State on entry ("state promotion"); fragments run on the local copy, which
// SROA/mem2reg turn into SSA. The local copy is written back to %state
// wherever control leaves the function (returns, calls, tail jumps, faults,
// block-budget exhaustion) and reloaded after calls. Loading the stack
// pointer from %state assumes it lies at least 64 KiB away from 0 and from
// 2^64 (a !range annotation that lets null checks of stack addresses fold).
//
// Registers that only an opaque intrinsic's descriptor names (no node of the
// function reads or writes them) are not part of the local copy: a runtime
// that applies such register effects through __taroo_opaque's state pointer
// sees them only in single-instruction lifts.

#include "taroo/core/error.hpp"
#include "taroo/lift/state.hpp"
#include "taroo/sem/lifter.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <vector>
#include <string>
#include <string_view>

namespace llvm {
class Function;
class Module;
} // namespace llvm

namespace taroo::lift {

// Knobs and analysis results that steer translate_function. Pointer members
// and the objects std::function members refer to must outlive the call;
// the callbacks are only called during it, from the calling thread.
struct FunctionOptions {
    // Calling-convention assumption (Win64 / SysV / AAPCS64): status flags
    // are dead at calls and returns, so they are not written back there and
    // their computation can be deleted. x86 DF is kept (callers rely on it
    // being clear).
    bool abi_flags_dead = false;
    // Calls leave the function (the callee address is stored to the program
    // counter) instead of calling the callee: the unit archsem's
    // Machine::run(function) executes.
    bool stop_at_calls = false;
    // Calls __taroo_tick at every block entry and returns when it reports
    // exhaustion (bounded execution for testing).
    bool block_budget = false;
    // Analysis: each indirect jump calls __taroo_jump_site(site, target)
    // before leaving, so the target expression survives optimization.
    bool mark_indirect_jumps = false;
    // How an indirect jump is lowered, for the jump instruction at a site.
    // The resolutions below are tried in this order, each one falling
    // through to the next for targets it does not cover:
    //   jump_targets, import_tail_calls, tail_call_targets,
    //   then dispatch_indirect_jumps, else leaving with the PC at the target.
    //
    // Resolved indirect-jump targets (jump tables), keyed by the address of
    // the jump instruction: those targets become in-function edges.
    const std::map<std::uint64_t, std::vector<std::uint64_t>> *jump_targets = nullptr;
    // Resolved targets of indirect jumps that are tail calls (PLT / GOT
    // slots, function-pointer tables), keyed like jump_targets: each target
    // is tail-called as sub_<target>.
    const std::map<std::uint64_t, std::vector<std::uint64_t>> *tail_call_targets = nullptr;
    // Indirect jumps that tail-call an import: jump site → callee name.
    const std::map<std::uint64_t, std::string> *import_tail_calls = nullptr;
    // Names the function a direct call or tail jump to `address` refers to
    // (e.g. an import for a PLT stub). Default: function_name(address).
    std::function<std::string(std::uint64_t address)> callee_name;
    // Analysis: guest returns call __taroo_return_site(state, fn, pc) after
    // writing the state back, so facts about the returning state survive
    // optimization (the marker reads the state, so the register flush cannot
    // be sunk past it into a shared return block).
    bool mark_returns = false;
    // Whether the function at `address` never returns: a call to it ends the
    // path (no reload, no continuation).
    std::function<bool(std::uint64_t address)> is_noreturn;
    // Whether the indirect call at `site` never returns (a call through the
    // import slot of exit / ExitProcess / ...).
    std::function<bool(std::uint64_t site)> is_noreturn_call;
    // Indirect jumps nothing resolved (`jmp rax`) tail-call
    // __taroo_call_indirect(state, mem, target) instead of returning with
    // the program counter set: with a module dispatcher (see
    // analysis::emit_dispatcher) control continues in the target function.
    bool dispatch_indirect_jumps = false;
    // Block entries only unwind data reaches (discover::ExceptionHandler
    // in_function(): __except blocks, catch continuations, landing pads).
    // After a call in [try_begin, try_end) (any call when both are 0),
    // __taroo_unwind(mem, call_site) picks the handler control resumes at,
    // or 0 for the normal return.
    struct ExceptionEdge {
        std::uint64_t try_begin = 0;
        std::uint64_t try_end = 0;
        std::uint64_t target = 0;
    };
    std::vector<ExceptionEdge> exception_edges;
};

// Metadata kind on the `ret` of a guest return: !{!"return"}. Other exits
// (tail jumps, faults, stops) carry none.
inline constexpr const char *kExitMetadata = "taroo.exit";

// "sub_140001000"
inline constexpr std::string_view kFunctionPrefix = "sub_";
std::string function_name(std::uint64_t address);
std::optional<std::uint64_t> parse_function_name(std::string_view name) noexcept;

// Translates `function` into `module`, defining `name` (function_name of the
// entry address by default); an existing declaration of that name is filled
// in. Direct calls and tail jumps reference `sub_<target>` declarations.
Result<llvm::Function *> translate_function(llvm::Module &module, const StateLayout &layout,
                                            const sem::Function &function,
                                            const FunctionOptions &options = {},
                                            std::string_view name = {});

} // namespace taroo::lift
