#pragma once

// A discovered program lifted into one LLVM module: every function that
// lifted becomes sub_<entry>; calls to import stubs and indirect calls
// through import slots (PE IAT, ELF GOT) become calls to `import.<name>`
// declarations; resolved jump tables become switches.
//
// Each lifted function has the state-passing shape
// `ptr sub_<entry>(ptr State, ptr mem)`: registers live in the State
// struct (lift/state.hpp), guest memory is reached through the runtime's
// __taroo_read/write calls on the `mem` token, and the returned token orders
// memory effects across calls.

#include "taroo/core/error.hpp"
#include "taroo/discover/program.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llvm {
class LLVMContext;
class Module;
} // namespace llvm

namespace taroo::analysis {

struct ProgramLiftOptions {
    bool optimize = true;      // LLVM -O2
    bool abi_flags_dead = true; // lift::FunctionOptions::abi_flags_dead
    // Emit the analysis markers analyze() needs (lift::FunctionOptions::mark_returns)
    // and keep functions from being inlined into each other.
    bool analysis_markers = false;
    // Promote private stack frames to locals (analysis::promote_stack).
    bool promote_stack = false;
    // Define __taroo_call_indirect as a dispatcher over the lifted functions
    // and route unresolved indirect jumps through it.
    bool dispatcher = true;
    // Tick the runtime's block budget at every block (bounded execution for
    // testing: lift::FunctionOptions::block_budget).
    bool block_budget = false;
    // Read the control state a user thread starts with
    // (arch::user_mode_environment: CR0/CR4/XCR0 enabling SSE and AVX,
    // MXCSR, the x87 control word) as constants, for each register no
    // lifted function writes. Native entries start from the same values;
    // without it every SSE instruction carries #UD/#NM exits that hide its
    // results from signature recovery.
    bool assume_user_environment = true;
};

// The result of lift_program.
struct ProgramModule {
    std::unique_ptr<llvm::Module> module; // owned by the context lift_program was given
    std::size_t lifted = 0;               // functions defined in `module`
    std::size_t stack_promoted = 0; // functions whose frame became locals
    std::vector<std::pair<std::uint64_t, std::string>> failed; // entry, reason
};

// "import.ExitProcess"
inline constexpr std::string_view kImportPrefix = "import.";
std::string import_function_name(std::string_view import_name);
std::optional<std::string_view> parse_import_name(std::string_view name) noexcept;

// Lifts every discovered function of `program` into a new module in
// `context`. Functions discovery could not decode, or that fail to
// translate, are listed in ProgramModule::failed (calls to them stay calls
// to a `sub_<entry>` declaration). Constant indirect calls are then resolved
// (resolve_indirect_calls), after a first optimization when `optimize` is set.
Result<ProgramModule> lift_program(llvm::LLVMContext &context, const discover::Program &program,
                                   const ProgramLiftOptions &options = {});

// Defines `__taroo_call_indirect(state, mem, target)` in `module`: a switch
// over every lifted function's entry that tail-calls it; other targets go to
// the runtime's __taroo_unresolved. Returns the number of cases.
std::size_t emit_dispatcher(llvm::Module &module, const discover::Program &program);

// Rewrites `__taroo_call_indirect(state, mem, read_64(mem, <slot>))` where
// <slot> is an import slot or a relocated code pointer into a direct call.
// Returns the number of calls rewritten.
std::size_t resolve_indirect_calls(llvm::Module &module, const image::BinaryImage &image);

} // namespace taroo::analysis
