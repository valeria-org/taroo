#pragma once

// Native signature recovery from a lifted, optimized (ABI-mode) program
// module: which argument registers of the calling convention a function
// reads, their widths, and whether it returns a value. Plus native wrappers
// that call a lifted function with ordinary arguments.
//
// In the lifted IR every guest function is `sub_<addr>(State*, mem*)`:
// registers are State fields, guest memory goes through runtime calls. A
// per-function register dataflow finds which argument registers' entry
// values are used, what is written to the return registers, and what each
// call site sets up; interprocedural fixpoints then pass parameters and
// results along calls, and rebuild imports' prototypes from their callers.
// facts.hpp reports the result; clean.hpp builds native-callable modules
// from it with emit_native_wrapper.

#include "taroo/arch/register_file.hpp"
#include "taroo/core/error.hpp"
#include "taroo/discover/program.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llvm {
class Function;
class Module;
} // namespace llvm

namespace taroo::analysis {

// The calling conventions recovered signatures follow (Microsoft x64,
// System V AMD64, AArch64 procedure call standard).
enum class CallingConv { Win64, SysV64, Aapcs64 };
std::string_view to_string(CallingConv cc) noexcept;

// Win64 for PE x86-64, SysV for other x86-64, AAPCS64 for AArch64.
CallingConv default_calling_convention(const image::BinaryImage &image) noexcept;

// Integer argument registers of `cc`, in order (parent register indices).
std::vector<std::uint32_t> argument_registers(CallingConv cc, const arch::RegisterFile &file);
// The integer result register (rax, x0).
std::uint32_t return_register(CallingConv cc, const arch::RegisterFile &file);
// Floating-point / vector argument registers (xmm0-3, xmm0-7, v0-7) and the
// FP return register (xmm0, v0), as parent registers (zmm*, v*).
std::vector<std::uint32_t> float_argument_registers(CallingConv cc, const arch::RegisterFile &file);
std::uint32_t float_return_register(CallingConv cc, const arch::RegisterFile &file);
// General-purpose registers a callee must preserve (the stack pointer is
// checked through the stack delta; vector callee-saved registers are not
// checked yet), and the volatile ones that carry no argument.
std::vector<std::uint32_t> callee_saved_registers(CallingConv cc, const arch::RegisterFile &file);
// Vector registers whose low bits are callee-saved, with how many bits
// (Win64: xmm6..xmm15, 128; AAPCS64: v8..v15, 64; SysV: none).
std::vector<std::pair<std::uint32_t, unsigned>> vector_callee_saved_registers(CallingConv cc,
                                                                              const arch::RegisterFile &file);
std::vector<std::uint32_t> scratch_registers(CallingConv cc, const arch::RegisterFile &file);

// The stack at a call, above the callee's entry stack pointer: the return
// address the call pushed (x86-64: 8 bytes; AArch64 keeps it in x30: 0),
// then the home space for the register arguments (Win64: 32 bytes), then
// the stack arguments, the first of them at first_stack_param_offset (Win64
// 0x28, SysV 8, AAPCS64 0).
constexpr std::int64_t return_address_bytes(CallingConv cc) noexcept { return cc == CallingConv::Aapcs64 ? 0 : 8; }
constexpr std::int64_t home_space_bytes(CallingConv cc) noexcept { return cc == CallingConv::Win64 ? 32 : 0; }
constexpr std::int64_t first_stack_param_offset(CallingConv cc) noexcept {
    return return_address_bytes(cc) + home_space_bytes(cc);
}

enum class ParamKind : std::uint8_t {
    Int,    // iN in a general-purpose register
    Float,  // f32 / f64 in the low lane of a vector register
    Vector, // a whole 128-bit vector register
};

// A guest memory access through a pointer: `bits` wide at `offset` from it.
struct FieldAccess {
    std::int64_t offset = 0;
    std::uint16_t bits = 0;
    bool read = false;
    bool write = false;
    friend bool operator==(const FieldAccess &, const FieldAccess &) = default;
};

// One parameter (or the result) of a recovered prototype: a register or a
// stack slot, with its kind and width.
struct Param {
    std::uint32_t reg = 0;   // parent register index
    std::uint16_t bits = 64; // Int: 32 when only the low half is used; Float: 32 / 64
    ParamKind kind = ParamKind::Int;
    // Int: used as a guest address (directly or at a constant offset), with
    // the accesses seen through it, sorted by offset: a struct layout.
    bool pointer = false;
    std::vector<FieldAccess> fields;
    // Set for a parameter passed on the stack: its offset from the stack
    // pointer at entry (Win64: 0x28 for the fifth; SysV: 8 for the first
    // stack one). `reg` is unused then.
    std::optional<std::int64_t> stack_offset;
};

// A recovered native prototype, plus how the function conforms to its
// calling convention.
struct Signature {
    CallingConv cc = CallingConv::SysV64;
    std::vector<Param> params;
    std::optional<Param> ret;
    bool variadic = false; // params are the fixed ones
    // Calling-convention conformance: callee-saved registers not holding
    // their entry value at some return, and registers read at entry that
    // are neither parameters nor saved (a custom convention: __chkstk reads
    // rax).
    std::vector<std::uint32_t> clobbered_callee_saved;
    std::vector<std::uint32_t> unexpected_entry_reads;
    // Argument registers the function passes on unchanged to a callee it
    // cannot see (an indirect call, a CFG dispatch): not parameters of its
    // own, but its native entry must carry them to that callee.
    std::vector<std::uint32_t> forwarded;
    // Return registers every return hands back holding their entry value
    // (__security_check_cookie keeps the caller's rax).
    std::vector<std::uint32_t> preserved_results;
    std::size_t call_sites = 0; // import prototypes: calls the evidence comes from
    // Variadic: the highest stack-argument offset (from the entry stack
    // pointer) any call site writes; 0 when none passes stack arguments.
    std::int64_t variadic_stack_top = 0;
};

// With register names: "i32 f(i64 rcx, f64 xmm1)". Win64 parameters are
// positional (the n-th one is in the n-th integer or vector register);
// SysV / AAPCS64 list the integer parameters, then the FP ones.
std::string format_signature(const Signature &signature, std::string_view name,
                             const arch::RegisterFile &file);
// A pointer parameter's accesses: "{+0 i32 r, +8 i64 w}".
std::string format_fields(const std::vector<FieldAccess> &fields);

// CFG dispatch thunks: `jmp rax`, or a single jump through a slot that
// holds one (the dispatch function pointer the compiler calls through). A
// call to one is an indirect call to rax.
std::set<std::uint64_t> dispatch_thunks(const discover::Program &program);

// `module` must come from lift_program over `program` (ABI flags mode).
// With `imports`, also prototypes of the imports called, from how their
// call sites set up arguments (keyed by callee name, "import.X").
std::map<std::uint64_t, Signature> recover_signatures(const discover::Program &program,
                                                      const llvm::Module &module,
                                                      std::map<std::string, Signature> *imports = nullptr);

// Defines `<ret> @native.<name>(ptr %mem, i64 %sp, <params>)`: a fresh
// State with the stack pointer at %sp and the arguments in their registers,
// a call to sub_<entry>, and the return register (void if none). On x86-64
// the caller provides the return-address slot at %sp.
Result<llvm::Function *> emit_native_wrapper(llvm::Module &module, std::uint64_t entry,
                                             const Signature &signature, std::string_view name);

} // namespace taroo::analysis
