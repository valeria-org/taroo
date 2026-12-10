#pragma once

// Internal types, bounds, shared helpers, and phase declarations for native
// signature recovery (local_scan.cpp, interprocedural.cpp, abi_fit.cpp).

#include "taroo/analysis/signature.hpp"
#include "taroo/analysis/stack_pointer.hpp"

#include <llvm/IR/Constants.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace taroo::analysis::detail {

using analysis::wrapping_add;
using analysis::wrapping_neg;

// Bounds of the Scanner's def-use walks. Hitting one stops the walk with
// the plain answer: not the entry value, not a restore, a 64-bit width, no
// further uses or accesses.
inline constexpr int kMaxValueDepth = 8;            // phi / select / cast chains
inline constexpr int kMaxLowBitsDepth = 12;         // merges of a vector register's low part
inline constexpr int kMaxAddressDepth = 16;         // pointer arithmetic to an access
inline constexpr int kMaxStackStoreDepth = 4;       // truncations before a stack store
inline constexpr std::size_t kMaxMergeValues = 64;  // values visited through merges
// Rounds of the per-function register dataflow; loops settle within them.
// When the optimistic phase does not, dataflow() keeps the proven result.
inline constexpr int kMaxDataflowRounds = 16;
// Rounds of recover_signatures' parameter / result propagation; the result
// after the last round stands.
inline constexpr int kMaxInterproceduralRounds = 32;
// Stack parameters are looked for in 32 slots from the first one; a call
// site's stack arguments in 32 slots above the SP at the call.
inline constexpr std::int64_t kMaxStackParamBytes = 32 * 8;
// A constant set in an argument register is a pointer when it is an image
// address and at least this large (small values are counts and flags).
inline constexpr std::uint64_t kMinPointerConstant = 0x100;

inline Param param_of(std::uint32_t reg, std::uint16_t bits) {
    Param p;
    p.reg = reg;
    p.bits = bits;
    return p;
}

// Whether `and` with `mask` clears the low byte, keeping only upper bytes:
// the merge of a partial write (`mov al, 1`). Any width: vector register
// fields are i128 / i512, beyond what getZExtValue() may be asked for.
inline bool clears_low_byte(const llvm::ConstantInt &mask) {
    return mask.getValue().countr_zero() >= std::min(8u, mask.getBitWidth());
}

// Sorts a pointer's field accesses by offset and width, merging the
// read / write flags of accesses to the same field.
inline std::vector<FieldAccess> normalize_fields(std::vector<FieldAccess> fields) {
    std::ranges::sort(fields, {}, [](const FieldAccess &f) { return std::pair(f.offset, f.bits); });
    std::vector<FieldAccess> out;
    for (const FieldAccess &f : fields) {
        if (!out.empty() && out.back().offset == f.offset && out.back().bits == f.bits) {
            out.back().read |= f.read;
            out.back().write |= f.write;
        } else {
            out.push_back(f);
        }
    }
    return out;
}

// TAROO_DEBUG_ABI set: trace callee-saved registers found changed at a
// return (read once).
inline bool debug_abi() {
    static const bool enabled = std::getenv("TAROO_DEBUG_ABI") != nullptr;
    return enabled;
}

// Register content along a path: the entry value, a value this function
// stored since the last call (Set, with what it looks like), something
// else, or the result of a call. The meet of two different states is Dirty,
// or Set when both are Set; the may-information (maybe_entry, maybe_results)
// remembers what any path into the merge held.
struct RegState {
    enum Kind { Clean, Set, Dirty, CallResult } kind = Clean;
    std::string callee;
    // CallResult: the register's kind before the call (and its callee / width).
    Kind prior = Clean;
    std::string prior_callee;
    std::uint16_t prior_bits = 0;
    std::uint16_t bits = 0;
    bool pointer = false;
    bool fp = false;
    std::optional<std::uint64_t> constant;
    // Not Clean, but holding the entry value along some path into here.
    bool maybe_entry = false;
    // Callees whose result it may hold along some path (besides `callee`).
    std::set<std::string> maybe_results;
    // Set: another argument register's entry value plus a constant
    // (`mov rdx, rcx`, `lea rdx, [rcx+8]`), or a vector arg copied to another
    // vector register (`movapd xmm6, xmm3`).
    std::optional<std::pair<std::uint32_t, std::int64_t>> copy_of;
    std::optional<std::uint32_t> vector_copy_of;
    // Set: a vector register copy of a call's FP result (`movapd xmm3, xmm0`
    // after a call, kept across later calls): that load, whose callee (and
    // prior callee) a read of this register reads the result of.
    const llvm::LoadInst *result_copy = nullptr;
    // Set: true when the stored value is not consumed by any internal use
    // (only written to its return register / CPU flag fields).
    bool return_only = false;
    // Set: true when an x86-64 return register was loaded from [entry_sp - 8]
    // (the 1-byte `pop rax` epilogue stack-teardown idiom, e.g. after `push rax`).
    bool epilogue_pop = false;
    // RPO sequence number of the defining core instruction.
    std::uint64_t store_order = 0;
    friend bool operator==(const RegState &, const RegState &) = default;
    bool may_hold_entry() const { return kind == Clean || maybe_entry; }
    std::set<std::string> may_results() const {
        std::set<std::string> out = maybe_results;
        if (kind == CallResult) out.insert(callee);
        return out;
    }
    RegState meet(const RegState &o) const {
        if (*this == o) return *this;
        RegState m = of(Dirty);
        if (kind == Set && o.kind == Set) {
            m = of(Set);
            m.bits = std::max(bits, o.bits);
            m.pointer = pointer && o.pointer;
            m.fp = fp && o.fp;
            if (constant == o.constant) m.constant = constant;
            m.return_only = return_only && o.return_only;
            m.epilogue_pop = epilogue_pop && o.epilogue_pop;
            m.store_order = std::max(store_order, o.store_order);
        }
        m.maybe_entry = may_hold_entry() || o.may_hold_entry();
        m.maybe_results = may_results();
        m.maybe_results.merge(o.may_results());
        return m;
    }
    static RegState of(Kind kind, std::string callee = {}) {
        RegState s;
        s.kind = kind;
        s.callee = std::move(callee);
        return s;
    }
};

using Regs = std::map<std::uint32_t, RegState>;

// What a return register held before the call whose result a function
// returns: its kind, the callee when that was another call's result, and its
// width when Set.
struct PriorState {
    RegState::Kind kind = RegState::Clean;
    std::string callee;
    std::uint16_t bits = 0;
    friend bool operator==(const PriorState &, const PriorState &) = default;
};

// What a function does with its argument and return registers, from one
// forward pass over its optimized IR.
struct LocalFacts {
    std::set<std::uint32_t> direct_inputs;
    std::map<std::uint32_t, std::uint16_t> input_bits;
    std::map<std::uint32_t, ParamKind> input_kind; // vector registers: Float or Vector
    // Integer arguments used as guest addresses, with their accesses.
    std::map<std::uint32_t, std::vector<FieldAccess>> pointers;
    // Callers' evidence about callees' results: the integer or FP result
    // register is read after the call (and, for integer, used as an address).
    std::set<std::string> result_used;
    std::set<std::string> result_pointer;
    std::set<std::string> fp_result_used;
    // A result read after a call to a callee that may keep the register:
    // the callee called before it, whose result that is when it does.
    std::map<std::string, std::set<std::string>> result_used_through;
    std::map<std::string, std::set<std::string>> fp_result_used_through;
    // Arguments whose entry value may be the integer result (`return a`).
    std::set<std::uint32_t> returned_args;
    // Callee-saved registers not holding their entry value at some return;
    // registers whose entry value is used (other than saved to the stack).
    std::set<std::uint32_t> clobbered;
    std::set<std::uint32_t> entry_reads;
    struct Call {
        std::string callee;
        std::set<std::uint32_t> clean; // argument registers still holding entry values
        // Argument (and integer result) registers set since the previous
        // call, with what was stored; stack arguments written since then,
        // by offset from the stack pointer at the call.
        std::map<std::uint32_t, RegState> set;
        std::map<std::int64_t, std::uint16_t> stack_args;
        // Stack pointer at the call, from the entry stack pointer.
        std::optional<std::int64_t> sp;
        // A tail call (the function returns right after it): registers it
        // passes on unchanged (a thunk's) are arguments too.
        bool tail = false;
    };
    std::vector<Call> calls;
    // Per return register (integer, FP): written at a return point, the
    // widest value written, and callees whose result may be returned.
    std::map<std::uint32_t, bool> writes_return;
    // Set by the function itself (not just clobbered by a callee) at a return point.
    std::map<std::uint32_t, bool> sets_return;
    // Per return register: true when every return point where it is Set holds a
    // value with no internal consumer (i.e. computed purely for the return).
    std::map<std::uint32_t, bool> return_only;
    // Per return register: true when every Set return point came from an
    // x86-64 `[entry_sp - 8]` 64-bit load (`pop rax` stack teardown).
    std::map<std::uint32_t, bool> return_epilogue_pop;
    // Per return register: latest RPO core-instruction sequence at a return.
    std::map<std::uint32_t, std::uint64_t> return_order;
    std::map<std::uint32_t, std::uint16_t> return_bits;
    std::map<std::uint32_t, std::set<std::string>> returns_from;
    // Return registers some return point hands back holding their entry value.
    std::set<std::uint32_t> returns_entry;
    // Per return register: callees whose result some return point may hand
    // back (through merges too).
    std::map<std::uint32_t, std::set<std::string>> maybe_returns_from;
    // Callees whose result may be returned, with what the register held
    // before the call (its kind, and the callee of a CallResult): a callee
    // that leaves it alone (__security_check_cookie) returns that.
    std::map<std::uint32_t, std::map<std::string, PriorState>> returned_prior;
    // Stack parameters read, by offset from the entry stack pointer.
    std::map<std::int64_t, std::uint16_t> stack_params;
    // Variadic prologues: SysV reads al (vector-register count); Win64
    // spills r8 / r9 to their home slots.
    bool reads_al = false;
    bool spills_home = false;
    // Argument registers whose entry value is only stored to the stack
    // (a variadic function's register save area).
    std::set<std::uint32_t> only_stack_stored;
};

// Shared state threaded from local scanning through the interprocedural
// fixpoints into final signature fitting.
struct InterproceduralState {
    CallingConv cc = CallingConv::SysV64;
    std::vector<std::uint32_t> args;
    std::vector<std::uint32_t> fargs;
    std::set<std::uint32_t> vectors;
    std::uint32_t ret = 0;
    std::uint32_t fret = 0;
    std::int64_t first_stack = 0;

    std::map<std::string, std::uint64_t> by_name;
    std::map<std::uint64_t, LocalFacts> local;

    // SysV variadic call-site counts: callee -> (total sites, sites setting al <= 8).
    std::map<std::string, std::pair<std::size_t, std::size_t>> al_sites;
    std::map<std::uint64_t, bool> variadic;
    std::map<std::uint64_t, std::int64_t> variadic_top;

    // Return registers handed back unchanged on every path, and functions whose
    // integer return register is undefined on some path while written on others.
    std::map<std::uint64_t, std::set<std::uint32_t>> transparent;
    std::set<std::uint64_t> undefined_result;

    // Interprocedurally propagated parameters, field accesses, and return facts.
    std::map<std::uint64_t, std::map<std::int64_t, std::uint16_t>> stack_params;
    std::map<std::uint64_t, std::set<std::uint32_t>> params;
    std::map<std::uint64_t, std::map<std::uint32_t, std::uint16_t>> widths;
    std::map<std::uint64_t, std::map<std::uint32_t, ParamKind>> kinds;
    std::map<std::uint64_t, std::map<std::uint32_t, std::vector<FieldAccess>>> pointers;
    std::set<std::uint64_t> returns_pointer;
    std::map<std::uint64_t, std::optional<std::uint32_t>> returns;
    std::map<std::uint64_t, std::uint16_t> return_widths;

    // Reconstructed import prototypes and opaque-call forwarded registers.
    std::map<std::string, Signature> import_sigs;
    std::map<std::uint64_t, std::set<std::uint32_t>> forwarded;
};

// A prototype's parameter list, in `cc`'s order. Win64 is positional: slot i
// is the i-th integer argument register or, when `use_float(i)`, the i-th
// vector one. SysV / AAPCS64 list the integer registers, then the vector
// ones. Registers count up to the last one used (`count_used(regs)` gives
// how many of `regs` that is), or all integer ones when stack parameters
// follow: from the first stack parameter up to `last_stack`, one 8-byte slot
// each, with the width `stack_bits` records (a slot never seen is 64-bit).
std::vector<Param> layout_params(CallingConv cc, const std::vector<std::uint32_t> &args,
                                 const std::vector<std::uint32_t> &fargs,
                                 const std::function<std::size_t(const std::vector<std::uint32_t> &)> &count_used,
                                 const std::function<bool(std::size_t)> &use_float,
                                 const std::function<Param(std::uint32_t)> &make_param,
                                 std::optional<std::int64_t> last_stack,
                                 const std::map<std::int64_t, std::uint16_t> &stack_bits);

// Phase 1: run per-function register dataflow over every defined lifted function.
InterproceduralState scan_local_facts(const discover::Program &program, const llvm::Module &module);

// Phase 2: run interprocedural fixpoints over LocalFacts (variadics, transparent
// returns, import prototypes, parameter / return propagation, forwarded args).
void solve_interprocedural(const discover::Program &program, InterproceduralState &state);

// Phase 3: assemble final calling-convention Signatures from solved state.
std::map<std::uint64_t, Signature> fit_signatures(const discover::Program &program,
                                                  const InterproceduralState &state);

} // namespace taroo::analysis::detail
