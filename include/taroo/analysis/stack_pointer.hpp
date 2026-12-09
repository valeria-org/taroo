#pragma once

// Stack-pointer values relative to a lifted function's entry, over its
// optimized IR. This is the base layer of the ABI analyses: stack promotion
// (stack_promotion.hpp), signature recovery (signature.hpp) and the program
// facts (facts.hpp) all ask it "is this IR value the entry SP plus k?".
//
// A forward dataflow over the basic blocks (reverse post-order) follows the
// SP field of the State: stores to it set it, loads of it read it, and calls
// to guest code return with it plus the callee's return adjustment (x86-64
// `ret` pops the return address). Frame-pointer registers (callee-saved: rbp,
// x29) are tracked the same way and survive calls, so frame-pointer-relative
// accesses resolve too. Within a block, constants stored to State fields are
// remembered, so `mov eax, N; call __chkstk; sub rsp, rax` resolves.
//
// The lattice (SpValue) has four levels:
//
//                 Top            no information yet
//              /   |   \
//     Const(k0) Const(k1) ...    entry SP + k            NotSp
//              \   |   /                                   |
//               Bottom  <--------------------------------- +
//                                may be SP-derived at an unknown offset
//
//   meet(Top, x)        = x
//   meet(Const a, Const a) = Const a;   meet(Const a, Const b) = Bottom (a != b)
//   meet(NotSp, NotSp)  = NotSp;        meet(NotSp, Const k)  = Bottom
//   meet(Bottom, x)     = Bottom

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace llvm {
class BasicBlock;
class CallInst;
class DataLayout;
class Function;
class Instruction;
class LoadInst;
class PHINode;
class Value;
} // namespace llvm

namespace taroo::analysis {

// Guest address arithmetic is modulo 2^64. Offsets from the stack pointer are
// added and negated with wrapping (never signed overflow, which is undefined
// behaviour): `add rsp, K; sub rsp, K` comes back to the same offset for any K.
constexpr std::int64_t wrapping_add(std::int64_t a, std::int64_t b) noexcept {
    return static_cast<std::int64_t>(static_cast<std::uint64_t>(a) + static_cast<std::uint64_t>(b));
}
constexpr std::int64_t wrapping_neg(std::int64_t a) noexcept {
    return static_cast<std::int64_t>(std::uint64_t{0} - static_cast<std::uint64_t>(a));
}

// One element of the stack-pointer lattice (see the diagram above).
// Top: no information yet. Const: entry SP + value. NotSp: does not derive
// from the stack pointer. Bottom: may derive from it at an unknown offset.
struct SpValue {
    enum Kind { Top, Const, NotSp, Bottom } kind = Top;
    std::int64_t value = 0;

    static SpValue constant(std::int64_t v) { return {Const, v}; }
    static SpValue bottom() { return {Bottom, 0}; }
    static SpValue not_sp() { return {NotSp, 0}; }
    SpValue meet(const SpValue &o) const;
    // Const + c (wrapping); other kinds unchanged.
    SpValue plus(std::int64_t c) const { return kind == Const ? constant(wrapping_add(value, c)) : *this; }
    bool is_const() const { return kind == Const; }
    friend bool operator==(const SpValue &, const SpValue &) = default;
};

// The stack pointer (and frame pointers) of one lifted function `sub_<entry>`,
// computed once at construction.
class StackPointerAnalysis {
public:
    // `entry`: the function's guest entry (return-site markers of inlined
    // callees are ignored); `sp_field`: byte offset of the SP in the State;
    // `callee_return_adjust`: what a guest call adds to the SP (8 on x86-64,
    // where the callee's `ret` pops the return address; 0 on AArch64);
    // `frame_fields`: byte offsets of frame-pointer registers to track.
    StackPointerAnalysis(const llvm::Function &fn, std::uint64_t entry, std::uint64_t sp_field,
                         std::int64_t callee_return_adjust,
                         std::vector<std::uint64_t> frame_fields = {});

    // Is `value` the entry stack pointer plus a constant?
    SpValue offset(const llvm::Value *value) const;

    // Whether `pointer` addresses a State field at byte `field`.
    bool is_state_field(const llvm::Value *pointer, std::uint64_t field) const;
    bool is_sp_field(const llvm::Value *pointer) const { return is_state_field(pointer, sp_field_); }
    // Which tracked field `pointer` addresses: 0 for the SP field, i + 1
    // for frame_fields[i].
    std::optional<std::size_t> tracked_field(const llvm::Value *pointer) const;

    // Meet of the SP at this function's own guest returns.
    SpValue at_returns() const;
    // The SP value at each guest call: after the lifted return-address push,
    // so it is the callee's entry SP.
    const std::map<const llvm::CallInst *, SpValue> &at_calls() const { return calls_; }

    // A call to guest code: a lifted function (sub_*), an import (import.*)
    // or an indirect call (__taroo_call_indirect).
    static bool is_guest_call(const llvm::Instruction &inst);

    // Whether `callee` never changes the State field at byte `field`
    // (stores back only its entry value; guest callees preserve it too), as
    // a stack probe (`mov eax, N; call __chkstk; sub rsp, rax`) keeps rax.
    // Merged wide stores and memset / memcpy over the field count as writes.
    bool preserves(const llvm::Function *callee, std::uint64_t field, int depth = 0) const;

private:
    SpValue offset(const llvm::Value *value, int depth) const;
    void compute();
    // A constant `value` is known to hold: a ConstantInt, or a State field
    // loaded where a constant stored to it survived (see compute()).
    std::optional<std::int64_t> known_constant(const llvm::Value *value) const;

    const llvm::Function &fn_;
    const llvm::DataLayout &layout_;
    std::uint64_t entry_;
    std::uint64_t sp_field_;
    std::int64_t callee_adjust_;
    std::vector<std::uint64_t> frame_fields_;
    std::map<const llvm::LoadInst *, SpValue> loads_;
    std::map<const llvm::LoadInst *, std::int64_t> constant_loads_;
    mutable std::map<std::pair<const llvm::Function *, std::uint64_t>, bool> preserves_;
    std::map<const llvm::CallInst *, SpValue> returns_;
    std::map<const llvm::CallInst *, SpValue> calls_;
    // The phi walk (offset): phis being evaluated, outermost first, and
    // their stack positions; phi_memo_ holds results that rest on no
    // in-progress phi, tentative_ those resting on the in-progress phi at
    // stack position `low` (valid until that phi finishes, dropped from
    // tentative_by_low_[low] then). low_ is the lowest position the current
    // evaluation has rested on (npos: none).
    struct Tentative {
        SpValue value;
        std::size_t low;
    };
    mutable std::vector<const llvm::PHINode *> phi_stack_;
    mutable std::map<const llvm::PHINode *, std::size_t> phis_in_progress_;
    mutable std::map<const llvm::PHINode *, SpValue> phi_memo_;
    mutable std::map<const llvm::PHINode *, Tentative> tentative_;
    mutable std::vector<std::vector<const llvm::PHINode *>> tentative_by_low_;
    mutable std::size_t low_ = static_cast<std::size_t>(-1);
};

} // namespace taroo::analysis
