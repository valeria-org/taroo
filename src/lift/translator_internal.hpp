#pragma once

// Shared internals of the fragment translator (translator.cpp and
// translator_ops.cpp): FragmentTranslator::Impl and internal helpers shared
// between the core driver and out-of-line operation lowering.

#include "taroo/lift/translator.hpp"

#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>

#include <array>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <vector>

namespace taroo::lift {

// Shared internal helpers defined in translator.cpp.
bool is_hint_intrinsic(std::string_view name);
bool is_aarch64_fp_effects(std::string_view name);
bool is_inline_intrinsic(std::string_view name);
llvm::Value *as_bool(Builder &builder, llvm::Value *v);

// Round-to-odd (AArch64 FCVTXN and archsem's `.rto` operations) has no LLVM
// rounding mode and no lowering here: the default mode would silently round
// to nearest-even instead, so such operations are Unsupported.
inline bool is_round_to_odd(const archsem::FpInfo &info) {
    return info.rounding() == archsem::Rounding::Odd;
}

// Per-fragment emission state. node() translates one node; everything else
// is a helper for a family of nodes. Core value/register/memory/fault/control
// methods live in translator.cpp; arithmetic, bit-vector, floating-point,
// SIMD element, and opaque-intrinsic lowering methods live in
// translator_ops.cpp.
struct FragmentTranslator::Impl {
    llvm::Module &module;
    const StateLayout &layout;
    const arch::RegisterFile &file;
    Builder &b;
    llvm::Value *state; // the working State the fragment reads and writes
    llvm::Value *mem;   // the runtime's memory token
    const sem::FragmentRef &fragment;
    std::vector<llvm::Value *> &values; // archsem value id -> IR value
    std::uint64_t pc;                   // stored to the program counter on a fault
    const FragmentTranslator::ExitHook &exit_hook;
    const FragmentTranslator::LeaveHook &leave_hook;
    const FragmentTranslator::FaultHook &fault_hook;

    llvm::LLVMContext &ctx() { return module.getContext(); }
    llvm::IntegerType *ity(unsigned bits) { return llvm::IntegerType::get(ctx(), bits); }
    llvm::Value *as_bool(llvm::Value *v) { return lift::as_bool(b, v); }

    // ── value lookup and fitting (translator.cpp) ──
    Result<llvm::Value *> in(const sem::Node &node, std::size_t i);
    llvm::Value *fit(llvm::Value *v, unsigned bits);
    void define(sem::ValueId id, llvm::Value *v);
    void define(const sem::Node &node, llvm::Value *v);
    llvm::Value *address(llvm::Value *v);
    Result<std::vector<llvm::Value *>> all_inputs(const sem::Node &node);

    // The first N inputs of `node`, or the first missing one's error.
    template <std::size_t N>
    Result<std::array<llvm::Value *, N>> inputs(const sem::Node &node) {
        std::array<llvm::Value *, N> out{};
        for (std::size_t i = 0; i < N; ++i) {
            auto v = in(node, i);
            if (!v) return std::unexpected(v.error());
            out[i] = *v;
        }
        return out;
    }

    // Emits `body` only when the i1 `condition` holds:
    //   br %condition, %<then_name>, %<join_name>
    // and leaves the builder at the start of the join block. Returns the
    // block `body` ended in (the then-side predecessor of the join).
    template <class Body>
    Result<llvm::BasicBlock *> when(llvm::Value *condition, const char *then_name, const char *join_name,
                                    Body &&body) {
        llvm::Function *fn = b.GetInsertBlock()->getParent();
        auto *then = llvm::BasicBlock::Create(ctx(), then_name, fn);
        auto *join = llvm::BasicBlock::Create(ctx(), join_name, fn);
        b.CreateCondBr(condition, then, join);
        b.SetInsertPoint(then);
        if (Result<void> ok = body(); !ok) return std::unexpected(ok.error());
        llvm::BasicBlock *then_end = b.GetInsertBlock();
        b.CreateBr(join);
        b.SetInsertPoint(join);
        return then_end;
    }

    // ── runtime memory, registers, faults, and dispatch (translator.cpp) ──
    llvm::Value *load(llvm::Value *addr, unsigned bits);
    void store(llvm::Value *addr, llvm::Value *value, unsigned bits);
    llvm::Value *entry_alloca(llvm::Type *type);
    llvm::BasicBlock *fault_block(std::string_view name);
    void continue_in_new_block(std::string_view name);
    Result<llvm::Value *> read_register(const sem::Register &reg);
    Result<void> write_register(const sem::Register &reg, llvm::Value *value, archsem::WritePolicy policy);
    Result<void> write_register_if(const sem::Node &n);
    Result<void> indexed_register(const sem::Node &n);
    Result<llvm::Value *> choice(const sem::Node &n, std::size_t index);
    void check_ordered_alignment(const sem::Node &n, std::size_t index, llvm::Value *addr);
    Result<llvm::Value *> load_if(const sem::Node &n);
    Result<void> store_node(const sem::Node &n, std::size_t index);
    Result<llvm::Value *> atomic_rmw(const sem::Node &n);
    Result<void> atomic_cmpxchg(const sem::Node &n);
    Result<llvm::Value *> load_exclusive(const sem::Node &n);
    Result<llvm::Value *> store_exclusive(const sem::Node &n);
    Result<void> fault_if(const sem::Node &n, std::string_view name, bool fault_when, const char *continue_name);
    Result<void> node(const sem::Node &n, std::size_t index);

    // ── arithmetic, bit-vector, FP, SIMD, and opaque op lowering (translator_ops.cpp) ──
    llvm::Type *float_type(unsigned bits, archsem::FpFormat format);
    llvm::Value *with_rounding(archsem::Rounding r, const std::function<llvm::Value *()> &body);
    llvm::Value *fp_call(llvm::Intrinsic::ID plain, std::initializer_list<llvm::Value *> args);
    llvm::Value *round_integral(llvm::Value *f, archsem::Rounding r);
    Result<llvm::Value *> fp_binary(archsem::FpOp op, std::span<llvm::Value *const> args, unsigned bits,
                                    const std::optional<archsem::FpInfo> &info);
    Result<llvm::Value *> fp_intrinsic(const sem::Node &node, const archsem::FpInfo &info);
    llvm::Function *opaque_wrapper(const sem::Node &node, const std::optional<archsem::IntrinsicInfo> &info,
                                   const std::vector<llvm::Type *> &args, const std::vector<unsigned> &results);
    std::optional<Result<void>> address_intrinsic(const sem::Node &node);
    Result<void> opaque_call(const sem::Node &node, std::size_t index);
    llvm::Value *shift(archsem::BinOp op, llvm::Value *a, llvm::Value *count);
    llvm::Value *divide(archsem::BinOp op, llvm::Value *a, llvm::Value *d);
    Result<llvm::Value *> binop(const sem::Node &node);
    Result<llvm::Value *> unop(const sem::Node &node);
    Result<llvm::Value *> compare(const sem::Node &node);
    llvm::Value *atomic_op(archsem::AtomicOp op, llvm::Value *old, llvm::Value *v);
    Result<llvm::Value *> convert(const sem::Node &n);
    Result<llvm::Value *> select(const sem::Node &n);
    Result<llvm::Value *> extract_element(const sem::Node &n);
    Result<llvm::Value *> insert_element(const sem::Node &n);
    Result<void> fp_node(const sem::Node &n, std::size_t index);
    Result<void> typed_intrinsic(const sem::Node &n, std::size_t index);
};

} // namespace taroo::lift
