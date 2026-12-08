// Internal declarations for the partial evaluator (src/devirt/eval/).
//
// Declares taroo::devirt::Evaluator (befriended by ByteStore and
// SemanticExpression in the public headers), its fields, inline trivial
// helpers, and out-of-line methods grouped by concern across:
//   - byte_store.cpp: ByteStore tables, provenance pool, block-entry rebasing
//   - widen.cpp: monotone CFG join (ByteStore::widen_with)
//   - external_models.cpp: Win64 library contracts and environment instructions
//   - definedness.cpp: poison/definedness, known-bits transfer, resolution
//   - symbolic_ops.cpp: bitwright expression building, normalization, FP math
//   - instructions.cpp: local allocas, call dispatch, instruction visitors
//   - evaluator.cpp: Evaluator::run/step loop, diagnostics, public entry points

#pragma once

#include "taroo/devirt/eval.hpp"
#include "taroo/image/image.hpp"
#include "taroo/lift/runtime.hpp"
#include "taroo/lift/state.hpp"
#include "../provenance.hpp"
#include "../symbolic.hpp"

#include <llvm/ADT/APInt.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/Support/KnownBits.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace llvm {
class AllocaInst;
class BasicBlock;
class BinaryOperator;
class CallInst;
class CastInst;
class Function;
class ICmpInst;
class Instruction;
class IntrinsicInst;
class MemIntrinsic;
class PHINode;
class ReturnInst;
class Type;
class Value;
} // namespace llvm

namespace taroo::devirt {

// One partial-evaluation run over one lifted region (`i64 @(ptr state, ptr mem)`).
// Walks the unoptimized IR block by block, giving every SSA value a concrete
// APInt, LLVM known bits, or (with bitwright) an expression.
class Evaluator {
public:
    // A value on the evaluated path: a number, or not known.
    using Val = std::optional<llvm::APInt>;

    Evaluator(const llvm::Function &fn, const lift::StateLayout &layout, ByteStore &memory,
              const EvalOptions &options, const llvm::BasicBlock *native_entry = nullptr)
        : native_entry_(native_entry), fn_(fn), layout_(layout), memory_(memory), options_(options) {}

    Result<EvalResult> run();

private:
    struct DivisionAssumption {
        const llvm::Value *condition;
        bool truth;
    };

    // What a phi receives along the edge from `from`, in the domain its type
    // is evaluated in: known bits (and an expression) for integers, an
    // expression for floating point, otherwise a concrete value. Without an
    // edge (`from` null) it receives nothing.
    struct PhiIncoming {
        llvm::KnownBits known;
        Val value;
#if TAROO_HAS_BITWRIGHT
        bw::Expr expression;
#endif
    };

    // Work budget of each of the two walks of one defined_machine_value query.
    static constexpr unsigned definedness_work = 1024;

    // Size of the finite value set resolve() enumerates to sharpen a value's
    // known bits. Independent of EvalOptions::max_read_addresses: it only
    // refines bit facts, it never chooses among alternatives.
    static constexpr unsigned resolve_finite_values = 16;

    // Compiler-local allocations live in `locals_`, their own address space,
    // carved downward from here. The value only has to keep them apart from
    // each other; it matches the default State base to read well in traces.
    static constexpr std::uint64_t alloca_top = 0xdead'0000'0000;
    // Unused bytes between consecutive allocations.
    static constexpr std::uint64_t alloca_gap = 16;
    // Largest alloca or compiler memory intrinsic (memset/memcpy) modelled
    // byte by byte. Lifted handlers use small transport buffers only.
    static constexpr std::uint64_t max_local_bytes = 1u << 20;

    // ── entry points & block execution (evaluator.cpp) ──
    Result<EvalResult> finish();
    PhiIncoming phi_incoming(const llvm::PHINode &phi, const llvm::BasicBlock *from);
    void assign_phi(const llvm::PHINode &phi, const llvm::BasicBlock *from, const PhiIncoming &incoming);
    Result<const llvm::BasicBlock *> step(const llvm::BasicBlock &block, const llvm::BasicBlock *from);

    // ── value lookup, known-bits & definedness engine (evaluator.cpp) ──
    Val get(const llvm::Value *value);
    llvm::KnownBits bits(const llvm::Value *value);
    void set_bits(const llvm::Value *value, llvm::KnownBits known);
    void set(const llvm::Value *value, Val of);
    llvm::KnownBits infer_bits(const llvm::Value *value);
    Val resolve(const llvm::Value *value);
    Val resolve_memory_address(const llvm::Value *value);

    bool defined_machine_value(const llvm::Value *value);
    bool is_defined_value(const llvm::Value *value, unsigned &work, unsigned depth = 0);
    bool freezes_are_defined(const llvm::Value *value, unsigned &work, unsigned depth = 0);
    Val division_hypothesis(const llvm::Value *value, const llvm::Value *a, const llvm::APInt &av,
                            const llvm::Value *b, const llvm::APInt &bv, unsigned &work, unsigned depth = 0);
    bool value_excludes(const llvm::Value *value, const llvm::APInt &candidate,
                        std::vector<DivisionAssumption> &assumptions, unsigned &work, unsigned depth = 0);
    bool signed_division_domain(const llvm::Value *a, const llvm::Value *b,
                                std::vector<DivisionAssumption> &assumptions, unsigned &work, unsigned depth = 0);
    bool signed_division_operands_defined(const llvm::BinaryOperator *bin);
    bool count_zero_defined(const llvm::CallInst *call);
    bool signed_division_defined(const llvm::BinaryOperator *bin);

    // ── symbolic expression & floating-point engine (evaluator.cpp) ──
#if TAROO_HAS_BITWRIGHT
    SymbolicArena &arena() { return *memory_.symbolic_arena_; }

    SemanticExpression snapshot(bw::Expr value) {
        return value ? SemanticExpression(memory_.symbolic_arena_, value.raw()) : SemanticExpression{};
    }

    bw::Expr fresh_expression(const llvm::KnownBits &known) { return arena().fresh(known); }

    const SymbolicArena::Facts &facts() {
        if (!facts_) facts_ = SymbolicArena::facts(memory_.symbolic_bindings_, memory_.symbolic_masks_);
        return *facts_;
    }

    bw::Expr normalize(bw::Expr value, bool try_proof = true);
    bw::Expr specialize(bw::Expr value);
    void constrain(bw::Expr root, std::uint64_t chosen);
    void record_checked_predicate(const llvm::Value *value, bw::Expr root, std::uint64_t expected);
    void constrain_branch_equality(const llvm::Value *value, bw::Expr condition, bool take);
    bool candidate_contradicts_branch(bw::Expr address, std::uint64_t candidate);
    void filter_branch_candidates(const llvm::Value *value, bw::Expr address,
                                  std::vector<std::uint64_t> &candidates);
    bw::Expr expression(const llvm::Value *value);
    void write_expression(std::uint64_t at, unsigned bytes, bw::Expr value) {
        write_expression(memory_, at, bytes, value);
    }
    void write_expression(ByteStore &store, std::uint64_t at, unsigned bytes, bw::Expr value);
    bw::Expr read_expression(std::uint64_t at, unsigned bytes);
    bool sign_extended_width(bw::Expr value, unsigned narrow, unsigned depth = 0);
    std::optional<bool> signed_quotient_fit_compare(const llvm::ICmpInst *cmp);
    bool choose_dispatch(const llvm::ReturnInst &ret, Val &resolved);
    bool never_zero(const llvm::Value *value, unsigned depth = 0);
    bw::Expr build_expression(const llvm::Value *value);
    static std::optional<bw::FpFormat> fp_format(const llvm::Type *type);
    void set_floating(const llvm::Instruction &inst, bw::Expr e);
    bool floating(const llvm::Instruction &inst);
    bool replay_memory_address(const llvm::CallInst &call, Val &resolved);
    bool immutable_table_read(const llvm::CallInst &call, unsigned bytes);
#endif

    // ── external library & machine-environment models (external_models.cpp) ──
#if TAROO_HAS_BITWRIGHT
    bool external_call(const image::Import &import, std::uint64_t slot, const llvm::Instruction &inst);
    void record_environment(const llvm::CallInst &call, SemanticExternalCall record);
    void cpuid(const llvm::CallInst &call);
    void xgetbv(const llvm::CallInst &call);
    void timestamp(const llvm::CallInst &call, std::uint64_t selector);
#endif

    // ── address space, locals & diagnostics (evaluator.cpp) ──
    bool in_state(std::uint64_t address) const {
        return address >= options_.state_base && address - options_.state_base < layout_.size();
    }
    const llvm::AllocaInst *local_base(const llvm::Value *pointer) const;
    std::optional<std::uint64_t> local_address(const llvm::Value *pointer, unsigned bytes);
    bool local_initialized(std::uint64_t at, unsigned bytes) const;
    std::optional<std::uint64_t> pc_of(const llvm::Instruction &inst) const;
    std::string address_of(const llvm::Instruction &inst) const;
    std::string explain(const llvm::Value *value, int depth = 0);
    void note_unknown(const std::string &why);
    void unsupported(const llvm::Instruction &inst, std::string_view what);

    // ── call dispatch & instruction evaluation (evaluator.cpp) ──
    Result<void> visit_call(const llvm::CallInst &call);
    void visit_mem_intrinsic(const llvm::MemIntrinsic &intrinsic);
    void visit_intrinsic_call(const llvm::IntrinsicInst &intrinsic);
    void visit_wide_memory_call(const llvm::CallInst &call, const lift::runtime::MemoryAccess &access);
    void visit_scalar_memory_call(const llvm::CallInst &call, const lift::runtime::MemoryAccess &access);
    void visit_runtime_helper_call(const llvm::CallInst &call, const llvm::Function &callee);
    bool access_indexed(const llvm::CallInst &call, unsigned bytes, bool writing, Val &resolved);

    Result<void> visit(const llvm::Instruction &inst);
    bool visit_memory_inst(const llvm::Instruction &inst);
    bool visit_compare_or_select(const llvm::Instruction &inst);
    void visit_cast_op(const llvm::CastInst &cast);
    void visit_binary_op(const llvm::BinaryOperator &binary);

    // ── evaluation state ──
    const llvm::BasicBlock *native_entry_ = nullptr;
    const llvm::Function &fn_;
    const lift::StateLayout &layout_;
    ByteStore &memory_;
    ByteStore locals_;
    llvm::DenseMap<const llvm::AllocaInst *, std::uint64_t> allocations_;
    const EvalOptions &options_;
    // Evaluation looks up immutable LLVM identities; no ordering or retained
    // references are needed across insertions. These tables are handler-local.
    llvm::DenseMap<const llvm::Value *, Val> values_;
    llvm::DenseMap<const llvm::Value *, llvm::KnownBits> partial_;
#if TAROO_HAS_BITWRIGHT
    llvm::DenseMap<const llvm::Value *, bw::Expr> expressions_;
    // Members of struct-typed results (cpuid) by index, for extractvalue.
    llvm::DenseMap<const llvm::Value *, std::vector<bw::Expr>> aggregates_;
#endif
    std::uint64_t next_alloca_ = alloca_top;
    EvalResult out_;
    DispatchProvenance provenance_;
#if TAROO_HAS_BITWRIGHT
    std::unordered_map<std::uint64_t, bw::Expr> specialized_;
    const llvm::Value *last_condition_ = nullptr; // of the last conditional branch taken
    // The arena's name for the current bindings and masks, until constrain().
    std::optional<SymbolicArena::Facts> facts_;
#endif
};

} // namespace taroo::devirt
