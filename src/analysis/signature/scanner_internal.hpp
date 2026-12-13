#pragma once

// Internal per-function Scanner class declaration shared between Phase 1's
// value-use/provenance helpers (scanner_uses.cpp) and dataflow driver
// (local_scan.cpp).

#include "signature_internal.hpp"

#include "taroo/lift/state.hpp"

#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/IR/DataLayout.h>

#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace llvm {
class BasicBlock;
class BinaryOperator;
class CallInst;
class Function;
class Instruction;
class LoadInst;
class MemSetInst;
class StoreInst;
class Value;
} // namespace llvm

namespace taroo::analysis::detail {

class Scanner {
public:
    Scanner(const llvm::Function &fn, std::uint64_t entry, const lift::StateLayout &layout,
            std::vector<std::uint32_t> tracked, std::set<std::uint32_t> vector_args,
            std::vector<std::uint32_t> rets, std::uint32_t sp, CallingConv cc,
            std::vector<std::uint64_t> frame_fields, std::function<bool(std::uint64_t)> mapped,
            std::vector<std::uint32_t> callee_saved = {}, std::vector<std::uint32_t> scratch = {},
            std::vector<std::pair<std::uint32_t, unsigned>> vector_saved = {});

    LocalFacts run();

private:
    struct VectorUse {
        unsigned scalar_bits = 0;
        bool vector = false;
    };

    struct GuestAccess {
        bool write = false;
        unsigned bits = 0;
        const llvm::Value *address = nullptr;
        const llvm::Value *value = nullptr;
    };

    // Value-use, pointer-provenance, and stack-argument helpers (scanner_uses.cpp)
    std::vector<std::uint32_t> fields_covered(const llvm::Value *pointer, std::uint64_t bytes,
                                              bool except_exact) const;
    std::optional<std::uint32_t> field_of(const llvm::Value *pointer) const;
    bool is_entry_value(const llvm::Value *v, std::uint32_t reg, int depth = 0) const;
    bool meaningful(const llvm::Value *v, std::uint32_t reg, std::set<const llvm::Value *> &seen,
                    bool &narrow) const;
    bool packs_fault_state(const llvm::Instruction &shift) const;
    void vector_use(const llvm::Value *v, std::uint32_t reg, std::set<const llvm::Value *> &seen,
                    VectorUse &use) const;
    std::uint16_t float_bits(const llvm::Value *v, int depth = 0) const;
    static void roots(const llvm::Value *v, std::set<const llvm::Value *> &seen,
                      std::set<const llvm::Value *> &out, int depth = 0);
    static bool same_root(const llvm::Value *a, const llvm::Value *b);
    void address_uses(const llvm::Value *v, std::int64_t offset, std::set<const llvm::Value *> &seen,
                      std::vector<FieldAccess> &fields, bool &pointer, int depth = 0,
                      bool exact = true) const;
    void sources(const llvm::Value *v, std::set<std::uint32_t> &out, int depth = 0) const;
    static std::optional<GuestAccess> guest_access(const llvm::Instruction &inst);
    void scan_stack(LocalFacts &out) const;
    bool used_beyond_merges(const llvm::Value *v, std::uint32_t reg,
                            std::set<const llvm::Value *> &seen) const;
    bool reads_low_byte(const llvm::Value *v, std::set<const llvm::Value *> &seen) const;
    static std::optional<std::uint64_t> stored_constant(const llvm::Value *value);
    bool only_stack_stores(const llvm::Value *v, std::uint32_t reg, int depth) const;
    bool may_be_entry(const llvm::Value *v, std::uint32_t reg,
                      std::set<const llvm::Value *> &seen) const;
    void may_be_results(const llvm::Value *v, std::set<const llvm::Value *> &seen,
                        std::set<std::string> &out) const;
    std::optional<std::uint32_t> spilled_arg_of(const llvm::Value *v) const;
    std::optional<std::pair<std::uint32_t, std::int64_t>> entry_copy(const llvm::Value *v) const;
    std::optional<std::uint32_t> vector_entry_copy(const llvm::Value *v) const;
    const llvm::LoadInst *vector_result_copy(const llvm::Value *v) const;
    RegState set_state(std::uint32_t reg, const llvm::Value *value) const;
    bool saves_entry_register(const llvm::Value *v) const;
    std::map<std::int64_t, std::uint16_t> stack_arguments(const llvm::CallInst &call) const;

    // Saved-slot recognition & register-state dataflow (local_scan.cpp)
    void find_saved_slots();
    std::optional<GuestAccess> buffer_access(const llvm::Instruction &inst) const;
    static std::optional<std::pair<const llvm::Value *, const llvm::Value *>>
    pair_halves(const llvm::Value *v);
    std::optional<std::pair<std::int64_t, unsigned>> buffer_read_slot(const llvm::Value *v) const;
    bool low_is_entry(const llvm::Value *v, std::uint32_t reg, unsigned bits, int depth = 0) const;
    bool is_restore(const llvm::Value *v, std::uint32_t reg, int depth = 0) const;
    bool is_ret_restore(const llvm::Value *v, int depth = 0) const;
    bool is_state_flag_store(const llvm::StoreInst &store) const;
    bool only_feeds_return_or_flags(const llvm::Value *v, std::uint32_t ret_reg,
                                    std::set<const llvm::Value *> &seen, int depth = 0) const;
    static const llvm::Value *unwrap_return_packaging(const llvm::Value *v);
    std::pair<bool, std::uint64_t> classify_return_store(const llvm::StoreInst &store,
                                                         std::uint32_t ret_reg) const;
    static bool is_guest_call(const llvm::CallInst &call, std::string &callee);
    std::uint16_t value_bits(const llvm::Value *v, int depth = 0) const;
    void return_point(const Regs &regs);
    void dataflow();
    bool fixpoint(llvm::ReversePostOrderTraversal<const llvm::Function *> &order);
    bool transfer_load(const llvm::LoadInst &load, Regs &cur);
    void transfer_memset(const llvm::MemSetInst &set, Regs &cur) const;
    void transfer_store(const llvm::StoreInst &store, Regs &cur);
    static bool is_tail_call(const llvm::CallInst &call);
    void transfer_guest_call(const llvm::CallInst &call, const std::string &callee, Regs &cur);

    const llvm::Function &fn_;
    std::uint64_t entry_;
    const lift::StateLayout &layout_;
    const llvm::DataLayout &data_layout_;
    std::vector<std::uint32_t> tracked_;
    std::set<std::uint32_t> args_;
    std::set<std::uint32_t> vectors_;
    std::vector<std::uint32_t> rets_; // integer return register first
    std::uint32_t sp_;
    CallingConv cc_;
    std::function<bool(std::uint64_t)> mapped_; // an image address
    std::set<std::uint64_t> frame_fields_;      // frame-pointer State field offsets
    std::set<std::uint32_t> preserved_;            // callee-saved registers followed
    std::map<std::uint32_t, unsigned> preserved_bits_; // vector ones: the low bits preserved
    std::map<std::int64_t, std::uint32_t> saved_;  // see find_saved_slots
    std::set<std::int64_t> saved_ret_slots_;       // proven entry-rax alignment save slots
    std::map<std::int64_t, std::uint32_t> spilled_arg_slots_; // pure -O0 int arg spill slots
    std::map<const llvm::Instruction *, std::uint64_t> inst_order_;
    StackPointerAnalysis stack_;
    std::map<std::uint32_t, std::set<const llvm::LoadInst *>> entry_loads_;
    bool freeze_slots_ = false; // keep saved_ (the optimistic phase)
    // The optimistic phase's loads: still assumed to see the entry value.
    std::map<const llvm::LoadInst *, bool> assumed_;
    std::map<const llvm::LoadInst *, std::string> result_loads_;    // int result reg after a call
    std::map<const llvm::LoadInst *, std::string> fp_result_loads_; // FP result reg after a call
    // The call before that one, when the register held its result at the
    // later call (`call f; call g; use xmm0`: f's, if g keeps xmm0).
    std::map<const llvm::LoadInst *, std::string> prior_result_loads_;
    // Loads of a register holding a copy of an argument's entry value (plus
    // a constant): `mov rdi, rdx` kept across a call.
    std::map<const llvm::LoadInst *, std::pair<std::uint32_t, std::int64_t>> copy_loads_;
    // Loads of a vector register holding a copy of a float/vector argument's
    // entry value (`movapd xmm6, xmm3` kept across a call): {source_arg, carrier_reg}.
    std::map<const llvm::LoadInst *, std::pair<std::uint32_t, std::uint32_t>> vector_copy_loads_;
    LocalFacts facts_;
};

} // namespace taroo::analysis::detail
