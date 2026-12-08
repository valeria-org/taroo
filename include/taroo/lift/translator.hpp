#pragma once

// Fragment → LLVM IR: the core of the lifter.
//
// One archsem fragment (one instruction's RTL, a small dataflow graph of
// nodes over numbered values) becomes straight-line IR over the State struct
// (taroo/lift/state.hpp) and the runtime memory interface
// (taroo/lift/runtime.hpp). Faults branch to a block that stores the
// faulting PC and calls __taroo_fault, then returns the memory token, so the
// enclosing function must return `ptr` unless a hook (see FragmentTranslator)
// ends fault paths differently.
//
// build_instruction_function wraps one fragment as a complete function
// ("single-step" lifting); translate_function (taroo/lift/function.hpp)
// lifts whole CFGs on top of FragmentTranslator.

#include "taroo/core/error.hpp"
#include "taroo/lift/state.hpp"
#include "taroo/sem/lifter.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>
#include <vector>

#include <llvm/IR/IRBuilder.h>

namespace taroo::lift {

// Inserts like IRBuilderDefaultInserter and attaches !taroo.pc (when set)
// to every instruction.
class PcInserter : public llvm::IRBuilderDefaultInserter {
public:
    void InsertHelper(llvm::Instruction *inst, const llvm::Twine &name,
                      llvm::BasicBlock::iterator where) const override;
    llvm::MDNode *pc = nullptr;
};

// The IRBuilder all lifting code uses: every instruction it creates carries
// the guest address of the instruction being lifted.
using Builder = llvm::IRBuilder<llvm::ConstantFolder, PcInserter>;

// Metadata kind on every lifted instruction: !{i64 <guest address>} of the
// instruction it came from (kept on most instructions through optimization).
inline constexpr const char *kPcMetadata = "taroo.pc";
// The guest address in an instruction's !taroo.pc, if it has one.
std::optional<std::uint64_t> guest_pc(const llvm::Instruction &inst);

// `ptr (ptr %state, ptr %mem)`: the type of every lifted function, single
// instruction or whole function. It returns the memory token.
llvm::FunctionType *lifted_function_type(llvm::LLVMContext &context);

// `v != 0` as an i1 (`v` itself when it already is one).
llvm::Value *as_bool(Builder &builder, llvm::Value *v);

// Why a fragment cannot be translated faithfully (Unsupported), or empty.
// Opaque intrinsics and opaque values are translated (to runtime calls /
// frozen poison) and are not reported here. REP-style repeat / latch
// fragments are only translatable inside a function, whose CFG expands them.
Result<void> check_translatable(const sem::FragmentRef &fragment, bool in_function = false);

// Hint intrinsics with no architectural effect (pause, prefetch, yield): the
// translator lowers them to nothing.
bool is_hint_intrinsic(std::string_view name);

// Opaque intrinsics the translator lowers inline rather than through a
// runtime call: the hints, and AArch64 address preparation
// (aarch64.memory.address and its unprivileged / structured-SIMD forms)
// under the default user-mode environment.
bool is_inline_intrinsic(std::string_view name);

// Whether a fragment has FP operations with a static (instruction-encoded)
// rounding mode. Such code switches the FP environment and must be
// strictfp (all FP operations constrained) to survive optimization.
bool needs_strict_fp(const sem::FragmentRef &fragment);
// Marks `fn` strictfp and puts `builder` in constrained-FP mode.
void make_strict_fp(llvm::Function &fn, Builder &builder);

// Translates fragments one at a time into the function at a builder's
// insertion point. The archsem values of the last fragment stay available
// (value() / values()) so a caller can lower block terminators that name
// them.
class FragmentTranslator {
public:
    FragmentTranslator(llvm::Module &module, const StateLayout &layout);

    // Emits `fragment`'s effects at the builder's insertion point, reading
    // and writing registers through `state` and guest memory through `mem`.
    // On a fault the fragment's address (0 if it has none) is stored to the
    // program counter. The builder may end up in a different basic block
    // (conditional writes, loads and faults split blocks).
    Result<void> emit(Builder &builder, llvm::Value *state, llvm::Value *mem,
                      const sem::FragmentRef &fragment);

    // The IR value of an archsem value id of the last emitted fragment.
    llvm::Value *value(sem::ValueId id) const;
    // All of them, indexed by value id (null where a value has no IR value).
    const std::vector<llvm::Value *> &values() const noexcept { return values_; }

    // Called on paths that leave the enclosing function (faults), after the
    // program counter is stored to the working state and before the
    // runtime call: flushes a promoted state and returns the state pointer
    // to hand to the runtime. Default: none (the working state is the state).
    using ExitHook = std::function<llvm::Value *(Builder &builder)>;
    void set_exit_hook(ExitHook hook) { exit_hook_ = std::move(hook); }
    // Ends such a path (after the runtime call). Default: `ret ptr %mem`.
    using LeaveHook = std::function<void(Builder &builder)>;
    void set_leave_hook(LeaveHook hook) { leave_hook_ = std::move(hook); }
    // Replaces the whole fault path after the program counter is stored to
    // the working state: no __taroo_fault call is emitted, and the hook must
    // end the block itself. `name` is the fault's name (e.g. "#DE"). Takes
    // precedence over the exit and leave hooks. Used by translate_function,
    // which calls the runtime only after writing its promoted state back.
    using FaultHook = std::function<void(Builder &builder, std::string_view name)>;
    void set_fault_hook(FaultHook hook) { fault_hook_ = std::move(hook); }

private:
    struct Impl;
    llvm::Module *module_;
    const StateLayout *layout_;
    std::vector<llvm::Value *> values_;
    ExitHook exit_hook_;
    LeaveHook leave_hook_;
    FaultHook fault_hook_;
};

// `ptr @name(ptr %state, ptr %mem)`: runs the fragment and stores the next
// program counter (per its control successors) to the state; returns %mem.
Result<llvm::Function *> build_instruction_function(llvm::Module &module,
                                                    const StateLayout &layout,
                                                    const sem::FragmentRef &fragment,
                                                    std::string_view name);

} // namespace taroo::lift
