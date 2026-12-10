// Internal Cleaner declaration and shared constants/helpers for clean-IR
// generation (lift_clean). Implementation is split across native_entries.cpp,
// image_global.cpp and memory_lowering.cpp.

#pragma once

#include "taroo/analysis/clean.hpp"
#include "taroo/lift/state.hpp"

#include <llvm/IR/DerivedTypes.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace llvm {
class CallInst;
class Constant;
class Function;
class GlobalVariable;
class IRBuilderBase;
class LLVMContext;
class Module;
class Value;
} // namespace llvm

namespace taroo::analysis::detail {

// Win64 TEB: gs:[0x30] holds the TEB's own linear address. LLVM's x86
// backend maps address space 256 to the GS segment.
inline constexpr std::uint64_t kTebSelfOffset = 0x30;
inline constexpr unsigned kGsAddressSpace = 256;
// Images whose lowest segment lies below this are told apart from small
// integers too poorly to map their addresses (an ELF shared object at 0).
inline constexpr std::uint64_t kMinHostDomainBase = 0x100000;
// @image holds every segment at its offset from the lowest one; past this
// span a global (and 32-bit RIP-relative offsets into it) is not practical.
inline constexpr std::uint64_t kMaxImageSpan = 1ull << 31;
// Recursion limit of the provenance walks over address arithmetic.
inline constexpr int kMaxProvenanceDepth = 16;
// Bytes scanned for a NUL-terminated string when naming data.
inline constexpr std::size_t kMaxStringScan = 512;
// Stack frames are kept 16-byte aligned (x86-64 and AArch64 ABIs).
inline constexpr std::uint64_t kStackAlign = arch::stack_alignment(CallingConv::SysV64);

inline std::uint64_t align_stack(std::uint64_t bytes) { return (bytes + kStackAlign - 1) & ~(kStackAlign - 1); }

class Cleaner {
public:
    Cleaner(llvm::LLVMContext &ctx, const discover::Program &program, const ProgramFacts &facts,
            const CleanOptions &options, llvm::Module &module);

    // The phase driver (see memory_lowering.cpp).
    Result<CleanProgram> run();

private:
    // @image and the guest range it mirrors: guest address `address + k`
    // is byte k of `global`.
    struct ImageGlobal {
        std::uint64_t address = 0; // lowest segment's guest address
        std::uint64_t size = 0;
        llvm::GlobalVariable *global = nullptr; // null when there is no @image
    };

    // ── native entries, calls and optimization (native_entries.cpp) ──
    void index_bodies();
    void declare_natives();
    void mark_bodies(CleanProgram &out);
    void optimize_to_fixpoint();
    bool rebase_int_pointers();
    bool fold_readonly_loads();

    llvm::Type *type_of(const Param &p) const;
    llvm::PointerType *ptr_type() const { return llvm::PointerType::getUnqual(ctx_); }
    llvm::Type *i64() const { return llvm::Type::getInt64Ty(ctx_); }
    llvm::FunctionType *native_type(const Signature &sig) const;

    llvm::Value *guest_read(llvm::IRBuilderBase &b, unsigned bits, llvm::Value *address);
    void guest_write(llvm::IRBuilderBase &b, llvm::Value *address, llvm::Value *value);
    llvm::Value *from_raw(llvm::IRBuilderBase &b, const Param &p, llvm::Value *raw);
    llvm::Value *to_raw(llvm::IRBuilderBase &b, llvm::Value *v);
    llvm::Value *load_param(llvm::IRBuilderBase &b, llvm::Value *state, const Param &p, llvm::Value *sp);
    void store_param(llvm::IRBuilderBase &b, llvm::Value *state, const Param &p, llvm::Value *value, llvm::Value *sp);

    llvm::Function *declare_native(std::uint64_t entry, const FunctionFacts &f);
    bool reads_gs_base(const llvm::Function *fn) const;
    bool expand_variadic(Signature &sig) const;
    std::uint64_t above_entry(const Signature &sig) const;
    // Bytes a call pushes for the return address (0 when it goes in a register).
    std::uint64_t return_address_bytes() const { return static_cast<std::uint64_t>(arch::return_address_bytes(cc_)); }
    bool stays_state_passing(std::uint64_t callee) const;
    std::uint64_t state_callee_stack(std::uint64_t entry);
    void define_native(std::uint64_t entry, llvm::Function *native);

    void collect_calls();
    void after_native_call(llvm::IRBuilderBase &b, llvm::Value *state, const Signature &sig, llvm::Value *result,
                           llvm::Value *sp);
    void pop_return_address(llvm::IRBuilderBase &b, llvm::Value *state, llvm::Value *sp);
    void rewrite_call(llvm::CallInst *call, const Signature &sig, llvm::FunctionCallee target);
    Signature default_signature() const;
    void pad_register_params(Signature &sig) const;
    void rewrite_calls();

    void make_icall();
    llvm::FunctionCallee foreign_call();
    llvm::Value *load_register(llvm::CallInst *call, std::uint32_t reg);
    void drop_probe(llvm::CallInst *call);
    void rewrite_indirect(llvm::CallInst *call);
    void rewrite_indirect(llvm::CallInst *call, llvm::Value *target);

    // ── @image, @taroo.guest and data naming (image_global.cpp) ──
    void make_image_global();
    llvm::Constant *image_address(std::uint64_t offset) const;
    void convert_data_constants();
    // &image_global_ when `address` is a guest address inside @image.
    const ImageGlobal *image_containing(std::uint64_t address) const {
        if (image_global_.global != nullptr && address >= image_global_.address &&
            address - image_global_.address < image_global_.size)
            return &image_global_;
        return nullptr;
    }
    void make_guest_helper();
    std::vector<std::uint8_t> image_bytes(std::uint64_t address, std::size_t count) const;
    std::optional<std::string> string_at(std::uint64_t address, bool wide) const;
    std::string data_name(std::uint64_t address, const std::map<std::uint64_t, std::string> &symbols) const;
    void name_data();

    // ── memory lowering (memory_lowering.cpp) ──
    void make_placeholders();
    std::pair<llvm::Value *, llvm::Value *> place(llvm::IRBuilderBase &b, llvm::Value *address, int depth = 0);
    bool is_placeable(llvm::Value *address, int depth) const;
    llvm::Value *host(llvm::IRBuilderBase &b, llvm::Value *address);
    void lower_memory();
    void lower_leftovers();

    llvm::LLVMContext &ctx_;
    const image::BinaryImage &image_;
    const ProgramFacts &facts_;
    const CleanOptions &options_;
    llvm::Module &module_;
    const arch::RegisterFile &file_;
    lift::StateLayout layout_;
    CallingConv cc_;
    bool x86_;
    std::vector<std::uint32_t> int_args_, fp_args_, volatile_;
    std::uint32_t ret_ = 0, fret_ = 0;
    ImageGlobal image_global_;
    std::size_t folded_loads_ = 0;
    bool host_domain_ = false;
    llvm::Function *guest_ = nullptr;
    llvm::Function *to_ptr_ = nullptr;
    llvm::Function *icall_ = nullptr;
    std::map<std::uint64_t, llvm::Function *> natives_;
    std::map<std::uint64_t, llvm::Function *> bodies_;       // state-passing bodies
    std::map<const llvm::Function *, std::uint64_t> body_entry_;
    std::map<std::uint64_t, bool> conforming_;
    std::map<std::uint64_t, Signature> native_sigs_;    // the native entry's parameters
    std::map<std::uint64_t, CalleeStack> callee_stack_; // memo of state_callee_stack's walk
    std::vector<llvm::CallInst *> calls_;
};

} // namespace taroo::analysis::detail
