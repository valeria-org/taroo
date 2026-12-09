#pragma once

// The guest State struct `taroo.state.<arch>`: one integer field per parent
// register of an arch::RegisterFile (RAX, not EAX), in register-file order.
// Lifted functions take a pointer to it; sub-register reads/writes go
// through read()/write(), which apply archsem's slice and write-back rules.
// StateBuffer is the same struct as host bytes, for running lifted code.

#include "taroo/arch/register_file.hpp"

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace llvm {
class DataLayout;
class IRBuilderBase;
class LLVMContext;
class StructType;
class Type;
class Value;
} // namespace llvm

namespace taroo::lift {

// The data layout taroo uses for lifted modules (little-endian, 64-bit
// pointers, i128 aligned to 16).
std::string_view guest_data_layout() noexcept;

// Maps the parent registers of an arch::RegisterFile to the fields of one
// LLVM struct, and emits sub-register (slice) reads and writes on it.
class StateLayout {
public:
    StateLayout(llvm::LLVMContext &context, const arch::RegisterFile &file);

    const arch::RegisterFile &registers() const noexcept { return *file_; }
    llvm::StructType *type() const noexcept { return type_; }

    // Byte layout under guest_data_layout(); also what a host-side buffer
    // for the state must look like (see StateBuffer).
    std::uint64_t size() const noexcept { return size_; }
    std::uint64_t offset_of(std::uint32_t reg) const { return offsets_.at(reg); }
    // Bytes a field's value occupies (its store size); <= its slot.
    std::uint64_t store_size_of(std::uint32_t reg) const;

    // The integer type of parent register `reg`'s field (i<bits>). Unlike
    // offset_of, `reg` is not bounds-checked.
    llvm::Type *field_type(std::uint32_t reg) const;

    // Pointer to a parent register's field.
    llvm::Value *pointer(llvm::IRBuilderBase &builder, llvm::Value *state, std::uint32_t reg) const;

    // Stores the control state a user thread starts with
    // (arch::user_mode_environment: CR0/CR4/XCR0, MXCSR, FPCW) into `state`,
    // for code that starts a state from zero.
    void store_user_environment(llvm::IRBuilderBase &builder, llvm::Value *state) const;

    // Loads `slice` as an i<slice.bits>.
    llvm::Value *read(llvm::IRBuilderBase &builder, llvm::Value *state,
                      const arch::Slice &slice) const;

    // Stores an i<slice.bits> `value` into `slice`, applying the write rule
    // (replace / merge / zero-extend) for `policy`.
    void write(llvm::IRBuilderBase &builder, llvm::Value *state, const arch::Slice &slice,
               llvm::Value *value, arch::WritePolicy policy) const;

    // Pure-value form of write(): the new parent value given the old one.
    llvm::Value *merge(llvm::IRBuilderBase &builder, llvm::Value *parent, const arch::Slice &slice,
                       llvm::Value *value, arch::WritePolicy policy) const;

private:
    const arch::RegisterFile *file_;
    llvm::StructType *type_;
    std::vector<std::uint64_t> offsets_;
    std::uint64_t size_ = 0;
};

// A host-side byte image of a State, for seeding and inspecting lifted code
// run under a JIT. Values are little-endian limbs of 64 bits.
class StateBuffer {
public:
    explicit StateBuffer(const StateLayout &layout);

    std::span<std::uint8_t> bytes() noexcept { return bytes_; }
    void *data() noexcept { return bytes_.data(); }

    std::vector<std::uint64_t> get(std::uint32_t reg) const;
    void set(std::uint32_t reg, std::span<const std::uint64_t> limbs);
    std::uint64_t get64(std::uint32_t reg) const { return get(reg).at(0); }
    void set64(std::uint32_t reg, std::uint64_t value) { set(reg, {&value, 1}); }

private:
    const StateLayout *layout_;
    std::vector<std::uint8_t> bytes_;
};

} // namespace taroo::lift
