// The guest State struct and its slice semantics (see taroo/lift/state.hpp).

#include "taroo/lift/state.hpp"

#include "taroo/arch/abi.hpp"

#include <llvm/ADT/APInt.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/IRBuilder.h>

#include <cstring>
#include <format>

namespace taroo::lift {

std::string_view guest_data_layout() noexcept {
    return "e-m:e-p:64:64-i64:64-i128:128-n8:16:32:64-S128";
}

StateLayout::StateLayout(llvm::LLVMContext &context, const arch::RegisterFile &file)
    : file_(&file) {
    std::vector<llvm::Type *> fields;
    for (const arch::Register &reg : file.registers())
        fields.push_back(llvm::IntegerType::get(context, reg.bits));
    std::string name = std::format("taroo.state.{}", to_string(file.arch()));
    type_ = llvm::StructType::getTypeByName(context, name);
    if (type_ == nullptr) type_ = llvm::StructType::create(context, fields, name);

    llvm::DataLayout layout(guest_data_layout());
    const llvm::StructLayout *struct_layout = layout.getStructLayout(type_);
    size_ = struct_layout->getSizeInBytes();
    for (unsigned i = 0; i < fields.size(); ++i)
        offsets_.push_back(struct_layout->getElementOffset(i));
}

std::uint64_t StateLayout::store_size_of(std::uint32_t reg) const {
    return (static_cast<std::uint64_t>(file_->at(reg).bits) + 7) / 8;
}

llvm::Type *StateLayout::field_type(std::uint32_t reg) const {
    return type_->getElementType(reg);
}

void StateLayout::store_user_environment(llvm::IRBuilderBase &builder, llvm::Value *state) const {
    for (const arch::EnvironmentValue &env : arch::user_mode_environment(file_->arch()))
        if (auto reg = file_->find(env.reg))
            builder.CreateStore(llvm::ConstantInt::get(field_type(*reg), env.value), pointer(builder, state, *reg));
}

llvm::Value *StateLayout::pointer(llvm::IRBuilderBase &builder, llvm::Value *state,
                                  std::uint32_t reg) const {
    return builder.CreateStructGEP(type_, state, reg, file_->at(reg).name);
}

llvm::Value *StateLayout::read(llvm::IRBuilderBase &builder, llvm::Value *state,
                               const arch::Slice &slice) const {
    llvm::Type *type = field_type(slice.reg);
    llvm::Value *value = builder.CreateLoad(type, pointer(builder, state, slice.reg));
    if (slice.offset != 0) value = builder.CreateLShr(value, slice.offset);
    if (slice.bits != type->getIntegerBitWidth())
        value = builder.CreateTrunc(value, builder.getIntNTy(slice.bits));
    return value;
}

llvm::Value *StateLayout::merge(llvm::IRBuilderBase &builder, llvm::Value *parent,
                                const arch::Slice &slice, llvm::Value *value,
                                arch::WritePolicy policy) const {
    llvm::Type *type = field_type(slice.reg);
    unsigned width = type->getIntegerBitWidth();
    arch::WriteKind kind = file_->write_kind(slice, policy);

    llvm::Value *wide = value->getType() == type ? value : builder.CreateZExt(value, type);
    if (kind == arch::WriteKind::Replace) return wide;
    if (slice.offset != 0) wide = builder.CreateShl(wide, slice.offset);
    if (kind == arch::WriteKind::ZeroExtend) return wide;

    llvm::APInt mask = llvm::APInt::getBitsSet(width, slice.offset, slice.offset + slice.bits);
    llvm::Value *kept = builder.CreateAnd(parent, llvm::ConstantInt::get(type, ~mask));
    return builder.CreateOr(kept, wide);
}

void StateLayout::write(llvm::IRBuilderBase &builder, llvm::Value *state,
                        const arch::Slice &slice, llvm::Value *value,
                        arch::WritePolicy policy) const {
    llvm::Value *ptr = pointer(builder, state, slice.reg);
    arch::WriteKind kind = file_->write_kind(slice, policy);
    llvm::Value *parent = nullptr;
    if (kind == arch::WriteKind::Merge) parent = builder.CreateLoad(field_type(slice.reg), ptr);
    builder.CreateStore(merge(builder, parent, slice, value, policy), ptr);
}

// ─── StateBuffer ────────────────────────────────────────────────────────────

StateBuffer::StateBuffer(const StateLayout &layout)
    : layout_(&layout), bytes_(layout.size(), 0) {}

std::vector<std::uint64_t> StateBuffer::get(std::uint32_t reg) const {
    std::uint64_t size = layout_->store_size_of(reg);
    std::vector<std::uint64_t> limbs((size + 7) / 8, 0);
    std::memcpy(limbs.data(), bytes_.data() + layout_->offset_of(reg), size);
    // Mask bits above the register width (store padding is unspecified).
    unsigned bits = layout_->registers().at(reg).bits;
    if (bits % 64 != 0) limbs.back() &= (std::uint64_t{1} << (bits % 64)) - 1;
    return limbs;
}

void StateBuffer::set(std::uint32_t reg, std::span<const std::uint64_t> limbs) {
    std::uint64_t size = layout_->store_size_of(reg);
    std::vector<std::uint64_t> padded((size + 7) / 8, 0);
    std::memcpy(padded.data(), limbs.data(),
                std::min<std::size_t>(limbs.size(), padded.size()) * 8);
    unsigned bits = layout_->registers().at(reg).bits;
    if (bits % 64 != 0) padded.back() &= (std::uint64_t{1} << (bits % 64)) - 1;
    std::memcpy(bytes_.data() + layout_->offset_of(reg), padded.data(), size);
}

} // namespace taroo::lift
