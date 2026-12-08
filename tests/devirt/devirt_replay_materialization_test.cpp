#include "taroo/devirt/eval.hpp"
#include "../../src/devirt/replay_inputs.hpp"
#include <llvm/IR/LLVMContext.h>
#include <gtest/gtest.h>

using namespace taroo;

namespace {
void same_expression(const devirt::SemanticExpression &old_value,
                     const devirt::SemanticExpression &new_value) {
    ASSERT_TRUE(old_value);
    ASSERT_TRUE(new_value);
    ASSERT_EQ(old_value.width(), new_value.width());
    EXPECT_EQ(old_value.exact(), new_value.exact());
    const auto old_inputs = old_value.inputs(), new_inputs = new_value.inputs();
    ASSERT_EQ(old_inputs.size(), new_inputs.size());
    // Match located origins and facts, rather than context-scoped raw handles.
    for (std::size_t i = 0; i != old_inputs.size(); ++i) {
        const auto &a = old_inputs[i], &b = new_inputs[i];
        EXPECT_EQ(a.address, b.address);
        EXPECT_EQ(a.width, b.width);
        EXPECT_EQ(a.opaque, b.opaque);
        EXPECT_EQ(a.known.Zero, b.known.Zero);
        EXPECT_EQ(a.known.One, b.known.One);
    }
    for (const auto salt : {0u, 1u, 37u, 129u}) {
        std::map<std::uint64_t, llvm::APInt> old_assignments, new_assignments;
        for (std::size_t i = 0; i != old_inputs.size(); ++i) {
            const auto &a = old_inputs[i], &b = new_inputs[i];
            llvm::APInt value(a.width, 0);
            for (unsigned byte = 0; byte * 8 < a.width; ++byte)
                value |= llvm::APInt(a.width, (a.address.value_or(i) + byte * 17 + salt * 37) & 255).shl(byte * 8);
            value = (value & ~a.known.Zero) | a.known.One;
            old_assignments.emplace(a.id, value);
            new_assignments.emplace(b.id, value);
        }
        auto a = old_value.evaluate(old_assignments), b = new_value.evaluate(new_assignments);
        ASSERT_TRUE(static_cast<bool>(a));
        ASSERT_TRUE(static_cast<bool>(b));
        EXPECT_EQ(*a, *b);
    }
}

// The old preparation path, including padding and concrete overrides. This
// independent copy is deliberately kept only in the test, for API parity.
void legacy_prepare(devirt::ByteStore &memory, const lift::StateLayout &layout,
                    const devirt::EvalOptions &options) {
    for (const auto &[reg, value] : options.registers)
        memory.write(options.state_base + layout.offset_of(reg),
                     static_cast<unsigned>(std::min<std::uint64_t>(8, layout.store_size_of(reg))), value);
    if (options.seed_return_address && options.return_address)
        if (auto sp = memory.read(options.state_base + layout.offset_of(layout.registers().stack_pointer()), 8))
            memory.write(*sp, 8, *options.return_address);
    auto materialize = [&](std::uint64_t at, std::uint64_t bytes) {
        for (std::uint64_t offset = 0; offset < bytes; offset += 64)
            (void)memory.semantic_value(at + offset, static_cast<unsigned>(std::min<std::uint64_t>(64, bytes - offset)));
    };
    std::uint64_t cursor = 0;
    for (std::uint32_t reg = 0; reg != layout.registers().registers().size(); ++reg) {
        const auto offset = layout.offset_of(reg), bytes = layout.store_size_of(reg);
        materialize(options.state_base + cursor, offset - cursor);
        materialize(options.state_base + offset, bytes);
        cursor = offset + bytes;
    }
    materialize(options.state_base + cursor, layout.size() - cursor);
    const auto prefix = options.state_base & 7;
    if (prefix) materialize(options.state_base - prefix, prefix);
    const auto end = options.state_base + layout.size();
    if (end & 7) materialize(end, 8 - (end & 7));
}
}

TEST(DevirtReplayMaterialization, MissingLeavesKeepWholeFieldCorrelationAndFacts) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (const auto bytes : {1u, 8u, 64u}) {
        devirt::ByteStore original, optimized;
        llvm::KnownBits known(bytes * 8);
        known.Zero = llvm::APInt(bytes * 8, 0xf0);
        known.One = llvm::APInt(bytes * 8, 3);
        original.write_bits(4093, known);
        optimized.write_bits(4093, known);
        const auto value = original.semantic_value(4093, bytes);
        optimized.ensure_semantic_inputs(4093, bytes);
        EXPECT_EQ(original.symbolic_node_count(), optimized.symbolic_node_count());
        const auto other = optimized.semantic_value(4093, bytes);
        ASSERT_EQ(value.inputs().size(), 1u);
        ASSERT_EQ(other.inputs().size(), 1u);
        EXPECT_EQ(other.inputs()[0].address, 4093u);
        EXPECT_EQ(other.inputs()[0].width, bytes * 8);
        same_expression(value, other);
    }
}

TEST(DevirtReplayMaterialization, RepresentedFragmentsNeedNoDiscardedConcatRoot) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore original, optimized;
    for (unsigned i = 0; i != 64; ++i) {
        (void)original.semantic_value(4093 + i, 1);
        optimized.ensure_semantic_inputs(4093 + i, 1);
    }
    const auto before = optimized.symbolic_node_count();
    ASSERT_EQ(original.symbolic_node_count(), before);
    for (unsigned repeat = 0; repeat != 32; ++repeat) optimized.ensure_semantic_inputs(4093, 64);
    EXPECT_EQ(optimized.symbolic_node_count(), before);
    const auto combined = original.semantic_value(4093, 64);
    EXPECT_GT(original.symbolic_node_count(), before);
    same_expression(combined, optimized.semantic_value(4093, 64));
    EXPECT_EQ(original.symbolic_node_count(), optimized.symbolic_node_count());
}

TEST(DevirtReplayMaterialization, PartialFieldsWritesAndSiblingSnapshotsMatchLegacy) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore original, optimized;
    (void)original.semantic_value(4093, 64);
    optimized.ensure_semantic_inputs(4093, 64);
    auto old_sibling = original, new_sibling = optimized;
    original.write(4097, 3, 0x123456);
    optimized.write(4097, 3, 0x123456);
    llvm::KnownBits facts(16);
    facts.Zero = llvm::APInt(16, 0xf0);
    facts.One = llvm::APInt(16, 3);
    original.write_bits(4124, facts);
    optimized.write_bits(4124, facts);
    const auto before = original.semantic_value(4093, 64);
    optimized.ensure_semantic_inputs(4093, 64);
    EXPECT_EQ(original.symbolic_node_count(), optimized.symbolic_node_count());
    same_expression(before, optimized.semantic_value(4093, 64));
    EXPECT_EQ(optimized.read(4097, 3), 0x123456u);
    EXPECT_FALSE(new_sibling.read(4097, 3).has_value());
    same_expression(old_sibling.semantic_value(4093, 64), new_sibling.semantic_value(4093, 64));
    // A later sibling-only mutation does not modify the prepared first arm.
    old_sibling.forget(4100, 2, "sibling-only");
    new_sibling.forget(4100, 2, "sibling-only");
    const auto sibling = old_sibling.semantic_value(4093, 64);
    new_sibling.ensure_semantic_inputs(4093, 64);
    same_expression(sibling, new_sibling.semantic_value(4093, 64));
    EXPECT_EQ(optimized.read(4097, 3), 0x123456u);
}

TEST(DevirtReplayMaterialization, WrappingAndInvalidRangesKeepExistingBehavior) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore original, optimized;
    const auto value = original.semantic_value(UINT64_MAX - 1, 4);
    optimized.ensure_semantic_inputs(UINT64_MAX - 1, 4);
    same_expression(value, optimized.semantic_value(UINT64_MAX - 1, 4));
    const auto before = optimized.symbolic_node_count();
    optimized.ensure_semantic_inputs(UINT64_MAX - 1, 4);
    optimized.ensure_semantic_inputs(0, 0);
    optimized.ensure_semantic_inputs(0, 65);
    EXPECT_EQ(optimized.symbolic_node_count(), before);
    original.write(0, 1, 0x5a);
    optimized.write(0, 1, 0x5a);
    const auto changed = original.semantic_value(UINT64_MAX - 1, 4);
    optimized.ensure_semantic_inputs(UINT64_MAX - 1, 4);
    same_expression(changed, optimized.semantic_value(UINT64_MAX - 1, 4));
}

TEST(DevirtReplayMaterialization, FullLayoutSeedingPaddingOverridesAndForksMatchLegacy) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    const auto stack_pointer = layout.registers().stack_pointer();
    devirt::EvalOptions options;
    options.state_base = 0x10003;
    options.registers[stack_pointer] = 0x8000;
    options.return_address = 0x12345678;
    options.seed_return_address = true;
    devirt::ByteStore original, optimized;
    legacy_prepare(original, layout, options);
    auto result = devirt::detail::prepare_replay_inputs(optimized, layout, options);
    ASSERT_TRUE(static_cast<bool>(result));
    EXPECT_EQ(original.symbolic_node_count(), optimized.symbolic_node_count());
    EXPECT_EQ(optimized.read(0x8000, 8), options.return_address);
    EXPECT_EQ(optimized.read(options.state_base + layout.offset_of(stack_pointer), 8), 0x8000u);
    for (std::uint32_t reg = 0; reg != layout.registers().registers().size(); ++reg) {
        const auto at = options.state_base + layout.offset_of(reg);
        const auto bytes = static_cast<unsigned>(layout.store_size_of(reg));
        if (bytes <= 64) same_expression(original.semantic_value(at, bytes), optimized.semantic_value(at, bytes));
    }
    const auto prefix = options.state_base & 7;
    same_expression(original.semantic_value(options.state_base - prefix, prefix),
                    optimized.semantic_value(options.state_base - prefix, prefix));
    const auto end = options.state_base + layout.size();
    if (end & 7) same_expression(original.semantic_value(end, 8 - (end & 7)),
                                 optimized.semantic_value(end, 8 - (end & 7)));
    auto sibling = optimized;
    options.registers.clear();
    options.seed_return_address = false;
    const auto before = optimized.symbolic_node_count();
    result = devirt::detail::prepare_replay_inputs(optimized, layout, options);
    ASSERT_TRUE(static_cast<bool>(result));
    EXPECT_EQ(optimized.symbolic_node_count(), before);
    // No preparation writes occurred, so joining an identical fork is stable.
    EXPECT_FALSE(optimized.widen_with(sibling));
}
