#include "taroo/devirt/eval.hpp"
#include "../../src/devirt/symbolic.hpp"
#include <gtest/gtest.h>

using namespace taroo;
#if TAROO_HAS_BITWRIGHT
namespace {
namespace bw = bitwright;
using Bindings = std::vector<std::pair<std::uint64_t, std::uint64_t>>;
using Masks = devirt::SymbolicArena::Masks;

// The exact previous implementation, retained as an independent reference.
bw::Expr unshielded(devirt::SymbolicArena &arena, bw::Expr root,
                    const Bindings &bindings, const Masks &masks) {
    for (auto [id, chosen] : bindings) {
        const auto input = arena.context.wrap(id);
        root = arena.context.substitute(root, {{input, input.constant(chosen)}});
    }
    for (auto [id, constraint] : masks) {
        const auto input = arena.context.wrap(id);
        const auto [mask, bits] = constraint;
        const auto replacement = (input & ~input.constant(mask)) | input.constant(bits & mask);
        root = arena.context.substitute(root, {{input, replacement}});
    }
    return root;
}

void equivalent_for_byte(devirt::SymbolicArena &arena, bw::Expr left, bw::Expr right, bw::Expr input) {
    for (unsigned value = 0; value < 256; ++value) {
        SCOPED_TRACE(value);
        const std::vector<std::pair<bw::Expr, bw::Value>> env{{input, bw::Value(input.width(), value)}};
        EXPECT_EQ(arena.context.eval(left, env), arena.context.eval(right, env));
    }
}
}
#endif

TEST(DevirtSpecializationShield, RepeatedMaskProjectionPreservesRootAndAllocatesNoFurtherNodes) {
#if TAROO_HAS_BITWRIGHT
    for (unsigned width : {3u, 8u, 16u, 64u}) {
        SCOPED_TRACE(width);
        devirt::SymbolicArena arena;
        auto input = arena.context.fresh_symbol(width);
        auto compound = (input + input.constant(3)) ^ input.constant(5);
        const Masks masks{{compound.raw(), {3, 1}}};
        auto root = (compound * compound.constant(7)) + compound;
        auto once = arena.specialize(root, {}, masks);
        const auto after_first = arena.context.size();
        auto repeated = once;
        for (unsigned i = 0; i < 200; ++i) repeated = arena.specialize(repeated, {}, masks);
        EXPECT_EQ(repeated, once);
        EXPECT_EQ(arena.context.size(), after_first);
        auto old = unshielded(arena, once, {}, masks);
        equivalent_for_byte(arena, repeated, old, input);
    }
#else
    GTEST_SKIP();
#endif
}

TEST(DevirtKnownBits, DeepBitwiseChainDoesNotUseTheNativeStack) {
#if TAROO_HAS_BITWRIGHT
    devirt::SymbolicArena arena;
    llvm::KnownBits input_bits(64);
    input_bits.Zero = llvm::APInt(64,255);
    auto root=arena.fresh(input_bits);
    for(unsigned i=0;i<900;++i) root=root ^ arena.fresh(input_bits);
    auto facts=arena.known(root);
    EXPECT_EQ(facts.Zero,llvm::APInt(64,255));
    EXPECT_TRUE(facts.One.isZero());
    auto again=arena.known(root);
    EXPECT_EQ(facts.Zero,again.Zero);
    EXPECT_EQ(facts.One,again.One);
#else
    GTEST_SKIP();
#endif
}

TEST(DevirtSpecializationShield, OrderedOverlappingCompoundMasksAndBindingsMatchPreviousSemantics) {
#if TAROO_HAS_BITWRIGHT
    devirt::SymbolicArena arena;
    const auto input = arena.context.fresh_symbol(8);
    const auto sum = input + input.constant(13);
    const auto compound = sum ^ input.constant(0x53);
    const auto projection = (compound & ~compound.constant(0x3c)) | compound.constant(0x24);
    const auto root = projection + (compound * sum) + input;
    const std::vector<Masks> masks{
        {{compound.raw(), {0x3c, 0x24}}},
        {{input.raw(), {0x0f, 0x05}}, {compound.raw(), {0x3c, 0x24}}},
        {{sum.raw(), {0xf0, 0x70}}, {compound.raw(), {0x3c, 0x24}}},
        {{input.raw(), {0xc0, 0x80}}, {sum.raw(), {0x0f, 0x09}}, {projection.raw(), {0xf0, 0xa0}}}
    };
    const std::vector<Bindings> bindings{{}, {{sum.raw(), 29}},
        {{sum.raw(), 29}, {input.raw(), 7}}, {{input.raw(), 7}, {sum.raw(), 29}}};
    for (const auto &mask : masks) for (const auto &binding : bindings) {
        auto previous = root, shielded = root;
        // Compare every intermediate ordered pass, including preexisting
        // projections. Arbitrary interacting substitutions need not have a
        // structural fixed point; the requirement is unchanged values.
        for (unsigned repeat = 0; repeat < 3; ++repeat) {
            previous = unshielded(arena, previous, binding, mask);
            shielded = arena.specialize(shielded, binding, mask);
            equivalent_for_byte(arena, previous, shielded, input);
        }
    }
#else
    GTEST_SKIP();
#endif
}

TEST(DevirtSpecializationShield, StrengthenedAndChangedMasksDoNotReuseAStaleProjection) {
#if TAROO_HAS_BITWRIGHT
    devirt::SymbolicArena arena;
    const auto input = arena.context.fresh_symbol(8);
    const auto compound = input + input.constant(9);
    const auto root = (compound * compound.constant(3)) ^ input;
    auto previous = root, shielded = root;
    for (const auto [mask, bits] : {std::pair{0x0full, 0x05ull}, {0x3full, 0x21ull},
                                   {0x3full, 0x2aull}, {0xf0ull, 0x80ull}}) {
        const Masks facts{{compound.raw(), {mask, bits}}};
        previous = unshielded(arena, previous, {}, facts);
        shielded = arena.specialize(shielded, {}, facts);
        equivalent_for_byte(arena, previous, shielded, input);
        equivalent_for_byte(arena, unshielded(arena, root, {}, facts), arena.specialize(root, {}, facts), input);
    }
#else
    GTEST_SKIP();
#endif
}

TEST(DevirtSpecializationShield, SiblingConstraintsStayIndependentAndIdentityMapDoesNotDuplicateKeys) {
#if TAROO_HAS_BITWRIGHT
    devirt::SymbolicArena arena;
    const auto input = arena.context.fresh_symbol(8);
    const auto root = input * input.constant(7);
    const Masks left_masks{{input.raw(), {0x0f, 0x05}}};
    const Masks right_masks{{input.raw(), {0x0f, 0x09}}};
    const auto left = arena.specialize(root, {}, left_masks);
    const auto right = arena.specialize(root, {}, right_masks);
    EXPECT_NE(left, right);
    for (unsigned value = 0; value < 256; ++value) {
        const std::vector<std::pair<bw::Expr, bw::Value>> env{{input, bw::Value(8, value)}};
        EXPECT_EQ(arena.context.eval(left, env).to_u64(), (((value & 0xf0) | 5) * 7) & 255);
        EXPECT_EQ(arena.context.eval(right, env).to_u64(), (((value & 0xf0) | 9) * 7) & 255);
        EXPECT_EQ(arena.context.eval(root, env).to_u64(), (value * 7) & 255);
    }
    const auto nodes = arena.context.size();
    EXPECT_EQ(arena.specialize(root, {}, left_masks), left);
    EXPECT_EQ(arena.specialize(root, {}, right_masks), right);
    EXPECT_EQ(arena.context.size(), nodes);
    // A zero projection produces input==replacement, so there must be no
    // duplicate (input,input) keys in the two-entry shielding map.
    EXPECT_NO_THROW(EXPECT_EQ(arena.specialize(root, {}, {{input.raw(), {0, 0xff}}}), root));
#else
    GTEST_SKIP();
#endif
}
