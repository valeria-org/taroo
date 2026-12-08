#include "taroo/devirt/eval.hpp"
#include "../../src/devirt/symbolic.hpp"
#include <gtest/gtest.h>
#include <chrono>
#include <limits>

using namespace taroo;
#if TAROO_HAS_BITWRIGHT
namespace {
namespace bw = bitwright;
using Bindings = std::vector<std::pair<std::uint64_t, std::uint64_t>>;
using Masks = devirt::SymbolicArena::Masks;

// The shielded implementation immediately before the reachability change.
bw::Expr previous(devirt::SymbolicArena &arena, bw::Expr root,
                  const Bindings &bindings, const Masks &masks) {
    for (auto [id, chosen] : bindings) {
        auto input = arena.context.wrap(id);
        root = arena.context.substitute(root, {{input, input.constant(chosen)}});
    }
    for (auto [id, constraint] : masks) {
        auto input = arena.context.wrap(id);
        auto [mask, bits] = constraint;
        auto replacement = (input & ~input.constant(mask)) | input.constant(bits & mask);
        if (replacement == input) continue;
        root = arena.context.substitute(root, {{input, replacement}, {replacement, replacement}});
    }
    return root;
}
}
#endif

TEST(DevirtSpecializationReachability, AbsentTargetsAvoidReplacementNodesAndPreserveRoot) {
#if TAROO_HAS_BITWRIGHT
    devirt::SymbolicArena arena;
    auto input = arena.context.fresh_symbol(8);
    auto root = (input * input.constant(7)) ^ input.constant(0x53);
    Masks masks;
    Bindings bindings;
    for (unsigned i = 0; i < 256; ++i) {
        auto unrelated = arena.context.fresh_symbol(8);
        masks.emplace(unrelated.raw(), std::pair{0x0full, 0x05ull});
        bindings.emplace_back(unrelated.raw(), 0x97);
    }
    const auto before = arena.context.size();
    EXPECT_EQ(arena.specialize(root, bindings, masks), root);
    EXPECT_EQ(arena.context.size(), before);
    const auto old_before = arena.context.size();
    EXPECT_EQ(previous(arena, root, bindings, masks), root);
    const auto old_nodes = arena.context.size() - old_before;
    EXPECT_GE(old_nodes, 512u);
    RecordProperty("previous_replacement_nodes", std::to_string(old_nodes));
    RecordProperty("optimized_replacement_nodes", "0");
    // Warm repetitions measure the checks separately from the initial node
    // saving. This microfixture is not a corpus timing claim.
    auto time = [&](bool optimized) {
        auto start = std::chrono::steady_clock::now();
        for (unsigned repeat = 0; repeat < 256; ++repeat) {
            auto result = optimized ? arena.specialize(root, bindings, masks) :
                                      previous(arena, root, bindings, masks);
            EXPECT_EQ(result, root);
        }
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
    };
    RecordProperty("previous_warm_ms", std::to_string(time(false)));
    RecordProperty("optimized_warm_ms", std::to_string(time(true)));
#else
    GTEST_SKIP();
#endif
}

TEST(DevirtSpecializationReachability, OrderedStepsDetectTargetsIntroducedByEarlierSubstitutions) {
#if TAROO_HAS_BITWRIGHT
    devirt::SymbolicArena arena;
    auto x = arena.context.fresh_symbol(8), y = arena.context.fresh_symbol(8);
    auto sum = x + y;
    auto introduced = x.constant(7) + y;
    auto root = sum * sum.constant(3);
    const Bindings bindings{{x.raw(), 7}, {introduced.raw(), 19}};
    ASSERT_FALSE(arena.may_contain_substitution_target(root, introduced));
    auto actual = arena.specialize(root, bindings, {});
    EXPECT_EQ(actual, previous(arena, root, bindings, {}));
    ASSERT_TRUE(actual.value());
    EXPECT_EQ(actual.value()->to_u64(), 57u);

    auto projection = (x & ~x.constant(3)) | x.constant(1);
    auto introduced_sum = projection + y;
    const Masks masks{{x.raw(), {3, 1}}, {introduced_sum.raw(), {255, 37}}};
    ASSERT_FALSE(arena.may_contain_substitution_target(sum, introduced_sum));
    EXPECT_EQ(arena.specialize(sum, {}, masks), previous(arena, sum, {}, masks));
    EXPECT_EQ(arena.specialize(sum, {}, masks).value()->to_u64(), 37u);
#else
    GTEST_SKIP();
#endif
}

TEST(DevirtSpecializationReachability, CompoundOverlappingAndSiblingFactsMatchPreviousForEveryByte) {
#if TAROO_HAS_BITWRIGHT
    devirt::SymbolicArena arena;
    auto x = arena.context.fresh_symbol(8);
    auto sum = x + x.constant(13);
    auto compound = sum ^ x.constant(0x53);
    auto root = compound.concat(x).extract(4, 8) + (sum * compound);
    const std::vector<Masks> cases{
        {{x.raw(), {0x0f, 5}}, {compound.raw(), {0x3c, 0x24}}},
        {{sum.raw(), {0xf0, 0x70}}, {compound.raw(), {0x3c, 0x24}}},
        {{x.raw(), {0x0f, 9}}}, {{x.raw(), {0x3f, 0x21}}},
        {{x.raw(), {0x3f, 0x2a}}}
    };
    for (const auto &masks : cases) for (const auto &bindings :
        std::vector<Bindings>{{}, {{sum.raw(), 29}}, {{x.raw(), 7}, {sum.raw(), 29}}}) {
        auto actual = arena.specialize(root, bindings, masks);
        auto expected = previous(arena, root, bindings, masks);
        EXPECT_EQ(actual, expected);
        for (unsigned value = 0; value < 256; ++value) {
            const std::vector<std::pair<bw::Expr, bw::Value>> env{{x, bw::Value(8, value)}};
            EXPECT_EQ(arena.context.eval(actual, env), arena.context.eval(expected, env));
        }
    }
    EXPECT_EQ(arena.specialize(root, {}, {}), root);
#else
    GTEST_SKIP();
#endif
}

TEST(DevirtSpecializationReachability, EveryDependencyAndOpaqueInputRemainsReachable) {
#if TAROO_HAS_BITWRIGHT
    devirt::SymbolicArena arena;
    auto condition = arena.context.fresh_symbol(1);
    auto x = arena.context.fresh_symbol(8), y = arena.context.fresh_symbol(8);
    auto low = arena.context.fresh_symbol(8);
    auto root = condition.select(x, y).concat(low).extract(3, 8);
    for (auto target : {condition, x, y, low}) {
        EXPECT_TRUE(arena.may_contain_substitution_target(root, target));
        const Bindings bindings{{target.raw(), 1}};
        EXPECT_EQ(arena.specialize(root, bindings, {}), previous(arena, root, bindings, {}));
    }
    auto a = arena.context.fresh_symbol(32), b = arena.context.fresh_symbol(32);
    auto c = arena.context.fresh_symbol(32);
    auto fp = a.ffma(b, c, bw::F32);
    for (auto target : {a, b, c})
        EXPECT_TRUE(arena.may_contain_substitution_target(fp, target));
    // Anonymous symbols also represent unsupported/possibly poison LLVM
    // computations. Reachability does not declare them exact or nonpoison.
    EXPECT_TRUE(arena.input_addresses.empty());
    EXPECT_TRUE(arena.semantic_exact.empty());
#else
    GTEST_SKIP();
#endif
}

TEST(DevirtSpecializationReachability, TraversalAndCacheLimitsCannotProveFalseAbsence) {
#if TAROO_HAS_BITWRIGHT
    devirt::SymbolicArena arena;
    auto x = arena.context.fresh_symbol(8);
    auto large = x;
    // Larger than the reachability visit limit.
    for (unsigned i = 0; i < devirt::SymbolicArena::substitution_visit_limit; ++i)
        large = (large + arena.context.fresh_symbol(8)) ^ large.constant(i & 255);
    auto absent = arena.context.fresh_symbol(8);
    EXPECT_TRUE(arena.may_contain_substitution_target(large, absent));
    ASSERT_TRUE(arena.substitution_nodes.contains(large.raw()));
    EXPECT_FALSE(arena.substitution_nodes.at(large.raw()).has_value());
    const Masks facts{{absent.raw(), {3, 1}}};
    const auto before = arena.context.size();
    EXPECT_EQ(arena.specialize(large, {}, facts), previous(arena, large, {}, facts));
    EXPECT_GT(arena.context.size(), before); // The conservative fallback ran.
    for (unsigned i = 0; i < devirt::SymbolicArena::substitution_root_limit + 5; ++i) {
        auto other = arena.context.fresh_symbol(8);
        EXPECT_FALSE(arena.may_contain_substitution_target(other, absent));
    }
    EXPECT_LE(arena.substitution_nodes.size(), devirt::SymbolicArena::substitution_root_limit);
    std::size_t retained = 0;
    for (const auto &[id, nodes] : arena.substitution_nodes) if (nodes) retained += nodes->size();
    EXPECT_LE(retained, devirt::SymbolicArena::substitution_root_limit *
                        devirt::SymbolicArena::substitution_visit_limit);
    EXPECT_TRUE(arena.may_contain_substitution_target(large, x));
#else
    GTEST_SKIP();
#endif
}

TEST(DevirtSpecializationReachability, InvalidAndForeignHandlesKeepBackendErrors) {
#if TAROO_HAS_BITWRIGHT
    devirt::SymbolicArena arena, foreign;
    auto x = arena.context.fresh_symbol(8);
    auto absent = arena.context.fresh_symbol(8);
    auto other = foreign.context.fresh_symbol(8);
    EXPECT_THROW(arena.specialize(other, {{x.raw(), 7}}, {}), bw::Error);
    EXPECT_THROW(arena.specialize(x, {{other.raw(), 7}}, {}), bw::Error);
    EXPECT_THROW(arena.specialize(x, {}, {{other.raw(), {3, 1}}}), bw::Error);
    EXPECT_THROW(arena.specialize(x, {{std::numeric_limits<std::uint64_t>::max(), 7}}, {}), bw::Error);
    EXPECT_THROW(arena.specialize(x, {{absent.raw(), 256}}, {}), bw::Error);
    EXPECT_THROW(arena.specialize(x, {}, {{absent.raw(), {256, 0}}}), bw::Error);
#else
    GTEST_SKIP();
#endif
}
