#include "taroo/devirt/eval.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <set>

using namespace taroo;

namespace {
constexpr std::uint64_t address = 0x9000, base = 0x13579bdf00000000ull;
std::vector<std::uint64_t> domain(unsigned count, unsigned offset = 0) {
    std::vector<std::uint64_t> values;
    for (unsigned i = 0; i < count; ++i) values.push_back(base + (i + offset) * 0x10001ull);
    return values;
}
devirt::ByteStore sparse(unsigned count, unsigned limit = 16, unsigned offset = 0) {
    devirt::ByteStore memory;
    const auto values = domain(count, offset);
    memory.write(address, 8, values.front());
    for (unsigned i = 1; i < count; ++i) {
        auto incoming = memory;
        incoming.write(address, 8, values[i]);
        EXPECT_TRUE(memory.widen_with(incoming, limit));
        auto stored = memory.finite_word_values(address);
        EXPECT_TRUE(stored.has_value());
        if (stored) EXPECT_EQ(*stored, std::vector<std::uint64_t>(values.begin(), values.begin() + i + 1));
    }
    return memory;
}
std::set<std::uint64_t> value_image(const devirt::SemanticExpression &value) {
    const auto inputs = value.inputs();
    EXPECT_LE(inputs.size(), 8u);
    std::set<std::uint64_t> result;
    for (unsigned mask = 0; mask < (1u << inputs.size()); ++mask) {
        std::map<std::uint64_t, llvm::APInt> bindings;
        for (unsigned i = 0; i < inputs.size(); ++i) {
            EXPECT_EQ(inputs[i].width, 1u);
            bindings.emplace(inputs[i].id, llvm::APInt(1, (mask >> i) & 1));
        }
        const auto evaluated = value.evaluate(bindings);
        EXPECT_TRUE(evaluated);
        if (evaluated) result.insert(evaluated->getZExtValue());
    }
    return result;
}
} // namespace

TEST(DevirtStoredDomain, SplitByteSlicesRetainSparseWordDomainAndRebaseGuard) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (unsigned count : {3u, 16u, 32u, 64u}) {
        SCOPED_TRACE(count);
        auto memory = sparse(count, count);
        const auto expected = domain(count);
        EXPECT_EQ(value_image(memory.semantic_value(address, 8)), (std::set<std::uint64_t>(expected.begin(), expected.end())));
        const auto guards = memory.begin_semantic_block(true, count);
        ASSERT_EQ(guards.size(), 1u);
        const auto value = memory.semantic_value(address, 8);
        ASSERT_TRUE(value.exact());
        for (unsigned lo = 0; lo < count; ++lo) for (unsigned hi = 0; hi < count; ++hi) {
            const auto candidate = base + lo + (hi << 16);
            std::map<std::uint64_t, llvm::APInt> bindings;
            for (const auto &input : guards.front().inputs()) {
                EXPECT_EQ(input.address, address);
                bindings.emplace(input.id, llvm::APInt(input.width, candidate));
            }
            const auto allowed = guards.front().evaluate(bindings);
            ASSERT_TRUE(allowed);
            EXPECT_EQ(allowed->getBoolValue(), lo == hi);
            if (lo == hi) {
                const auto selected = value.evaluate(bindings);
                ASSERT_TRUE(selected);
                EXPECT_EQ(selected->getZExtValue(), candidate);
            }
        }
    }
}

TEST(DevirtStoredDomain, IndependentArenasRetainBothIncomingCertificates) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto left = sparse(8), right = sparse(8, 16, 8);
    EXPECT_EQ(left.finite_word_values(address), domain(8));
    EXPECT_EQ(right.finite_word_values(address), domain(8, 8));
    EXPECT_TRUE(left.widen_with(right));
    EXPECT_EQ(left.finite_word_values(address), domain(16));
    const auto expected = domain(16);
    EXPECT_EQ(value_image(left.semantic_value(address, 8)), (std::set<std::uint64_t>(expected.begin(), expected.end())));
}

TEST(DevirtStoredDomain, PartialWritesForgetAndBitWritesInvalidateCertificates) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (unsigned operation = 0; operation < 3; ++operation) {
        auto changed = sparse(3), incoming = changed;
        if (operation == 0) changed.write(address + 1, 1, 0xff);
        else if (operation == 1) changed.forget(address + 1, 1);
        else changed.write_bits(address + 1, llvm::KnownBits(8));
        EXPECT_FALSE(changed.finite_word_values(address).has_value());
        incoming.write(address, 8, domain(4).back());
        EXPECT_FALSE(incoming.finite_word_values(address).has_value());
        EXPECT_TRUE(changed.widen_with(incoming));
        if (operation != 0) EXPECT_FALSE(changed.finite_word_values(address).has_value());
    }
}

TEST(DevirtStoredDomain, UnknownAndOverflowIncomingDomainsAreNeverTruncated) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (unsigned mode = 0; mode < 3; ++mode) {
        auto left = sparse(mode == 2 ? 17 : 16, 32);
        auto right = left;
        if (mode == 0) right.forget(address, 8);
        else right.write(address, 8, domain(mode == 2 ? 18 : 17).back());
        EXPECT_TRUE(left.widen_with(right, 16));
        EXPECT_FALSE(left.finite_word_values(address).has_value());
        EXPECT_TRUE(left.begin_semantic_block(true).empty());
    }
}
