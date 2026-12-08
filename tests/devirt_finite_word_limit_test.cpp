#include "taroo/devirt/block_semantics.hpp"
#include "taroo/image/loader.hpp"
#include <gtest/gtest.h>
#include <array>
#include <stdexcept>

using namespace taroo;

namespace {
devirt::ByteStore sparse_word(unsigned count, unsigned limit) {
    devirt::ByteStore left;
    (void)left.semantic_value(0xa000, 8); // share an arena across all predecessors
    left.write(0x9000, 8, 0x1000);
    for (unsigned i = 1; i < count; ++i) {
        auto right = left;
        right.write(0x9000, 8, 0x1000 + i * 3);
        EXPECT_TRUE(left.widen_with(right, limit));
    }
    return left;
}

Result<llvm::APInt> at_value(const devirt::SemanticExpression &expression, std::uint64_t value) {
    std::map<std::uint64_t, llvm::APInt> inputs;
    for (const auto &input : expression.inputs()) {
        EXPECT_EQ(input.address, 0x9000u);
        EXPECT_FALSE(input.opaque);
        inputs.emplace(input.id, llvm::APInt(input.width, value));
    }
    return expression.evaluate(inputs);
}
} // namespace

TEST(DevirtFiniteWordLimit, LargerSparseDomainRetainsEveryValueAndExplicitlyRejectsHoles) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto memory = sparse_word(32, 32);
    auto domain = memory.finite_word_values(0x9000);
    ASSERT_TRUE(domain);
    ASSERT_EQ(domain->size(), 32u);
    for (unsigned i = 0; i < 32; ++i) EXPECT_EQ((*domain)[i], 0x1000 + 3 * i);
    const auto guards = memory.begin_semantic_block(true, 32);
    ASSERT_EQ(guards.size(), 1u);
    const auto value = memory.semantic_value(0x9000, 8);
    EXPECT_TRUE(value.exact()); EXPECT_TRUE(guards.front().exact());
    for (unsigned offset = 0; offset < 128; ++offset) {
        auto member = at_value(guards.front(), 0x1000 + offset);
        ASSERT_TRUE(member);
        const bool expected = offset <= 93 && offset % 3 == 0;
        EXPECT_EQ(member->getBoolValue(), expected) << offset;
        if (expected) {
            auto selected = at_value(value, 0x1000 + offset);
            ASSERT_TRUE(selected);
            EXPECT_EQ(selected->getZExtValue(), 0x1000 + offset);
        }
    }
}

TEST(DevirtFiniteWordLimit, DefaultAndNonPowerOfTwoOverflowNeverKeepTruncatedDomains) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto sixteen = sparse_word(17, 16);
    EXPECT_FALSE(sixteen.finite_word_values(0x9000).has_value());
    EXPECT_TRUE(sixteen.begin_semantic_block(true).empty());
    auto thirty_one = sparse_word(32, 31);
    EXPECT_FALSE(thirty_one.finite_word_values(0x9000).has_value());
    EXPECT_TRUE(thirty_one.begin_semantic_block(true, 31).empty());
    // A larger stored domain cannot be silently truncated during rebasing.
    auto thirty_two = sparse_word(32, 32);
    EXPECT_TRUE(thirty_two.begin_semantic_block(true, 31).empty());
}

TEST(DevirtFiniteWordLimit, MaskEnumerationUsesWholeDomainSize) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto run = [&](unsigned limit) {
        devirt::ByteStore left;
        (void)left.semantic_value(0xa000, 8);
        left.write(0x9000, 8, 0);
        auto right = left;
        llvm::KnownBits bits(64);
        bits.Zero = llvm::APInt(64, ~31ull);
        right.write_bits(0x9000, bits);
        EXPECT_TRUE(left.widen_with(right, limit));
        return left.finite_word_values(0x9000);
    };
    EXPECT_FALSE(run(16).has_value());
    EXPECT_FALSE(run(31).has_value());
    const auto domain = run(32);
    ASSERT_TRUE(domain.has_value());
    ASSERT_EQ(domain->size(), 32u);
    for (unsigned i = 0; i < 32; ++i) EXPECT_EQ((*domain)[i], i);
}

TEST(DevirtFiniteWordLimit, RecoveryAndSemanticOptionsCarryTheBudgetAndRejectInvalidValues) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto image = image::load_raw(std::vector<std::uint8_t>(0x2000), Arch::X86_64, 0x1000);
    auto recover = [&](unsigned limit, unsigned count = 17, std::optional<devirt::ByteStore> *joined = nullptr) {
        devirt::GuestRecoveryOptions options;
        options.finite_word_values = limit;
        return devirt::recover_guest_cfg([count, joined](auto at, auto &memory, const auto &eval) -> Result<devirt::EvalResult> {
            devirt::EvalResult result;
            if (at == 0x1000) {
                if (eval.indexed_choices.empty()) {
                    result.stop = devirt::EvalStop::DataBranch;
                    for (unsigned i = 0; i < count; ++i) result.read_choices.push_back(i);
                } else {
                    memory.write(0x9000, 8, 0x8000 + eval.indexed_choices.front() * 3);
                    result.stop = devirt::EvalStop::Dispatch; result.next = 0x1100;
                }
            } else {
                if (joined) *joined = memory;
                result.stop = devirt::EvalStop::Returned;
            }
            return result;
        }, image, 0x1000, devirt::ByteStore(&image), options);
    };
    std::optional<devirt::ByteStore> default_mem, larger_mem, eighteen_mem;
    auto default_cfg = recover(16, 17, &default_mem);
    auto larger_cfg = recover(32, 17, &larger_mem);
    auto eighteen_cfg = recover(32, 18, &eighteen_mem);
    ASSERT_TRUE(default_cfg); ASSERT_TRUE(larger_cfg); ASSERT_TRUE(eighteen_cfg);
    EXPECT_TRUE(default_cfg->exploration_complete);
    EXPECT_TRUE(larger_cfg->exploration_complete);
    EXPECT_TRUE(eighteen_cfg->exploration_complete);
    ASSERT_TRUE(default_mem); ASSERT_TRUE(larger_mem); ASSERT_TRUE(eighteen_mem);
    EXPECT_FALSE(default_mem->finite_word_values(0x9000).has_value());
    auto larger_domain = larger_mem->finite_word_values(0x9000);
    ASSERT_TRUE(larger_domain);
    EXPECT_EQ(larger_domain->size(), 17u);
    auto eighteen_domain = eighteen_mem->finite_word_values(0x9000);
    ASSERT_TRUE(eighteen_domain);
    EXPECT_EQ(eighteen_domain->size(), 18u);

    const std::array<std::uint64_t, 1> handlers{0x1000};
    auto handler = [](auto, auto &, const auto &) -> Result<devirt::EvalResult> {
        devirt::EvalResult result; result.stop = devirt::EvalStop::Returned; return result;
    };
    devirt::BlockSemanticOptions semantic;
    auto finite = sparse_word(32, 32);
    auto old_semantics = devirt::recover_block_semantics(handler, image, handlers, finite, semantic);
    semantic.finite_word_values = 32;
    auto new_semantics = devirt::recover_block_semantics(handler, image, handlers, finite, semantic);
    ASSERT_TRUE(old_semantics); ASSERT_TRUE(new_semantics);
    ASSERT_EQ(old_semantics->outcomes.size(), 1u); ASSERT_EQ(new_semantics->outcomes.size(), 1u);
    EXPECT_TRUE(old_semantics->outcomes.front().guards.empty());
    EXPECT_EQ(new_semantics->outcomes.front().guards.size(), 1u);
    for (unsigned invalid : {0u, 257u}) {
        auto cfg = recover(invalid);
        ASSERT_FALSE(cfg); EXPECT_EQ(cfg.error().code, ErrorCode::InvalidArgument);
        semantic.finite_word_values = invalid;
        auto rejected = devirt::recover_block_semantics(handler, image, handlers, finite, semantic);
        ASSERT_FALSE(rejected); EXPECT_EQ(rejected.error().code, ErrorCode::InvalidArgument);
        EXPECT_THROW(finite.widen_with(finite, invalid), std::invalid_argument);
        EXPECT_THROW(finite.begin_semantic_block(true, invalid), std::invalid_argument);
    }
}

TEST(DevirtFiniteWordLimit, LoopBackEdgesWidenDataButKeepPointerAlternatives) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    const std::function<bool(std::uint64_t)> pointer_like = [](std::uint64_t value) {
        return value >= 0x1000 && value < 0x3000;
    };
    auto domain_after = [&](std::uint64_t base, bool back_edge) {
        devirt::ByteStore left;
        (void)left.semantic_value(0xa000, 8);
        left.write(0x9000, 8, base);
        for (unsigned i = 1; i < 4; ++i) {
            auto right = left;
            right.write(0x9000, 8, base + i * 0x40);
            (void)left.widen_with(right, 16, back_edge ? &pointer_like : nullptr, 1);
        }
        return std::pair{left.finite_word_values(0x9000), left.read(0x9000, 8)};
    };
    auto [data, data_value] = domain_after(0x100000, true);
    EXPECT_FALSE(data.has_value());
    EXPECT_FALSE(data_value);
    auto [merge, merge_value] = domain_after(0x100000, false);
    ASSERT_TRUE(merge.has_value());
    EXPECT_EQ(merge->size(), 4u);
    auto [pointers, pointer_value] = domain_after(0x1000, true);
    ASSERT_TRUE(pointers.has_value());
    EXPECT_EQ(*pointers, (std::vector<std::uint64_t>{0x1000, 0x1040, 0x1080, 0x10c0}));
    devirt::ByteStore store;
    EXPECT_THROW(store.widen_with(store, 16, &pointer_like, 0), std::invalid_argument);
    EXPECT_THROW(store.widen_with(store, 4, &pointer_like, 5), std::invalid_argument);
}

TEST(DevirtFiniteWordLimit, GuestLoopWithTheCapConverges) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto image = image::load_raw(std::vector<std::uint8_t>(0x2000), Arch::X86_64, 0x1000);
    devirt::GuestRecoveryOptions options;
    options.max_evaluations = 200;
    devirt::ByteStore entry(&image);
    entry.write(0x9000, 8, 0x100000);
    auto cfg = devirt::recover_guest_cfg([](auto, auto &memory, const auto &) -> Result<devirt::EvalResult> {
        if (auto value = memory.read(0x9000, 8)) memory.write(0x9000, 8, *value + 1);
        else memory.forget(0x9000, 8, "incremented unknown counter");
        devirt::EvalResult result;
        result.stop = devirt::EvalStop::Dispatch;
        result.next = 0x1000;
        return result;
    }, image, 0x1000, std::move(entry), options);
    ASSERT_TRUE(cfg);
    EXPECT_TRUE(cfg->exploration_complete);
    EXPECT_LE(cfg->evaluations, 4u);
}
