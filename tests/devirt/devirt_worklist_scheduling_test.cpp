#include "taroo/devirt/guest_cfg.hpp"
#include "taroo/image/image.hpp"
#include <gtest/gtest.h>

using namespace taroo;

TEST(DevirtWorklistScheduling, CoalescesForwardReplayBeforeAdvancingLongSuffix) {
    image::ImageBuilder builder(image::Format::Raw, Arch::X86_64, "worklist-diamond");
    auto image = std::move(builder).build();
    devirt::GuestRecoveryOptions options;
    options.eval.seed_return_address = false;
    options.max_evaluations = 1000;
    llvm::KnownBits final(64);
    auto cfg = devirt::recover_guest_cfg([&](auto at, auto &memory, const auto &eval)
        -> Result<devirt::EvalResult> {
        devirt::EvalResult result;
        result.stop = devirt::EvalStop::Dispatch;
        if (at == 0x1000) {
            if (eval.indexed_choices.empty()) {
                result.stop = devirt::EvalStop::DataBranch;
                result.read_choices = {0, 1};
            } else {
                const bool detour = eval.indexed_choices.front() != 0;
                memory.write(0x9000, 8, detour ? 3 : 1);
                result.next = detour ? 0x1100 : 0x2000;
            }
        } else if (at < 0x2000) {
            result.next = at == 0x1150 ? 0x2000 : at + 0x10;
        } else if (at == 0x23f0) {
            final = memory.read_bits(0x9000, 8);
            result.stop = devirt::EvalStop::Returned;
        } else result.next = at + 0x10;
        return result;
    }, image, 0x1000, devirt::ByteStore{}, options);
    ASSERT_TRUE(cfg);
    ASSERT_TRUE(cfg->exploration_complete);
    EXPECT_TRUE(cfg->unresolved.empty());
    EXPECT_EQ(cfg->instructions.size(), 71u);
    EXPECT_EQ(final.Zero.getZExtValue(), ~std::uint64_t{3});
    EXPECT_EQ(final.One.getZExtValue(), 1u);
    // The late arm changes an already visited prefix. Catching that replay
    // up to the queued suffix avoids a second visit to every downstream node.
    EXPECT_LT(cfg->evaluations, 100u);
    RecordProperty("evaluations", cfg->evaluations);
}

TEST(DevirtWorklistScheduling, ReplayingCycleDoesNotStarveUnvisitedExit) {
    image::ImageBuilder builder(image::Format::Raw, Arch::X86_64, "worklist-fairness");
    auto image = std::move(builder).build();
    devirt::GuestRecoveryOptions options;
    options.eval.seed_return_address = false;
    options.max_evaluations = 24;
    unsigned loop_visits = 0, visits_at_exit = 1000;
    auto cfg = devirt::recover_guest_cfg([&](auto at, auto &memory, const auto &eval)
        -> Result<devirt::EvalResult> {
        devirt::EvalResult result;
        result.stop = devirt::EvalStop::Dispatch;
        if (at == 0x1000) {
            if (eval.indexed_choices.empty()) {
                result.stop = devirt::EvalStop::DataBranch;
                result.read_choices = {0, 1};
            } else {
                memory.write(0x9000, 8, 0);
                result.next = eval.indexed_choices.front() ? 0x2000 : 0x3000;
            }
        } else if (at == 0x2000) {
            ++loop_visits;
            auto bits = memory.read_bits(0x9000, 8);
            bits.Zero <<= 1;
            memory.write_bits(0x9000, bits);
            result.next = 0x2000;
        } else {
            visits_at_exit = loop_visits;
            result.stop = devirt::EvalStop::Returned;
        }
        return result;
    }, image, 0x1000, devirt::ByteStore{}, options);
    ASSERT_TRUE(cfg);
    EXPECT_LE(visits_at_exit, 9u);
    EXPECT_FALSE(cfg->exploration_complete);
    EXPECT_FALSE(cfg->unresolved.empty());
    EXPECT_EQ(cfg->evaluations, options.max_evaluations);
}

TEST(DevirtWorklistScheduling, FirstVisitQueueRemainsVisibleAtBudget) {
    image::ImageBuilder builder(image::Format::Raw, Arch::X86_64, "worklist-budget");
    auto image = std::move(builder).build();
    devirt::GuestRecoveryOptions options;
    options.eval.seed_return_address = false;
    options.max_evaluations = 1;
    auto cfg = devirt::recover_guest_cfg([](auto at, auto &, const auto &)
        -> Result<devirt::EvalResult> {
        devirt::EvalResult result;
        result.stop = devirt::EvalStop::Dispatch;
        result.next = at + 1;
        return result;
    }, image, 0x1000, devirt::ByteStore{}, options);
    ASSERT_TRUE(cfg);
    EXPECT_FALSE(cfg->exploration_complete);
    ASSERT_EQ(cfg->unresolved.size(), 1u);
    EXPECT_EQ(cfg->unresolved.front(), "evaluation budget with pending states");
}

TEST(DevirtWorklistScheduling, DiscoveryAndReplayBothProgressBeforeBudget) {
    image::ImageBuilder builder(image::Format::Raw, Arch::X86_64, "worklist-both-fifos");
    auto image = std::move(builder).build();
    devirt::GuestRecoveryOptions options;
    options.eval.seed_return_address = false;
    options.max_evaluations = 40;
    unsigned loop_visits = 0, new_visits = 0;
    auto cfg = devirt::recover_guest_cfg([&](auto at, auto &memory, const auto &eval)
        -> Result<devirt::EvalResult> {
        devirt::EvalResult result;
        result.stop = devirt::EvalStop::Dispatch;
        if (at == 0x1000) {
            if (eval.indexed_choices.empty()) {
                result.stop = devirt::EvalStop::DataBranch;
                result.read_choices = {0, 1};
            } else {
                memory.write(0x9000, 8, 0);
                result.next = eval.indexed_choices.front() ? 0x2000 : 0x4000;
            }
        } else if (at == 0x2000) {
            ++loop_visits;
            auto bits = memory.read_bits(0x9000, 8);
            bits.Zero <<= 1;
            memory.write_bits(0x9000, bits);
            result.next = 0x2000;
        } else {
            ++new_visits;
            result.next = at + 1;
        }
        return result;
    }, image, 0x1000, devirt::ByteStore{}, options);
    ASSERT_TRUE(cfg);
    EXPECT_GE(loop_visits, 16u);
    EXPECT_GE(new_visits, 3u);
    EXPECT_FALSE(cfg->exploration_complete);
    EXPECT_EQ(cfg->evaluations, options.max_evaluations);
    ASSERT_EQ(cfg->unresolved.size(), 1u);
    EXPECT_EQ(cfg->unresolved.front(), "evaluation budget with pending states");
}
