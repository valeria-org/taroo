#include "taroo/devirt/export.hpp"
#include "taroo/devirt/guest_cfg.hpp"
#include "taroo/image/loader.hpp"
#include <llvm/Support/JSON.h>
#include <gtest/gtest.h>
#include <algorithm>

using namespace taroo;

namespace {
constexpr std::uint64_t packed_low = 0xaabbccdd;
std::uint64_t packed(unsigned rva) { return (std::uint64_t{rva} << 32) | packed_low; }
std::uint64_t payload(unsigned arm) { return 0x8877665555667700ull + arm; }
bool permits(const llvm::KnownBits &bits, std::uint64_t value) {
    const llvm::APInt candidate(bits.getBitWidth(), value);
    return (candidate & bits.Zero).isZero() && (candidate & bits.One) == bits.One;
}

Result<devirt::GuestCfg> rva_fan_in(const image::BinaryImage &image, bool enabled,
    std::size_t cap, unsigned first_rva, std::vector<devirt::ByteStore> &entries,
    bool unknown_low = false) {
    devirt::GuestRecoveryOptions options;
    options.partition_image_rvas = enabled;
    options.max_pointer_contexts_per_location = cap;
    const auto entry = image.image_base() + 0x10;
    const auto target = image.image_base() + 0x20;
    return devirt::recover_guest_cfg([&](auto at, auto &memory, const auto &eval)
        -> Result<devirt::EvalResult> {
        devirt::EvalResult result;
        if (at == target) {
            entries.push_back(memory);
            result.stop = devirt::EvalStop::Returned;
        } else if (eval.indexed_choices.empty()) {
            result.stop = devirt::EvalStop::DataBranch;
            for (unsigned i = 0; i < 17; ++i) result.read_choices.push_back(i);
        } else {
            const auto arm = eval.indexed_choices.front();
            const auto rva = first_rva + arm * 4;
            if (unknown_low) {
                memory.forget(0x8000, 4, "independent unknown low half");
                memory.write(0x8004, 4, rva);
            } else memory.write(0x8000, 8, packed(rva));
            memory.write(0x8020, 8, payload(arm));
            result.stop = devirt::EvalStop::Dispatch;
            result.next = target;
        }
        return result;
    }, image, entry, devirt::ByteStore(&image), options);
}
}

TEST(DevirtRvaContext, DefaultMergesPackedValuesAndOptionalRefinementKeepsExactSnapshots) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto image = image::load_raw(std::vector<std::uint8_t>(0x2000), Arch::X86_64, 0x100000000ull);
    std::vector<devirt::ByteStore> merged, exact;
    auto plain = rva_fan_in(image, false, 0, 0x100, merged);
    auto refined = rva_fan_in(image, true, 0, 0x100, exact);
    ASSERT_TRUE(plain); ASSERT_TRUE(refined);
    EXPECT_FALSE(devirt::GuestRecoveryOptions{}.partition_image_rvas);
    EXPECT_TRUE(plain->exploration_complete); EXPECT_TRUE(refined->exploration_complete);
    EXPECT_EQ(plain->state_partitions, 2u);
    EXPECT_EQ(refined->state_partitions, 18u);
    ASSERT_EQ(merged.size(), 1u); ASSERT_EQ(exact.size(), 17u);
    EXPECT_EQ(plain->instructions.size(), refined->instructions.size());
    EXPECT_EQ(plain->instructions[0].edges.size(), refined->instructions[0].edges.size());
    EXPECT_FALSE(merged.front().read(0x8000, 8));
    for (unsigned i = 0; i < 17; ++i) {
        ASSERT_TRUE(exact[i].read(0x8000, 8));
        EXPECT_EQ(*exact[i].read(0x8000, 8), packed(0x100 + i * 4));
        EXPECT_EQ(exact[i].read(0x8020, 8), payload(i));
        EXPECT_FALSE(image.is_mapped(packed(0x100 + i * 4)));
        EXPECT_TRUE(image.is_mapped(image.image_base() + 0x100 + i * 4));
    }
    auto document = llvm::json::parse(devirt::guest_cfg_json(*refined));
    ASSERT_TRUE(static_cast<bool>(document));
    EXPECT_EQ(document->getAsObject()->getBoolean("partition_image_rvas"), true);
}

TEST(DevirtRvaContext, ExistingOverflowCapJoinsEveryRemainingArmConservatively) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto image = image::load_raw(std::vector<std::uint8_t>(0x2000), Arch::X86_64, 0x100000000ull);
    std::vector<devirt::ByteStore> entries;
    auto cfg = rva_fan_in(image, true, 2, 0x100, entries);
    ASSERT_TRUE(cfg);
    EXPECT_TRUE(cfg->exploration_complete);
    EXPECT_EQ(cfg->state_partitions, 4u);
    ASSERT_EQ(entries.size(), 3u);
    EXPECT_GE(cfg->widened_states, 1u);
    for (unsigned i = 0; i < 17; ++i) EXPECT_TRUE(std::ranges::any_of(entries, [&](const auto &entry) {
        return permits(entry.read_bits(0x8000, 8), packed(0x100 + i * 4)) &&
               permits(entry.read_bits(0x8020, 8), payload(i));
    })) << i;
    EXPECT_EQ(entries[0].read(0x8000, 8), packed(0x100));
    EXPECT_EQ(entries[1].read(0x8000, 8), packed(0x104));
}

TEST(DevirtRvaContext, KnownAlignedHighHalfRefinesAnUnknownContainingWord) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto image = image::load_raw(std::vector<std::uint8_t>(0x2000), Arch::X86_64, 0x100000000ull);
    std::vector<devirt::ByteStore> entries;
    auto cfg = rva_fan_in(image, true, 0, 0x100, entries, true);
    ASSERT_TRUE(cfg);
    EXPECT_EQ(cfg->state_partitions, 18u);
    ASSERT_EQ(entries.size(), 17u);
    for (unsigned i = 0; i < 17; ++i) {
        EXPECT_FALSE(entries[i].read(0x8000, 8));
        EXPECT_EQ(entries[i].read(0x8004, 4), 0x100u + i * 4);
        EXPECT_EQ(entries[i].read(0x8020, 8), payload(i));
    }
}

TEST(DevirtRvaContext, UnmappedAndOverflowingImageRelativeValuesDoNotRefineTheKey) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto image = image::load_raw(std::vector<std::uint8_t>(0x2000), Arch::X86_64, 0x100000000ull);
    std::vector<devirt::ByteStore> unmapped_entries;
    auto unmapped = rva_fan_in(image, true, 0, 0x4000, unmapped_entries);
    ASSERT_TRUE(unmapped);
    EXPECT_EQ(unmapped->state_partitions, 2u);
    EXPECT_EQ(unmapped_entries.size(), 1u);
    image::ImageBuilder builder(image::Format::Raw, Arch::X86_64, "overflow-rva");
    builder.set_image_base(UINT64_MAX - 0x100);
    builder.add_segment({"wrapped-addresses", 0x80, 0x400, image::Perm::Read, {}});
    auto overflow_image = std::move(builder).build();
    ASSERT_TRUE(overflow_image.is_mapped((overflow_image.image_base() + 0x200)));
    std::vector<devirt::ByteStore> overflow_entries;
    auto overflow = rva_fan_in(overflow_image, true, 0, 0x200, overflow_entries);
    ASSERT_TRUE(overflow);
    EXPECT_EQ(overflow->state_partitions, 2u);
    EXPECT_EQ(overflow_entries.size(), 1u);
}
