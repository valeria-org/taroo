#include "taroo/devirt/eval.hpp"
#include "taroo/image/loader.hpp"
#include <gtest/gtest.h>
#include <map>
#include <random>

using namespace taroo;

TEST(DevirtByteReads, ConstantBitWritesMatchBytewiseKillsAcrossWidthsAndForks) {
    const std::uint64_t bases[]{0, 0xffc, UINT64_MAX - 3};
    for (auto at : bases) for (unsigned width = 1; width <= 64; ++width) {
        SCOPED_TRACE(width);
        devirt::ByteStore parent;
        parent.forget(at, 16, "original input");
        if (devirt::symbolic_evaluation_available()) (void)parent.semantic_value(at, 8);
        auto actual = parent, expected = parent;
        const unsigned bytes = (width + 7) / 8;
        const auto value = llvm::APInt(64, 0xa519d37eb08426cfull).zextOrTrunc(width);
        actual.write_bits(at, llvm::KnownBits::makeConstant(value), "discarded concrete origin");
        // Previous implementation: forget first, then install each padded byte.
        expected.forget(at, bytes, "discarded concrete origin");
        const auto padded = value.zextOrTrunc(bytes * 8);
        for (unsigned i = 0; i < bytes; ++i)
            expected.write(at + i, 1, padded.extractBitsAsZExtValue(8, i * 8));
        EXPECT_EQ(actual.written(), expected.written());
        for (unsigned i = 0; i < 16; ++i) {
            EXPECT_EQ(actual.read(at + i, 1), expected.read(at + i, 1));
            EXPECT_EQ(actual.source(at + i), expected.source(at + i));
            EXPECT_FALSE(parent.read(at + i, 1));
        }
        if (devirt::symbolic_evaluation_available()) {
            const auto expression = actual.semantic_value(at, bytes);
            EXPECT_TRUE(expression.exact());
            auto result = expression.evaluate({});
            ASSERT_TRUE(result);
            EXPECT_EQ(*result, padded);
        }
    }
}

TEST(DevirtByteReads, SparseOverwritesUnknownsImageFallbackAndWrappingAddresses) {
    auto image = image::load_raw({1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16}, Arch::X86_64, 0x1000);
    devirt::ByteStore memory(&image);
    std::map<std::uint64_t, std::optional<std::uint8_t>> reference;
    std::mt19937_64 random(0x65134589);
    const std::uint64_t bases[] = {0, 0xff8, 0x1000, 0x1008, 0x2000, UINT64_MAX - 15};
    auto expected = [&](std::uint64_t address, unsigned bytes) -> std::optional<std::uint64_t> {
        if (!bytes || bytes > 8) return {};
        std::uint64_t result = 0;
        for (unsigned i = 0; i < bytes; ++i) {
            auto at = address + i;
            std::uint8_t byte = 0;
            if (auto found = reference.find(at); found != reference.end()) {
                if (!found->second) return {};
                byte = *found->second;
            } else if (!image.read(at, {&byte, 1})) return {};
            result |= std::uint64_t(byte) << (8*i);
        }
        return result;
    };
    for (unsigned step = 0; step < 1000; ++step) {
        auto at = bases[random() % 6] + random() % 16;
        const unsigned bytes = 1 + random() % 8;
        const auto value = random();
        const bool unknown = random() % 4 == 0;
        if (unknown) memory.forget(at, bytes, "oracle unknown");
        else memory.write(at, bytes, value);
        for (unsigned i = 0; i < bytes; ++i)
            reference[at + i] = unknown ? std::nullopt : std::optional<std::uint8_t>(value >> (8*i));
        for (auto base : bases) for (unsigned width = 0; width <= 9; ++width) {
            const auto address = base + random() % 16;
            const auto want = expected(address, width);
            EXPECT_EQ(memory.read(address, width), want);
            if (width >= 1 && width <= 8) {
                const auto known = memory.read_bits(address, width);
                EXPECT_EQ(known.isConstant(), want.has_value());
                if (want) EXPECT_EQ(known.getConstant().getZExtValue(), *want);
            }
        }
    }
}
