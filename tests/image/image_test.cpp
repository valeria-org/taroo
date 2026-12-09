#include "taroo/image/loader.hpp"

#include <gtest/gtest.h>

#include <array>

using namespace taroo;
using namespace taroo::image;

TEST(BinaryImage, RawBlobReads) {
    BinaryImage img = load_raw({0x48, 0x01, 0xd8, 0xc3}, Arch::X86_64, 0x1000, 0x1000);
    EXPECT_EQ(img.format(), Format::Raw);
    EXPECT_EQ(img.entry_point(), 0x1000u);
    ASSERT_EQ(img.seeds().size(), 1u);
    EXPECT_EQ(img.seeds()[0].sources, static_cast<std::uint32_t>(SeedSource::Entry));

    std::array<std::uint8_t, 2> out{};
    ASSERT_TRUE(img.read(0x1002, out));
    EXPECT_EQ(out[0], 0xd8);
    EXPECT_EQ(out[1], 0xc3);
    EXPECT_FALSE(img.read(0x1003, out)); // runs off the end
    EXPECT_FALSE(img.read(0xfff, out));
    EXPECT_TRUE(img.is_executable(0x1003));
    EXPECT_FALSE(img.is_mapped(0x1004));
    EXPECT_EQ(img.read_value<std::uint32_t>(0x1000), 0xc3d80148u);
    EXPECT_EQ(img.bytes_at(0x1001).size(), 3u);
}

TEST(BinaryImage, BuilderMergesSeedsAndZeroFills) {
    static const std::array<std::uint8_t, 4> text{0x90, 0x90, 0x90, 0xc3};
    ImageBuilder builder(Format::Raw, Arch::X86_64, "t");
    builder.add_segment({"text", 0x1000, 0x10, Perm::Read | Perm::Execute, text});
    builder.add_segment({"data", 0x1010, 0x10, Perm::Read | Perm::Write, {}});
    builder.add_seed(0x1001, SeedSource::Export);
    builder.add_seed(0x1001, SeedSource::Symbol, 3);
    builder.add_seed(0x1000, SeedSource::Entry);
    builder.add_seed(0x1014, SeedSource::Symbol); // not executable: dropped
    BinaryImage img = std::move(builder).build();

    ASSERT_EQ(img.seeds().size(), 2u);
    EXPECT_EQ(img.seeds()[0].address, 0x1000u);
    EXPECT_EQ(img.seeds()[1].address, 0x1001u);
    EXPECT_EQ(img.seeds()[1].sources, static_cast<std::uint32_t>(SeedSource::Export) |
                                          static_cast<std::uint32_t>(SeedSource::Symbol));
    EXPECT_EQ(img.seeds()[1].size, 3u);

    // Reads cross segments and zero-fill beyond file data.
    std::array<std::uint8_t, 8> out{};
    out.fill(0xff);
    ASSERT_TRUE(img.read(0x100c, out));
    for (std::uint8_t byte : out) EXPECT_EQ(byte, 0);
    EXPECT_FALSE(img.read(0x101c, out));
}

TEST(BinaryImage, BuilderTrimsOverlappingSegments) {
    static const std::array<std::uint8_t, 8> headers{1, 1, 1, 1, 1, 1, 1, 1};
    static const std::array<std::uint8_t, 8> text{2, 2, 2, 2, 2, 2, 2, 2};
    ImageBuilder builder(Format::Raw, Arch::X86_64, "t");
    // A header mapping that runs 4 bytes into the code: the code keeps the
    // rest of its range instead of being dropped.
    builder.add_segment({"HEADERS", 0x1000, 8, Perm::Read, headers});
    builder.add_segment({"text", 0x1004, 8, Perm::Read | Perm::Execute, text});
    builder.add_segment({"inner", 0x1005, 2, Perm::Read, {}}); // fully covered: dropped
    builder.add_seed(0x100a, SeedSource::Entry);
    BinaryImage img = std::move(builder).build();

    ASSERT_EQ(img.segments().size(), 2u);
    EXPECT_EQ(img.segments()[1].address, 0x1008u);
    EXPECT_EQ(img.segments()[1].size, 4u);
    EXPECT_EQ(img.segments()[1].data.size(), 4u);
    EXPECT_TRUE(img.is_executable(0x100b));
    EXPECT_FALSE(img.is_executable(0x1007));
    EXPECT_EQ(img.read_value<std::uint8_t>(0x1008), 2u);
    EXPECT_EQ(img.seeds().size(), 1u);
}

TEST(BinaryImage, BuilderClampsSegmentsAtTopOfAddressSpace) {
    ImageBuilder builder(Format::Raw, Arch::X86_64, "t");
    builder.add_segment({"high", 0xffff'ffff'ffff'f000, 0x2000, Perm::Read, {}});
    BinaryImage img = std::move(builder).build();
    ASSERT_EQ(img.segments().size(), 1u);
    EXPECT_GT(img.segments()[0].end(), img.segments()[0].address); // end() does not wrap
    EXPECT_TRUE(img.is_mapped(0xffff'ffff'ffff'fffe));
    EXPECT_FALSE(img.is_mapped(0x10));
}

// is_code: a GNU ld AArch64 ELF maps its headers into the r-x segment, so
// executable sections, when the image names any, decide; AArch64 also needs
// 4-byte alignment. Without executable sections the segment decides.
TEST(BinaryImage, IsCodeUsesExecutableSectionsAndAlignment) {
    static const std::array<std::uint8_t, 0x80> bytes{};
    {
        ImageBuilder builder(Format::ELF, Arch::AArch64, "t");
        builder.add_segment({"LOAD0", 0, 0x80, Perm::Read | Perm::Execute, bytes});
        builder.add_section({".text", 0x40, 0x20, Perm::Read | Perm::Execute});
        builder.add_section({".rodata", 0x60, 0x20, Perm::Read});
        BinaryImage img = std::move(builder).build();
        EXPECT_TRUE(img.is_executable(0x0));
        EXPECT_FALSE(img.is_code(0x0));  // ELF header
        EXPECT_FALSE(img.is_code(0x4));
        EXPECT_TRUE(img.is_code(0x40));
        EXPECT_TRUE(img.is_code(0x5c));
        EXPECT_FALSE(img.is_code(0x42)); // misaligned
        EXPECT_FALSE(img.is_code(0x60)); // read-only section in the r-x segment
        EXPECT_FALSE(img.is_code(0x80)); // unmapped
    }
    {
        ImageBuilder builder(Format::Raw, Arch::X86_64, "t");
        builder.add_segment({"text", 0x1000, 0x80, Perm::Read | Perm::Execute, bytes});
        BinaryImage img = std::move(builder).build();
        EXPECT_TRUE(img.is_code(0x1000));
        EXPECT_TRUE(img.is_code(0x1003)); // x86 has no alignment
        EXPECT_FALSE(img.is_code(0x1080));
    }
}
