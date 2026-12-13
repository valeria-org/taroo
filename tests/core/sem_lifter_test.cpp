#include "taroo/sem/dump.hpp"
#include "taroo/sem/lifter.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

using namespace taroo;

namespace {

bool writes_register(const sem::FragmentRef &fragment, std::string_view name) {
    auto nodes = fragment.nodes();
    return std::any_of(nodes.begin(), nodes.end(), [&](sem::Node node) {
        return node.kind() == sem::NodeKind::WriteReg && node.reg().name() == name;
    });
}

bool writes_flag(const sem::FragmentRef &fragment) {
    auto nodes = fragment.nodes();
    return std::any_of(nodes.begin(), nodes.end(), [](sem::Node node) {
        return node.kind() == sem::NodeKind::WriteReg &&
               node.reg().role() == sem::RegisterRole::Flag;
    });
}

} // namespace

TEST(SemLifter, AbiCompatible) {
    EXPECT_TRUE(sem::abi_compatible());
    EXPECT_EQ(archsem_abi_version(), 4u);
    EXPECT_GE(archsem_abi_minor_version(), 12u);
}

TEST(SemLifter, NativeSymexMatchesConfiguration) {
    EXPECT_EQ(archsem_symex_available(), TAROO_EXPECT_ARCHSEM_SYMEX);
}

TEST(SemLifter, LiftsX64Add) {
    auto lifter = sem::Lifter::create(Arch::X86_64);
    ASSERT_TRUE(lifter) << lifter.error().message;

    constexpr std::array<std::uint8_t, 3> add_rax_rbx{0x48, 0x01, 0xd8};
    auto fragment = lifter->lift_instruction(add_rax_rbx, 0x1000);
    ASSERT_TRUE(fragment) << fragment.error().message;

    EXPECT_EQ(fragment->length(), 3u);
    EXPECT_EQ(fragment->address(), 0x1000u);
    EXPECT_TRUE(writes_register(*fragment, "rax"));
    EXPECT_TRUE(writes_flag(*fragment));
    EXPECT_FALSE(sem::dump(*fragment).empty());
}

TEST(SemLifter, LiftsArm64Adds) {
    auto lifter = sem::Lifter::create(Arch::AArch64);
    ASSERT_TRUE(lifter) << lifter.error().message;

    constexpr std::array<std::uint8_t, 4> adds_x0_x1_x2{0x20, 0x00, 0x02, 0xab};
    auto fragment = lifter->lift_instruction(adds_x0_x1_x2, 0x4000);
    ASSERT_TRUE(fragment) << fragment.error().message;

    EXPECT_EQ(fragment->length(), 4u);
    EXPECT_TRUE(writes_flag(*fragment));
}

TEST(SemLifter, RawAndOptimizedBothLift) {
    constexpr std::array<std::uint8_t, 3> xor_eax_eax{0x31, 0xc0, 0x90};
    for (bool optimize : {false, true}) {
        auto lifter = sem::Lifter::create(Arch::X86_64, {.optimize = optimize});
        ASSERT_TRUE(lifter);
        auto fragment = lifter->lift_instruction(xor_eax_eax, 0);
        ASSERT_TRUE(fragment) << fragment.error().message;
        EXPECT_EQ(fragment->length(), 2u);
    }
}

TEST(SemLifter, EmptyInputIsError) {
    auto lifter = sem::Lifter::create(Arch::X86_64);
    ASSERT_TRUE(lifter);
    auto fragment = lifter->lift_instruction({}, 0);
    ASSERT_FALSE(fragment);
    EXPECT_EQ(fragment.error().code, ErrorCode::InvalidArgument);
}

TEST(SemLifter, TruncatedInstructionIsError) {
    auto lifter = sem::Lifter::create(Arch::X86_64);
    ASSERT_TRUE(lifter);
    constexpr std::array<std::uint8_t, 1> rex_only{0x48};
    auto fragment = lifter->lift_instruction(rex_only, 0);
    ASSERT_FALSE(fragment);
    EXPECT_NE(fragment.error().code, ErrorCode::Internal) << fragment.error().message;
}

// taroo builds with RTTI off to match LLVM; archsem.hpp still throws. Make sure
// throwing and catching archsem::Error works in this configuration.
TEST(SemLifter, ArchsemExceptionsWorkWithoutRtti) {
    archsem::Lifter lifter(archsem::Arch::X86_64);
    constexpr std::array<std::uint8_t, 1> rex_only{0x48};
    bool caught = false;
    try {
        (void)lifter.lift(rex_only, 0);
    } catch (const archsem::Error &error) {
        caught = true;
        EXPECT_NE(error.status(), archsem::Status::Ok);
    }
    EXPECT_TRUE(caught);
}

// With executable_only, a read must fail unless *every* byte is executable,
// not just the first and last. Here `mov eax, 7` (b8 07 00 00 00) starts in an
// executable segment, crosses a read-only one, and ends in another executable
// segment, so archsem's 15-byte decode window has executable endpoints.
TEST(SemLifter, ExecutableOnlyRejectsSpansCrossingDataSegments) {
    auto bytes = std::make_shared<std::vector<std::uint8_t>>(
        std::initializer_list<std::uint8_t>{0xb8, 0x07, 0x00, 0x00, 0x00, 0xc3});
    std::span<const std::uint8_t> data(*bytes);
    image::ImageBuilder builder(image::Format::Raw, Arch::X86_64, "straddle");
    builder.keep_alive(bytes);
    builder.set_entry(0x1000);
    const auto code = image::Perm::Read | image::Perm::Execute;
    builder.add_segment({"text", 0x1000, 1, code, data.first(1)});
    builder.add_segment({"rodata", 0x1001, 3, image::Perm::Read, data.subspan(1, 3)});
    builder.add_segment({"text2", 0x1004, 16, code, data.subspan(4)});
    image::BinaryImage image = std::move(builder).build();

    auto lifter = sem::Lifter::create(Arch::X86_64);
    ASSERT_TRUE(lifter);

    sem::DiscoverOptions any_bytes;
    any_bytes.executable_only = false;
    auto anywhere = lifter->discover(image, 0x1000, any_bytes);
    ASSERT_TRUE(anywhere) << anywhere.error().message;
    EXPECT_TRUE(anywhere->complete());

    auto code_only = lifter->discover(image, 0x1000);
    EXPECT_TRUE(!code_only || !code_only->complete());
}

// Architectura v0.2.0 (C ABI 4.12): same-register zeroing idioms yield exact
// known-zero write facts and zero demanded read bits even on raw fragments.
TEST(SemLifter, BitFactsSameRegisterZeroing) {
    constexpr std::array<std::uint8_t, 2> xor_eax_eax{0x31, 0xc0};
    constexpr std::array<std::uint8_t, 4> pxor_xmm0_xmm0{0x66, 0x0f, 0xef, 0xc0};
    // Demanded input bits, ignoring reads of the registers in `except`.
    auto total_demanded = [](const sem::BitEffects &fx, std::initializer_list<std::string_view> except = {}) {
        std::uint64_t bits = 0;
        for (const archsem_register_read_demand &r : fx.reads())
            if (!r.reg.name || std::ranges::find(except, std::string_view(r.reg.name)) == except.end())
                bits += r.demanded_bit_count;
        return bits;
    };
    for (bool optimize : {false, true}) {
        auto lifter = sem::Lifter::create(Arch::X86_64, {.optimize = optimize});
        ASSERT_TRUE(lifter);

        auto x = lifter->lift_instruction(xor_eax_eax, 0x1000);
        ASSERT_TRUE(x) << x.error().message;
        auto fx = sem::bit_effects(*x, sem::BitDemand::drop_flags());
        ASSERT_TRUE(fx) << fx.error().message;
        EXPECT_EQ(total_demanded(*fx), 0u) << sem::dump_bit_effects(*fx);
        bool saw_zero_rax = false;
        for (const archsem_register_write_facts &w : fx->writes()) {
            if (w.reg.name && (std::string_view(w.reg.name) == "rax" || std::string_view(w.reg.name) == "eax")) {
                ASSERT_GE(w.limb_count, 1u);
                const std::uint64_t mask = w.reg.bits >= 64 ? ~0ull : ((1ull << w.reg.bits) - 1);
                EXPECT_EQ(w.known_zero[0] & mask, mask);
                EXPECT_EQ(w.known_one[0] & mask, 0ull);
                saw_zero_rax = true;
            }
        }
        EXPECT_TRUE(saw_zero_rax) << sem::dump_bit_effects(*fx);

        auto p = lifter->lift_instruction(pxor_xmm0_xmm0, 0x1002);
        ASSERT_TRUE(p) << p.error().message;
        auto fp = sem::bit_effects(*p);
        ASSERT_TRUE(fp) << fp.error().message;
        // No xmm0 bit is demanded; only the SSE-enable controls are (CR0.EM,
        // CR0.TS, CR4.OSFXSR; Architectura 0.3.0).
        EXPECT_EQ(total_demanded(*fp, {"cr0", "cr4"}), 0u) << sem::dump_bit_effects(*fp);
        EXPECT_FALSE(sem::dump_bit_effects(*fp).empty());
    }
}

TEST(SemLifter, Arm64BitFactsPreserveFullZRegisterDemand) {
    constexpr std::array<std::uint8_t, 4> fmov_d8_1_25{0x08, 0x90, 0x6e, 0x1e};
    for (bool optimize : {false, true}) {
        SCOPED_TRACE(optimize);
        auto lifter = sem::Lifter::create(Arch::AArch64, {.optimize = optimize});
        ASSERT_TRUE(lifter) << lifter.error().message;
        auto fragment = lifter->lift_instruction(fmov_d8_1_25, 0x1000);
        ASSERT_TRUE(fragment) << fragment.error().message;
        auto facts = sem::bit_effects(*fragment);
        ASSERT_TRUE(facts) << facts.error().message;
        auto writes = facts->writes();
        auto parent = std::ranges::find_if(writes, [](const auto &w) { return w.reg.bits == 2048; });
        ASSERT_NE(parent, writes.end()) << sem::dump_bit_effects(*facts);
        ASSERT_EQ(parent->limb_count, 32u);

        // FMOV D8 replaces the whole Q8, even when higher Z8 bits survive.
        auto q = std::ranges::find_if(writes, [&](const auto &w) {
            return w.reg.cid == parent->reg.cid && w.reg.bits == 128;
        });
        ASSERT_NE(q, writes.end()) << sem::dump_bit_effects(*facts);
        ASSERT_EQ(q->limb_count, 2u);
        EXPECT_EQ(q->known_zero[1], ~0ull);

        // The guest may preserve lanes above its vector length. Observe just
        // bit 2047 of Z8, beyond the old eight-limb analysis domain.
        std::vector<std::uint64_t> mask(parent->limb_count);
        mask.back() = 1ull << 63;
        sem::BitDemand demand;
        demand.set_register(parent->reg, mask);
        auto narrowed = sem::bit_effects(*fragment, demand);
        ASSERT_TRUE(narrowed) << narrowed.error().message;
        auto reads = narrowed->reads();
        auto old = std::ranges::find_if(reads, [](const auto &r) { return r.reg.bits == 2048; });
        ASSERT_NE(old, reads.end()) << sem::dump_bit_effects(*narrowed);
        ASSERT_EQ(old->limb_count, mask.size());
        EXPECT_EQ(old->demanded_bit_count, 1u);
        EXPECT_EQ(old->demanded[31], mask.back());
        EXPECT_TRUE(sem::dump_bit_effects(*narrowed).contains("demanded=0x8" + std::string(511, '0')));
    }
}

TEST(SemLifter, BitFactsAllOnesAndRepeatAnalysis) {
    auto lifter = sem::Lifter::create(Arch::X86_64);
    ASSERT_TRUE(lifter);

    // `or rcx, -1` unconditionally sets all 64 bits of rcx to 1.
    constexpr std::array<std::uint8_t, 4> or_rcx_neg1{0x48, 0x83, 0xc9, 0xff};
    auto frag = lifter->lift_instruction(or_rcx_neg1, 0x2000);
    ASSERT_TRUE(frag) << frag.error().message;
    auto analysis = sem::bit_analysis(*frag);
    ASSERT_TRUE(analysis) << analysis.error().message;
    auto fx = sem::bit_effects(*analysis, sem::BitDemand::drop_flags());
    ASSERT_TRUE(fx) << fx.error().message;
    bool saw_all_ones_rcx = false;
    for (const archsem_register_write_facts &w : fx->writes()) {
        if (w.reg.name && std::string_view(w.reg.name) == "rcx" && w.reg.bits == 64 && w.limb_count >= 1) {
            EXPECT_EQ(w.known_one[0], ~0ull);
            saw_all_ones_rcx = true;
        }
    }
    EXPECT_TRUE(saw_all_ones_rcx) << sem::dump_bit_effects(*fx);

    // `rep movsb`: reusable RepeatBitAnalysis via Lifter.
    constexpr std::array<std::uint8_t, 2> rep_movsb{0xf3, 0xa4};
    auto rep = lifter->repeat_bit_analysis(rep_movsb, 0x2010);
    ASSERT_TRUE(rep) << rep.error().message;
    auto rep_fx = sem::bit_effects(*rep, sem::BitDemand::drop_flags());
    ASSERT_TRUE(rep_fx) << rep_fx.error().message;
    EXPECT_FALSE(rep_fx->reads().empty());
    EXPECT_FALSE(rep_fx->writes().empty());
}

// Architectura v0.2.0 lowers AArch64 fixed-point SCVTF/UCVTF/FCVTZS/FCVTZU
// concretely (resolving valeria-org/architectura#16).
TEST(SemLifter, Arm64FixedPointConvertIsConcrete) {
    auto lifter = sem::Lifter::create(Arch::AArch64);
    ASSERT_TRUE(lifter);
    // ucvtf d0, w0, #3
    constexpr std::array<std::uint8_t, 4> ucvtf_d0_w0_3{0x00, 0xf4, 0x43, 0x1e};
    auto frag = lifter->lift_instruction(ucvtf_d0_w0_3, 0x4000);
    ASSERT_TRUE(frag) << frag.error().message;
    for (std::size_t i = 0; i < frag->nodes().size(); ++i) {
        if (auto intr = frag->intrinsic(i))
            EXPECT_NE(intr->name(), "aarch64.ucvtf.fixed") << sem::dump(*frag);
    }
}
