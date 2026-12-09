// AArch64 register table: every parent register taroo keeps in its lifted
// state, with the archsem identity a lifted access names it by and the rules
// for its sub-registers (Wn of Xn, B/H/S/D/Q of Zn, ...).
//
// cids mirror architectura/src/arm64/regmap.rs; banks and widths mirror
// architectura/src/arm64/manifest.rs, at the Architectura commit pinned by
// TAROO_ARCHSEM_TAG. The arch_test.cpp test AgreesWithArchsemEnumeration
// compares this table with the enumeration archsem itself exports.

#include "taroo/arch/register_file.hpp"

#include "tables.hpp"

#include <array>
#include <format>

namespace taroo::arch {

namespace {
constexpr std::uint8_t kBank = 1; // regmap::ARCH
constexpr std::uint32_t kSp = 31;
constexpr std::uint32_t kXzr = 32;
constexpr std::uint32_t kFlagBase = 0x80; // N, Z, C, V
constexpr std::uint32_t kVecBase = 0x100;
constexpr std::uint32_t kFpcr = 0x200;
constexpr std::uint32_t kFpsr = 0x201;
constexpr std::uint32_t kFpmr = 0x202;
constexpr std::uint32_t kPredBase = 0x300; // SVE P0..P15
constexpr std::uint32_t kFfr = 0x310;
constexpr std::uint32_t kZaRowBase = 0x400; // SME ZA, one register per row
constexpr std::uint32_t kZt0 = 0x500;
constexpr std::uint32_t kAmxXBase = 0x600; // Apple AMX X, Y, Z register banks
constexpr std::uint32_t kAmxYBase = 0x608;
constexpr std::uint32_t kAmxZBase = 0x620;

constexpr std::uint32_t kGxfBankBase = 0x6b0; // Apple GXF EL1 then EL2 banks
constexpr std::uint32_t kGxfStackBase = 0x6ba;

// Single System-role state registers (SME streaming state, PAC, Apple AMX,
// TINDEX, MTE random tag generation, the address-translation result and
// virtual SError controls, Apple GXF/APFLG/PRSV/AFP state, RCW masks).
struct StateRegister {
    const char *name;
    std::uint32_t cid;
    std::uint16_t bits;
};
constexpr std::array<StateRegister, 24> kStateRegisters{{
    {"par_el1", 0x2a0, 64},
    {"hcr_el2", 0x2b0, 64},
    {"vdisr_el2", 0x2b1, 64},
    {"vsesr_el2", 0x2b2, 64},
    {"streaming", 0x501, 1},
    {"za_enabled", 0x502, 1},
    {"pacm", 0x503, 1},
    {"amx_enabled", 0x660, 1},
    {"tindex", 0x670, 7},
    {"saved_tindex", 0x671, 7},
    {"tenter_return", 0x672, 64},
    {"rgsr_seed", 0x680, 16},
    {"rgsr_tag", 0x681, 4},
    {"gxf_current_g", 0x6a0, 1},
    {"gxf_pstate", 0x6a1, 64},
    {"apple_apflg_enabled", 0x6d0, 1},
    {"apple_apflg_flags", 0x6d1, 2},
    {"aspsr_el1", 0x6d2, 64},
    {"aspsr_el2", 0x6d3, 64},
    {"rcwmask_el1", 0x6d4, 128},
    {"rcwsmask_el1", 0x6d5, 128},
    {"apple_prsv_enabled", 0x6d6, 1},
    {"apple_afp_enabled", 0x6d7, 1},
    {"afpcr_el0", 0x6d8, 2},
}};

// Apple GXF guarded-mode banks: per level entry, SPSR, ASPSR, ESR and ELR,
// then the stack pointers a GXF stack-selection policy chooses between.
constexpr std::array<const char *, 5> kGxfBankFields{"entry", "spsr", "aspsr", "esr", "elr"};
constexpr std::array<const char *, 5> kGxfStacks{"gxf_sp_el0", "gxf_sp_el1", "gxf_sp_el1_guarded",
                                                 "gxf_sp_el2", "gxf_sp_el2_guarded"};
} // namespace

RegisterFile make_aarch64_register_file() {
    RegisterFile file(Arch::AArch64, kBank);
    using enum RegRole;

    // X0..X30 and SP; Wn is the low half of Xn (writes zero-extend).
    for (std::uint32_t i = 0; i < 31; ++i)
        file.add(std::format("x{}", i), Physical, i, 64, RegClass::Gpr, AliasRule::GprNested);
    file.add("sp", Physical, kSp, 64, RegClass::Gpr, AliasRule::GprNested);

    static constexpr std::array<const char *, 4> flags{"n", "z", "c", "v"};
    for (std::uint32_t i = 0; i < flags.size(); ++i)
        file.add(flags[i], Flag, kFlagBase + i, 1, RegClass::Flag, AliasRule::Exact);

    file.add("pc", ProgramCounter, 0, 64, RegClass::ProgramCounter, AliasRule::Exact);

    // Vn is the low 128-bit view of Zn. Architectura stores the maximum VL
    // (2048 bits); B/H/S/D/Q writes zero-extend through the whole register.
    for (std::uint32_t i = 0; i < 32; ++i)
        file.add(std::format("v{}", i), Physical, kVecBase + i, 2048, RegClass::Vector,
                 AliasRule::VectorZext);

    file.add("fpcr", System, kFpcr, 32, RegClass::FpControl, AliasRule::Exact);
    file.add("fpsr", System, kFpsr, 32, RegClass::FpControl, AliasRule::Exact);

    // SVE predicates and FFR, SME ZA/ZT0 and streaming state, Apple AMX,
    // FPMR, and the PAC/TINDEX/MTE state archsem's AArch64 manifest declares.
    auto bank = [&](const char *name, RegRole role, unsigned first, unsigned count,
                    std::uint16_t width, RegClass cls) {
        for (unsigned i = 0; i < count; ++i)
            file.add(std::format("{}{}", name, i), role, first + i, width, cls, AliasRule::Exact);
    };
    bank("p", Physical, kPredBase, 16, 256, RegClass::Mask);
    bank("za_row", System, kZaRowBase, 256, 2048, RegClass::Tile);
    bank("amx_x", System, kAmxXBase, 8, 512, RegClass::Tile);
    bank("amx_y", System, kAmxYBase, 8, 512, RegClass::Tile);
    bank("amx_z", System, kAmxZBase, 64, 512, RegClass::Tile);
    file.add("ffr", System, kFfr, 256, RegClass::Mask, AliasRule::Exact);
    file.add("zt0", System, kZt0, 512, RegClass::Tile, AliasRule::Exact);
    file.add("fpmr", System, kFpmr, 64, RegClass::FpControl, AliasRule::Exact);
    for (const StateRegister &reg : kStateRegisters)
        file.add(reg.name, System, reg.cid, reg.bits, RegClass::Control, AliasRule::Exact);
    for (std::uint32_t level = 0; level < 2; ++level)
        for (std::uint32_t i = 0; i < kGxfBankFields.size(); ++i)
            file.add(std::format("gxf_{}_el{}", kGxfBankFields[i], level + 1), System,
                     kGxfBankBase + level * kGxfBankFields.size() + i, 64, RegClass::Control,
                     AliasRule::Exact);
    for (std::uint32_t i = 0; i < kGxfStacks.size(); ++i)
        file.add(kGxfStacks[i], System, kGxfStackBase + i, 64, RegClass::Control, AliasRule::Exact);

    file.set_zero_register(RegKey{kBank, Physical, kXzr});
    file.finalize();
    return file;
}

} // namespace taroo::arch
