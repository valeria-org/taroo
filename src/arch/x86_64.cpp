// x86-64 register table: every parent register taroo keeps in its lifted
// state, with the archsem identity a lifted access names it by and the rules
// for its sub-registers (EAX/AX/AL/AH of RAX, XMM/YMM of ZMM, ...).
//
// cids mirror architectura/src/x86/regmap.rs; banks and widths mirror
// architectura/src/x86/manifest.rs (BANKS), at the Architectura commit pinned
// by TAROO_ARCHSEM_TAG. The arch_test.cpp test AgreesWithArchsemEnumeration
// compares this table with the enumeration archsem itself exports.

#include "taroo/arch/register_file.hpp"

#include "tables.hpp"

#include <array>
#include <format>

namespace taroo::arch {

namespace {
constexpr std::uint8_t kBank = 0; // regmap::ARCH

constexpr std::uint32_t kVecBase = 0x100;
constexpr std::uint32_t kStBase = 0x80;
constexpr std::uint32_t kFpcw = 0x88;
constexpr std::uint32_t kFpsw = 0x89;
constexpr std::uint32_t kX87Top = 0x8A;
constexpr std::uint32_t kFptw = 0x8B;
constexpr std::uint32_t kMaskBase = 0x90;
constexpr std::uint32_t kTileBase = 0x98;
constexpr std::uint32_t kMmxBase = 0xA0;
constexpr std::uint32_t kMxcsr = 0x200;
constexpr std::uint32_t kRflagsControl = 0x201;
constexpr std::uint32_t kCrBase = 0x210;
constexpr std::uint32_t kDrBase = 0x220;
constexpr std::uint32_t kSegBase = 0x230;
constexpr std::uint32_t kFsBase = 0x240;
constexpr std::uint32_t kSsp = 0x243;
constexpr std::uint32_t kShstkEnabled = 0x244;
constexpr std::uint32_t kLdtr = 0x245;
constexpr std::uint32_t kTr = 0x246;
constexpr std::uint32_t kMxcsrMask = 0x247;
constexpr std::uint32_t kFpuIp = 0x248; // FPU_IP, FPU_DP
constexpr std::uint32_t kFpuOp = 0x24a;
constexpr std::uint32_t kFpuCs = 0x24b; // FPU_CS, FPU_DS
constexpr std::uint32_t kFpuPointerBits = 0x24d;
constexpr std::uint32_t kFpuRestoreSse = 0x24f;
constexpr std::uint32_t kNmiBlocked = 0x250;
constexpr std::uint32_t kFpuPointerKnownBits = 0x251;
constexpr std::uint32_t kSegCacheBase = 0x260;
constexpr std::uint32_t kSegLimitBase = 0x268;
constexpr std::uint32_t kSegAttrBase = 0x270;
constexpr std::uint32_t kGdtrBase = 0x278; // GDTR base/limit, IDTR base/limit
constexpr std::uint32_t kLdtrBase = 0x27c; // LDTR and TR base/limit/attributes
constexpr std::uint32_t kA20m = 0x282;     // A20M, EFER_LMA
constexpr std::uint32_t kAceControl = 0x290; // then ACE_KEY_BASE..+16
constexpr std::uint32_t kCyrixSmhr = 0x2a1;
constexpr std::uint32_t kUif = 0x2c0;
constexpr std::uint32_t kApxGprBase = 16; // APX r16..r31
constexpr std::uint32_t kBndBase = 0x2d0;  // MPX BND0..BND3

// Single System-role state registers: MPX status/configuration, PKRU, CET and
// FRED MSRs, interrupt shadows, XCR0, XFD, and the AMX tile configuration.
struct StateRegister {
    const char *name;
    std::uint32_t cid;
    std::uint16_t bits;
};
constexpr std::array<StateRegister, 30> kStateRegisters{{
    {"bndstatus", 0x2d4, 64},
    {"mpx_enabled", 0x2d5, 1},
    {"bnd_in_use", 0x2d6, 1},
    {"bndcfgu", 0x2d7, 64},
    {"bndcfgs", 0x2d8, 64},
    {"mpx_mawau", 0x2d9, 5},
    {"mpx_xcr0_enabled", 0x2da, 1},
    {"pkru", 0x2dc, 32},
    {"ia32_u_cet", 0x2dd, 64},
    {"ia32_s_cet", 0x2de, 64},
    {"ia32_pl0_ssp", 0x2df, 64},
    {"ia32_pl1_ssp", 0x2e0, 64},
    {"ia32_pl2_ssp", 0x2e1, 64},
    {"ia32_pl3_ssp", 0x2e2, 64},
    {"max_linear_address_bits", 0x2e3, 8},
    {"ia32_interrupt_ssp_table_addr", 0x2e4, 64},
    {"ia32_fred_config", 0x2e6, 64},
    {"ia32_fred_stklvls", 0x2e7, 64},
    {"ia32_fred_rsp0", 0x2e8, 64},
    {"ia32_fred_rsp1", 0x2e9, 64},
    {"ia32_fred_rsp2", 0x2ea, 64},
    {"ia32_fred_rsp3", 0x2eb, 64},
    {"ia32_fred_ssp1", 0x2ec, 64},
    {"ia32_fred_ssp2", 0x2ed, 64},
    {"ia32_fred_ssp3", 0x2ee, 64},
    {"sti_blocked", 0x2ef, 1},
    {"single_step_pending", 0x2f0, 1},
    {"xcr0", 0x2f1, 64},
    {"ia32_xfd", 0x2f2, 64},
    {"ia32_xfd_err", 0x2f3, 64},
}};

// ES, CS, SS, DS, FS, GS: the order of the segment-register cids.
constexpr std::array<const char *, 6> kSegments{"es", "cs", "ss", "ds", "fs", "gs"};
// Only ES/CS/SS/DS have a hidden-cache base register; the FS/GS bases are
// fs_base/gs_base.
constexpr std::size_t kSegmentsWithCacheBase = 4;
} // namespace

RegisterFile make_x86_64_register_file() {
    RegisterFile file(Arch::X86_64, kBank);
    using enum RegRole;

    static constexpr std::array<const char *, 16> gprs{
        "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
        "r8",  "r9",  "r10", "r11", "r12", "r13", "r14", "r15"};
    for (std::uint32_t i = 0; i < gprs.size(); ++i)
        file.add(gprs[i], Physical, i, 64, RegClass::Gpr, AliasRule::GprNested);

    // Flags are separate 1-bit registers (cid 1..7, Flag role).
    static constexpr std::array<const char *, 7> flags{"cf", "pf", "af", "zf", "sf", "of", "df"};
    for (std::uint32_t i = 0; i < flags.size(); ++i)
        file.add(flags[i], Flag, i + 1, 1, RegClass::Flag, AliasRule::Exact);

    // Not an archsem register (control flow is explicit); taroo's own slot.
    file.add("rip", ProgramCounter, 0, 64, RegClass::ProgramCounter, AliasRule::Exact);

    for (std::uint32_t i = 0; i < 32; ++i)
        file.add(std::format("zmm{}", i), Physical, kVecBase + i, 512, RegClass::Vector,
                 AliasRule::VectorMerge);
    for (std::uint32_t i = 0; i < 8; ++i)
        file.add(std::format("k{}", i), Physical, kMaskBase + i, 64, RegClass::Mask,
                 AliasRule::Slices);

    // x87. archsem declares no bank for these (each exact descriptor is an
    // independent variable there); taroo models the architectural aliasing
    // of the status/control words (e.g. C0..C3 are FPSW bits).
    // An MMX operation reaches st<i> as its low 64 bits (the mantissa), so
    // these take in-range slices, not only full-width accesses. archsem's
    // own MMX paths read the 80-bit register and truncate (the manifest
    // declares no x87 bank, so a narrower descriptor would be a separate
    // variable in its reference machine), but the aliasing is real.
    for (std::uint32_t i = 0; i < 8; ++i)
        file.add(std::format("st{}", i), Physical, kStBase + i, 80, RegClass::X87,
                 AliasRule::Slices);
    file.add("fpcw", Physical, kFpcw, 16, RegClass::X87Control, AliasRule::Slices);
    file.add("fpsw", Physical, kFpsw, 16, RegClass::X87Control, AliasRule::Slices);
    // TOP is FSW's 3-bit field. archsem's authored x87 programs access it as a
    // byte, its native providers (EMMS, MMX, FXSAVE/FXRSTOR, checked x87) at
    // 3 bits; its "x87-top" bank makes the 3-bit form a merging low slice.
    file.add("fptop", Physical, kX87Top, 8, RegClass::X87Control, AliasRule::Slices);
    file.add("fptw", Physical, kFptw, 16, RegClass::X87Control, AliasRule::Slices);

    // MMX. Architecturally MM0..7 alias the ST0..7 mantissas, and archsem's
    // native MMX integer paths go to the physical x87 state (st<i> above).
    // The MMX/SSE bridge moves (MOVQ2DQ, MOVDQ2Q) still read and write
    // archsem's separate MMX registers, which it keeps enumerating, so these
    // stay: dropping them would leave those operands unmapped. They are
    // classed X87 because they belong to the x87/MMX register state.
    for (std::uint32_t i = 0; i < 8; ++i)
        file.add(std::format("mm{}", i), Physical, kMmxBase + i, 64, RegClass::X87,
                 AliasRule::Exact);

    for (std::uint32_t i = 0; i < 8; ++i)
        file.add(std::format("tmm{}", i), Physical, kTileBase + i, 8192, RegClass::Tile,
                 AliasRule::Exact);

    file.add("mxcsr", System, kMxcsr, 32, RegClass::FpControl, AliasRule::Exact);
    file.add("rflags_control", System, kRflagsControl, 64, RegClass::Other, AliasRule::Exact);
    for (std::uint32_t i = 0; i < 16; ++i)
        file.add(std::format("cr{}", i), System, kCrBase + i, 64, RegClass::Control,
                 AliasRule::GprNested);
    for (std::uint32_t i = 0; i < 16; ++i)
        file.add(std::format("dr{}", i), System, kDrBase + i, 64, RegClass::Debug,
                 AliasRule::GprNested);
    for (std::uint32_t i = 0; i < kSegments.size(); ++i)
        file.add(kSegments[i], System, kSegBase + i, 16, RegClass::Segment, AliasRule::Exact);
    static constexpr std::array<const char *, 3> bases{"fs_base", "gs_base", "kernel_gs_base"};
    for (std::uint32_t i = 0; i < bases.size(); ++i)
        file.add(bases[i], System, kFsBase + i, 64, RegClass::SegmentBase, AliasRule::Exact);
    file.add("ssp", System, kSsp, 64, RegClass::Other, AliasRule::Exact);
    file.add("shstk_enabled", System, kShstkEnabled, 1, RegClass::Other, AliasRule::Exact);
    file.add("ldtr", System, kLdtr, 16, RegClass::Segment, AliasRule::Exact);
    file.add("tr", System, kTr, 16, RegClass::Segment, AliasRule::Exact);

    // x87 last-instruction state, written by every x87 instruction.
    file.add("mxcsr_mask", System, kMxcsrMask, 32, RegClass::FpControl, AliasRule::Exact);
    file.add("fpu_ip", System, kFpuIp, 64, RegClass::X87Control, AliasRule::Exact);
    file.add("fpu_dp", System, kFpuIp + 1, 64, RegClass::X87Control, AliasRule::Exact);
    file.add("fpu_op", System, kFpuOp, 16, RegClass::X87Control, AliasRule::Exact);
    file.add("fpu_cs", System, kFpuCs, 16, RegClass::X87Control, AliasRule::Exact);
    file.add("fpu_ds", System, kFpuCs + 1, 16, RegClass::X87Control, AliasRule::Exact);
    file.add("fpu_pointer_bits", System, kFpuPointerBits, 8, RegClass::X87Control, AliasRule::Exact);
    file.add("fpu_restore_sse", System, kFpuRestoreSse, 1, RegClass::X87Control, AliasRule::Exact);
    file.add("fpu_pointer_known_bits", System, kFpuPointerKnownBits, 8, RegClass::X87Control,
             AliasRule::Exact);
    file.add("nmi_blocked", System, kNmiBlocked, 1, RegClass::Other, AliasRule::Exact);

    // Hidden segment descriptor caches (architectural segmentation only).
    for (std::uint32_t i = 0; i < kSegmentsWithCacheBase; ++i)
        file.add(std::format("{}_cache_base", kSegments[i]), System, kSegCacheBase + i, 32,
                 RegClass::SegmentBase, AliasRule::Exact);
    for (std::uint32_t i = 0; i < kSegments.size(); ++i) {
        file.add(std::format("{}_cache_limit", kSegments[i]), System, kSegLimitBase + i, 32,
                 RegClass::Segment, AliasRule::Exact);
        file.add(std::format("{}_cache_attr", kSegments[i]), System, kSegAttrBase + i, 32,
                 RegClass::Segment, AliasRule::Exact);
    }
    // archsem accesses these at two widths with no declared aliasing. As for
    // CRn/DRn, the narrower form is a low slice of one register; its writes
    // come from modes where the upper bits do not exist, so they zero-extend.
    static constexpr std::array<const char *, 4> tables{"gdtr_base", "gdtr_limit", "idtr_base",
                                                        "idtr_limit"};
    for (std::uint32_t i = 0; i < tables.size(); ++i)
        file.add(tables[i], System, kGdtrBase + i, 64, RegClass::Segment,
                 AliasRule::ZeroExtendSlices);
    static constexpr std::array<const char *, 6> system_segments{
        "ldtr_base", "ldtr_limit", "ldtr_attr", "tr_base", "tr_limit", "tr_attr"};
    for (std::uint32_t i = 0; i < system_segments.size(); ++i)
        file.add(system_segments[i], System, kLdtrBase + i, 64, RegClass::Segment,
                 AliasRule::ZeroExtendSlices);
    file.add("a20m", System, kA20m, 1, RegClass::Other, AliasRule::Exact);
    file.add("efer_lma", System, kA20m + 1, 1, RegClass::Other, AliasRule::Exact);

    // VIA PadLock ACE control word and key schedule, Cyrix SMHR, UIF.
    file.add("ace_control", System, kAceControl, 128, RegClass::Other, AliasRule::Exact);
    for (std::uint32_t i = 0; i < 16; ++i)
        file.add(std::format("ace_key{}", i), System, kAceControl + 1 + i, 128, RegClass::Other,
                 AliasRule::Exact);
    file.add("cyrix_smhr", System, kCyrixSmhr, 32, RegClass::Other, AliasRule::Exact);
    file.add("uif", System, kUif, 1, RegClass::Other, AliasRule::Exact);

    // Intel APX r16..r31 (REX2 / extended EVEX). Appended so the state layout
    // of the registers above keeps its offsets.
    for (std::uint32_t i = 0; i < 16; ++i)
        file.add(std::format("r{}", 16 + i), Physical, kApxGprBase + i, 64, RegClass::Gpr,
                 AliasRule::GprNested);
    // MPX bounds registers: a lower and a complemented upper qword each.
    for (std::uint32_t i = 0; i < 4; ++i)
        file.add(std::format("bnd{}", i), System, kBndBase + i, 128, RegClass::Other, AliasRule::Exact);
    for (const StateRegister &reg : kStateRegisters)
        file.add(reg.name, System, reg.cid, reg.bits, RegClass::Other, AliasRule::Exact);
    file.add("tilecfg", System, 0x2f4, 512, RegClass::Tile, AliasRule::Exact);

    file.finalize();
    return file;
}

} // namespace taroo::arch
