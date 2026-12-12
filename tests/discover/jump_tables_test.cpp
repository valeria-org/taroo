// Table-driven unit tests for jump-table resolution (`src/discover/jump_tables.cpp`).
//
// Two layers of coverage, both asserting the EXACT set of resolved targets:
//   1. Hand-crafted assembly patterns modeling GCC, Clang, and MSVC switch
//      lowering across x86-64 (ELF PIC, ELF non-PIC, PE/Win64 RVA) and AArch64
//      (ELF PIC): dense, sparse, signed-biased, byte-indexed, relative-offset,
//      halfword-indexed, and two-level byte-map + offset tables. Ground truth
//      is the exact set of exported case label addresses.
//   2. Real C switch functions compiled with Clang across
//      {x86_64-linux-gnu, x86_64-pc-windows-msvc, aarch64-linux-gnu} x {-O1, -O2, -O3}.
//      Ground truth for every resolved indirect jump site is obtained by
//      stepping the function on archsem::Machine over every switch input value
//      and recording the exact target PC reached at the jump site.

#include "taroo/arch/abi.hpp"
#include "taroo/arch/register_file.hpp"
#include "taroo/discover/jump_tables.hpp"
#include "taroo/discover/program.hpp"
#include "taroo/image/loader.hpp"
#include "taroo/sem/choice.hpp"
#include "taroo/sem/lifter.hpp"
#include "taroo/sem/registers.hpp"

#include <archsem.hpp>
#include <gtest/gtest.h>
#include <llvm/Support/Process.h>
#include <llvm/Support/Program.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace taroo;

namespace {

std::vector<std::string> split_lld_dirs() {
    std::vector<std::string> out;
    std::string_view raw = TAROO_LLD_DIRS;
    while (!raw.empty()) {
        const std::size_t sep = raw.find(';');
        const std::string_view item = sep == std::string_view::npos ? raw : raw.substr(0, sep);
        if (!item.empty()) out.emplace_back(item);
        if (sep == std::string_view::npos) break;
        raw.remove_prefix(sep + 1);
    }
    return out;
}

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        static std::atomic<std::uint64_t> counter{0};
        path = std::filesystem::temp_directory_path() /
               std::format("taroo_jt_test_{}_{}", static_cast<std::uint64_t>(llvm::sys::Process::getProcessId()),
                           counter.fetch_add(1));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

Result<image::BinaryImage> compile_source(std::string_view source, std::string_view filename,
                                          std::string_view triple, int opt_level,
                                          const std::vector<std::string> &extra_flags) {
    TempDir tmp;
    const std::filesystem::path src = tmp.path / std::string(filename);
    const std::filesystem::path out = tmp.path / (triple.find("windows") != std::string_view::npos ? "out.dll" : "out.bin");
    const std::filesystem::path err = tmp.path / "stderr.txt";

    {
        std::ofstream ofs(src, std::ios::binary);
        ofs << source;
    }

    std::vector<std::string> owned;
    owned.emplace_back(TAROO_CLANG_PATH);
    owned.push_back(std::format("--target={}", triple));
    if (opt_level >= 0) owned.push_back(std::format("-O{}", opt_level));
    owned.emplace_back("-nostdlib");
    owned.emplace_back("-fuse-ld=lld");
    for (const std::string &dir : split_lld_dirs()) owned.push_back("-B" + dir);
    for (const std::string &flag : extra_flags) owned.push_back(flag);
    owned.emplace_back("-o");
    owned.push_back(out.string());
    owned.push_back(src.string());

    std::vector<llvm::StringRef> argv;
    argv.reserve(owned.size());
    for (const std::string &s : owned) argv.push_back(s);

    std::string err_str = err.string();
    std::optional<llvm::StringRef> redirects[3] = {std::nullopt, std::nullopt, llvm::StringRef(err_str)};
    std::string exec_err;
    const int rc = llvm::sys::ExecuteAndWait(TAROO_CLANG_PATH, argv, std::nullopt, redirects, 0, 0, &exec_err);
    if (rc != 0) {
        std::ifstream ifs(err);
        std::ostringstream ss;
        if (ifs) ss << ifs.rdbuf();
        return make_error(ErrorCode::Internal, std::format("clang failed (rc={}): {} {}", rc, exec_err, ss.str()));
    }
    return image::load_file(out);
}

std::optional<std::uint64_t> symbol_or_export(const image::BinaryImage &img, std::string_view name) {
    for (const auto &sym : img.symbols())
        if (sym.name == name) return sym.address;
    for (const auto &exp : img.exports())
        if (exp.name == name) return exp.address;
    return std::nullopt;
}

std::string format_addrs(const std::set<std::uint64_t> &addrs) {
    std::string out = "{";
    bool first = true;
    for (std::uint64_t a : addrs) {
        if (!first) out += ", ";
        first = false;
        out += std::format("0x{:x}", a);
    }
    out += "}";
    return out;
}

// ─── Part 1: Hand-crafted GCC / Clang / MSVC assembly switch patterns ────────

struct AsmSwitchCase {
    const char *name;
    const char *triple;
    std::vector<std::string> flags;
    const char *entry_name;
    std::vector<const char *> expected_labels;
    const char *asm_source;
};

const std::vector<AsmSwitchCase> &asm_switch_cases() {
    static const std::vector<AsmSwitchCase> kCases = {
        // 1. x86-64 GCC/Clang PIC: dense 32-bit signed relative-offset table.
        {
            "x64_gcc_dense_rel32",
            "x86_64-linux-gnu",
            {"-fPIC", "-shared", "-Wl,-Bsymbolic"},
            "sw_entry",
            {"c0", "c1", "c2", "c3", "c4", "c5"},
            R"(
                .intel_syntax noprefix
                .text
                .globl sw_entry, c0, c1, c2, c3, c4, c5
                .type sw_entry, @function
            sw_entry:
                cmp     edi, 5
                ja      .Ldef
                mov     eax, edi
                lea     rdx, [rip + .Ltbl]
                movsxd  rcx, dword ptr [rdx + rax*4]
                add     rcx, rdx
                jmp     rcx
            c0: mov eax, 10; ret
            c1: mov eax, 20; ret
            c2: mov eax, 30; ret
            c3: mov eax, 40; ret
            c4: mov eax, 50; ret
            c5: mov eax, 60; ret
            .Ldef:
                mov eax, -1; ret
                .section .rodata
                .p2align 2
            .Ltbl:
                .long c0 - .Ltbl
                .long c1 - .Ltbl
                .long c2 - .Ltbl
                .long c3 - .Ltbl
                .long c4 - .Ltbl
                .long c5 - .Ltbl
            )",
        },
        // 2. x86-64 GCC non-PIC: 64-bit absolute jump table in ET_EXEC.
        {
            "x64_gcc_abs64_nopie",
            "x86_64-linux-gnu",
            {"-no-pie", "-Wl,-e,sw_entry"},
            "sw_entry",
            {"c0", "c1", "c2", "c3", "c4", "c5"},
            R"(
                .intel_syntax noprefix
                .text
                .globl sw_entry, c0, c1, c2, c3, c4, c5
            sw_entry:
                cmp     edi, 5
                ja      .Ldef
                mov     eax, edi
                jmp     qword ptr [rax*8 + .Ltbl]
            c0: mov eax, 11; ret
            c1: mov eax, 22; ret
            c2: mov eax, 33; ret
            c3: mov eax, 44; ret
            c4: mov eax, 55; ret
            c5: mov eax, 66; ret
            .Ldef:
                xor eax, eax; ret
                .section .rodata
                .p2align 3
            .Ltbl:
                .quad c0, c1, c2, c3, c4, c5
            )",
        },
        // 3. x86-64 Clang/GCC signed negative bias (-3..+3).
        {
            "x64_signed_bias_rel32",
            "x86_64-linux-gnu",
            {"-fPIC", "-shared", "-Wl,-Bsymbolic"},
            "sw_entry",
            {"cm3", "cm2", "cm1", "c0", "c1", "c2", "c3"},
            R"(
                .intel_syntax noprefix
                .text
                .globl sw_entry, cm3, cm2, cm1, c0, c1, c2, c3
                .type sw_entry, @function
            sw_entry:
                lea     eax, [rdi + 3]
                cmp     eax, 6
                ja      .Ldef
                lea     rdx, [rip + .Ltbl]
                movsxd  rcx, dword ptr [rdx + rax*4]
                add     rcx, rdx
                jmp     rcx
            cm3: mov eax, 100; ret
            cm2: mov eax, 101; ret
            cm1: mov eax, 102; ret
            c0:  mov eax, 103; ret
            c1:  mov eax, 104; ret
            c2:  mov eax, 105; ret
            c3:  mov eax, 106; ret
            .Ldef:
                mov eax, -1; ret
                .section .rodata
                .p2align 2
            .Ltbl:
                .long cm3 - .Ltbl, cm2 - .Ltbl, cm1 - .Ltbl, c0 - .Ltbl
                .long c1 - .Ltbl, c2 - .Ltbl, c3 - .Ltbl
            )",
        },
        // 4. x86-64 byte-indexed scaled offset table.
        {
            "x64_byte_indexed_scaled",
            "x86_64-linux-gnu",
            {"-fPIC", "-shared", "-Wl,-Bsymbolic"},
            "sw_entry",
            {"c0", "c1", "c2", "c3", "c4", "c5"},
            R"(
                .intel_syntax noprefix
                .text
                .globl sw_entry, c0, c1, c2, c3, c4, c5
                .type sw_entry, @function
            sw_entry:
                cmp     edi, 5
                ja      .Ldef
                mov     eax, edi
                lea     rdx, [rip + .Lbtbl]
                movzx   ecx, byte ptr [rdx + rax]
                shl     rcx, 2
                lea     rax, [rip + .Lbase]
                add     rax, rcx
                jmp     rax
                .p2align 2
            .Lbase:
            c0: mov eax, 1; ret
                .p2align 2
            c1: mov eax, 2; ret
                .p2align 2
            c2: mov eax, 3; ret
                .p2align 2
            c3: mov eax, 4; ret
                .p2align 2
            c4: mov eax, 5; ret
                .p2align 2
            c5: mov eax, 6; ret
            .Ldef:
                xor eax, eax; ret
                .section .rodata
            .Lbtbl:
                .byte (c0 - .Lbase) / 4
                .byte (c1 - .Lbase) / 4
                .byte (c2 - .Lbase) / 4
                .byte (c3 - .Lbase) / 4
                .byte (c4 - .Lbase) / 4
                .byte (c5 - .Lbase) / 4
            )",
        },
        // 5. x86-64 sparse switch with default-slot gaps.
        {
            "x64_sparse_with_default",
            "x86_64-linux-gnu",
            {"-fPIC", "-shared", "-Wl,-Bsymbolic"},
            "sw_entry",
            {"c0", "c2", "c5", "c7", "c10", "cdef"},
            R"(
                .intel_syntax noprefix
                .text
                .globl sw_entry, c0, c2, c5, c7, c10, cdef
                .type sw_entry, @function
            sw_entry:
                cmp     edi, 10
                ja      cdef
                mov     eax, edi
                lea     rdx, [rip + .Ltbl]
                movsxd  rcx, dword ptr [rdx + rax*4]
                add     rcx, rdx
                jmp     rcx
            c0:  mov eax, 1; ret
            c2:  mov eax, 2; ret
            c5:  mov eax, 5; ret
            c7:  mov eax, 7; ret
            c10: mov eax, 10; ret
            cdef:
                mov eax, -1; ret
                .section .rodata
                .p2align 2
            .Ltbl:
                .long c0 - .Ltbl, cdef - .Ltbl, c2 - .Ltbl, cdef - .Ltbl
                .long cdef - .Ltbl, c5 - .Ltbl, cdef - .Ltbl, c7 - .Ltbl
                .long cdef - .Ltbl, cdef - .Ltbl, c10 - .Ltbl
            )",
        },
        // 6. x86-64 two-level table (byte map -> 32-bit relative offset table).
        {
            "x64_two_level_byte_map",
            "x86_64-linux-gnu",
            {"-fPIC", "-shared", "-Wl,-Bsymbolic"},
            "sw_entry",
            {"c0", "c1", "c2", "c3"},
            R"(
                .intel_syntax noprefix
                .text
                .globl sw_entry, c0, c1, c2, c3
                .type sw_entry, @function
            sw_entry:
                cmp     edi, 15
                ja      .Ldef
                mov     eax, edi
                lea     rdx, [rip + .Lmap]
                movzx   eax, byte ptr [rdx + rax]
                lea     rdx, [rip + .Ltbl]
                movsxd  rcx, dword ptr [rdx + rax*4]
                add     rcx, rdx
                jmp     rcx
            c0: mov eax, 10; ret
            c1: mov eax, 20; ret
            c2: mov eax, 30; ret
            c3: mov eax, 40; ret
            .Ldef:
                xor eax, eax; ret
                .section .rodata
            .Lmap:
                .byte 0, 1, 0, 2, 3, 1, 2, 0, 3, 1, 0, 2, 3, 2, 1, 0
                .p2align 2
            .Ltbl:
                .long c0 - .Ltbl, c1 - .Ltbl, c2 - .Ltbl, c3 - .Ltbl
            )",
        },
        // 7. x86-64 MSVC-style PE RVA jump table off __ImageBase with 32-bit biased index.
        {
            "x64_msvc_rva_biased",
            "x86_64-pc-windows-msvc",
            {"-shared", "-Wl,-noentry", "-Wl,-export:sw_entry", "-Wl,-export:c0", "-Wl,-export:c1", "-Wl,-export:c2",
             "-Wl,-export:c3"},
            "sw_entry",
            {"c0", "c1", "c2", "c3"},
            R"(
                .intel_syntax noprefix
                .text
                .globl sw_entry, c0, c1, c2, c3
            sw_entry:
                lea     eax, [rcx - 2]
                cmp     eax, 3
                ja      .Ldef
                lea     rdx, [rip + __ImageBase]
                .att_syntax
                movl    .Ltbl@IMGREL(%rdx,%rax,4), %ecx
                .intel_syntax noprefix
                add     rcx, rdx
                jmp     rcx
            c0: mov eax, 10; ret
            c1: mov eax, 11; ret
            c2: mov eax, 12; ret
            c3: mov eax, 13; ret
            .Ldef:
                mov eax, -1; ret
                .section .rdata,"dr"
                .p2align 2
            .Ltbl:
                .rva c0, c1, c2, c3
            )",
        },
        // 8. x86-64 MSVC-style two-level byte-map + RVA table with disjunctive range guard.
        {
            "x64_msvc_two_level_rva",
            "x86_64-pc-windows-msvc",
            {"-shared", "-Wl,-noentry", "-Wl,-export:sw_entry", "-Wl,-export:ca", "-Wl,-export:cb", "-Wl,-export:cz"},
            "sw_entry",
            {"ca", "cb", "cz"},
            R"(
                .intel_syntax noprefix
                .text
                .globl sw_entry, ca, cb, cz
            sw_entry:
                movzx   eax, cx
                cmp     eax, 122
                je      .Ldisp
                lea     edx, [rax - 97]
                cmp     edx, 5
                jae     .Ldef
            .Ldisp:
                sub     eax, 97
                lea     rdx, [rip + __ImageBase]
                .att_syntax
                movzbl  .Lmap@IMGREL(%rdx,%rax), %eax
                movl    .Ltbl@IMGREL(%rdx,%rax,4), %ecx
                .intel_syntax noprefix
                add     rcx, rdx
                jmp     rcx
            ca: mov eax, 1; ret
            cb: mov eax, 2; ret
            cz: mov eax, 26; ret
            .Ldef:
                xor eax, eax; ret
                .section .rdata,"dr"
                .p2align 2
            .Ltbl:
                .rva ca, cb, cz
            .Lmap:
                .byte 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0
                .byte 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2
            )",
        },
        // 9. AArch64 Clang-style compact byte-indexed shifted offset table.
        {
            "a64_clang_byte_indexed",
            "aarch64-linux-gnu",
            {"-fPIC", "-shared", "-Wl,-Bsymbolic"},
            "sw_entry",
            {"c0", "c1", "c2", "c3", "c4", "c5"},
            R"(
                .text
                .globl sw_entry, c0, c1, c2, c3, c4, c5
                .type sw_entry, %function
                .p2align 2
            sw_entry:
                cmp     w0, #5
                b.hi    .Ldef
                mov     w0, w0
                adr     x8, .Lbtbl
                ldrb    w9, [x8, x0]
                adr     x10, .Lbase
                add     x10, x10, x9, lsl #2
                br      x10
            .Lbase:
            c0: mov w0, #10; ret
            c1: mov w0, #20; ret
            c2: mov w0, #30; ret
            c3: mov w0, #40; ret
            c4: mov w0, #50; ret
            c5: mov w0, #60; ret
            .Ldef:
                mov w0, #-1; ret
                .section .rodata
            .Lbtbl:
                .byte (c0 - .Lbase) / 4
                .byte (c1 - .Lbase) / 4
                .byte (c2 - .Lbase) / 4
                .byte (c3 - .Lbase) / 4
                .byte (c4 - .Lbase) / 4
                .byte (c5 - .Lbase) / 4
            )",
        },
        // 10. AArch64 GCC-style signed-biased 32-bit relative-offset table (-4..+1).
        {
            "a64_gcc_signed_rel32",
            "aarch64-linux-gnu",
            {"-fPIC", "-shared", "-Wl,-Bsymbolic"},
            "sw_entry",
            {"cm4", "cm3", "cm2", "cm1", "c0", "c1"},
            R"(
                .text
                .globl sw_entry, cm4, cm3, cm2, cm1, c0, c1
                .type sw_entry, %function
                .p2align 2
            sw_entry:
                add     w0, w0, #4
                cmp     w0, #5
                b.hi    .Ldef
                adr     x8, .Ltbl
                ldrsw   x9, [x8, w0, uxtw #2]
                add     x9, x8, x9
                br      x9
            cm4: mov w0, #1; ret
            cm3: mov w0, #2; ret
            cm2: mov w0, #3; ret
            cm1: mov w0, #4; ret
            c0:  mov w0, #5; ret
            c1:  mov w0, #6; ret
            .Ldef:
                mov w0, #0; ret
                .section .rodata
                .p2align 2
            .Ltbl:
                .word cm4 - .Ltbl
                .word cm3 - .Ltbl
                .word cm2 - .Ltbl
                .word cm1 - .Ltbl
                .word c0  - .Ltbl
                .word c1  - .Ltbl
            )",
        },
        // 11. AArch64 sparse 16-bit halfword shifted offset table with default slots.
        {
            "a64_sparse_halfword_rel16",
            "aarch64-linux-gnu",
            {"-fPIC", "-shared", "-Wl,-Bsymbolic"},
            "sw_entry",
            {"c0", "c2", "c4", "c7", "cdef"},
            R"(
                .text
                .globl sw_entry, c0, c2, c4, c7, cdef
                .type sw_entry, %function
                .p2align 2
            sw_entry:
                cmp     w0, #7
                b.hi    cdef
                mov     w0, w0
                adr     x8, .Lhtbl
                ldrh    w9, [x8, x0, lsl #1]
                adr     x10, .Lbase
                add     x10, x10, x9, lsl #2
                br      x10
            .Lbase:
            c0:   mov w0, #10; ret
            c2:   mov w0, #20; ret
            c4:   mov w0, #40; ret
            c7:   mov w0, #70; ret
            cdef: mov w0, #-1; ret
                .section .rodata
                .p2align 1
            .Lhtbl:
                .hword (c0 - .Lbase) / 4
                .hword (cdef - .Lbase) / 4
                .hword (c2 - .Lbase) / 4
                .hword (cdef - .Lbase) / 4
                .hword (c4 - .Lbase) / 4
                .hword (cdef - .Lbase) / 4
                .hword (cdef - .Lbase) / 4
                .hword (c7 - .Lbase) / 4
            )",
        },
        // 12. AArch64 two-level byte-map + 32-bit relative-offset table.
        {
            "a64_two_level_byte_map",
            "aarch64-linux-gnu",
            {"-fPIC", "-shared", "-Wl,-Bsymbolic"},
            "sw_entry",
            {"c0", "c1", "c2", "c3"},
            R"(
                .text
                .globl sw_entry, c0, c1, c2, c3
                .type sw_entry, %function
                .p2align 2
            sw_entry:
                cmp     w0, #15
                b.hi    .Ldef
                mov     w0, w0
                adr     x8, .Lmap
                ldrb    w9, [x8, x0]
                adr     x10, .Ltbl
                ldrsw   x11, [x10, x9, lsl #2]
                add     x11, x10, x11
                br      x11
            c0: mov w0, #11; ret
            c1: mov w0, #22; ret
            c2: mov w0, #33; ret
            c3: mov w0, #44; ret
            .Ldef:
                mov w0, #0; ret
                .section .rodata
            .Lmap:
                .byte 0, 1, 2, 3, 0, 1, 2, 3, 3, 2, 1, 0, 1, 0, 3, 2
                .p2align 2
            .Ltbl:
                .word c0 - .Ltbl
                .word c1 - .Ltbl
                .word c2 - .Ltbl
                .word c3 - .Ltbl
            )",
        },
        // 13. x86-64 parity guard (`(x & 1) == 0 && x <= 7`): regression for
        //     demanded_leaf_bits soundness — the 1-bit parity mask must NOT
        //     collapse the 3-bit switch index to {case 0}, and must filter the
        //     resolved targets to only the even cases {c0, c2, c4, c6}.
        {
            "x64_parity_guarded_even_cases",
            "x86_64-linux-gnu",
            {"-fPIC", "-shared", "-Wl,-Bsymbolic"},
            "sw_entry",
            {"c0", "c2", "c4", "c6"},
            R"(
                .intel_syntax noprefix
                .text
                .globl sw_entry, c0, c1, c2, c3, c4, c5, c6, c7
                .type sw_entry, @function
            sw_entry:
                test    edi, 1
                jnz     .Ldef
                cmp     edi, 7
                ja      .Ldef
                mov     eax, edi
                lea     rdx, [rip + .Ltbl]
                movsxd  rcx, dword ptr [rdx + rax*4]
                add     rcx, rdx
                jmp     rcx
            c0: mov eax, 0; ret
            c1: mov eax, 1; ret
            c2: mov eax, 2; ret
            c3: mov eax, 3; ret
            c4: mov eax, 4; ret
            c5: mov eax, 5; ret
            c6: mov eax, 6; ret
            c7: mov eax, 7; ret
            .Ldef:
                mov eax, -1; ret
                .section .rodata
                .p2align 2
            .Ltbl:
                .long c0 - .Ltbl, c1 - .Ltbl, c2 - .Ltbl, c3 - .Ltbl
                .long c4 - .Ltbl, c5 - .Ltbl, c6 - .Ltbl, c7 - .Ltbl
            )",
        },
    };
    return kCases;
}

class JumpTablesAsm : public ::testing::TestWithParam<std::size_t> {};

TEST_P(JumpTablesAsm, ResolvesExactTargets) {
    const AsmSwitchCase &tc = asm_switch_cases()[GetParam()];
    auto img = compile_source(tc.asm_source, "switch.s", tc.triple, /*opt_level=*/-1, tc.flags);
    ASSERT_TRUE(img) << tc.name << ": " << img.error().message;

    auto entry = symbol_or_export(*img, tc.entry_name);
    ASSERT_TRUE(entry) << tc.name << ": missing entry symbol " << tc.entry_name;

    std::set<std::uint64_t> expected;
    for (const char *label : tc.expected_labels) {
        auto addr = symbol_or_export(*img, label);
        ASSERT_TRUE(addr) << tc.name << ": missing expected label " << label;
        expected.insert(*addr);
    }

    auto program = discover::discover_program(*img);
    ASSERT_TRUE(program) << tc.name << ": " << program.error().message;
    const discover::FunctionInfo *info = program->function(*entry);
    ASSERT_NE(info, nullptr) << tc.name;
    ASSERT_TRUE(info->ok()) << tc.name << ": " << info->error;
    EXPECT_TRUE(info->unresolved_indirect_jumps.empty()) << tc.name;
    ASSERT_EQ(info->jump_tables.size(), 1u) << tc.name;

    const auto &[site, targets] = *info->jump_tables.begin();
    const std::set<std::uint64_t> actual(targets.begin(), targets.end());
    EXPECT_EQ(actual, expected) << tc.name << " at site 0x" << std::hex << site
                                << "\n  actual:   " << format_addrs(actual)
                                << "\n  expected: " << format_addrs(expected);
}

INSTANTIATE_TEST_SUITE_P(Patterns, JumpTablesAsm, ::testing::Range<std::size_t>(0, asm_switch_cases().size()),
                         [](const ::testing::TestParamInfo<std::size_t> &info) {
                             return std::string(asm_switch_cases()[info.param].name);
                         });

// ─── Part 2: Real Clang-compiled C switches across (arch, ABI, -O1..-O3) ────

constexpr const char *kCompiledSwitchesC = R"(
#include <stdint.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

// Distinct noinline helpers stop the optimizer from merging switch cases or
// turning the jump table into a constant-data lookup table.
__attribute__((noinline)) static uint64_t tag(volatile uint64_t *sink, uint64_t a, uint64_t b) {
    uint64_t v = (*sink * a) ^ b;
    *sink = v;
    return v;
}

// 1. Dense unsigned switch (0..9).
EXPORT uint64_t sw_dense(uint32_t x, volatile uint64_t *sink) {
    switch (x) {
    case 0: return tag(sink, 3, 0x101) + 1;
    case 1: return tag(sink, 5, 0x202) ^ 3;
    case 2: return tag(sink, 7, 0x303) - 5;
    case 3: return tag(sink, 11, 0x404) + 7;
    case 4: return tag(sink, 13, 0x505) ^ 11;
    case 5: return tag(sink, 17, 0x606) - 13;
    case 6: return tag(sink, 19, 0x707) + 17;
    case 7: return tag(sink, 23, 0x808) ^ 19;
    case 8: return tag(sink, 29, 0x909) - 23;
    case 9: return tag(sink, 31, 0xa0a) + 29;
    default: return *sink ^ 0xdead;
    }
}

// 2. Sparse switch with gaps defaulting to the default arm.
EXPORT uint64_t sw_sparse(uint32_t x, volatile uint64_t *sink) {
    switch (x) {
    case 0:  return tag(sink, 3, 0x11) + 10;
    case 1:  return tag(sink, 5, 0x22) ^ 20;
    case 3:  return tag(sink, 7, 0x33) - 30;
    case 4:  return tag(sink, 11, 0x44) + 40;
    case 7:  return tag(sink, 13, 0x55) ^ 50;
    case 8:  return tag(sink, 17, 0x66) - 60;
    case 11: return tag(sink, 19, 0x77) + 70;
    case 13: return tag(sink, 23, 0x88) ^ 80;
    case 15: return tag(sink, 29, 0x99) - 90;
    case 18: return tag(sink, 31, 0xaa) + 100;
    default: return tag(sink, 37, 0xbb) ^ 0xff;
    }
}

// 3. Signed switch spanning negative and positive indices (-6..+3).
EXPORT uint64_t sw_signed(int32_t x, volatile uint64_t *sink) {
    switch (x) {
    case -6: return tag(sink, 3, 1) + 1;
    case -5: return tag(sink, 5, 2) ^ 2;
    case -4: return tag(sink, 7, 3) - 3;
    case -3: return tag(sink, 11, 4) + 4;
    case -2: return tag(sink, 13, 5) ^ 5;
    case -1: return tag(sink, 17, 6) - 6;
    case 0:  return tag(sink, 19, 7) + 7;
    case 1:  return tag(sink, 23, 8) ^ 8;
    case 2:  return tag(sink, 29, 9) - 9;
    case 3:  return tag(sink, 31, 10) + 10;
    default: return *sink + 99;
    }
}

// 4. Byte-indexed switch (uint8_t input).
EXPORT uint64_t sw_byte_indexed(uint8_t x, volatile uint64_t *sink) {
    switch (x) {
    case 0:  return tag(sink, 3, 0x10) + 1;
    case 1:  return tag(sink, 5, 0x20) ^ 2;
    case 2:  return tag(sink, 7, 0x30) - 3;
    case 3:  return tag(sink, 11, 0x40) + 4;
    case 4:  return tag(sink, 13, 0x50) ^ 5;
    case 5:  return tag(sink, 17, 0x60) - 6;
    case 6:  return tag(sink, 19, 0x70) + 7;
    case 7:  return tag(sink, 23, 0x80) ^ 8;
    case 8:  return tag(sink, 29, 0x90) - 9;
    case 9:  return tag(sink, 31, 0xa0) + 10;
    case 10: return tag(sink, 37, 0xb0) ^ 11;
    case 11: return tag(sink, 41, 0xc0) - 12;
    default: return *sink ^ 0x5555;
    }
}

// 5. Large-body switch forcing wider relative offsets (beyond 8-bit AArch64 table range).
#define BIG_CASE(N, A, B)                                                              \
    case N: {                                                                          \
        uint64_t r = tag(sink, A, B);                                                  \
        r = tag(sink, r ^ (A + 1), B + 0x100);                                         \
        r = tag(sink, r + (A + 2), B + 0x200);                                         \
        r = tag(sink, r ^ (A + 3), B + 0x300);                                         \
        r = tag(sink, r + (A + 4), B + 0x400);                                         \
        return r + N;                                                                  \
    }

EXPORT uint64_t sw_large_offset(uint32_t x, volatile uint64_t *sink) {
    switch (x) {
    BIG_CASE(0, 3, 0x11)
    BIG_CASE(1, 5, 0x22)
    BIG_CASE(2, 7, 0x33)
    BIG_CASE(3, 11, 0x44)
    BIG_CASE(4, 13, 0x55)
    BIG_CASE(5, 17, 0x66)
    BIG_CASE(6, 19, 0x77)
    BIG_CASE(7, 23, 0x88)
    BIG_CASE(8, 29, 0x99)
    BIG_CASE(9, 31, 0xaa)
    default: return *sink ^ 0xbeef;
    }
}

// 6. Two-level switch: range check -> static byte map -> dense switch.
static const uint8_t kTwoLevelMap[24] = {
    0, 1, 2, 3, 4, 5, 6, 7,
    7, 6, 5, 4, 3, 2, 1, 0,
    2, 4, 6, 0, 1, 3, 5, 7,
};

EXPORT uint64_t sw_two_level(uint32_t x, volatile uint64_t *sink) {
    if (x >= 24) return *sink + 777;
    switch (kTwoLevelMap[x]) {
    case 0: return tag(sink, 3, 0x1001) + 1;
    case 1: return tag(sink, 5, 0x2002) ^ 2;
    case 2: return tag(sink, 7, 0x3003) - 3;
    case 3: return tag(sink, 11, 0x4004) + 4;
    case 4: return tag(sink, 13, 0x5005) ^ 5;
    case 5: return tag(sink, 17, 0x6006) - 6;
    case 6: return tag(sink, 19, 0x7007) + 7;
    case 7: return tag(sink, 23, 0x8008) ^ 8;
    default: return 0;
    }
}
)";

// Executes `entry(arg0, sink_ptr)` in archsem::Machine and returns the exact
// target PC jumped to when execution reaches `site` (nullopt if `site` is not
// reached for this input, e.g., when a range check branches to `default`).
std::optional<std::uint64_t> observe_jump_target(const archsem::Machine &base, archsem::Lifter &lifter, Arch arch,
                                                 bool is_win64, const arch::RegisterFile &rf,
                                                 const std::vector<std::optional<archsem::Register>> &theirs,
                                                 std::uint64_t entry, std::uint64_t site, std::uint64_t arg0) {
    constexpr std::uint64_t kStackTop = 0x7fff'0000ull;
    constexpr std::uint64_t kSentinel = 0x0000'0000'feed'0000ull;
    constexpr std::uint64_t kSinkAddr = 0x1000'0000ull;

    archsem::Machine m = base.clone();
    auto set_reg = [&](std::uint32_t idx, std::uint64_t val) {
        if (!theirs[idx]) return;
        std::vector<std::uint64_t> limbs((rf.at(idx).bits + 63) / 64, 0);
        limbs[0] = val;
        m.set(*theirs[idx], limbs);
    };
    auto write_u64 = [&](std::uint64_t addr, std::uint64_t val) {
        std::uint8_t b[8];
        for (unsigned i = 0; i < 8; ++i) b[i] = static_cast<std::uint8_t>(val >> (8 * i));
        m.write(addr, b, 8);
    };

    const std::uint64_t sp = arch::abi_entry_sp(arch, kStackTop);
    set_reg(rf.stack_pointer(), sp);
    if (arch == Arch::X86_64) {
        write_u64(sp, kSentinel);
        const auto cc = is_win64 ? arch::CallingConv::Win64 : arch::CallingConv::SysV64;
        const auto &params = arch::Abi::get(cc).int_args;
        set_reg(params[0], arg0);
        set_reg(params[1], kSinkAddr);
    } else {
        if (auto lr = rf.link_register()) set_reg(*lr, kSentinel);
        const auto &params = arch::Abi::get(arch::CallingConv::Aapcs64).int_args;
        set_reg(params[0], arg0);
        set_reg(params[1], kSinkAddr);
    }
    write_u64(kSinkAddr, 0x12345678ull);
    m.set_pc(entry);

    const archsem::ExecutionResult res = m.run(lifter, 2000, {site, kSentinel});
    if (res.exit != archsem::Exit::Breakpoint || m.pc() != site) return std::nullopt;
    // Step the indirect jump itself by exactly 1 instruction to observe its target PC.
    (void)m.run(lifter, 1, {});
    return m.pc();
}

struct CompiledMatrixCase {
    const char *label;
    const char *triple;
    int opt_level;
    bool is_win64;
    std::vector<std::string> flags;
};

const std::vector<CompiledMatrixCase> &compiled_matrix_cases() {
    static const std::vector<CompiledMatrixCase> kCases = {
        {"x64_sysv_O1", "x86_64-linux-gnu", 1, false, {"-fPIC", "-shared", "-Wl,-Bsymbolic"}},
        {"x64_sysv_O2", "x86_64-linux-gnu", 2, false, {"-fPIC", "-shared", "-Wl,-Bsymbolic"}},
        {"x64_sysv_O3", "x86_64-linux-gnu", 3, false, {"-fPIC", "-shared", "-Wl,-Bsymbolic"}},
        {"x64_win64_O1", "x86_64-pc-windows-msvc", 1, true, {"-shared", "-Wl,-noentry"}},
        {"x64_win64_O2", "x86_64-pc-windows-msvc", 2, true, {"-shared", "-Wl,-noentry"}},
        {"x64_win64_O3", "x86_64-pc-windows-msvc", 3, true, {"-shared", "-Wl,-noentry"}},
        {"a64_sysv_O1", "aarch64-linux-gnu", 1, false, {"-fPIC", "-shared", "-Wl,-Bsymbolic"}},
        {"a64_sysv_O2", "aarch64-linux-gnu", 2, false, {"-fPIC", "-shared", "-Wl,-Bsymbolic"}},
        {"a64_sysv_O3", "aarch64-linux-gnu", 3, false, {"-fPIC", "-shared", "-Wl,-Bsymbolic"}},
    };
    return kCases;
}

class JumpTablesCompiled : public ::testing::TestWithParam<std::size_t> {};

TEST_P(JumpTablesCompiled, ExactTargetsMatchReferenceExecution) {
    const CompiledMatrixCase &cfg = compiled_matrix_cases()[GetParam()];
    auto img = compile_source(kCompiledSwitchesC, "switches.c", cfg.triple, cfg.opt_level, cfg.flags);
    ASSERT_TRUE(img) << cfg.label << ": " << img.error().message;

    auto program = discover::discover_program(*img);
    ASSERT_TRUE(program) << cfg.label << ": " << program.error().message;

    // Set up reference archsem::Machine once for this binary.
    const Arch arch = img->arch();
    const arch::RegisterFile &rf = arch::RegisterFile::get(arch);
    archsem::Lifter lifter(sem::to_archsem(arch), sem::archsem_lifter_options(arch));
    archsem::MachineOptions mopts;
    mopts.zero_registers = true;
    mopts.zero_memory = true;
    archsem::Machine base(sem::to_archsem(arch), mopts);
    archsem::RegisterFile sem_rf(sem::to_archsem(arch));
    std::vector<std::optional<archsem::Register>> theirs(rf.registers().size(), std::nullopt);
    for (archsem::RegisterInfo info : sem_rf.parents()) {
        if (info.is_zero_register()) continue;
        if (auto idx = rf.index_of(sem::key_of(info.reg()))) theirs[*idx] = info.reg();
    }
    for (const arch::EnvironmentValue &env : arch::user_mode_environment(arch)) {
        const auto index = rf.find(env.reg);
        ASSERT_TRUE(index && theirs[*index]) << env.reg;
        base.set(*theirs[*index], {env.value});
    }
    for (const image::Segment &seg : img->segments())
        if (!seg.data.empty()) base.write(seg.address, seg.data.data(), seg.data.size());
    for (const auto &[slot, val] : img->pointers()) {
        std::uint8_t b[8];
        for (unsigned i = 0; i < 8; ++i) b[i] = static_cast<std::uint8_t>(val >> (8 * i));
        base.write(slot, b, 8);
    }
    base.set_floating_point(archsem::host_floating_point());
    base.set_choice([](const archsem_choice_request &req) { return std::optional(sem::canonical_choice(req)); });

    struct SwitchSpec {
        const char *name;
        std::vector<std::uint64_t> inputs;
    };
    const std::vector<SwitchSpec> specs = {
        {"sw_dense", {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 99}},
        {"sw_sparse", {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 100}},
        {"sw_signed",
         {static_cast<std::uint32_t>(-7), static_cast<std::uint32_t>(-6), static_cast<std::uint32_t>(-5),
          static_cast<std::uint32_t>(-4), static_cast<std::uint32_t>(-3), static_cast<std::uint32_t>(-2),
          static_cast<std::uint32_t>(-1), 0, 1, 2, 3, 4}},
        {"sw_byte_indexed", {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 255}},
        {"sw_large_offset", {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}},
        {"sw_two_level",
         {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 99}},
    };

    std::size_t tables_verified = 0;
    for (const SwitchSpec &spec : specs) {
        auto entry = symbol_or_export(*img, spec.name);
        ASSERT_TRUE(entry) << cfg.label << ": missing " << spec.name;
        const discover::FunctionInfo *info = program->function(*entry);
        ASSERT_NE(info, nullptr) << cfg.label << "/" << spec.name;
        ASSERT_TRUE(info->ok()) << cfg.label << "/" << spec.name << ": " << info->error;
        EXPECT_TRUE(info->unresolved_indirect_jumps.empty())
            << cfg.label << "/" << spec.name << " has " << info->unresolved_indirect_jumps.size()
            << " unresolved indirect jump(s)";

        for (const auto &[site, resolved] : info->jump_tables) {
            std::set<std::uint64_t> observed;
            for (std::uint64_t input : spec.inputs) {
                if (auto target =
                        observe_jump_target(base, lifter, arch, cfg.is_win64, rf, theirs, *entry, site, input))
                    observed.insert(*target);
            }
            const std::set<std::uint64_t> actual(resolved.begin(), resolved.end());
            EXPECT_EQ(actual, observed) << cfg.label << "/" << spec.name << " at site 0x" << std::hex << site
                                        << "\n  resolved: " << format_addrs(actual)
                                        << "\n  observed: " << format_addrs(observed);
            ++tables_verified;
        }
    }
    // Every (arch, opt) configuration must emit and verify real jump tables
    // (not vacuously lower every switch into compare trees).
    EXPECT_GE(tables_verified, 4u) << cfg.label;
}

INSTANTIATE_TEST_SUITE_P(Matrix, JumpTablesCompiled,
                         ::testing::Range<std::size_t>(0, compiled_matrix_cases().size()),
                         [](const ::testing::TestParamInfo<std::size_t> &info) {
                             return std::string(compiled_matrix_cases()[info.param].label);
                         });

} // namespace
