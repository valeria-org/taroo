#pragma once

// Single source of truth for calling-convention (ABI) register roles and
// stack-boundary layout across Win64, System V AMD64, and AAPCS64.
//
// Keeps ABI tables in taroo::arch (zero LLVM / image dependencies) so lift,
// analysis, devirt, and testing all consult one authoritative definition.

#include "taroo/arch/register_file.hpp"
#include "taroo/core/arch.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace taroo::arch {

// The calling conventions taroo models (Microsoft x64, System V AMD64,
// AArch64 procedure call standard).
enum class CallingConv { Win64, SysV64, Aapcs64 };

std::string_view to_string(CallingConv cc) noexcept;

constexpr Arch arch_of(CallingConv cc) noexcept {
    return cc == CallingConv::Aapcs64 ? Arch::AArch64 : Arch::X86_64;
}

// Stack layout at a call boundary, relative to the callee's entry SP:
//   - x86-64 pushes an 8-byte return address; AArch64 keeps it in x30 (0).
//   - Win64 reserves 32 bytes of home space above the return address.
//   - Stack arguments begin at first_stack_param_offset (Win64 0x28, SysV 8, AAPCS64 0).
constexpr std::int64_t return_address_bytes(Arch arch) noexcept {
    return arch == Arch::X86_64 ? 8 : 0;
}
constexpr std::int64_t return_address_bytes(CallingConv cc) noexcept {
    return return_address_bytes(arch_of(cc));
}
constexpr std::int64_t home_space_bytes(CallingConv cc) noexcept {
    return cc == CallingConv::Win64 ? 32 : 0;
}
constexpr std::int64_t first_stack_param_offset(CallingConv cc) noexcept {
    return return_address_bytes(cc) + home_space_bytes(cc);
}
constexpr std::uint64_t stack_alignment(CallingConv) noexcept { return 16; }

// A control or status register's value in a user thread of a 64-bit OS.
struct EnvironmentValue {
    std::string_view reg; // RegisterFile name
    std::uint64_t value;
};

// What a 64-bit OS sets up for user code and lifted code otherwise sees as
// zero: x86-64 enables x87/SSE/AVX/AVX-512/AMX/APX state (CR0, CR4, XCR0;
// archsem faults SSE and AVX instructions without it) and starts MXCSR and
// the x87 control word at their defaults. AArch64 needs none (FPCR 0 is the
// default). Native entries and reference executions start from these.
std::span<const EnvironmentValue> user_mode_environment(Arch arch) noexcept;

// Callee entry SP below a 16-byte-aligned stack top (x86-64: top - 8; AArch64: top).
constexpr std::uint64_t abi_entry_sp(Arch arch, std::uint64_t aligned_top) noexcept {
    return aligned_top - static_cast<std::uint64_t>(return_address_bytes(arch));
}

// Whether a flag register is volatile/dead across calls and returns under
// standard ABIs (every RegClass::Flag register except x86 DF).
bool is_abi_volatile_flag(const RegisterFile &file, std::uint32_t reg) noexcept;

// A vector register whose low `bits` are callee-saved (Win64: xmm6..15 = 128;
// AAPCS64: d8..15 = 64).
struct PreservedVector {
    std::uint32_t reg = 0;
    unsigned bits = 0;
};

// Cached per-CallingConv register tables (parent register indices in
// RegisterFile::get(arch_of(cc))), built once on first use.
struct Abi {
    CallingConv cc = CallingConv::SysV64;
    Arch arch = Arch::X86_64;
    bool positional_args = false; // Win64 pairs int/float regs by slot index

    std::uint32_t stack_pointer = 0;
    std::uint32_t frame_pointer = 0;
    std::optional<std::uint32_t> link_register;
    std::uint32_t int_return = 0;
    std::uint32_t float_return = 0;

    std::vector<std::uint32_t> int_args;
    std::vector<std::uint32_t> float_args;
    std::vector<std::uint32_t> callee_saved_gprs;
    std::vector<PreservedVector> callee_saved_vectors;
    // Volatile GPRs that carry neither arguments nor return values (r10-11; x9-17).
    std::vector<std::uint32_t> scratch_gprs;
    // All caller-saved GPRs (rax, rcx, rdx, r8-11; ...; x0-18).
    std::vector<std::uint32_t> volatile_gprs;
    // Fully caller-saved vector registers (0 preserved bits).
    std::vector<std::uint32_t> volatile_vectors;
    // Combined volatile GPRs + fully volatile vector registers (for clobber/poisoning).
    std::vector<std::uint32_t> volatile_regs;
    // Status flags clobbered across calls (all flags except x86 DF).
    std::vector<std::uint32_t> volatile_flags;

    static const Abi &get(CallingConv cc);
};

} // namespace taroo::arch
