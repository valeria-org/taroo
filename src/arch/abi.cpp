// Calling-convention register tables and ABI predicates (see taroo/arch/abi.hpp).

#include "taroo/arch/abi.hpp"

#include <array>
#include <format>
#include <initializer_list>

namespace taroo::arch {

std::string_view to_string(CallingConv cc) noexcept {
    switch (cc) {
    case CallingConv::Win64: return "win64";
    case CallingConv::SysV64: return "sysv64";
    case CallingConv::Aapcs64: return "aapcs64";
    }
    return "?";
}

bool is_abi_volatile_flag(const RegisterFile &file, std::uint32_t reg) noexcept {
    const Register &r = file.at(reg);
    return r.cls == RegClass::Flag && r.name != "df";
}

namespace {

std::vector<std::uint32_t> lookup_names(const RegisterFile &file,
                                        std::initializer_list<const char *> names) {
    std::vector<std::uint32_t> out;
    out.reserve(names.size());
    for (const char *name : names)
        if (auto idx = file.find(name)) out.push_back(*idx);
    return out;
}

std::vector<std::uint32_t> lookup_range(const RegisterFile &file, std::string_view prefix,
                                        unsigned first, unsigned last) {
    std::vector<std::uint32_t> out;
    for (unsigned i = first; i <= last; ++i)
        if (auto idx = file.find(std::format("{}{}", prefix, i))) out.push_back(*idx);
    return out;
}

Abi make_abi(CallingConv cc) {
    const Arch arch = arch_of(cc);
    const RegisterFile &file = RegisterFile::get(arch);

    Abi abi;
    abi.cc = cc;
    abi.arch = arch;
    abi.positional_args = cc == CallingConv::Win64;
    abi.stack_pointer = file.stack_pointer();
    abi.frame_pointer = file.frame_pointer().value_or(0);
    abi.link_register = file.link_register();
    for (std::uint32_t flag : file.flags())
        if (is_abi_volatile_flag(file, flag)) abi.volatile_flags.push_back(flag);

    switch (cc) {
    case CallingConv::Win64:
        abi.int_return = *file.find("rax");
        abi.float_return = *file.find("zmm0");
        abi.int_args = lookup_names(file, {"rcx", "rdx", "r8", "r9"});
        abi.float_args = lookup_range(file, "zmm", 0, 3);
        abi.callee_saved_gprs = lookup_names(file, {"rbx", "rbp", "rdi", "rsi", "r12", "r13", "r14", "r15"});
        for (std::uint32_t reg : lookup_range(file, "zmm", 6, 15))
            abi.callee_saved_vectors.push_back({reg, 128});
        abi.scratch_gprs = lookup_names(file, {"r10", "r11"});
        abi.volatile_gprs = lookup_names(file, {"rax", "rcx", "rdx", "r8", "r9", "r10", "r11"});
        abi.volatile_vectors = lookup_range(file, "zmm", 0, 5);
        for (std::uint32_t reg : lookup_range(file, "zmm", 16, 31))
            abi.volatile_vectors.push_back(reg);
        break;
    case CallingConv::SysV64:
        abi.int_return = *file.find("rax");
        abi.float_return = *file.find("zmm0");
        abi.int_args = lookup_names(file, {"rdi", "rsi", "rdx", "rcx", "r8", "r9"});
        abi.float_args = lookup_range(file, "zmm", 0, 7);
        abi.callee_saved_gprs = lookup_names(file, {"rbx", "rbp", "r12", "r13", "r14", "r15"});
        abi.scratch_gprs = lookup_names(file, {"r10", "r11"});
        abi.volatile_gprs = lookup_names(file, {"rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"});
        abi.volatile_vectors = lookup_range(file, "zmm", 0, 31);
        break;
    case CallingConv::Aapcs64:
        abi.int_return = *file.find("x0");
        abi.float_return = *file.find("v0");
        abi.int_args = lookup_range(file, "x", 0, 7);
        abi.float_args = lookup_range(file, "v", 0, 7);
        abi.callee_saved_gprs = lookup_range(file, "x", 19, 29);
        for (std::uint32_t reg : lookup_range(file, "v", 8, 15))
            abi.callee_saved_vectors.push_back({reg, 64});
        abi.scratch_gprs = lookup_range(file, "x", 9, 17);
        abi.volatile_gprs = lookup_range(file, "x", 0, 18);
        abi.volatile_vectors = lookup_range(file, "v", 0, 7);
        for (std::uint32_t reg : lookup_range(file, "v", 16, 31))
            abi.volatile_vectors.push_back(reg);
        break;
    }

    abi.volatile_regs = abi.volatile_gprs;
    abi.volatile_regs.insert(abi.volatile_regs.end(), abi.volatile_vectors.begin(), abi.volatile_vectors.end());
    return abi;
}

} // namespace

const Abi &Abi::get(CallingConv cc) {
    static const Abi win64 = make_abi(CallingConv::Win64);
    static const Abi sysv64 = make_abi(CallingConv::SysV64);
    static const Abi aapcs64 = make_abi(CallingConv::Aapcs64);
    switch (cc) {
    case CallingConv::Win64: return win64;
    case CallingConv::SysV64: return sysv64;
    case CallingConv::Aapcs64: return aapcs64;
    }
    return sysv64;
}

std::span<const EnvironmentValue> user_mode_environment(Arch arch) noexcept {
    static constexpr std::array<EnvironmentValue, 5> x86_64{{
        // PE MP ET NE WP AM PG
        {"cr0", 0x80050033},
        // PAE PGE OSFXSR OSXMMEXCPT FSGSBASE OSXSAVE
        {"cr4", 0x000506a0},
        // x87 SSE AVX opmask ZMM_Hi256 Hi16_ZMM TILECFG TILEDATA APX
        {"xcr0", 0x000e00e7},
        // Round to nearest, every exception masked.
        {"mxcsr", 0x1f80},
        // Extended precision, round to nearest, every exception masked.
        {"fpcw", 0x037f},
    }};
    if (arch == Arch::X86_64) return x86_64;
    return {};
}

} // namespace taroo::arch
