// The host side of taroo's runtime ABI for JIT-compiled lifted code (see
// jit_runtime.hpp): the __taroo_* callbacks over a JitMemory, the
// deterministic cpuid/xgetbv model both difftest sides share, and the C
// runtime and compiler-rt routines the JIT must be handed explicitly.

#include "taroo/testing/jit_runtime.hpp"

#include "taroo/lift/runtime.hpp"

#include <llvm/ExecutionEngine/Orc/LLJIT.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace taroo::testing {

std::uint8_t JitMemory::get(std::uint64_t address) const {
    auto it = bytes.find(address);
    if (it != bytes.end()) return it->second;
    std::uint8_t byte = 0;
    if (image != nullptr && image->read(address, {&byte, 1})) return byte;
    if (std::ranges::none_of(zeros, [&](const auto &r) { return address >= r.first && address < r.second; })) wild = true;
    return byte;
}

void JitMemory::put(std::uint64_t address, std::uint8_t value) {
    bytes[address] = value;
    written.insert(address);
}

void JitMemory::attach(const image::BinaryImage &backing) {
    image = &backing;
    for (const auto &[slot, value] : backing.pointers())
        for (unsigned i = 0; i < 8; ++i) bytes[slot + i] = static_cast<std::uint8_t>(value >> (8 * i));
}

namespace {

// ─── runtime callbacks (the __taroo_* symbols) ──────────────────────────────

JitMemory &memory(void *mem) { return *static_cast<JitMemory *>(mem); }

template <class T>
T rt_read(void *mem, std::uint64_t address) {
    T value = 0;
    for (unsigned i = 0; i < sizeof(T); ++i)
        value |= static_cast<T>(memory(mem).get(address + i)) << (8 * i);
    return value;
}

template <class T>
void rt_write(void *mem, std::uint64_t address, T value) {
    for (unsigned i = 0; i < sizeof(T); ++i)
        memory(mem).put(address + i, static_cast<std::uint8_t>(value >> (8 * i)));
}

void rt_read_bytes(void *mem, std::uint64_t address, void *out, std::uint64_t size) {
    auto *dst = static_cast<std::uint8_t *>(out);
    for (std::uint64_t i = 0; i < size; ++i) dst[i] = memory(mem).get(address + i);
}

void rt_write_bytes(void *mem, std::uint64_t address, const void *in, std::uint64_t size) {
    auto *src = static_cast<const std::uint8_t *>(in);
    for (std::uint64_t i = 0; i < size; ++i) memory(mem).put(address + i, src[i]);
}

void rt_fault(void *, void *mem, std::uint64_t site, const char *name) {
    if (!memory(mem).stop_site) memory(mem).stop_site = site;
    memory(mem).faulted = true;
    memory(mem).reason = name;
}

void rt_stop(void *, void *mem, std::uint64_t site, const char *reason) {
    if (!memory(mem).stop_site) memory(mem).stop_site = site;
    memory(mem).stopped = true;
    memory(mem).reason = reason;
}

void rt_monitor_arm(void *mem, std::uint64_t address, std::uint64_t size) {
    memory(mem).monitor = std::pair{address, size};
}

bool rt_monitor_check(void *mem, std::uint64_t address, std::uint64_t size) {
    JitMemory &m = memory(mem);
    bool held = m.monitor && m.monitor->first == address && m.monitor->second == size;
    m.monitor.reset();
    return held;
}

bool rt_tick(void *mem) {
    JitMemory &m = memory(mem);
    if (m.ticks_left == 0) {
        m.budget_out = true;
        return false;
    }
    --m.ticks_left;
    return true;
}

void *rt_unresolved(void *, void *mem, std::uint64_t target) {
    memory(mem).unresolved = target;
    return mem;
}

void rt_return_site(std::uint64_t, std::uint64_t) {}
void rt_jump_site(std::uint64_t, std::uint64_t) {}

void *rt_call_indirect(void *, void *mem, std::uint64_t) {
    memory(mem).opaque = true;
    if (memory(mem).reason.empty()) memory(mem).reason = "indirect transfer";
    return mem;
}

void rt_opaque(void *, void *mem, const char *name, const void *args, void *results) {
    std::string_view op(name);
    if (!has_opaque_model(op)) {
        memory(mem).opaque = true;
        if (memory(mem).reason.empty()) memory(mem).reason = std::string(op);
        return;
    }
    // Limb counts of the modelled signatures: cpuid(i32, i32) -> 4 x i32,
    // xgetbv(i32) -> i64, aarch64.fp.round.controls(i32) -> i3.
    std::size_t arg_count = op == "x86.cpuid" ? 2 : 1;
    std::size_t result_count = op == "x86.cpuid" ? 4 : 1;
    emulate_opaque(op, std::span(static_cast<const std::uint64_t *>(args), arg_count),
                   std::span(static_cast<std::uint64_t *>(results), result_count));
}

// Nothing raises under the JIT: every call returns normally.
std::uint64_t rt_unwind(void *, std::uint64_t) { return 0; }

std::uint64_t rt_environment(void *, std::uint32_t, std::uint32_t, std::uint64_t fallback) {
    return fallback;
}

// ─── compiler-rt and libc replacements ──────────────────────────────────────

// compiler-rt's 128-bit division, which the JIT links against for i128
// udiv/urem (x86 DIV/IDIV r64). Long division on halves: `/` on __int128
// here would itself need these routines.
using u128 = unsigned __int128;
using s128 = __int128;

u128 udivmod128(u128 n, u128 d, u128 *rem) {
    if (d == 0) {
        if (rem) *rem = n;
        return ~u128{0};
    }
    u128 q = 0, r = 0;
    for (int i = 127; i >= 0; --i) {
        r = (r << 1) | ((n >> i) & 1);
        if (r >= d) {
            r -= d;
            q |= u128{1} << i;
        }
    }
    if (rem) *rem = r;
    return q;
}
u128 magnitude(s128 v) { return v < 0 ? -static_cast<u128>(v) : static_cast<u128>(v); }
u128 rt_udivti3(u128 n, u128 d) { return udivmod128(n, d, nullptr); }
u128 rt_umodti3(u128 n, u128 d) {
    u128 r;
    udivmod128(n, d, &r);
    return r;
}
// The sign is applied in unsigned arithmetic: INT128_MIN / 1 has quotient
// magnitude 2^127, and negating that as an s128 would overflow.
s128 rt_divti3(s128 n, s128 d) {
    u128 q = udivmod128(magnitude(n), magnitude(d), nullptr);
    return static_cast<s128>((n < 0) != (d < 0) ? u128{0} - q : q);
}
s128 rt_modti3(s128 n, s128 d) {
    u128 r;
    udivmod128(magnitude(n), magnitude(d), &r);
    return static_cast<s128>(n < 0 ? u128{0} - r : r);
}

// wcslen over 16-bit units, whatever the host's wchar_t: the state side's
// model of the import (clean_difftest.cpp) scans 2-byte units too, and
// std::wcslen scans 4-byte ones on Linux and macOS.
std::size_t rt_wcslen16(const char16_t *s) {
    std::size_t n = 0;
    while (s[n] != 0) ++n;
    return n;
}

} // namespace

bool has_opaque_model(std::string_view name) {
    return name == "x86.cpuid" || name == "x86.xgetbv" || name == "aarch64.fp.round.controls";
}

bool emulate_opaque(std::string_view name, std::span<const std::uint64_t> args,
                    std::span<std::uint64_t> results) {
    if (name == "x86.cpuid" && args.size() >= 2 && results.size() >= 4) {
        // A fixed x86-64 CPU: "GenuineIntel", family 6, SSE..SSE4.2, AVX,
        // XSAVE/OSXSAVE; every other leaf reads as zero.
        std::uint32_t leaf = static_cast<std::uint32_t>(args[0]);
        std::uint32_t r[4] = {0, 0, 0, 0}; // eax, ebx, ecx, edx
        switch (leaf) {
        case 0: r[0] = 1; r[1] = 0x756e6547; r[2] = 0x6c65746e; r[3] = 0x49656e69; break;
        case 1: r[0] = 0x000906a3; r[2] = 0x1c982203; r[3] = 0x078bfbff; break;
        case 0x80000000: r[0] = 0x80000001; break;
        case 0x80000001: r[2] = 0x00000121; r[3] = 0x2c100800; break;
        default: break;
        }
        for (unsigned i = 0; i < 4; ++i) results[i] = r[i];
        return true;
    }
    if (name == "x86.xgetbv" && !args.empty() && !results.empty()) {
        // XCR0 = x87 | SSE | AVX; other XCRs zero.
        results[0] = static_cast<std::uint32_t>(args[0]) == 0 ? 7 : 0;
        return true;
    }
    if (name == "aarch64.fp.round.controls" && !args.empty() && !results.empty()) {
        // The effective FPCR AH / merging / FIZ controls (bits 0-2). The
        // modelled AArch64 CPU lacks FEAT_AFP, so they all read as zero
        // whatever FPCR holds (Architectura's arm64::fp_round::controls).
        results[0] = 0;
        return true;
    }
    return false;
}

llvm::Error define_runtime(llvm::orc::LLJIT &jit) {
    using llvm::orc::ExecutorAddr;
    llvm::orc::SymbolMap symbols;
    auto add = [&](std::string_view name, auto *fn) {
        symbols[jit.mangleAndIntern(llvm::StringRef(name.data(), name.size()))] = {
            ExecutorAddr::fromPtr(reinterpret_cast<void *>(fn)), llvm::JITSymbolFlags::Exported};
    };
    namespace rt = lift::runtime;
    add(rt::read_name(8), &rt_read<std::uint8_t>);
    add(rt::read_name(16), &rt_read<std::uint16_t>);
    add(rt::read_name(32), &rt_read<std::uint32_t>);
    add(rt::read_name(64), &rt_read<std::uint64_t>);
    add(rt::write_name(8), &rt_write<std::uint8_t>);
    add(rt::write_name(16), &rt_write<std::uint16_t>);
    add(rt::write_name(32), &rt_write<std::uint32_t>);
    add(rt::write_name(64), &rt_write<std::uint64_t>);
    add(rt::kReadBytes, &rt_read_bytes);
    add(rt::kWriteBytes, &rt_write_bytes);
    add(rt::kFault, &rt_fault);
    add(rt::kStop, &rt_stop);
    add(rt::kOpaque, &rt_opaque);
    add(rt::kEnvironment, &rt_environment);
    add(rt::kUnwind, &rt_unwind);
    add(rt::kMonitorArm, &rt_monitor_arm);
    add(rt::kMonitorCheck, &rt_monitor_check);
    add(rt::kTick, &rt_tick);
    add(rt::kCallIndirect, &rt_call_indirect);
    add(rt::kReturnSite, &rt_return_site);
    add(rt::kUnresolved, &rt_unresolved);
    add(rt::kJumpSite, &rt_jump_site);
    for (const auto &[name, address] : compiler_support_symbols()) add(name, reinterpret_cast<void (*)()>(address));
    return jit.getMainJITDylib().define(llvm::orc::absoluteSymbols(std::move(symbols)));
}

std::vector<std::pair<std::string, std::uint64_t>> compiler_support_symbols() {
    std::vector<std::pair<std::string, std::uint64_t>> out;
    auto add = [&](std::string_view name, auto *fn) {
        out.emplace_back(std::string(name), reinterpret_cast<std::uint64_t>(reinterpret_cast<void *>(fn)));
    };
    // The static CRT does not export these for the process-symbol search.
    add("fmod", static_cast<double (*)(double, double)>(&std::fmod));
    add("fmodf", static_cast<float (*)(float, float)>(&std::fmod));
    add("sin", static_cast<double (*)(double)>(&std::sin));
    add("sinf", static_cast<float (*)(float)>(&std::sin));
    add("cos", static_cast<double (*)(double)>(&std::cos));
    add("cosf", static_cast<float (*)(float)>(&std::cos));
    add("tan", static_cast<double (*)(double)>(&std::tan));
    add("tanf", static_cast<float (*)(float)>(&std::tan));
    add("trunc", static_cast<double (*)(double)>(&std::trunc));
    add("truncf", static_cast<float (*)(float)>(&std::trunc));
    add("__udivti3", &rt_udivti3);
    add("__umodti3", &rt_umodti3);
    add("__divti3", &rt_divti3);
    add("__modti3", &rt_modti3);
    add("memcpy", &std::memcpy);
    add("memset", &std::memset);
    add("memmove", &std::memmove);
    add("memcmp", &std::memcmp);
    add("strlen", &std::strlen);
    add("wcslen", &rt_wcslen16);
    return out;
}

llvm::Error define_compiler_support(llvm::orc::LLJIT &jit, const std::set<std::string> &skip) {
    llvm::orc::SymbolMap symbols;
    for (const auto &[name, address] : compiler_support_symbols())
        if (!skip.contains(name))
            symbols[jit.mangleAndIntern(name)] = {llvm::orc::ExecutorAddr(address), llvm::JITSymbolFlags::Exported};
    return jit.getMainJITDylib().define(llvm::orc::absoluteSymbols(std::move(symbols)));
}

} // namespace taroo::testing
