// Example 05: Deobfuscate MBA expressions & opaque predicates, inspect the
// simplified IR and C23 output, and verify behavioral equivalence via ORC JIT.
//
// Usage: 05_deobfuscate_and_verify <binary-path>
//
// When run against tests/fixtures/obf-x64.dll (or obf-x64.so):
//   1. Compiles the binary once with deobfuscation OFF and once with ON.
//   2. Prints per-function LLVM instruction counts before and after bitwright.
//   3. Emits scalar C23 code for the deobfuscated module.
//   4. Executes plain reference functions vs deobfuscated functions in ORC LLJIT.

#include "taroo/pipeline.hpp"

#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>
#include <llvm/Support/TargetSelect.h>

#include <array>
#include <cstdint>
#include <map>
#include <print>
#include <string>
#include <string_view>
#include <utility>

namespace {

struct FnSig {
    unsigned ret_bits = 0;
    std::array<unsigned, 2> arg_bits{0, 0};
    std::size_t argc = 0;
};

std::map<std::string, std::size_t> count_instructions(const llvm::Module &mod) {
    std::map<std::string, std::size_t> counts;
    for (const llvm::Function &fn : mod) {
        if (fn.isDeclaration()) continue;
        std::size_t n = 0;
        for (const llvm::BasicBlock &bb : fn) n += bb.size();
        counts.emplace(fn.getName().str(), n);
    }
    return counts;
}

std::optional<FnSig> record_sig(const llvm::Function &fn) {
    auto *fty = fn.getFunctionType();
    if (!fty->getReturnType()->isIntegerTy()) return std::nullopt;
    FnSig sig;
    sig.ret_bits = fty->getReturnType()->getIntegerBitWidth();
    sig.argc = fty->getNumParams();
    if (sig.argc > sig.arg_bits.size()) return std::nullopt;
    for (std::size_t i = 0; i < sig.argc; ++i) {
        if (!fty->getParamType(static_cast<unsigned>(i))->isIntegerTy()) return std::nullopt;
        sig.arg_bits[i] = fty->getParamType(static_cast<unsigned>(i))->getIntegerBitWidth();
    }
    return sig;
}

taroo::Result<std::uint64_t> call_u32_binop(llvm::orc::LLJIT &jit,
                                            const std::map<std::string, FnSig> &sigs,
                                            std::string_view name, std::uint32_t a,
                                            std::uint32_t b) {
    auto it = sigs.find(std::string(name));
    if (it == sigs.end() || it->second.argc != 2) {
        return taroo::make_error(taroo::ErrorCode::InvalidArgument,
                                 std::format("missing 2-arg integer function '{}'", name));
    }
    auto sym = jit.lookup(llvm::StringRef(name.data(), name.size()));
    if (!sym) {
        return taroo::make_error(taroo::ErrorCode::Internal, llvm::toString(sym.takeError()));
    }

    const FnSig &s = it->second;
    // Match exact recovered LLVM parameter/return bitwidths so register-size
    // extensions never rely on caller assumptions across SysV / Win64 ABIs.
    if (s.ret_bits == 32 && s.arg_bits[0] == 32 && s.arg_bits[1] == 32) {
        return sym->toPtr<std::uint32_t (*)(std::uint32_t, std::uint32_t)>()(a, b);
    }
    if (s.ret_bits == 32 && s.arg_bits[0] == 64 && s.arg_bits[1] == 64) {
        return sym->toPtr<std::uint32_t (*)(std::uint64_t, std::uint64_t)>()(a, b);
    }
    if (s.ret_bits == 32 && s.arg_bits[0] == 64 && s.arg_bits[1] == 32) {
        return sym->toPtr<std::uint32_t (*)(std::uint64_t, std::uint32_t)>()(a, b);
    }
    if (s.ret_bits == 32 && s.arg_bits[0] == 32 && s.arg_bits[1] == 64) {
        return sym->toPtr<std::uint32_t (*)(std::uint32_t, std::uint64_t)>()(a, b);
    }
    if (s.ret_bits == 64 && s.arg_bits[0] == 32 && s.arg_bits[1] == 64) {
        return sym->toPtr<std::uint64_t (*)(std::uint32_t, std::uint64_t)>()(a, b);
    }
    if (s.ret_bits == 64 && s.arg_bits[0] == 64 && s.arg_bits[1] == 64) {
        return sym->toPtr<std::uint64_t (*)(std::uint64_t, std::uint64_t)>()(a, b);
    }
    if (s.ret_bits == 64 && s.arg_bits[0] == 32 && s.arg_bits[1] == 32) {
        return sym->toPtr<std::uint64_t (*)(std::uint32_t, std::uint32_t)>()(a, b);
    }
    if (s.ret_bits == 64 && s.arg_bits[0] == 64 && s.arg_bits[1] == 32) {
        return sym->toPtr<std::uint64_t (*)(std::uint64_t, std::uint32_t)>()(a, b);
    }
    return taroo::make_error(taroo::ErrorCode::Unsupported,
                             std::format("unsupported integer widths ({}, {}, {}) on '{}'",
                                         s.ret_bits, s.arg_bits[0], s.arg_bits[1], name));
}

std::string extract_c_function(const std::string &c_source, std::string_view name) {
    // The definition: the line naming the function that opens a body.
    const std::string needle = std::format(" {}(", name);
    std::size_t pos = c_source.find(needle);
    auto opens_body = [&](std::size_t at) {
        const std::size_t eol = c_source.find('\n', at);
        return eol != std::string::npos && std::string_view(c_source).substr(at, eol - at).ends_with(") {");
    };
    while (pos != std::string::npos && !opens_body(pos)) pos = c_source.find(needle, pos + 1);
    if (pos == std::string::npos) return {};
    const std::size_t start = c_source.rfind('\n', pos);
    const std::size_t begin = (start == std::string::npos) ? 0 : start + 1;
    const std::size_t end = c_source.find("\n}\n", pos);
    if (end == std::string::npos) return c_source.substr(begin);
    return c_source.substr(begin, end + 2 - begin);
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::println(stderr, "usage: {} <binary-path>", argv[0]);
        return 2;
    }

    // 1. Recompile without vs with bitwright MBA deobfuscation.
    auto pipe_raw = taroo::recompile_file(argv[1], {.optimize = true, .deobfuscate = false});
    if (!pipe_raw) {
        std::println(stderr, "raw recompile failed: {}", pipe_raw.error().message);
        return 1;
    }
    auto pipe_clean = taroo::recompile_file(argv[1], {.optimize = true, .deobfuscate = true});
    if (!pipe_clean) {
        std::println(stderr, "deobfuscated recompile failed: {}", pipe_clean.error().message);
        return 1;
    }

    auto raw_clean = pipe_raw->lift_clean({.optimize = true, .deobfuscate = false});
    auto clean_res = pipe_clean->lift_clean({.optimize = true, .deobfuscate = true});
    if (!raw_clean || !clean_res) {
        std::println(stderr, "lift_clean failed");
        return 1;
    }

    const auto before_counts = count_instructions(*(*raw_clean)->module);
    const auto after_counts = count_instructions(*(*clean_res)->module);

    std::println("=== Deobfuscation Instruction Count Reduction ===");
    std::println("{:<18}  {:>6}  {:>6}  {:>7}", "function", "before", "after", "delta");
    for (const auto &[name, after] : after_counts) {
        const std::size_t before = before_counts.contains(name) ? before_counts.at(name) : after;
        const std::ptrdiff_t delta =
            static_cast<std::ptrdiff_t>(after) - static_cast<std::ptrdiff_t>(before);
        std::println("{:<18}  {:>6}  {:>6}  {:>+7}", name, before, after, delta);
    }

    // 2. Emit C23 source and show recovered functions.
    auto c23 = pipe_clean->emit_c({.optimize = true, .deobfuscate = true});
    if (!c23) {
        std::println(stderr, "emit_c failed: {}", c23.error().message);
        return 1;
    }
    std::println("\n=== Recovered C23 Excerpt ===");
    if (auto s = extract_c_function(*c23, "ob_add_mba"); !s.empty()) std::println("{}\n", s);
    if (auto s = extract_c_function(*c23, "ob_opaque"); !s.empty()) std::println("{}", s);

    // 3. Hand deobfuscated module off to ORC LLJIT and verify equivalence.
    auto owned = pipe_clean->take_clean({.optimize = true, .deobfuscate = true});
    if (!owned) {
        std::println(stderr, "take_clean failed: {}", owned.error().message);
        return 1;
    }
    if (auto *f = owned->program.module->getFunction("taroo.call_foreign"); !f || f->use_empty())
        owned->program.module->setModuleInlineAsm("");

    std::map<std::string, FnSig> sigs;
    for (const llvm::Function &fn : *owned->program.module) {
        if (fn.isDeclaration()) continue;
        if (auto sig = record_sig(fn)) sigs.emplace(fn.getName().str(), *sig);
    }

    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    llvm::InitializeNativeTargetAsmParser();
    auto jit = llvm::orc::LLJITBuilder().create();
    if (!jit) {
        std::println(stderr, "LLJIT init failed: {}", llvm::toString(jit.takeError()));
        return 1;
    }
    owned->program.module->setDataLayout((*jit)->getDataLayout());
    owned->program.module->setTargetTriple((*jit)->getTargetTriple());
    llvm::orc::ThreadSafeModule tsm(std::move(owned->program.module), std::move(owned->context));
    if (auto err = (*jit)->addIRModule(std::move(tsm))) {
        std::println(stderr, "addIRModule failed: {}", llvm::toString(std::move(err)));
        return 1;
    }

    constexpr std::array<std::pair<std::uint32_t, std::uint32_t>, 5> kPairs{{
        {0u, 0u},
        {19u, 23u},
        {0xdeadbeefu, 0x12345678u},
        {0xffffffffu, 1u},
        {42u, 7u},
    }};

    if (!sigs.contains("ob_add_mba")) {
        std::println("\nNo ob_* functions in binary; skipping equivalence checks.");
        return 0;
    }

    std::println("\n=== ORC JIT Behavioral Verification ===");
    for (const auto &[a, b] : kPairs) {
        auto add_plain = call_u32_binop(**jit, sigs, "ob_add_plain", a, b);
        auto add_mba = call_u32_binop(**jit, sigs, "ob_add_mba", a, b);
        auto sub_plain = call_u32_binop(**jit, sigs, "ob_sub_plain", a, b);
        auto sub_mba = call_u32_binop(**jit, sigs, "ob_sub_mba", a, b);
        auto xor_plain = call_u32_binop(**jit, sigs, "ob_xor_plain", a, b);
        auto xor_mba = call_u32_binop(**jit, sigs, "ob_xor_mba", a, b);
        auto and_plain = call_u32_binop(**jit, sigs, "ob_and_plain", a, b);
        auto and_mba = call_u32_binop(**jit, sigs, "ob_and_mba", a, b);
        auto opaque1 = call_u32_binop(**jit, sigs, "ob_opaque", a, b);
        auto opaque2 = call_u32_binop(**jit, sigs, "ob_opaque2", a, b);
        auto loop_res = call_u32_binop(**jit, sigs, "ob_loop", a, b);

        if (!add_plain || !add_mba || !sub_plain || !sub_mba || !xor_plain || !xor_mba ||
            !and_plain || !and_mba || !opaque1 || !opaque2 || !loop_res) {
            std::println(stderr, "JIT call failed for ({:#x}, {:#x})", a, b);
            return 1;
        }

        const std::uint32_t expected_add = a + b;
        const std::uint32_t expected_sub = a - b;
        const std::uint32_t expected_xor = a ^ b;
        const std::uint32_t expected_and = a & b;
        const std::uint32_t expected_loop = a * (b & 0xffu);

        if (static_cast<std::uint32_t>(*add_plain) != expected_add ||
            static_cast<std::uint32_t>(*add_mba) != expected_add ||
            static_cast<std::uint32_t>(*sub_plain) != expected_sub ||
            static_cast<std::uint32_t>(*sub_mba) != expected_sub ||
            static_cast<std::uint32_t>(*xor_plain) != expected_xor ||
            static_cast<std::uint32_t>(*xor_mba) != expected_xor ||
            static_cast<std::uint32_t>(*and_plain) != expected_and ||
            static_cast<std::uint32_t>(*and_mba) != expected_and ||
            static_cast<std::uint32_t>(*opaque1) != expected_add ||
            static_cast<std::uint32_t>(*opaque2) != expected_xor ||
            static_cast<std::uint32_t>(*loop_res) != expected_loop) {
            std::println(stderr, "MISMATCH on ({:#x}, {:#x})", a, b);
            return 1;
        }
    }
    std::println("Verified all {} input pairs across add/sub/xor/and/opaque/loop: 100% match.",
                 kPairs.size());
    return 0;
}
