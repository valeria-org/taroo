// Example 01: Lift machine instructions into Architectura RTL, inspect their
// bit-level register facts, and translate them to LLVM IR.
//
// Takes no arguments and inspects three built-in instructions:
//   - x86-64:  add rax, rbx   (48 01 d8)
//   - x86-64:  xor eax, eax   (31 c0)
//   - AArch64: add x0, x0, x1 (00 00 01 8b)

#include "taroo/arch/register_file.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/lift/state.hpp"
#include "taroo/lift/translator.hpp"
#include "taroo/sem/dump.hpp"
#include "taroo/sem/lifter.hpp"

#include <llvm/IR/Function.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>

#include <array>
#include <cstdint>
#include <print>
#include <span>

namespace {

int inspect_instruction(taroo::Arch arch, std::span<const std::uint8_t> bytes, std::uint64_t pc) {
    auto lifter = taroo::sem::Lifter::create(arch);
    if (!lifter) {
        std::println(stderr, "lifter error: {}", lifter.error().message);
        return 1;
    }
    auto fragment = lifter->lift_instruction(bytes, pc);
    if (!fragment) {
        std::println(stderr, "lift error: {}", fragment.error().message);
        return 1;
    }

    // 1. Architectura RTL fragment
    std::println("=== Architectura RTL ===");
    std::print("{}", taroo::sem::dump(*fragment));

    // 2. Architectura v0.2.0 bit-fact analysis (dropping dead flag writes)
    if (auto effects = taroo::sem::bit_effects(*fragment, taroo::sem::BitDemand::drop_flags())) {
        std::println("=== Register Bit Facts (flags dropped) ===");
        std::print("{}", taroo::sem::dump_bit_effects(*effects));
    }

    // 3. Lifted LLVM IR function operating on (ptr %state, ptr %mem)
    llvm::LLVMContext ctx;
    auto module = taroo::lift::create_module(ctx, "example01", arch);
    taroo::lift::StateLayout layout(ctx, taroo::arch::RegisterFile::get(arch));
    auto fn = taroo::lift::build_instruction_function(*module, layout, *fragment, "lifted_insn");
    if (!fn) {
        std::println(stderr, "translate error: {}", fn.error().message);
        return 1;
    }
    if (llvm::verifyFunction(**fn, &llvm::errs())) return 1;

    std::string ir;
    llvm::raw_string_ostream os(ir);
    (*fn)->print(os);
    std::println("=== Lifted LLVM IR ===");
    std::print("{}", ir);
    return 0;
}

} // namespace

int main() {
    // x86-64: add rax, rbx (48 01 d8)
    constexpr std::array<std::uint8_t, 3> add_rax_rbx{0x48, 0x01, 0xd8};
    if (inspect_instruction(taroo::Arch::X86_64, add_rax_rbx, 0x1000) != 0) return 1;

    // x86-64: xor eax, eax (31 c0) — zeroing idiom with 0 demanded input bits
    constexpr std::array<std::uint8_t, 2> xor_eax_eax{0x31, 0xc0};
    if (inspect_instruction(taroo::Arch::X86_64, xor_eax_eax, 0x1003) != 0) return 1;

    // AArch64: add x0, x0, x1 (00 00 01 8b)
    constexpr std::array<std::uint8_t, 4> add_x0_x1{0x00, 0x00, 0x01, 0x8b};
    return inspect_instruction(taroo::Arch::AArch64, add_x0_x1, 0x4000);
}
