// Example 07: Cross-architecture recompilation — lift a foreign-ISA binary
// (e.g. AArch64 machine code on an x86-64 host), inspect its guest assembly,
// emit portable C23, and JIT-execute the recovered functions natively on the host.
//
// Usage: 07_cross_arch_recompile <foreign-binary-path>
//
// When run against tests/fixtures/sample-a64.dll (or sample-a64.so):
//   - sample_add(19, 23)     == 42
//   - sample_use_table(14)   == 42
//   - sample_nonleaf(7)      == 505

#include "taroo/pipeline.hpp"

#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/TargetParser/Host.h>

#include <cstdint>
#include <map>
#include <print>
#include <string>
#include <string_view>

namespace {

struct Sig1 {
    unsigned ret_bits = 0;
    unsigned arg_bits = 0;
};

struct Sig2 {
    unsigned ret_bits = 0;
    unsigned arg0_bits = 0;
    unsigned arg1_bits = 0;
};

void print_guest_disasm(const taroo::discover::Program &program,
                        const taroo::analysis::ProgramFacts &facts, std::string_view fn_name) {
    for (const auto &[entry, fn] : facts.functions) {
        if (fn.name != fn_name) continue;
        const auto *info = program.function(entry);
        if (!info || !info->ok()) continue;
        std::println("{} ({:#x}) [{}]:", fn.name, entry, fn.prototype);
        for (taroo::sem::Block block : info->cfg->blocks()) {
            for (taroo::sem::FragmentRef frag : block.fragments()) {
                std::println("  {:#x}  {}", frag.address().value_or(0), frag.disassembly());
            }
        }
        return;
    }
}

taroo::Result<std::uint64_t> invoke_unary(llvm::orc::LLJIT &jit, const Sig1 &s,
                                          std::string_view name, std::uint64_t a0) {
    auto sym = jit.lookup(llvm::StringRef(name.data(), name.size()));
    if (!sym) {
        return taroo::make_error(taroo::ErrorCode::Internal, llvm::toString(sym.takeError()));
    }
    if (s.ret_bits == 32 && s.arg_bits == 32) {
        return sym->toPtr<std::uint32_t (*)(std::uint32_t)>()(static_cast<std::uint32_t>(a0));
    }
    if (s.ret_bits == 32 && s.arg_bits == 64) {
        return sym->toPtr<std::uint32_t (*)(std::uint64_t)>()(a0);
    }
    if (s.ret_bits == 64 && s.arg_bits == 32) {
        return sym->toPtr<std::uint64_t (*)(std::uint32_t)>()(static_cast<std::uint32_t>(a0));
    }
    return sym->toPtr<std::uint64_t (*)(std::uint64_t)>()(a0);
}

taroo::Result<std::uint64_t> invoke_binary(llvm::orc::LLJIT &jit, const Sig2 &s,
                                           std::string_view name, std::uint64_t a0,
                                           std::uint64_t a1) {
    auto sym = jit.lookup(llvm::StringRef(name.data(), name.size()));
    if (!sym) {
        return taroo::make_error(taroo::ErrorCode::Internal, llvm::toString(sym.takeError()));
    }
    if (s.ret_bits == 32 && s.arg0_bits == 64 && s.arg1_bits == 64) {
        return sym->toPtr<std::uint32_t (*)(std::uint64_t, std::uint64_t)>()(a0, a1);
    }
    if (s.ret_bits == 32 && s.arg0_bits == 32 && s.arg1_bits == 32) {
        return sym->toPtr<std::uint32_t (*)(std::uint32_t, std::uint32_t)>()(
            static_cast<std::uint32_t>(a0), static_cast<std::uint32_t>(a1));
    }
    if (s.ret_bits == 64 && s.arg0_bits == 64 && s.arg1_bits == 64) {
        return sym->toPtr<std::uint64_t (*)(std::uint64_t, std::uint64_t)>()(a0, a1);
    }
    return sym->toPtr<std::uint64_t (*)(std::uint32_t, std::uint32_t)>()(
        static_cast<std::uint32_t>(a0), static_cast<std::uint32_t>(a1));
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::println(stderr, "usage: {} <foreign-binary-path>", argv[0]);
        return 2;
    }

    auto pipe = taroo::Pipeline::load_file(argv[1]);
    if (!pipe) {
        std::println(stderr, "load failed: {}", pipe.error().message);
        return 1;
    }
    const taroo::image::BinaryImage &img = pipe->image();
    std::println("Guest binary: {} ({} {})", img.name(), taroo::image::to_string(img.format()),
                 taroo::to_string(img.arch()));
    std::println("Host target:  {}", llvm::sys::getProcessTriple());

    auto program = pipe->discover();
    if (!program) {
        std::println(stderr, "discover failed: {}", program.error().message);
        return 1;
    }
    auto facts = pipe->analyze();
    if (!facts) {
        std::println(stderr, "analyze failed: {}", facts.error().message);
        return 1;
    }

    std::println("\n=== Guest Assembly Excerpt ===");
    print_guest_disasm(**program, **facts, "sample_add");
    print_guest_disasm(**program, **facts, "sample_nonleaf");

    if (auto c23 = pipe->emit_c()) {
        std::println("\n=== Portable C23 Output ===\n{}", *c23);
    } else {
        std::println("\nC23 emission skipped: {}", c23.error().message);
    }

    auto owned = pipe->take_clean();
    if (!owned) {
        std::println(stderr, "take_clean failed: {}", owned.error().message);
        return 1;
    }
    if (auto *f = owned->program.module->getFunction("taroo.call_foreign"); !f || f->use_empty())
        owned->program.module->setModuleInlineAsm("");

    std::map<std::string, Sig1> sigs1;
    std::map<std::string, Sig2> sigs2;
    for (const llvm::Function &fn : *owned->program.module) {
        if (fn.isDeclaration()) continue;
        const auto *fty = fn.getFunctionType();
        if (!fty->getReturnType()->isIntegerTy()) continue;
        const unsigned rbits = fty->getReturnType()->getIntegerBitWidth();
        if (fty->getNumParams() == 1 && fty->getParamType(0)->isIntegerTy()) {
            sigs1.emplace(fn.getName().str(), Sig1{rbits, fty->getParamType(0)->getIntegerBitWidth()});
        } else if (fty->getNumParams() == 2 && fty->getParamType(0)->isIntegerTy() &&
                   fty->getParamType(1)->isIntegerTy()) {
            sigs2.emplace(fn.getName().str(),
                          Sig2{rbits, fty->getParamType(0)->getIntegerBitWidth(),
                               fty->getParamType(1)->getIntegerBitWidth()});
        }
    }

    // Re-target clean IR from guest architecture directly to host ORC JIT.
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

    std::println("=== Native Host Execution ===");
    bool ok = true;
    if (auto it = sigs2.find("sample_add"); it != sigs2.end()) {
        auto r = invoke_binary(**jit, it->second, "sample_add", 19, 23);
        if (!r || *r != 42) {
            std::println(stderr, "sample_add(19, 23) failed");
            ok = false;
        } else {
            std::println("  sample_add(19, 23)   = {}  (expected 42)", *r);
        }
    }
    if (auto it = sigs1.find("sample_use_table"); it != sigs1.end()) {
        auto r = invoke_unary(**jit, it->second, "sample_use_table", 14);
        if (!r || *r != 42) {
            std::println(stderr, "sample_use_table(14) failed");
            ok = false;
        } else {
            std::println("  sample_use_table(14) = {}  (expected 42)", *r);
        }
    }
    if (auto it = sigs1.find("sample_nonleaf"); it != sigs1.end()) {
        auto r = invoke_unary(**jit, it->second, "sample_nonleaf", 7);
        if (!r || *r != 505) {
            std::println(stderr, "sample_nonleaf(7) failed (got {})", r ? *r : 0);
            ok = false;
        } else {
            std::println("  sample_nonleaf(7)    = {} (expected 505)", *r);
        }
    }
    return ok ? 0 : 1;
}
