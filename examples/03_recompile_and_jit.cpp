// Example 03: Recompile a binary to clean native LLVM IR in one call, then
// JIT-compile and execute one of its recovered functions directly on the host.
//
// Usage: 03_recompile_and_jit <binary-path> [function-name]
//
// When run against tests/fixtures/sample-x64.dll (or sample-x64.so) with
// function "sample_add", executes the recompiled native `sample_add(19, 23)` and checks == 42.

#include "taroo/pipeline.hpp"

#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/TargetSelect.h>

#include <cstdint>
#include <print>
#include <string_view>

int main(int argc, char **argv) {
    if (argc < 2) {
        std::println(stderr, "usage: {} <binary-path> [export-name]", argv[0]);
        return 2;
    }
    const std::string_view target_name = argc >= 3 ? argv[2] : "sample_add";

    // One-call load -> discover -> analyze -> lift_clean.
    auto pipe = taroo::recompile_file(argv[1]);
    if (!pipe) {
        std::println(stderr, "recompile failed: {}", pipe.error().message);
        return 1;
    }

    auto owned = pipe->take_clean();
    if (!owned) {
        std::println(stderr, "take_clean failed: {}", owned.error().message);
        return 1;
    }
    std::println("Recompiled {} native functions ({} kept state-passing, {} failed).",
                 owned->program.native.size(), owned->program.state_kept.size(),
                 owned->program.failed.size());

    if (owned->program.module->getFunction(llvm::StringRef(target_name.data(), target_name.size())) == nullptr) {
        std::println("Function '{}' not present in module; skipping JIT call.", target_name);
        return 0;
    }

    // Strip unused Win64 foreign-call inline asm so PE binaries JIT cleanly
    // across hosts when no unknown-prototype call uses it.
    if (auto *f = owned->program.module->getFunction("taroo.call_foreign"); !f || f->use_empty())
        owned->program.module->setModuleInlineAsm("");

    // Hand the clean module directly to LLVM ORC JIT (AsmParser is needed for
    // clean modules that emit the Win64 foreign-call inline-asm trampoline).
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    llvm::InitializeNativeTargetAsmParser();
    auto jit = llvm::orc::LLJITBuilder().create();
    if (!jit) {
        std::println(stderr, "LLJIT init failed: {}", llvm::toString(jit.takeError()));
        return 1;
    }
    // Match the host JIT's data layout and target triple before adding the module.
    owned->program.module->setDataLayout((*jit)->getDataLayout());
    owned->program.module->setTargetTriple((*jit)->getTargetTriple());
    llvm::orc::ThreadSafeModule tsm(std::move(owned->program.module), std::move(owned->context));
    if (auto err = (*jit)->addIRModule(std::move(tsm))) {
        std::println(stderr, "addIRModule failed: {}", llvm::toString(std::move(err)));
        return 1;
    }
    auto sym = (*jit)->lookup(llvm::StringRef(target_name.data(), target_name.size()));
    if (!sym) {
        std::println(stderr, "lookup failed: {}", llvm::toString(sym.takeError()));
        return 1;
    }

    using AddFn = std::int32_t (*)(std::int64_t, std::int64_t);
    auto fn = sym->toPtr<AddFn>();
    const std::int32_t result = fn(19, 23);
    std::println("JIT {}(19, 23) = {}", target_name, result);
    return (target_name == "sample_add" && result != 42) ? 1 : 0;
}
