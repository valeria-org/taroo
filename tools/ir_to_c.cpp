// taroo-ir-to-c: optional last pipeline stage, after taroo-irclean.
// Thin CLI wrapper over taroo::analysis::emit_c().

#include "taroo/analysis/emit_c.hpp"

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>

#include <fstream>
#include <print>

int main(int argc, char **argv) {
    if (argc != 3) {
        std::println(stderr, "usage: taroo-ir-to-c <input.ll> <output.c>");
        return 1;
    }
    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseIRFile(argv[1], diagnostic, context);
    if (!module) {
        diagnostic.print(argv[0], llvm::errs());
        return 1;
    }
    if (llvm::verifyModule(*module, &llvm::errs())) return 1;
    auto text = taroo::analysis::emit_c(*module);
    if (!text) {
        std::println(stderr, "{}", text.error().message);
        return 1;
    }
    std::ofstream output(argv[2]);
    output << *text;
    output.flush();
    if (!output) {
        std::println(stderr, "C output write failed");
        return 1;
    }
    return 0;
}
