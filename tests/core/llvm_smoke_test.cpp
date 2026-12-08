#include "taroo/lift/module.hpp"

#include <gtest/gtest.h>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>

using namespace taroo;

TEST(LlvmSmoke, ModuleHasGuestTriple) {
    llvm::LLVMContext context;
    auto module = lift::create_module(context, "m", Arch::AArch64);
    EXPECT_EQ(module->getTargetTriple().str(), "aarch64-unknown-unknown");
}

TEST(LlvmSmoke, BuildsAndVerifiesFunction) {
    llvm::LLVMContext context;
    auto module = lift::create_module(context, "m", Arch::X86_64);

    auto *i64 = llvm::Type::getInt64Ty(context);
    auto *type = llvm::FunctionType::get(i64, {i64, i64}, false);
    auto *fn = llvm::Function::Create(type, llvm::Function::ExternalLinkage, "add", *module);
    llvm::IRBuilder<> builder(llvm::BasicBlock::Create(context, "entry", fn));
    builder.CreateRet(builder.CreateAdd(fn->getArg(0), fn->getArg(1)));

    std::string errors;
    llvm::raw_string_ostream stream(errors);
    EXPECT_FALSE(llvm::verifyModule(*module, &stream)) << errors;
}
