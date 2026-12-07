// taroo-irclean: cleanup stage for recovered LLVM IR.
//
// The block exporter (lower_block_semantics.py) is intentionally independent
// of the native lifter. This final stage applies the same verified MBA and
// predicate rewrites as taroo's clean pipeline to its standalone LLVM module
// (or another caller-supplied LLVM module):
//   1. lift::optimize, then up to kMaxMbaRounds of analysis::simplify_mba;
//   2. analysis::simplify_predicates, whose proofs go to <output>.proofs.json;
//   3. with --unary, drop an initial-state pointer parameter that the
//      optimized code provably never uses.
#include "taroo/analysis/mba.hpp"
#include "taroo/lift/optimize.hpp"

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/JSON.h>
#include <llvm/Support/raw_ostream.h>

#include <cstdio>
#include <print>
#include <string_view>
#include <vector>

namespace {
// A bounded second round catches identities exposed by propagation through
// guest joins without turning this tool into an unbounded rewrite loop.
constexpr unsigned kMaxMbaRounds = 2;

// --unary: wrap every `i64 f(i64, ptr %initial)` as `i64 f(i64)`, passing a
// null state pointer. This is permitted only after optimization proves that
// the initial memory parameter is unused. Never fill an observable input
// with zero. Returns false (after printing why) if a function does not fit.
bool remove_unused_initial_state(llvm::Module &module, llvm::LLVMContext &context) {
    std::vector<llvm::Function *> functions;
    for (auto &fn : module) if (!fn.isDeclaration()) functions.push_back(&fn);
    for (auto *fn : functions) {
        if (fn->arg_size() != 2 || !fn->getReturnType()->isIntegerTy(64) ||
            !fn->getArg(0)->getType()->isIntegerTy(64) ||
            !fn->getArg(1)->getType()->isPointerTy() ||
            fn->getArg(1)->getName() != "initial" || !fn->getArg(1)->use_empty()) {
            std::println(stderr, "{}: cannot remove an observable or unrecognized initial-state parameter", fn->getName().str());
            return false;
        }
        auto name = fn->getName().str();
        fn->setName(name + ".state");
        fn->setLinkage(llvm::GlobalValue::InternalLinkage);
        fn->addFnAttr(llvm::Attribute::AlwaysInline);
        auto *type = llvm::FunctionType::get(fn->getReturnType(), {fn->getArg(0)->getType()}, false);
        auto *wrapper = llvm::Function::Create(type, llvm::GlobalValue::ExternalLinkage, name, module);
        wrapper->getArg(0)->setName("argument");
        llvm::IRBuilder<> builder(llvm::BasicBlock::Create(context, "entry", wrapper));
        builder.CreateRet(builder.CreateCall(fn, {wrapper->getArg(0),
            llvm::ConstantPointerNull::get(llvm::cast<llvm::PointerType>(fn->getArg(1)->getType()))}));
    }
    return true;
}
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 4 || (argc == 4 && std::string_view(argv[3]) != "--unary")) {
        std::println(stderr, "usage: taroo-irclean <input.ll> <output.ll> [--unary]");
        return 1;
    }
    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseIRFile(argv[1], diagnostic, context);
    if (!module) { diagnostic.print(argv[0], llvm::errs()); return 1; }
    if (llvm::verifyModule(*module, &llvm::errs())) return 1;
    std::size_t before = 0, after = 0, rewrites = 0;
    for (const auto &fn : *module) before += taroo::lift::ir_stats(fn).instructions;
    taroo::lift::optimize(*module);
    for (unsigned round = 0; round < kMaxMbaRounds; ++round) {
        auto result = taroo::analysis::simplify_mba(*module);
        if (!result) { std::println(stderr, "{}", result.error().message); return 1; }
        rewrites += *result;
        if (!*result) break;
        taroo::lift::optimize(*module);
    }
    auto proofs = taroo::analysis::simplify_predicates(*module);
    if (!proofs) { std::println(stderr, "{}", proofs.error().message); return 1; }
    if (!proofs->empty()) taroo::lift::optimize(*module);
    if (argc == 4) {
        if (!remove_unused_initial_state(*module, context)) return 1;
        taroo::lift::optimize(*module);
    }
    if (llvm::verifyModule(*module, &llvm::errs())) return 1;
    for (const auto &fn : *module) {
        if (fn.isDeclaration()) continue;
        auto stats = taroo::lift::ir_stats(fn);
        after += stats.instructions;
        std::println("{}: {} instructions, {} blocks, {} loads, {} stores",
                     fn.getName().str(), stats.instructions, stats.blocks, stats.loads, stats.stores);
    }
    std::error_code error;
    llvm::raw_fd_ostream output(argv[2], error);
    if (error) { std::println(stderr, "{}", error.message()); return 1; }
    module->print(output, nullptr);
    output.flush();
    if (output.has_error()) { std::println(stderr, "LLVM output write failed"); return 1; }
    std::println("{} -> {} instructions; {} MBA rewrites", before, after, rewrites);
    llvm::raw_fd_ostream proof_output(std::string(argv[2]) + ".proofs.json", error);
    if (error) { std::println(stderr, "{}", error.message()); return 1; }
    llvm::json::OStream json(proof_output, 2);
    json.object([&] {
        json.attribute("schema", "taroo.predicate_proofs.v1");
        json.attribute("scope", "All bit-vector inputs, without source or path assumptions");
        json.attributeArray("proofs", [&] {
            for (const auto &proof : *proofs) json.object([&] {
                json.attribute("function", proof.function);
                json.attribute("before", proof.before);
                json.attribute("after", proof.after);
            });
        });
    });
    proof_output.flush();
    if (proof_output.has_error()) { std::println(stderr, "predicate proof output write failed"); return 1; }
    std::println("{} predicate replacements proved equivalent", proofs->size());
}
