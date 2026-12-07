// LLVM's default optimization pipeline over lifted code, and IR counters
// (see taroo/lift/optimize.hpp).

#include "taroo/lift/optimize.hpp"

#include <llvm/Analysis/CGSCCPassManager.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>

namespace taroo::lift {

void optimize(llvm::Module &module, OptLevel level) {
    llvm::LoopAnalysisManager lam;
    llvm::FunctionAnalysisManager fam;
    llvm::CGSCCAnalysisManager cgam;
    llvm::ModuleAnalysisManager mam;
    llvm::PassBuilder pb;
    pb.registerModuleAnalyses(mam);
    pb.registerCGSCCAnalyses(cgam);
    pb.registerFunctionAnalyses(fam);
    pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam, fam, cgam, mam);

    llvm::OptimizationLevel opt = llvm::OptimizationLevel::O2;
    if (level == OptLevel::O1) opt = llvm::OptimizationLevel::O1;
    if (level == OptLevel::O3) opt = llvm::OptimizationLevel::O3;
    llvm::ModulePassManager mpm = pb.buildPerModuleDefaultPipeline(opt);
    mpm.run(module, mam);
}

IrStats ir_stats(const llvm::Function &function) {
    IrStats stats;
    for (const llvm::BasicBlock &block : function) {
        ++stats.blocks;
        for (const llvm::Instruction &inst : block) {
            ++stats.instructions;
            if (llvm::isa<llvm::LoadInst>(inst)) ++stats.loads;
            if (llvm::isa<llvm::StoreInst>(inst)) ++stats.stores;
            if (llvm::isa<llvm::CallInst>(inst)) ++stats.calls;
        }
    }
    return stats;
}

} // namespace taroo::lift
