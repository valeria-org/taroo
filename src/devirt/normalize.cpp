// Simplifying a symbolic expression by a round trip through LLVM.
//
// normalize_expression_llvm emits a pure bitwright expression DAG as one LLVM
// function over its input symbols, runs the O3 pipeline on it, and lowers
// the single resulting block back into bitwright. Anything the round trip
// cannot express (a limit, an unsupported instruction, more than one block)
// leaves the expression unchanged. Results are memoized per arena.

#include "symbolic.hpp"
#if TAROO_HAS_BITWRIGHT
#include <llvm/Analysis/CGSCCPassManager.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Passes/PassBuilder.h>

namespace taroo::devirt {
namespace {

// Normalized results kept per arena. Long call-chain captures reuse many
// more than 1024 immutable roots, but the cache must stay bounded.
constexpr std::size_t kMaxNormalizedCacheEntries = 65536;

struct RoundTrip {
    // Some obfuscated functions carry DAGs slightly above 262K nodes. Retain
    // a finite work bound while allowing those roots to reach scalarization.
    static constexpr std::size_t max_nodes = 524288;
    // Widest value translated either way (an AVX-512 register).
    static constexpr unsigned max_width = 512;
    // Recursion depth bound for emit/lower, which walk operands natively.
    static constexpr unsigned max_depth = 512;
    // O3 runs: scalarizing packed lanes exposes identities only to a second.
    static constexpr unsigned o3_rounds = 2;
    SymbolicArena &arena;
    llvm::LLVMContext context;
    llvm::Module module{"pure_expression", context};
    llvm::IRBuilder<> builder{context};
    std::map<std::uint64_t, llvm::Value *> emitted;
    std::map<llvm::Value *, bw::Expr> lowered;

    llvm::Value *emit(bw::Expr e, unsigned depth = 0) {
        if (auto it = emitted.find(e.raw()); it != emitted.end()) return it->second;
        if (depth > max_depth || emitted.size() > max_nodes || e.width() > max_width) return nullptr;
        auto node = e.node();
        std::vector<llvm::Value *> a;
        for (auto child : node.children) {
            auto *v = emit(child, depth + 1);
            if (!v) return nullptr;
            a.push_back(v);
        }
        auto *type = builder.getIntNTy(e.width());
        auto constant = [&](std::uint64_t x) { return llvm::ConstantInt::get(type, x); };
        llvm::Value *v = nullptr;
        switch (node.kind) {
        case bw::Kind::Const: v = llvm::ConstantInt::get(context, SymbolicArena::integer(*e.value())); break;
        case bw::Kind::Binary:
            switch (static_cast<bw::BinOp>(node.op)) {
            case bw::BinOp::Add: v = builder.CreateAdd(a[0],a[1]); break;
            case bw::BinOp::Sub: v = builder.CreateSub(a[0],a[1]); break;
            case bw::BinOp::Mul: v = builder.CreateMul(a[0],a[1]); break;
            case bw::BinOp::And: v = builder.CreateAnd(a[0],a[1]); break;
            case bw::BinOp::Or: v = builder.CreateOr(a[0],a[1]); break;
            case bw::BinOp::Xor: v = builder.CreateXor(a[0],a[1]); break;
            case bw::BinOp::UDiv: case bw::BinOp::URem: {
                // Do not introduce LLVM division poison into a total DAG.
                auto *denominator = llvm::dyn_cast<llvm::ConstantInt>(a[1]);
                if (!denominator || denominator->isZero()) return nullptr;
                v = static_cast<bw::BinOp>(node.op) == bw::BinOp::UDiv
                    ? builder.CreateUDiv(a[0],a[1]) : builder.CreateURem(a[0],a[1]);
                break;
            }
            case bw::BinOp::Shl: case bw::BinOp::LShr: case bw::BinOp::AShr: {
                auto op = static_cast<bw::BinOp>(node.op);
                auto *ok = builder.CreateICmpULT(a[1],constant(e.width()));
                auto *shift = op == bw::BinOp::Shl ? builder.CreateShl(a[0],a[1])
                    : op == bw::BinOp::LShr ? builder.CreateLShr(a[0],a[1]) : builder.CreateAShr(a[0],a[1]);
                auto *other = op == bw::BinOp::AShr ? builder.CreateAShr(a[0],constant(e.width()-1)) : constant(0);
                v = builder.CreateSelect(ok,shift,other);
                break;
            }
            case bw::BinOp::RotL: case bw::BinOp::RotR:
                v = builder.CreateIntrinsic(type, static_cast<bw::BinOp>(node.op) == bw::BinOp::RotL
                    ? llvm::Intrinsic::fshl : llvm::Intrinsic::fshr, {a[0],a[0],a[1]}); break;
            default: return nullptr;
            }
            break;
        case bw::Kind::Unary:
            switch (static_cast<bw::UnOp>(node.op)) {
            case bw::UnOp::Not: v = builder.CreateNot(a[0]); break;
            case bw::UnOp::Neg: v = builder.CreateNeg(a[0]); break;
            case bw::UnOp::Popcnt: v = builder.CreateIntrinsic(type,llvm::Intrinsic::ctpop,{a[0]}); break;
            case bw::UnOp::Clz: v = builder.CreateIntrinsic(type,llvm::Intrinsic::ctlz,{a[0],builder.getFalse()}); break;
            case bw::UnOp::Ctz: v = builder.CreateIntrinsic(type,llvm::Intrinsic::cttz,{a[0],builder.getFalse()}); break;
            case bw::UnOp::Bswap: v = builder.CreateIntrinsic(type,llvm::Intrinsic::bswap,{a[0]}); break;
            case bw::UnOp::BitRev: v = builder.CreateIntrinsic(type,llvm::Intrinsic::bitreverse,{a[0]}); break;
            default: return nullptr;
            }
            break;
        case bw::Kind::Compare: {
            llvm::CmpInst::Predicate predicate;
            switch (static_cast<bw::CmpOp>(node.op)) {
#define CMP(OP, LLVMOP) case bw::CmpOp::OP: predicate=llvm::CmpInst::LLVMOP; break;
            CMP(Eq, ICMP_EQ) CMP(Ne, ICMP_NE) CMP(Ult, ICMP_ULT) CMP(Ule, ICMP_ULE)
            CMP(Ugt, ICMP_UGT) CMP(Uge, ICMP_UGE) CMP(Slt, ICMP_SLT) CMP(Sle, ICMP_SLE)
            CMP(Sgt, ICMP_SGT) CMP(Sge, ICMP_SGE)
#undef CMP
            default: return nullptr;
            }
            v = builder.CreateICmp(predicate,a[0],a[1]); break;
        }
        case bw::Kind::Zext: v = builder.CreateZExt(a[0],type); break;
        case bw::Kind::Sext: v = builder.CreateSExt(a[0],type); break;
        case bw::Kind::Extract:
            v = builder.CreateTrunc(builder.CreateLShr(a[0],node.lo),type); break;
        case bw::Kind::Concat:
            v = builder.CreateOr(builder.CreateShl(builder.CreateZExt(a[0],type),
                node.children[1].width()),builder.CreateZExt(a[1],type)); break;
        case bw::Kind::Select: v = builder.CreateSelect(a[0],a[1],a[2]); break;
        default: return nullptr;
        }
        emitted.emplace(e.raw(),v);
        return v;
    }

    bw::Expr lower(llvm::Value *v, unsigned depth = 0) {
        if (auto it=lowered.find(v); it!=lowered.end()) return it->second;
        if (depth > max_depth || lowered.size() > max_nodes || !v->getType()->isIntegerTy()) return {};
        const auto width=static_cast<std::uint16_t>(v->getType()->getIntegerBitWidth());
        if (width > max_width) return {};
        if (auto *constant=llvm::dyn_cast<llvm::ConstantInt>(v)) return arena.constant(constant->getValue());
        auto *inst=llvm::dyn_cast<llvm::Instruction>(v);
        if (!inst) return {}; // poison, undef, and new inputs never become leaves
        auto input=[&](unsigned i) { return lower(inst->getOperand(i),depth+1); };
        bw::Expr out;
        if (auto *bin=llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
            auto a=input(0), b=input(1);
            if (!a || !b) return {};
            switch (bin->getOpcode()) {
#define BIN(OP, BWOP) case llvm::Instruction::OP: out=a.bin(bw::BinOp::BWOP,b); break;
            BIN(Add,Add) BIN(Sub,Sub) BIN(Mul,Mul) BIN(And,And) BIN(Or,Or) BIN(Xor,Xor)
            BIN(Shl,Shl) BIN(LShr,LShr) BIN(AShr,AShr)
#undef BIN
            case llvm::Instruction::UDiv: case llvm::Instruction::URem:
                if (auto value=b.value(); value && !SymbolicArena::integer(*value).isZero())
                    out=bin->getOpcode()==llvm::Instruction::UDiv ? a.udiv(b) : a.urem(b);
                break;
            default: break;
            }
        } else if (auto *cast=llvm::dyn_cast<llvm::CastInst>(inst)) {
            auto a=input(0); if (!a) return {};
            switch (cast->getOpcode()) {
            case llvm::Instruction::Trunc: out=a.trunc(width); break;
            case llvm::Instruction::ZExt: out=a.zext(width); break;
            case llvm::Instruction::SExt: out=a.sext(width); break;
            default: break;
            }
        } else if (auto *cmp=llvm::dyn_cast<llvm::ICmpInst>(inst)) {
            auto a=input(0), b=input(1); if (!a || !b) return {};
            switch (cmp->getPredicate()) {
#define CMP(OP, BWOP) case llvm::CmpInst::OP: out=a.cmp(bw::CmpOp::BWOP,b); break;
            CMP(ICMP_EQ,Eq) CMP(ICMP_NE,Ne) CMP(ICMP_ULT,Ult) CMP(ICMP_ULE,Ule)
            CMP(ICMP_UGT,Ugt) CMP(ICMP_UGE,Uge) CMP(ICMP_SLT,Slt) CMP(ICMP_SLE,Sle)
            CMP(ICMP_SGT,Sgt) CMP(ICMP_SGE,Sge)
#undef CMP
            default: break;
            }
        } else if (auto *select=llvm::dyn_cast<llvm::SelectInst>(inst)) {
            auto c=input(0), a=input(1), b=input(2);
            if (c && a && b) out=c.select(a,b);
        } else if (auto *call=llvm::dyn_cast<llvm::IntrinsicInst>(inst)) {
            auto a=lower(call->getArgOperand(0),depth+1); if (!a) return {};
            switch (call->getIntrinsicID()) {
            case llvm::Intrinsic::ctpop: out=a.popcnt(); break;
            case llvm::Intrinsic::ctlz: out=a.clz(); break;
            case llvm::Intrinsic::cttz: out=a.ctz(); break;
            case llvm::Intrinsic::bswap: out=a.bswap(); break;
            case llvm::Intrinsic::bitreverse: out=a.bitrev(); break;
            case llvm::Intrinsic::abs: {
                auto *poison_min = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1));
                if (poison_min && poison_min->isZero())
                    out=a.slt(a.constant(0)).select(-a,a);
                break;
            }
            case llvm::Intrinsic::usub_sat: {
                auto b=lower(call->getArgOperand(1),depth+1);
                if (b) out=a.ult(b).select(a.constant(0),a-b);
                break;
            }
            case llvm::Intrinsic::uadd_sat: {
                auto b=lower(call->getArgOperand(1),depth+1);
                if (b) { auto sum=a+b; out=sum.ult(a).select(~a.constant(0),sum); }
                break;
            }
            case llvm::Intrinsic::fshl: case llvm::Intrinsic::fshr: {
                auto b=lower(call->getArgOperand(1),depth+1), n=lower(call->getArgOperand(2),depth+1);
                if (!b || !n) break;
                const bool left=call->getIntrinsicID()==llvm::Intrinsic::fshl;
                if (a==b) out=left ? a.rotl(n) : a.rotr(n);
                else { auto size=n.constant(width), by=n.urem(size);
                    out=left ? (a<<by)|(b>>(size-by)) : (a<<(size-by))|(b>>by); }
                break;
            }
            case llvm::Intrinsic::umin: case llvm::Intrinsic::umax:
            case llvm::Intrinsic::smin: case llvm::Intrinsic::smax: {
                auto b=lower(call->getArgOperand(1),depth+1); if (!b) break;
                switch (call->getIntrinsicID()) {
                case llvm::Intrinsic::umin: out=a.ult(b).select(a,b); break;
                case llvm::Intrinsic::umax: out=a.ugt(b).select(a,b); break;
                case llvm::Intrinsic::smin: out=a.slt(b).select(a,b); break;
                default: out=a.sgt(b).select(a,b); break;
                }
                break;
            }
            default: break;
            }
        }
        lowered.emplace(v,out);
        return out;
    }

    bw::Expr run(bw::Expr root) {
        std::map<std::uint64_t,bw::Expr> leaves;
        std::set<std::uint64_t> seen;
        std::vector<bw::Expr> order;
        std::vector<std::pair<bw::Expr,bool>> work{{root,false}};
        while (!work.empty()) {
            auto [e,expanded]=work.back(); work.pop_back();
            if (expanded) { order.push_back(e); continue; }
            if (!seen.insert(e.raw()).second) continue;
            if (seen.size()>max_nodes || e.width()>max_width) return root;
            if (e.kind()==bw::Kind::Symbol) leaves.emplace(e.raw(),e);
            work.emplace_back(e,true);
            for (auto child:e.children()) work.emplace_back(child,false);
        }
        std::vector<llvm::Type *> types;
        for (auto [id,e]:leaves) types.push_back(builder.getIntNTy(e.width()));
        auto *fn=llvm::Function::Create(llvm::FunctionType::get(builder.getIntNTy(root.width()),types,false),
            llvm::GlobalValue::ExternalLinkage,"expression",module);
        unsigned index=0;
        for (auto [id,e]:leaves) { auto *arg=fn->getArg(index++); emitted[id]=arg; lowered[arg]=e; }
        builder.SetInsertPoint(llvm::BasicBlock::Create(context,"entry",fn));
        // Children are emitted first. Very deep native expressions therefore
        // require a bounded worklist rather than native-stack recursion.
        for (auto e:order) if (!emit(e)) return root;
        auto *value=emitted.at(root.raw());
        builder.CreateRet(value);
        if (llvm::verifyModule(module)) return root;
        llvm::LoopAnalysisManager lam;
        llvm::FunctionAnalysisManager fam;
        llvm::CGSCCAnalysisManager cgam;
        llvm::ModuleAnalysisManager mam;
        llvm::PipelineTuningOptions tuning;
        tuning.LoopVectorization=tuning.SLPVectorization=false;
        llvm::PassBuilder pb(nullptr,tuning);
        pb.registerModuleAnalyses(mam); pb.registerCGSCCAnalyses(cgam);
        pb.registerFunctionAnalyses(fam); pb.registerLoopAnalyses(lam);
        pb.crossRegisterProxies(lam,fam,cgam,mam);
        // Scalarizing packed lanes can expose identities only after the first
        // pipeline has completed. Construct each pipeline afresh: the module
        // inliner consumes its nested pass manager during a run.
        for (unsigned round=0;round<o3_rounds;++round) {
            auto passes=pb.buildPerModuleDefaultPipeline(llvm::OptimizationLevel::O3);
            passes.run(module,mam);
        }
        fn=module.getFunction("expression");
        if (!fn || fn->size()!=1 || llvm::verifyModule(module)) return root;
        auto *ret=llvm::dyn_cast<llvm::ReturnInst>(fn->front().getTerminator());
        if (!ret) return root;
        // A verified single block is in SSA dependency order. Cache each
        // integer instruction before lowering its users, including deep DAGs.
        for (auto &inst:fn->front()) {
            if (&inst==ret) break;
            if (!inst.getType()->isIntegerTy() || !lower(&inst)) return root;
        }
        auto result=lower(ret->getReturnValue());
        return result ? result : root;
    }
};
} // namespace

bw::Expr normalize_expression_llvm(SymbolicArena &arena,bw::Expr value) {
    if (!value) return value;
    if (auto found=arena.llvm_normalized.find(value.raw());found!=arena.llvm_normalized.end()) return found->second;
    RoundTrip transform{arena};
    auto result=transform.run(value);
    // Long call-chain captures reuse many more than 1024 immutable roots.
    // Keep the cache bounded, but avoid re-running O3 for every saved register
    // after ordinary address normalization has filled the initial entries.
    if (arena.llvm_normalized.size()<kMaxNormalizedCacheEntries) arena.llvm_normalized.emplace(value.raw(),result);
    return result;
}
} // namespace taroo::devirt
#endif
