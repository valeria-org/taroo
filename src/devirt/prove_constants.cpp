// Proving symbolic subexpressions constant with Z3.
//
// prove_expression_constants walks an expression DAG bottom-up, translating
// each node to a Z3 bit-vector term. For every non-leaf node it first
// substitutes four fixed sample inputs; only a node that comes out as the
// same numeral every time is sent to the solver, which must show
// `node != candidate` UNSAT before the node is replaced by that constant.
// Samples only reject; SAT or UNKNOWN never authorizes a replacement. Proofs
// are remembered in the arena and can be recorded as SMT-LIB queries, which
// ConstantProofCache revalidates.

#include "taroo/devirt/expression.hpp"
#include "symbolic.hpp"
#if TAROO_HAS_Z3 && TAROO_HAS_BITWRIGHT
#include <z3++.h>
#include <llvm/ADT/SmallString.h>
#include <chrono>

namespace taroo::devirt {
namespace {
// Largest DAG (distinct nodes) and widest value the prover translates; any
// larger expression is returned unchanged.
constexpr std::size_t kMaxProofNodes = 8192;
constexpr unsigned kMaxProofWidth = 512;
// Wall-clock budget for proving intermediate nodes of one expression. The
// root always gets its own check (root_timeout_ms) even after it runs out.
constexpr auto kProofBudget = std::chrono::seconds(15);
// Solver timeout for one intermediate node's query.
constexpr unsigned kSubexpressionTimeoutMs = 2000;

// No native state, path guards, input facts or host CPU values enter this
// translation. Unsupported operations abort the transformation unchanged.
struct ConstantProver {
    SymbolicArena &arena;
    std::vector<ConstantProof> *proofs;
    unsigned root_timeout_ms = 5000;
    const ConstantProofCache *cache = nullptr;
    z3::context ctx;
    z3::expr_vector symbols{ctx};
    std::array<z3::expr_vector,4> samples{{{ctx},{ctx},{ctx},{ctx}}};
    std::map<std::uint64_t,z3::expr> values;
    std::map<std::uint64_t,bw::Expr> rewritten;

    z3::expr numeral(const llvm::APInt &value) {
        llvm::SmallString<160> text;
        value.toString(text,10,false);
        return ctx.bv_val(text.c_str(),value.getBitWidth());
    }
    z3::expr boolean(const z3::expr &value) {
        return z3::ite(value,ctx.bv_val(1,1),ctx.bv_val(0,1));
    }
    std::pair<z3::expr,bw::Expr> build(bw::Expr e) {
        auto n=e.node();
        std::vector<z3::expr> a;
        std::vector<bw::Expr> b;
        for (auto child:n.children) {
            a.push_back(values.at(child.raw())); b.push_back(rewritten.at(child.raw()));
        }
        switch(n.kind) {
        case bw::Kind::Const: return {numeral(SymbolicArena::integer(*e.value())),e};
        case bw::Kind::Symbol: {
            auto v=ctx.bv_const(("input_"+std::to_string(e.raw())).c_str(),e.width());
            symbols.push_back(v);
            const std::uint64_t seeds[]{0,~0ull,0x13579bdf2468ace0ull,0xdeadbeefcafef00dull};
            // Seeds are 64-bit patterns cut or zero-extended to the symbol's
            // width; APInt(width, seed) would assert for narrow widths.
            for(unsigned i=0;i<4;++i) {
                const auto seed=i==1 ? llvm::APInt::getAllOnes(e.width())
                                     : llvm::APInt(64,seeds[i]).zextOrTrunc(e.width());
                samples[i].push_back(numeral(seed));
            }
            return {v,e};
        }
        case bw::Kind::Binary: {
            auto op=static_cast<bw::BinOp>(n.op);
            z3::expr v(ctx);
            switch(op) {
            case bw::BinOp::Add:v=a[0]+a[1];break;
            case bw::BinOp::Sub:v=a[0]-a[1];break;
            case bw::BinOp::Mul:v=a[0]*a[1];break;
            case bw::BinOp::And:v=a[0]&a[1];break;
            case bw::BinOp::Or:v=a[0]|a[1];break;
            case bw::BinOp::Xor:v=a[0]^a[1];break;
            case bw::BinOp::Shl:v=z3::shl(a[0],a[1]);break;
            case bw::BinOp::LShr:v=z3::lshr(a[0],a[1]);break;
            case bw::BinOp::AShr:v=z3::ashr(a[0],a[1]);break;
            case bw::BinOp::RotL:v=a[0].ext_rotate_left(a[1]);break;
            case bw::BinOp::RotR:v=a[0].ext_rotate_right(a[1]);break;
            // Only nonzero literal divisors are translated; no host or LLVM
            // zero-divisor convention can accidentally become a theorem.
            case bw::BinOp::UDiv:case bw::BinOp::URem:
                if(!b[1].value() || SymbolicArena::integer(*b[1].value()).isZero())
                    throw std::runtime_error("unsupported divisor");
                v=op==bw::BinOp::UDiv ? z3::udiv(a[0],a[1]) : z3::urem(a[0],a[1]);break;
            default:throw std::runtime_error("unsupported binary operation");
            }
            return {v,b[0].bin(op,b[1])};
        }
        case bw::Kind::Compare: {
            auto op=static_cast<bw::CmpOp>(n.op);
            z3::expr v(ctx);
            switch(op) {
            case bw::CmpOp::Eq:v=a[0]==a[1];break;
            case bw::CmpOp::Ne:v=a[0]!=a[1];break;
            case bw::CmpOp::Ult:v=z3::ult(a[0],a[1]);break;
            case bw::CmpOp::Ule:v=z3::ule(a[0],a[1]);break;
            case bw::CmpOp::Ugt:v=z3::ugt(a[0],a[1]);break;
            case bw::CmpOp::Uge:v=z3::uge(a[0],a[1]);break;
            case bw::CmpOp::Slt:v=a[0]<a[1];break;
            case bw::CmpOp::Sle:v=a[0]<=a[1];break;
            case bw::CmpOp::Sgt:v=a[0]>a[1];break;
            case bw::CmpOp::Sge:v=a[0]>=a[1];break;
            default:throw std::runtime_error("unsupported comparison");
            }
            return {boolean(v),b[0].cmp(op,b[1])};
        }
        case bw::Kind::Unary: {
            auto op=static_cast<bw::UnOp>(n.op);
            z3::expr v(ctx);
            if(op==bw::UnOp::Not) v=~a[0];
            else if(op==bw::UnOp::Neg) v=-a[0];
            else if(op==bw::UnOp::Clz || op==bw::UnOp::Ctz) {
                v=ctx.bv_val(e.width(),e.width());
                for(unsigned i=0;i<e.width();++i) {
                    const unsigned bit=op==bw::UnOp::Clz ? i : e.width()-1-i;
                    const unsigned count=op==bw::UnOp::Clz ? e.width()-1-bit : bit;
                    v=z3::ite(a[0].extract(bit,bit)==ctx.bv_val(1,1),ctx.bv_val(count,e.width()),v);
                }
            }
            else if(op==bw::UnOp::Popcnt) {
                v=ctx.bv_val(0,e.width());
                for(unsigned bit=0;bit<e.width();++bit)
                    v=v+z3::zext(a[0].extract(bit,bit),e.width()-1);
            } else if(op==bw::UnOp::Bswap || op==bw::UnOp::BitRev) {
                unsigned lane=op==bw::UnOp::Bswap ? 8 : 1;
                if(e.width()%lane) throw std::runtime_error("unsupported byte width");
                v=a[0].extract(lane-1,0);
                for(unsigned bit=lane;bit<e.width();bit+=lane)
                    v=z3::concat(v,a[0].extract(bit+lane-1,bit));
            } else throw std::runtime_error("unsupported unary operation");
            return {v,b[0].un(op)};
        }
        case bw::Kind::Zext:return {z3::zext(a[0],e.width()-n.children[0].width()),b[0].zext(e.width())};
        case bw::Kind::Sext:return {z3::sext(a[0],e.width()-n.children[0].width()),b[0].sext(e.width())};
        case bw::Kind::Extract:return {a[0].extract(n.lo+e.width()-1,n.lo),b[0].extract(n.lo,e.width())};
        case bw::Kind::Concat:return {z3::concat(a[0],a[1]),b[0].concat(b[1])};
        case bw::Kind::Select:return {z3::ite(a[0]!=0,a[1],a[2]),b[0].select(b[1],b[2])};
        default:throw std::runtime_error("unsupported node");
        }
    }

    bw::Expr run(bw::Expr root) {
        std::vector<std::pair<bw::Expr,bool>> work{{root,false}};
        std::vector<bw::Expr> order;
        std::set<std::uint64_t> seen;
        while(!work.empty()) {
            auto [e,expanded]=work.back();work.pop_back();
            if(expanded) {order.push_back(e);continue;}
            if(!seen.insert(e.raw()).second) continue;
            if(seen.size()>kMaxProofNodes || e.width()>kMaxProofWidth) return root;
            work.emplace_back(e,true);
            for(auto child:e.children()) work.emplace_back(child,false);
        }
        auto deadline=std::chrono::steady_clock::now()+kProofBudget;
        for(auto e:order) {
            auto [value,replacement]=build(e);
            if(auto it=arena.proved_constants.find(e.raw());it!=arena.proved_constants.end()) {
                replacement=it->second;
                value=numeral(SymbolicArena::integer(*replacement.value()));
            } else if(e.kind()!=bw::Kind::Const && e.kind()!=bw::Kind::Symbol &&
                      (e==root || std::chrono::steady_clock::now()<deadline)) {
                auto candidate=value.substitute(symbols,samples[0]).simplify();
                bool consistent=candidate.is_numeral();
                for(unsigned i=1;i<4 && consistent;++i)
                    consistent=(value.substitute(symbols,samples[i]).simplify()==candidate).simplify().is_true();
                // Concrete probes are only a rejection filter. SAT/UNKNOWN
                // never authorize replacement, including rare counterexamples.
                if(consistent) {
                    z3::solver solver(ctx,"QF_BV");
                    // The root benefits from every earlier lemma and decides
                    // whether native evaluation can proceed. Reserve a final
                    // bounded check even when intermediate proof work ran out.
                    solver.set("timeout",e==root ? root_timeout_ms : kSubexpressionTimeoutMs);
                    solver.add(value!=candidate);
                    const auto query=cache ? solver.to_smt2() : std::string{};
                    if((cache && cache->contains(query)) || solver.check()==z3::unsat) {
                        std::string decimal;
                        candidate.is_numeral(decimal);
                        replacement=arena.constant(llvm::APInt(e.width(),decimal,10));
                        if(proofs) proofs->push_back({e.raw(),e.width(),decimal,cache ? query : solver.to_smt2()});
                        arena.proved_constants.emplace(e.raw(),replacement);
                        value=candidate;
                    }
                }
            }
            values.emplace(e.raw(),value);
            rewritten.emplace(e.raw(),replacement);
        }
        return rewritten.at(root.raw());
    }
};
}
bool constant_proving_available() noexcept {return true;}
bool ConstantProofCache::validate(std::string_view query,unsigned timeout_ms) {
    if(queries_.contains(query)) return true;
    try {
        z3::context context;
        z3::solver solver(context,"QF_BV");
        solver.set("timeout",timeout_ms);
        const std::string text(query);
        solver.from_string(text.c_str());
        if(solver.check()!=z3::unsat) return false;
        queries_.insert(text);
        return true;
    } catch(const z3::exception &) { return false; }
}
bool ConstantProofCache::contains(std::string_view query) const {
    if(!queries_.contains(query)) return false;
    hits_.fetch_add(1,std::memory_order_relaxed);
    return true;
}
bw::Expr prove_expression_constants(SymbolicArena &arena,bw::Expr value,std::vector<ConstantProof> *proofs,unsigned root_timeout_ms,const ConstantProofCache *cache) {
    if(!value || value.value()) return value;
    try {return ConstantProver{arena,proofs,root_timeout_ms,cache}.run(value);}
    catch(const z3::exception &) {return value;}
    catch(const std::runtime_error &) {return value;}
}
}
#else
namespace taroo::devirt {
bool constant_proving_available() noexcept {return false;}
bool ConstantProofCache::validate(std::string_view,unsigned) {return false;}
bool ConstantProofCache::contains(std::string_view) const {return false;}
#if TAROO_HAS_BITWRIGHT
bw::Expr prove_expression_constants(SymbolicArena &,bw::Expr value,std::vector<ConstantProof> *,unsigned,const ConstantProofCache *) {return value;}
#endif
}
#endif
