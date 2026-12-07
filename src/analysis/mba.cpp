// Arithmetic deobfuscation on LLVM IR, run by lift_clean after memory
// lowering and by taroo-irclean. Lowering turns an integer SSA DAG into a
// bitwright expression whose leaves stand for the values it cannot model;
// bitwright's deobfuscate engine simplifies it; Materializer emits the
// smaller result back as instructions. simplify_predicates instead searches
// for a tiny equivalent of each single-input comparison and replaces it only
// once bitwright has proved the two equal.

#include "taroo/analysis/mba.hpp"

#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/ValueHandle.h>
#include <llvm/Transforms/Utils/Local.h>

#if TAROO_HAS_BITWRIGHT
#include <bitwright.hpp>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <unordered_map>
#include <vector>

namespace taroo::analysis {

#if TAROO_HAS_BITWRIGHT

namespace {

namespace bw = bitwright;

// Lowers LLVM integer values to bit-vector expressions over opaque leaves,
// remembering the LLVM value each leaf stands for so a simplified expression
// can be materialized back.
class Lowering {
public:
    Lowering(bw::Context &cx, unsigned max_bits, bool comparisons = false)
        : cx_(cx), max_bits_(max_bits), comparisons_(comparisons) {}

    // The expression of `value`, or a leaf symbol for anything unsupported.
    // Returns a null Expr only when the value is not an integer in range.
    bw::Expr lower(llvm::Value *value) {
        auto *type = llvm::dyn_cast<llvm::IntegerType>(value->getType());
        if (type == nullptr || type->getBitWidth() < 1 || type->getBitWidth() > max_bits_)
            return bw::Expr{};
        auto width = static_cast<std::uint16_t>(type->getBitWidth());
        if (auto it = memo_.find(value); it != memo_.end()) return it->second;
        bw::Expr result = build(value, width);
        memo_.emplace(value, result);
        return result;
    }

    // The LLVM value leaf `key` stands for (null for a key it never made).
    llvm::Value *leaf(std::uint64_t key) const { return key < leaves_.size() ? leaves_[key] : nullptr; }

private:
    bw::Expr symbol(llvm::Value *value, std::uint16_t width) {
        std::uint64_t key = leaves_.size();
        leaves_.push_back(value);
        return cx_.symbol(key, width);
    }

    // A binary operator bitwright represents, else nullopt.
    static std::optional<bw::BinOp> binop(llvm::Instruction::BinaryOps op) {
        switch (op) {
        case llvm::Instruction::Add: return bw::BinOp::Add;
        case llvm::Instruction::Sub: return bw::BinOp::Sub;
        case llvm::Instruction::Mul: return bw::BinOp::Mul;
        case llvm::Instruction::And: return bw::BinOp::And;
        case llvm::Instruction::Or: return bw::BinOp::Or;
        case llvm::Instruction::Xor: return bw::BinOp::Xor;
        case llvm::Instruction::Shl: return bw::BinOp::Shl;
        case llvm::Instruction::LShr: return bw::BinOp::LShr;
        case llvm::Instruction::AShr: return bw::BinOp::AShr;
        default: return std::nullopt;
        }
    }

    bw::Expr build(llvm::Value *value, std::uint16_t width) {
        if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(value)) {
            const auto &bits = c->getValue();
            return cx_.constant(bw::Value::from_limbs(width,
                {bits.getRawData(), bits.getRawData() + bits.getNumWords()}));
        }
        auto *inst = llvm::dyn_cast<llvm::Instruction>(value);
        if (inst == nullptr) return symbol(value, width);

        if (auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
            if (auto op = binop(bin->getOpcode())) {
                bw::Expr a = lower(bin->getOperand(0)), b = lower(bin->getOperand(1));
                if (a && b) return a.bin(*op, b);
            }
            return symbol(value, width);
        }
        if (auto *cast = llvm::dyn_cast<llvm::CastInst>(inst)) {
            bw::Expr in = lower(cast->getOperand(0));
            if (in) switch (cast->getOpcode()) {
                case llvm::Instruction::ZExt: return in.zext(width);
                case llvm::Instruction::SExt: return in.sext(width);
                case llvm::Instruction::Trunc: return in.trunc(width);
                default: break;
                }
            return symbol(value, width);
        }
        if (auto *sel = llvm::dyn_cast<llvm::SelectInst>(inst)) {
            bw::Expr c = lower(sel->getCondition()), t = lower(sel->getTrueValue()),
                     f = lower(sel->getFalseValue());
            if (c && t && f && c.width() == 1) return c.select(t, f);
            return symbol(value, width);
        }
        if (auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(inst); cmp && comparisons_) {
            auto a = lower(cmp->getOperand(0)), b = lower(cmp->getOperand(1));
            if (a && b) switch (cmp->getPredicate()) {
            case llvm::CmpInst::ICMP_EQ: return a.eq(b);
            case llvm::CmpInst::ICMP_NE: return a.ne(b);
            case llvm::CmpInst::ICMP_ULT: return a.ult(b);
            case llvm::CmpInst::ICMP_ULE: return a.ule(b);
            case llvm::CmpInst::ICMP_UGT: return a.ugt(b);
            case llvm::CmpInst::ICMP_UGE: return a.uge(b);
            case llvm::CmpInst::ICMP_SLT: return a.slt(b);
            case llvm::CmpInst::ICMP_SLE: return a.sle(b);
            case llvm::CmpInst::ICMP_SGT: return a.sgt(b);
            case llvm::CmpInst::ICMP_SGE: return a.sge(b);
            default: break;
            }
        }
        if (auto *intr = llvm::dyn_cast<llvm::IntrinsicInst>(inst)) {
            switch (intr->getIntrinsicID()) {
            case llvm::Intrinsic::umin: case llvm::Intrinsic::umax:
            case llvm::Intrinsic::smin: case llvm::Intrinsic::smax: {
                auto a = lower(intr->getArgOperand(0)), b = lower(intr->getArgOperand(1));
                if (!a || !b) break;
                switch (intr->getIntrinsicID()) {
                case llvm::Intrinsic::umin: return a.ult(b).select(a, b);
                case llvm::Intrinsic::umax: return a.ugt(b).select(a, b);
                case llvm::Intrinsic::smin: return a.slt(b).select(a, b);
                default: return a.sgt(b).select(a, b);
                }
            }
            case llvm::Intrinsic::fshl: case llvm::Intrinsic::fshr: {
                // Only equal source operands are rotations. A general funnel
                // shift must not be modeled as rotating its first operand.
                if (intr->getArgOperand(0) != intr->getArgOperand(1)) break;
                auto a = lower(intr->getArgOperand(0)), n = lower(intr->getArgOperand(2));
                if (a && n) return a.bin(intr->getIntrinsicID() == llvm::Intrinsic::fshl
                    ? bw::BinOp::RotL : bw::BinOp::RotR, n);
                break;
            }
            default: break;
            }
        }
        return symbol(value, width);
    }

    bw::Context &cx_;
    unsigned max_bits_;
    bool comparisons_;
    std::unordered_map<llvm::Value *, bw::Expr> memo_;
    std::vector<llvm::Value *> leaves_;
};

// Rebuilds a bit-vector expression as LLVM instructions before `at`, mapping
// leaves back to their values. Returns nullptr for a node it cannot emit.
class Materializer {
public:
    Materializer(llvm::IRBuilder<> &b, const Lowering &lowering) : b_(b), lowering_(lowering) {}

    llvm::Value *emit(const bw::Expr &e) {
        if (auto found = emitted_.find(e.raw()); found != emitted_.end()) return found->second;
        auto *value = emit_node(e);
        emitted_.emplace(e.raw(), value);
        return value;
    }

private:
    // A bitvector is a DAG, not a tree. Crypto rounds and shared arithmetic
    // must not duplicate their entire dependency history on every use.
    llvm::Value *emit_node(const bw::Expr &e) {
        llvm::Type *type = b_.getIntNTy(e.width());
        switch (e.kind()) {
        case bw::Kind::Const: {
            std::optional<bw::Value> v = e.value();
            if (!v) return nullptr;
            llvm::APInt bits(e.width(), 0);
            for (unsigned i = 0; i * 64 < e.width(); ++i)
                bits.insertBits(v->limb(i), i * 64, std::min<unsigned>(64, e.width() - i * 64));
            return llvm::ConstantInt::get(b_.getContext(), bits);
        }
        case bw::Kind::Symbol: {
            std::optional<std::string> name = e.name();
            if (!name) return nullptr;
            // A u64-keyed symbol prints as "#<key>": read the digits.
            std::size_t digits = name->find_first_of("0123456789");
            if (digits == std::string::npos) return nullptr;
            char *end = nullptr;
            std::uint64_t key = std::strtoull(name->c_str() + digits, &end, 10);
            if (end == name->c_str() + digits) return nullptr;
            return lowering_.leaf(key);
        }
        case bw::Kind::Binary: {
            std::vector<bw::Expr> kids = e.children();
            llvm::Value *a = emit(kids[0]), *bb = emit(kids[1]);
            if (a == nullptr || bb == nullptr) return nullptr;
            return binop(static_cast<bw::BinOp>(e.node().op), a, bb);
        }
        case bw::Kind::Unary: {
            llvm::Value *a = emit(e.children()[0]);
            if (a == nullptr) return nullptr;
            switch (static_cast<bw::UnOp>(e.node().op)) {
            case bw::UnOp::Not: return b_.CreateNot(a);
            case bw::UnOp::Neg: return b_.CreateNeg(a);
            default: return nullptr; // popcnt/clz/ctz/bswap: leave to LLVM intrinsics
            }
        }
        case bw::Kind::Zext:
        case bw::Kind::Sext: {
            llvm::Value *a = emit(e.children()[0]);
            if (a == nullptr) return nullptr;
            return e.kind() == bw::Kind::Zext ? b_.CreateZExt(a, type) : b_.CreateSExt(a, type);
        }
        case bw::Kind::Extract: {
            // bits [lo, lo+width) of the child.
            llvm::Value *a = emit(e.children()[0]);
            if (a == nullptr) return nullptr;
            if (e.node().lo != 0) a = b_.CreateLShr(a, e.node().lo);
            return b_.CreateTrunc(a, type);
        }
        case bw::Kind::Select: {
            std::vector<bw::Expr> kids = e.children();
            llvm::Value *c = emit(kids[0]), *t = emit(kids[1]), *f = emit(kids[2]);
            if (c == nullptr || t == nullptr || f == nullptr) return nullptr;
            return b_.CreateSelect(c, t, f);
        }
        case bw::Kind::Compare: {
            std::vector<bw::Expr> kids = e.children();
            llvm::Value *a = emit(kids[0]), *bb = emit(kids[1]);
            if (a == nullptr || bb == nullptr) return nullptr;
            return compare(static_cast<bw::CmpOp>(e.node().op), a, bb);
        }
        default: return nullptr; // Concat, Ext, Fp: not emitted
        }
    }

    llvm::Value *binop(bw::BinOp op, llvm::Value *a, llvm::Value *b) {
        switch (op) {
        case bw::BinOp::Add: return b_.CreateAdd(a, b);
        case bw::BinOp::Sub: return b_.CreateSub(a, b);
        case bw::BinOp::Mul: return b_.CreateMul(a, b);
        case bw::BinOp::And: return b_.CreateAnd(a, b);
        case bw::BinOp::Or: return b_.CreateOr(a, b);
        case bw::BinOp::Xor: return b_.CreateXor(a, b);
        case bw::BinOp::Shl:
        case bw::BinOp::LShr:
        case bw::BinOp::AShr: return shift(op, a, b);
        case bw::BinOp::UDiv: return b_.CreateUDiv(a, b);
        case bw::BinOp::URem: return b_.CreateURem(a, b);
        case bw::BinOp::SDiv: return b_.CreateSDiv(a, b);
        case bw::BinOp::SRem: return b_.CreateSRem(a, b);
        case bw::BinOp::RotL: return b_.CreateIntrinsic(llvm::Intrinsic::fshl, {a->getType()}, {a, a, b});
        case bw::BinOp::RotR: return b_.CreateIntrinsic(llvm::Intrinsic::fshr, {a->getType()}, {a, a, b});
        default: return nullptr; // mulhi, pdep/pext: leave alone
        }
    }

    // A shift with bitwright's total semantics: an amount of the width or
    // more shifts every bit out (shl, lshr: 0; ashr: the sign fill). LLVM
    // makes such a shift poison, and bitwright may narrow a shift whose
    // amount was in range at the wider width, so an amount not known to be
    // in range is clamped (never poison) and, for shl/lshr, selected away.
    // InstCombine drops the guard when the amount is provably in range.
    llvm::Value *shift(bw::BinOp op, llvm::Value *a, llvm::Value *amount) {
        const unsigned width = a->getType()->getIntegerBitWidth();
        auto emit = [&](llvm::Value *by) -> llvm::Value * {
            switch (op) {
            case bw::BinOp::Shl: return b_.CreateShl(a, by);
            case bw::BinOp::LShr: return b_.CreateLShr(a, by);
            default: return b_.CreateAShr(a, by);
            }
        };
        if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(amount); c && c->getValue().ult(width)) return emit(amount);
        llvm::Value *last = llvm::ConstantInt::get(amount->getType(), width - 1);
        llvm::Value *clamped = b_.CreateBinaryIntrinsic(llvm::Intrinsic::umin, amount, last);
        if (op == bw::BinOp::AShr) return emit(clamped);
        llvm::Value *in_range = b_.CreateICmpULE(amount, last);
        return b_.CreateSelect(in_range, emit(clamped), llvm::Constant::getNullValue(a->getType()));
    }

    llvm::Value *compare(bw::CmpOp op, llvm::Value *a, llvm::Value *b) {
        switch (op) {
        case bw::CmpOp::Eq: return b_.CreateICmpEQ(a, b);
        case bw::CmpOp::Ne: return b_.CreateICmpNE(a, b);
        case bw::CmpOp::Ult: return b_.CreateICmpULT(a, b);
        case bw::CmpOp::Ule: return b_.CreateICmpULE(a, b);
        case bw::CmpOp::Ugt: return b_.CreateICmpUGT(a, b);
        case bw::CmpOp::Uge: return b_.CreateICmpUGE(a, b);
        case bw::CmpOp::Slt: return b_.CreateICmpSLT(a, b);
        case bw::CmpOp::Sle: return b_.CreateICmpSLE(a, b);
        case bw::CmpOp::Sgt: return b_.CreateICmpSGT(a, b);
        case bw::CmpOp::Sge: return b_.CreateICmpSGE(a, b);
        default: return nullptr;
        }
    }

    llvm::IRBuilder<> &b_;
    const Lowering &lowering_;
    std::unordered_map<std::uint64_t, llvm::Value *> emitted_;
};

// A divisor LLVM divides by without UB: a constant other than zero (and, for
// a signed division, other than -1, which overflows on INT_MIN). bitwright
// defines every division; LLVM does not.
bool safe_divisor(const bw::Expr &divisor, bool is_signed) {
    if (divisor.kind() != bw::Kind::Const) return false;
    std::optional<bw::Value> v = divisor.value();
    if (!v) return false;
    bool any = false, all = true;
    for (std::uint16_t i = 0; i < v->width(); ++i) {
        if (v->bit(i))
            any = true;
        else
            all = false;
    }
    return any && !(is_signed && all);
}

// Whether the whole expression can be emitted back to LLVM (only the node
// kinds Materializer::emit handles, and no unrepresentable operators).
bool emittable(const bw::Expr &e, std::set<std::uint64_t> &seen) {
    if (!seen.insert(e.raw()).second) return true;
    switch (e.kind()) {
    case bw::Kind::Const:
    case bw::Kind::Symbol: break;
    case bw::Kind::Binary:
        switch (static_cast<bw::BinOp>(e.node().op)) {
        case bw::BinOp::UMulHi:
        case bw::BinOp::SMulHi:
        case bw::BinOp::Pdep:
        case bw::BinOp::Pext: return false;
        case bw::BinOp::UDiv:
        case bw::BinOp::URem:
        case bw::BinOp::SDiv:
        case bw::BinOp::SRem:
        {
            const auto op = static_cast<bw::BinOp>(e.node().op);
            if (!safe_divisor(e.children()[1], op == bw::BinOp::SDiv || op == bw::BinOp::SRem)) return false;
            break;
        }
        default: break;
        }
        break;
    case bw::Kind::Unary:
        switch (static_cast<bw::UnOp>(e.node().op)) {
        case bw::UnOp::Not:
        case bw::UnOp::Neg: break;
        default: return false;
        }
        break;
    case bw::Kind::Zext:
    case bw::Kind::Sext:
    case bw::Kind::Extract:
    case bw::Kind::Select:
    case bw::Kind::Compare: break;
    default: return false;
    }
    for (const bw::Expr &child : e.children())
        if (!emittable(child, seen)) return false;
    return true;
}

bool emittable(const bw::Expr &e) {
    std::set<std::uint64_t> seen;
    return emittable(e, seen);
}

} // namespace

Result<std::size_t> simplify_mba(llvm::Function &function, const MbaOptions &options) {
    if (function.isDeclaration()) return std::size_t{0};
    std::size_t rewritten = 0;
    try {
        bw::Engine engine = bw::Engine::deobfuscate();
        // One arena per function bounds memory; a huge function that trips
        // the node cap is skipped, not fatal.
        bw::Context cx(1u << 20);
        Lowering lowering(cx, options.max_bits);

        // Candidate roots in RPO, then visited in reverse so consumer/sink
        // expressions are simplified first and subsume the instructions feeding
        // them without re-simplifying every intermediate round prefix.
        std::vector<std::pair<llvm::WeakTrackingVH, bw::Expr>> roots;
        llvm::ReversePostOrderTraversal<llvm::Function *> rpo(&function);
        for (llvm::BasicBlock *block : rpo) {
            for (llvm::Instruction &inst : *block) {
                auto *type = llvm::dyn_cast<llvm::IntegerType>(inst.getType());
                if (type == nullptr || type->getBitWidth() < 2 || type->getBitWidth() > options.max_bits) continue;
                if (!llvm::isa<llvm::BinaryOperator>(inst) && !llvm::isa<llvm::SelectInst>(inst) &&
                    !llvm::isa<llvm::IntrinsicInst>(inst)) continue;
                bw::Expr e = lowering.lower(&inst);
                if (e && e.kind() != bw::Kind::Symbol) roots.emplace_back(&inst, e);
            }
        }

        for (auto it = roots.rbegin(); it != roots.rend(); ++it) {
            auto *inst = llvm::dyn_cast_or_null<llvm::Instruction>(static_cast<llvm::Value *>(it->first));
            if (inst == nullptr || inst->use_empty()) continue;
            const bw::Expr &e = it->second;
            bw::Expr simplified = engine.simplify(e);
            if (simplified.dag_size() + options.min_savings > e.dag_size()) continue;
            if (!emittable(simplified)) continue;
            llvm::IRBuilder<> b(inst);
            llvm::Value *value = Materializer(b, lowering).emit(simplified);
            if (value == nullptr || value == inst) continue;
            inst->replaceAllUsesWith(value);
            if (llvm::isInstructionTriviallyDead(inst))
                llvm::RecursivelyDeleteTriviallyDeadInstructions(inst);
            ++rewritten;
        }
        if (rewritten != 0 && std::getenv("TAROO_DEBUG_MBA"))
            std::fprintf(stderr, "mba: %s: %zu of %zu roots rewritten\n", function.getName().str().c_str(), rewritten,
                         roots.size());
    } catch (const bitwright::Error &) {
        // A node-cap overflow or panic on some value: keep the rewrites
        // already applied (each is sound on its own) and stop.
    }

    // Drop the instructions the rewrites made dead.
    bool changed = true;
    while (changed) {
        changed = false;
        for (llvm::Instruction &inst : llvm::make_early_inc_range(llvm::instructions(function)))
            if (llvm::isInstructionTriviallyDead(&inst)) {
                inst.eraseFromParent();
                changed = true;
            }
    }
    return rewritten;
}

Result<std::size_t> simplify_mba(llvm::Module &module, const MbaOptions &options) {
    std::size_t total = 0;
    for (llvm::Function &function : module) {
        auto count = simplify_mba(function, options);
        if (!count) return count;
        total += *count;
    }
    if (std::getenv("TAROO_DEBUG_MBA")) std::fprintf(stderr, "mba: %zu values rewritten\n", total);
    return total;
}

namespace {

// Limits of the predicate search, which runs on every icmp and must stay cheap.
// Predicates smaller than this are already simple; larger ones cost too much.
constexpr std::size_t kMinPredicateNodes = 5;
constexpr std::size_t kMaxPredicateNodes = 32;
// At most this many variables (the symbol and its extracts).
constexpr std::size_t kMaxPredicateVariables = 3;
// Candidate constants above this are not tried.
constexpr std::uint64_t kMaxCandidateConstant = 65536;
// (variable, constant, comparison) candidates tried per predicate.
constexpr unsigned kMaxCandidateAttempts = 256;
// bitwright::equivalent's search budget per candidate.
constexpr std::uint64_t kProofBudget = 20000;
// Pseudo-random test points (on top of those near the constants), from an
// LCG (Knuth's MMIX constants) seeded with the golden-ratio constant.
constexpr unsigned kRandomTestPoints = 24;

// The inputs of a predicate: its symbols, its variables (the symbols and
// extracts of them) and the constants worth trying against them.
struct PredicateInputs {
    std::set<std::uint64_t> symbols;
    std::vector<bw::Expr> variables;
    std::set<std::uint64_t> constants{0, 1};
};

PredicateInputs collect_inputs(const bw::Expr &expression) {
    PredicateInputs in;
    std::set<std::uint64_t> seen;
    std::vector<bw::Expr> pending{expression};
    while (!pending.empty()) {
        auto node = pending.back();
        pending.pop_back();
        if (!seen.insert(node.raw()).second) continue;
        if (node.kind() == bw::Kind::Symbol) {
            in.symbols.insert(node.raw());
            in.variables.push_back(node);
        } else if (node.kind() == bw::Kind::Extract && node.children()[0].kind() == bw::Kind::Symbol)
            in.variables.push_back(node);
        else if (node.kind() == bw::Kind::Const && node.width() <= 64) {
            std::uint64_t value = node.value()->limb(0);
            std::uint64_t mask = node.width() == 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << node.width()) - 1;
            // Boundaries may be negated or biased by the sign bit.
            // Pattern matching proposes constants; only proof can
            // authorize replacement of the original predicate.
            for (auto candidate : {value, (std::uint64_t{0} - value) & mask,
                 value & (mask >> 1), (std::uint64_t{0} - value) & (mask >> 1)})
                for (auto neighbor : {candidate, (candidate + 1) & mask, (candidate - 1) & mask})
                    if (neighbor <= kMaxCandidateConstant) in.constants.insert(neighbor);
        }
        for (auto child : node.children()) pending.push_back(child);
    }
    return in;
}

// The predicate's value at fixed points of its one symbol: refutes most
// candidates by evaluation before any proof. A proof is still required for
// every replacement.
struct TestPoints {
    bw::Expr symbol;
    std::vector<bw::Value> points;
    std::vector<std::uint64_t> expected;

    bool refutes(bw::Context &cx, const bw::Expr &candidate) const {
        for (std::size_t i = 0; i < points.size(); ++i)
            if (cx.eval(candidate, {{symbol, points[i]}}).limb(0) != expected[i]) return true;
        return false;
    }
};

TestPoints build_test_points(bw::Context &cx, const bw::Expr &expression, const PredicateInputs &in) {
    TestPoints out;
    for (auto variable : in.variables)
        if (variable.kind() == bw::Kind::Symbol) out.symbol = variable;
    if (!out.symbol) return out;
    const unsigned width = out.symbol.width();
    const std::uint64_t mask = width >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << width) - 1;
    std::set<std::uint64_t> tests;
    for (auto c : in.constants)
        for (auto d : {c, c + 1, c - 1, c + 2, c - 2, ~c, mask - c}) tests.insert(d & mask);
    std::uint64_t x = 0x9e3779b97f4a7c15ull;
    for (unsigned i = 0; i < kRandomTestPoints; ++i, x = x * 6364136223846793005ull + 1442695040888963407ull)
        tests.insert((x >> (i % 7)) & mask);
    tests.insert(mask);
    tests.insert(mask >> 1);
    tests.insert((mask >> 1) + 1);
    for (auto t : tests) {
        if (width > 64) break;
        bw::Value value(static_cast<std::uint16_t>(width), t);
        auto result = cx.eval(expression, {{out.symbol, value}});
        out.points.push_back(value);
        out.expected.push_back(result.limb(0));
    }
    return out;
}

// Replaces `root` (lowered to `expression`) with the first candidate
// `anchor <op> constant` that is smaller and proved equivalent. Returns
// whether it did; at most kMaxCandidateAttempts candidates are tried.
bool try_replace(bw::Context &cx, const Lowering &lowering, llvm::ICmpInst *root, const bw::Expr &expression,
                 const PredicateInputs &in, std::vector<PredicateProof> &proofs) {
    std::vector<bw::Expr> variables = in.variables;
    std::sort(variables.begin(), variables.end(), [](auto a, auto b) { return a.width() < b.width(); });
    std::vector<bw::Expr> anchors;
    for (auto variable : variables) {
        anchors.push_back(variable);
        // Loop exits frequently compare the incremented counter;
        // keep wrapping arithmetic inside the proved candidate.
        auto one = cx.constant(variable.width(), 1);
        anchors.push_back(variable.bin(bw::BinOp::Add, one));
        anchors.push_back(variable.bin(bw::BinOp::Sub, one));
    }
    const TestPoints tests = build_test_points(cx, expression, in);
    unsigned attempts = 0;
    for (auto variable : anchors) {
        for (auto constant : in.constants) {
            if (variable.width() < 64 && constant >= (1ull << variable.width())) continue;
            for (auto op : {bw::CmpOp::Eq, bw::CmpOp::Ne, bw::CmpOp::Ult, bw::CmpOp::Uge,
                            bw::CmpOp::Ule, bw::CmpOp::Ugt, bw::CmpOp::Slt, bw::CmpOp::Sge}) {
                if (++attempts > kMaxCandidateAttempts) return false;
                auto candidate = variable.cmp(op, cx.constant(variable.width(), constant));
                if (candidate.dag_size() >= expression.dag_size()) continue;
                if (!tests.points.empty() && tests.refutes(cx, candidate)) continue;
                auto proof = bw::equivalent(expression, candidate, kProofBudget);
                if (!proof || !*proof) continue;
                llvm::IRBuilder<> builder(root);
                auto *value = Materializer(builder, lowering).emit(candidate);
                if (!value) continue;
                proofs.push_back({root->getFunction()->getName().str(), expression.str(), candidate.str()});
                root->replaceAllUsesWith(value);
                return true;
            }
        }
    }
    return false;
}

} // namespace

Result<std::vector<PredicateProof>> simplify_predicates(llvm::Module &module) {
    std::vector<PredicateProof> proofs;
    try {
        for (auto &function : module) {
            if (function.isDeclaration()) continue;
            bw::Context cx(1u << 18);
            Lowering lowering(cx, 64, true);
            std::vector<llvm::ICmpInst *> roots;
            for (auto &inst : llvm::instructions(function))
                if (auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(&inst)) roots.push_back(cmp);
            for (auto *root : roots) {
                if (root->use_empty()) continue;
                auto expression = lowering.lower(root);
                if (!expression || expression.dag_size() < kMinPredicateNodes ||
                    expression.dag_size() > kMaxPredicateNodes)
                    continue;
                const PredicateInputs in = collect_inputs(expression);
                if (in.symbols.size() != 1 || in.variables.size() > kMaxPredicateVariables) continue;
                (void)try_replace(cx, lowering, root, expression, in, proofs);
            }
        }
    } catch (const bw::Error &) {
        // Resource exhaustion never authorizes an unproved replacement.
    }
    return proofs;
}

#else // TAROO_HAS_BITWRIGHT

Result<std::size_t> simplify_mba(llvm::Function &, const MbaOptions &) { return std::size_t{0}; }
Result<std::size_t> simplify_mba(llvm::Module &, const MbaOptions &) { return std::size_t{0}; }
Result<std::vector<PredicateProof>> simplify_predicates(llvm::Module &) { return std::vector<PredicateProof>{}; }

#endif

} // namespace taroo::analysis
