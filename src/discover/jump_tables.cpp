#include "taroo/discover/jump_tables.hpp"

#include "taroo/lift/function.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/lift/optimize.hpp"
#include "taroo/lift/runtime.hpp"
#include "taroo/lift/state.hpp"

#include <llvm/Analysis/CGSCCPassManager.h>
#include <llvm/Analysis/ConstantFolding.h>
#include <llvm/Analysis/LoopAnalysisManager.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/Support/KnownBits.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Passes/PassBuilder.h>

#include <algorithm>
#include <format>
#include <cstdio>
#include <cstdlib>
#include <llvm/Support/raw_ostream.h>
#include <optional>
#include <set>
#include <unordered_map>

namespace taroo::discover {
namespace {

// The single input a jump target depends on: a load from the function's
// State argument (a register at entry), or a value the function computes
// that does not fold (a phi of several paths' indices, say).
struct Slice {
    llvm::Instruction *leaf = nullptr;
    bool ok = true;
};

bool is_guest_read(const llvm::CallInst *call, unsigned *bits) {
    const llvm::Function *callee = call->getCalledFunction();
    if (callee == nullptr) return false;
    llvm::StringRef name = callee->getName();
    for (unsigned n : {8u, 16u, 32u, 64u})
        if (name == lift::runtime::read_name(n)) {
            if (bits) *bits = n;
            return true;
        }
    return false;
}

void collect(llvm::Value *v, llvm::Argument *state, Slice &slice, std::set<llvm::Value *> &seen) {
    if (!slice.ok || !seen.insert(v).second) return;
    if (llvm::isa<llvm::Constant>(v)) return;
    auto *inst = llvm::dyn_cast<llvm::Instruction>(v);
    if (inst == nullptr) {
        slice.ok = false;
        return;
    }
    if (auto *load = llvm::dyn_cast<llvm::LoadInst>(inst)) {
        // Only loads of State fields are inputs.
        if (load->getPointerOperand()->stripInBoundsConstantOffsets() != state) {
            slice.ok = false;
            return;
        }
        if (slice.leaf != nullptr && slice.leaf != load) {
            // Two loads of the same field are the same input.
            auto *other = llvm::dyn_cast<llvm::LoadInst>(slice.leaf);
            if (other == nullptr || other->getPointerOperand() != load->getPointerOperand()) slice.ok = false;
            return;
        }
        slice.leaf = load;
        return;
    }
    if (auto *call = llvm::dyn_cast<llvm::CallInst>(inst)) {
        if (is_guest_read(call, nullptr)) {
            collect(call->getArgOperand(1), state, slice, seen);
            return;
        }
        if (auto *intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(call)) {
            for (llvm::Value *arg : intrinsic->args()) collect(arg, state, slice, seen);
            return;
        }
        slice.ok = false;
        return;
    }
    if (inst->mayHaveSideEffects()) {
        slice.ok = false;
        return;
    }
    // A phi (an index merged from several paths) is the input itself: its
    // values are bounded where it is used, not followed through the merge.
    if (llvm::isa<llvm::PHINode>(inst)) {
        if (slice.leaf != nullptr && slice.leaf != inst) slice.ok = false;
        slice.leaf = inst;
        return;
    }
    for (llvm::Value *op : inst->operands()) collect(op, state, slice, seen);
}

// Concrete evaluation of the target expression with the leaf fixed.
class Evaluator {
public:
    Evaluator(const llvm::DataLayout &layout, const image::BinaryImage &image, llvm::Instruction *leaf)
        : layout_(layout), image_(image), leaf_(leaf) {}

    llvm::Constant *eval(llvm::Value *v, llvm::Constant *leaf_value) {
        memo_.clear();
        last_reads_.clear();
        leaf_value_ = leaf_value;
        return value(v);
    }

    // Evaluation with an intermediate value of the slice pinned instead of
    // the leaf; null when the result still depends on the leaf.
    llvm::Constant *eval_pinned(llvm::Value *v, llvm::Value *pinned, llvm::Constant *pinned_value) {
        memo_.clear();
        leaf_value_ = nullptr;
        memo_[pinned] = pinned_value;
        return value(v);
    }

    // Guest addresses read by all evaluations so far (with their widths).
    const std::set<std::pair<std::uint64_t, unsigned>> &reads() const { return reads_; }
    // Guest addresses read by the most recent eval() only.
    const std::set<std::pair<std::uint64_t, unsigned>> &last_reads() const { return last_reads_; }

private:
    llvm::Constant *value(llvm::Value *v) {
        if (auto *c = llvm::dyn_cast<llvm::Constant>(v)) return c;
        if (auto it = memo_.find(v); it != memo_.end()) return it->second;
        llvm::Constant *result = compute(v);
        memo_[v] = result;
        return result;
    }

    llvm::Constant *compute(llvm::Value *v) {
        if (v == leaf_) return leaf_value_;
        auto *inst = llvm::dyn_cast<llvm::Instruction>(v);
        if (inst == nullptr) return nullptr;
        if (auto *load = llvm::dyn_cast<llvm::LoadInst>(inst))
            if (auto *leaf = llvm::dyn_cast_or_null<llvm::LoadInst>(leaf_);
                leaf && load->getPointerOperand() == leaf->getPointerOperand())
                return leaf_value_;
        if (auto *call = llvm::dyn_cast<llvm::CallInst>(inst)) {
            unsigned bits = 0;
            if (is_guest_read(call, &bits)) {
                auto *address = llvm::dyn_cast_or_null<llvm::ConstantInt>(value(call->getArgOperand(1)));
                if (address == nullptr) return nullptr;
                std::uint64_t raw = 0;
                std::uint8_t buffer[8] = {};
                std::uint64_t at = address->getZExtValue();
                if (!image_.read(at, {buffer, bits / 8})) return nullptr;
                reads_.emplace(at, bits);
                last_reads_.emplace(at, bits);
                std::memcpy(&raw, buffer, bits / 8);
                // A relocated pointer slot (GOT entry, pointer table in a PIE)
                // holds its relocated value at run time, not the file's bytes.
                if (bits == 64) {
                    auto slot = std::ranges::lower_bound(image_.pointers(), at, {},
                                                         &std::pair<std::uint64_t, std::uint64_t>::first);
                    if (slot != image_.pointers().end() && slot->first == at) raw = slot->second;
                }
                return llvm::ConstantInt::get(call->getType(), raw);
            }
            if (llvm::Function *fn = call->getCalledFunction()) {
                std::vector<llvm::Constant *> args;
                for (llvm::Value *arg : call->args()) {
                    llvm::Constant *c = value(arg);
                    if (c == nullptr) return nullptr;
                    args.push_back(c);
                }
                return llvm::ConstantFoldCall(call, fn, args);
            }
            return nullptr;
        }
        if (auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(inst)) return value(freeze->getOperand(0));
        std::vector<llvm::Constant *> ops;
        for (llvm::Value *op : inst->operands()) {
            llvm::Constant *c = value(op);
            if (c == nullptr) return nullptr;
            ops.push_back(c);
        }
        if (auto *cmp = llvm::dyn_cast<llvm::CmpInst>(inst))
            return llvm::ConstantFoldCompareInstOperands(cmp->getPredicate(), ops[0], ops[1], layout_);
        return llvm::ConstantFoldInstOperands(inst, ops, layout_);
    }

    const llvm::DataLayout &layout_;
    const image::BinaryImage &image_;
    llvm::Instruction *leaf_;
    llvm::Constant *leaf_value_ = nullptr;
    std::unordered_map<llvm::Value *, llvm::Constant *> memo_;
    std::set<std::pair<std::uint64_t, unsigned>> reads_;
    std::set<std::pair<std::uint64_t, unsigned>> last_reads_;
};

// A value derived from the leaf by operations that keep low bits (trunc,
// zext, and-with-constant), with the leaf value that makes it `b`.
struct Bounded {
    llvm::Value *value;
    enum { Same, Trunc, Mask } kind;
};

std::vector<Bounded> bounded_candidates(llvm::Instruction *leaf) {
    std::vector<Bounded> out{{leaf, Bounded::Same}};
    std::vector<llvm::Value *> work{leaf};
    std::set<llvm::Value *> seen{leaf};
    auto consider = [&](llvm::Value *from) {
        for (llvm::User *user : from->users()) {
            auto *inst = llvm::dyn_cast<llvm::Instruction>(user);
            if (inst == nullptr || !seen.insert(inst).second) continue;
            if (llvm::isa<llvm::TruncInst>(inst)) {
                out.push_back({inst, Bounded::Trunc});
                work.push_back(inst);
            } else if (inst->getOpcode() == llvm::Instruction::And &&
                       llvm::isa<llvm::ConstantInt>(inst->getOperand(1))) {
                out.push_back({inst, Bounded::Mask});
                work.push_back(inst);
            } else if (llvm::isa<llvm::ZExtInst>(inst)) {
                out.push_back({inst, Bounded::Mask});
                work.push_back(inst);
            }
        }
    };
    // Only one level of the chain from the leaf is followed per step, but
    // chains like trunc(and(x)) are reached transitively.
    for (std::size_t i = 0; i < work.size(); ++i) consider(work[i]);
    // Also the leaf's other loads of the same field.
    return out;
}

// The unsigned range of `value` at `at`: what the value itself implies
// (masks, extensions) intersected with the conditions of the conditional
// branches that dominate `at` (the switch's range check).
// Whether the low bits of `wide` are `narrow` (narrow's width): the same
// computation on the low bits — a truncation of it, or the same add / sub /
// and / or / xor / mul / shl with truncated constants. (InstCombine keeps a
// 32-bit `lea eax, [rcx-2]` compared as `trunc(x) - 2 <u 18` apart from the
// zero-extended index `(x - 2) & 0xffffffff` it feeds the table.)
bool low_bits_equal(const llvm::Value *wide, const llvm::Value *narrow, int depth = 0) {
    if (depth > 8) return false;
    unsigned bits = narrow->getType()->getIntegerBitWidth();
    if (const auto *trunc = llvm::dyn_cast<llvm::TruncInst>(narrow)) {
        const llvm::Value *source = trunc->getOperand(0);
        if (source == wide) return true;
        // trunc(zext / sext(y)) is y's low bits when y is no narrower.
        if (const auto *ext = llvm::dyn_cast<llvm::CastInst>(wide);
            ext && (llvm::isa<llvm::ZExtInst>(ext) || llvm::isa<llvm::SExtInst>(ext)) && ext->getOperand(0) == source)
            return true;
    }
    if (const auto *ext = llvm::dyn_cast<llvm::CastInst>(wide);
        ext && (llvm::isa<llvm::ZExtInst>(ext) || llvm::isa<llvm::SExtInst>(ext)) && ext->getOperand(0) == narrow)
        return true;
    const auto *a = llvm::dyn_cast<llvm::BinaryOperator>(wide);
    const auto *b = llvm::dyn_cast<llvm::BinaryOperator>(narrow);
    if (a == nullptr || b == nullptr || a->getOpcode() != b->getOpcode()) return false;
    switch (a->getOpcode()) {
    case llvm::Instruction::Add:
    case llvm::Instruction::Sub:
    case llvm::Instruction::And:
    case llvm::Instruction::Or:
    case llvm::Instruction::Xor:
    case llvm::Instruction::Mul:
    case llvm::Instruction::Shl: break;
    default: return false;
    }
    auto same = [&](const llvm::Value *x, const llvm::Value *y) {
        const auto *cx = llvm::dyn_cast<llvm::ConstantInt>(x);
        const auto *cy = llvm::dyn_cast<llvm::ConstantInt>(y);
        if (cx != nullptr || cy != nullptr)
            return cx != nullptr && cy != nullptr && cx->getValue().trunc(bits) == cy->getValue();
        return low_bits_equal(x, y, depth + 1);
    };
    // A shift amount is not a low-bits operand: it must be the same value.
    if (a->getOpcode() == llvm::Instruction::Shl) {
        const auto *sa = llvm::dyn_cast<llvm::ConstantInt>(a->getOperand(1));
        const auto *sb = llvm::dyn_cast<llvm::ConstantInt>(b->getOperand(1));
        return sa && sb && sa->getZExtValue() == sb->getZExtValue() && same(a->getOperand(0), b->getOperand(0));
    }
    return same(a->getOperand(0), b->getOperand(0)) && same(a->getOperand(1), b->getOperand(1));
}

// Whether `value` is the zero extension of the narrower `narrow`.
bool zext_of(const llvm::Value *value, const llvm::Value *narrow) {
    if (!narrow->getType()->isIntegerTy() || !value->getType()->isIntegerTy()) return false;
    unsigned bits = narrow->getType()->getIntegerBitWidth();
    if (bits >= value->getType()->getIntegerBitWidth()) return false;
    if (const auto *zext = llvm::dyn_cast<llvm::ZExtInst>(value)) return zext->getOperand(0) == narrow;
    const auto *mask = llvm::dyn_cast<llvm::BinaryOperator>(value);
    if (mask == nullptr || mask->getOpcode() != llvm::Instruction::And) return false;
    const auto *m = llvm::dyn_cast<llvm::ConstantInt>(mask->getOperand(1));
    return m != nullptr && m->getValue().isMask(bits) && low_bits_equal(mask->getOperand(0), narrow);
}

llvm::ConstantRange bound(llvm::Value *value, llvm::Instruction *at, llvm::DominatorTree &dt) {
    llvm::ConstantRange range = llvm::computeConstantRange(value, /*ForSigned=*/false);
    llvm::BasicBlock *block = at->getParent();
    llvm::DomTreeNode *node = dt.getNode(block);
    while (node != nullptr && node->getIDom() != nullptr) {
        llvm::BasicBlock *dom = node->getIDom()->getBlock();
        auto *branch = llvm::dyn_cast<llvm::BranchInst>(dom->getTerminator());
        if (branch != nullptr && branch->isConditional()) {
            bool via_true = dt.dominates(llvm::BasicBlockEdge(dom, branch->getSuccessor(0)), block);
            bool via_false = dt.dominates(llvm::BasicBlockEdge(dom, branch->getSuccessor(1)), block);
            auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(branch->getCondition());
            if (via_true != via_false && cmp != nullptr) {
                llvm::CmpInst::Predicate pred = via_true ? cmp->getPredicate() : cmp->getInversePredicate();
                llvm::Value *lhs = cmp->getOperand(0);
                llvm::Value *rhs = cmp->getOperand(1);
                if (lhs != value && rhs == value) {
                    std::swap(lhs, rhs);
                    pred = llvm::CmpInst::getSwappedPredicate(pred);
                }
                if (auto *constant = llvm::dyn_cast<llvm::ConstantInt>(rhs); lhs == value && constant)
                    range = range.intersectWith(
                        llvm::ConstantRange::makeAllowedICmpRegion(pred, llvm::ConstantRange(constant->getValue())));
                // A check on a narrower value this one zero-extends (an
                // unsigned compare: the range carries over).
                else if (constant && llvm::ICmpInst::isUnsigned(pred) && zext_of(value, lhs))
                    range = range.intersectWith(
                        llvm::ConstantRange::makeAllowedICmpRegion(pred, llvm::ConstantRange(constant->getValue()))
                            .zeroExtend(value->getType()->getIntegerBitWidth()));
            }
        }
        node = node->getIDom();
    }
    return range;
}

// Conditions compiled once to straight-line APInt operations over one input
// (a pinned value, or the slice's leaf), to filter a large domain fast: only
// pure integer operations (anything else and compile() fails).
class FastProgram {
public:
    bool compile(const std::vector<llvm::Value *> &roots, llvm::Value *input) {
        input_ = input;
        for (llvm::Value *root : roots) {
            auto at = slot(root, 0);
            if (!at) return false;
            roots_.push_back(*at);
        }
        return true;
    }

    // The roots' values with the input `x` (nullopt where not defined, e.g.
    // a shift by the width or more).
    std::vector<std::optional<llvm::APInt>> run(const llvm::APInt &x) {
        values_.assign(ops_.size(), llvm::APInt());
        valid_.assign(ops_.size(), false);
        for (std::size_t i = 0; i < ops_.size(); ++i) {
            const Op &op = ops_[i];
            auto arg = [&](int k) -> const llvm::APInt & { return values_[k]; };
            bool ok = (op.a < 0 || valid_[op.a]) && (op.b < 0 || valid_[op.b]) && (op.c < 0 || valid_[op.c]);
            if (!ok) continue;
            llvm::APInt v;
            switch (op.kind) {
            case Op::Input: v = x.zextOrTrunc(op.bits); break;
            case Op::Const: v = op.constant; break;
            case Op::Trunc: v = arg(op.a).trunc(op.bits); break;
            case Op::ZExt: v = arg(op.a).zext(op.bits); break;
            case Op::SExt: v = arg(op.a).sext(op.bits); break;
            case Op::Copy: v = arg(op.a); break;
            case Op::Select: v = arg(op.a).isOne() ? arg(op.b) : arg(op.c); break;
            case Op::Compare: v = llvm::APInt(1, llvm::ICmpInst::compare(arg(op.a), arg(op.b), op.predicate)); break;
            case Op::Binary: {
                const llvm::APInt &a = arg(op.a), &b = arg(op.b);
                switch (op.opcode) {
                case llvm::Instruction::Add: v = a + b; break;
                case llvm::Instruction::Sub: v = a - b; break;
                case llvm::Instruction::Mul: v = a * b; break;
                case llvm::Instruction::And: v = a & b; break;
                case llvm::Instruction::Or: v = a | b; break;
                case llvm::Instruction::Xor: v = a ^ b; break;
                case llvm::Instruction::Shl:
                case llvm::Instruction::LShr:
                case llvm::Instruction::AShr:
                    if (b.uge(a.getBitWidth())) continue;
                    v = op.opcode == llvm::Instruction::Shl    ? a.shl(b)
                        : op.opcode == llvm::Instruction::LShr ? a.lshr(b)
                                                               : a.ashr(b);
                    break;
                case llvm::Instruction::UDiv:
                case llvm::Instruction::URem:
                    if (b.isZero()) continue;
                    v = op.opcode == llvm::Instruction::UDiv ? a.udiv(b) : a.urem(b);
                    break;
                default: continue;
                }
                break;
            }
            }
            values_[i] = std::move(v);
            valid_[i] = true;
        }
        std::vector<std::optional<llvm::APInt>> out;
        for (int root : roots_) out.push_back(valid_[root] ? std::optional(values_[root]) : std::nullopt);
        return out;
    }

private:
    struct Op {
        enum Kind { Input, Const, Trunc, ZExt, SExt, Copy, Select, Compare, Binary } kind = Const;
        unsigned opcode = 0;
        llvm::CmpInst::Predicate predicate = llvm::CmpInst::ICMP_EQ;
        int a = -1, b = -1, c = -1;
        unsigned bits = 0;
        llvm::APInt constant;
    };

    std::optional<int> slot(llvm::Value *v, int depth) {
        if (auto it = index_.find(v); it != index_.end()) return it->second;
        if (depth > 64 || !v->getType()->isIntegerTy()) return std::nullopt;
        Op op;
        op.bits = v->getType()->getIntegerBitWidth();
        auto operand = [&](llvm::Value *in, int &into) {
            auto at = slot(in, depth + 1);
            if (at) into = *at;
            return at.has_value();
        };
        auto *input_load = llvm::dyn_cast<llvm::LoadInst>(input_);
        auto *load = llvm::dyn_cast<llvm::LoadInst>(v);
        if (v == input_ || (load && input_load && load->getPointerOperand() == input_load->getPointerOperand())) {
            op.kind = Op::Input;
        } else if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(v)) {
            op.constant = c->getValue();
        } else if (auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
            op.kind = Op::Binary;
            op.opcode = binary->getOpcode();
            if (!operand(binary->getOperand(0), op.a) || !operand(binary->getOperand(1), op.b)) return std::nullopt;
        } else if (auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(v)) {
            op.kind = Op::Compare;
            op.predicate = cmp->getPredicate();
            if (!operand(cmp->getOperand(0), op.a) || !operand(cmp->getOperand(1), op.b)) return std::nullopt;
        } else if (auto *select = llvm::dyn_cast<llvm::SelectInst>(v)) {
            op.kind = Op::Select;
            if (!operand(select->getCondition(), op.a) || !operand(select->getTrueValue(), op.b) ||
                !operand(select->getFalseValue(), op.c))
                return std::nullopt;
        } else if (auto *cast = llvm::dyn_cast<llvm::CastInst>(v)) {
            switch (cast->getOpcode()) {
            case llvm::Instruction::Trunc: op.kind = Op::Trunc; break;
            case llvm::Instruction::ZExt: op.kind = Op::ZExt; break;
            case llvm::Instruction::SExt: op.kind = Op::SExt; break;
            default: return std::nullopt;
            }
            if (!operand(cast->getOperand(0), op.a)) return std::nullopt;
        } else if (auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(v)) {
            op.kind = Op::Copy;
            if (!operand(freeze->getOperand(0), op.a)) return std::nullopt;
        } else {
            return std::nullopt;
        }
        ops_.push_back(std::move(op));
        int at = static_cast<int>(ops_.size()) - 1;
        index_[v] = at;
        return at;
    }

    llvm::Value *input_ = nullptr;
    std::vector<Op> ops_;
    std::map<llvm::Value *, int> index_;
    std::vector<int> roots_;
    std::vector<llvm::APInt> values_;
    std::vector<bool> valid_;
};

} // namespace

Result<ResolvedJumps> resolve_jump_tables(const sem::Function &function,
                                          const image::BinaryImage &image, const JumpTargets &known,
                                          const JumpTableOptions &options) {
    llvm::LLVMContext context;
    auto module = lift::create_module(context, "jump_tables", image.arch());
    lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
    lift::FunctionOptions fn_options;
    fn_options.abi_flags_dead = true;
    // Calls stay calls (to declarations): stopping at them would make every
    // jump after a call unreachable.
    fn_options.mark_indirect_jumps = true;
    fn_options.jump_targets = &known;
    auto fn = lift::translate_function(*module, layout, function, fn_options, "analyze");
    if (!fn) {
        if (const char *dump = std::getenv("TAROO_DUMP_JUMP_TABLES"); dump && *dump)
            std::fputs(("jump tables: translation failed: " + fn.error().message + '\n').c_str(), stderr);
        return std::unexpected(fn.error());
    }
    lift::optimize(*module, lift::OptLevel::O2);

    llvm::Function *analyzed = module->getFunction("analyze");
    llvm::Function *marker = module->getFunction(std::string(lift::runtime::kJumpSite));
    ResolvedJumps result;
    if (analyzed == nullptr || marker == nullptr) return result;

    if (const char *dump = std::getenv("TAROO_DUMP_JUMP_TABLES"); dump && *dump) {
        std::string text;
        llvm::raw_string_ostream stream(text);
        module->print(stream, nullptr);
        std::fputs(text.c_str(), stderr);
    }
    llvm::DominatorTree dominators(*analyzed);
    const llvm::DataLayout &data_layout = module->getDataLayout();
    llvm::Argument *state = analyzed->getArg(0);

    for (llvm::User *user : marker->users()) {
        auto *call = llvm::dyn_cast<llvm::CallInst>(user);
        if (call == nullptr || call->getFunction() != analyzed) continue;
        auto *site_constant = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(0));
        if (site_constant == nullptr) continue;
        std::uint64_t site = site_constant->getZExtValue();
        llvm::Value *target = call->getArgOperand(1);
        const bool trace = std::getenv("TAROO_TRACE_JUMPS") != nullptr;

        Slice slice;
        std::set<llvm::Value *> seen;
        collect(target, state, slice, seen);
        if (trace) {
            std::string text;
            llvm::raw_string_ostream stream(text);
            target->print(stream);
            std::fputs(std::format("site 0x{:x}: slice {} leaf {} target {}{}", site, slice.ok,
                                   slice.leaf != nullptr, text, '\n').c_str(),
                       stderr);
        }
        if (!slice.ok) continue;

        auto classify = [&](const Evaluator &evaluator) {
            // Every table entry a relocated pointer: an array of code
            // pointers (function-pointer table, GOT/PLT slot), not a jump table.
            if (evaluator.reads().empty()) return false;
            for (const auto &[address, bits] : evaluator.reads()) {
                auto slot = std::ranges::lower_bound(image.pointers(), address, {},
                                                     &std::pair<std::uint64_t, std::uint64_t>::first);
                if (bits != 64 || slot == image.pointers().end() || slot->first != address)
                    return false;
            }
            return true;
        };

        // A jump through an import slot is a tail call to the import.
        if (slice.leaf == nullptr)
            if (auto *read = llvm::dyn_cast<llvm::CallInst>(target); read && is_guest_read(read, nullptr))
                if (auto *slot = llvm::dyn_cast<llvm::ConstantInt>(read->getArgOperand(1));
                    slot && image.import_at_slot(slot->getZExtValue())) {
                    result.import_tail_calls[site] = slot->getZExtValue();
                    continue;
                }

        // Bounded values, smallest range first: values derived from the
        // input that keep its low bits (evaluated by fixing the input), and
        // any other value of the slice (evaluated with that value pinned,
        // e.g. an index InstCombine turned into `and (shl x, 2), 4`).
        struct Candidate {
            llvm::Value *value;
            bool pinned;
            llvm::ConstantRange range;
        };
        std::vector<Candidate> candidates;
        // The branch conditions on the way to the jump (with the outcome that
        // leads there): a range check of any shape (`x == 124 || x - 10 <u
        // 114` on a 16-bit index) filters the values a candidate enumerates.
        std::vector<std::pair<llvm::Value *, bool>> guards;
        for (llvm::DomTreeNode *node = dominators.getNode(call->getParent()); node && node->getIDom();
             node = node->getIDom()) {
            llvm::BasicBlock *dom = node->getIDom()->getBlock();
            auto *branch = llvm::dyn_cast<llvm::BranchInst>(dom->getTerminator());
            if (branch == nullptr || !branch->isConditional()) continue;
            bool via_true = dominators.dominates(llvm::BasicBlockEdge(dom, branch->getSuccessor(0)), call->getParent());
            bool via_false = dominators.dominates(llvm::BasicBlockEdge(dom, branch->getSuccessor(1)), call->getParent());
            if (via_true != via_false) guards.emplace_back(branch->getCondition(), via_true);
        }
        // A domain this small is enumerated and filtered by the guards.
        constexpr std::uint64_t kFiltered = 1u << 16;
        auto consider = [&](llvm::Value *value, bool pinned) {
            if (!value->getType()->isIntegerTy() || value->getType()->getIntegerBitWidth() > 64) return;
            llvm::ConstantRange range = bound(value, call, dominators);
            if (range.isFullSet() || range.isEmptySet() || range.isWrappedSet()) return;
            std::uint64_t size = (range.getUpper() - range.getLower()).getLimitedValue();
            if (size > options.max_cases && (guards.empty() || size > kFiltered)) return;
            candidates.push_back({value, pinned, range});
        };
        // Candidates come only from a State-field input: values derived from
        // it that keep its low bits, and any bounded value inside the target
        // (an index InstCombine turned into `and (shl x, 2), 4`). Without an
        // input the target is a constant expression or an opaque memory-indexed
        // table (handled by the extent scan / constant fallback below).
        if (slice.leaf != nullptr) {
            // The values the target is computed from, in walk order.
            std::vector<llvm::Instruction *> operands;
            std::set<llvm::Value *> visited;
            std::vector<llvm::Value *> work{target};
            while (!work.empty()) {
                llvm::Value *v = work.back();
                work.pop_back();
                auto *inst = llvm::dyn_cast<llvm::Instruction>(v);
                if (inst == nullptr || !visited.insert(inst).second || inst == slice.leaf) continue;
                if (inst != target) operands.push_back(inst);
                for (llvm::Value *op : inst->operands()) work.push_back(op);
            }
            // A value derived from the leaf counts only if the target is
            // computed from it: an unrelated `x & 3` elsewhere in the function
            // would otherwise enumerate just four leaf values and resolve the
            // switch to a subset of its cases.
            for (const Bounded &candidate : bounded_candidates(slice.leaf))
                if (candidate.value == slice.leaf || visited.contains(candidate.value))
                    consider(candidate.value, false);
            for (llvm::Instruction *inst : operands) consider(inst, true);
        }
        std::ranges::stable_sort(candidates, [](const Candidate &a, const Candidate &b) {
            return (a.range.getUpper() - a.range.getLower()).ult(b.range.getUpper() - b.range.getLower());
        });

        for (const Candidate &candidate : candidates) {
            Evaluator evaluator(data_layout, image, slice.leaf);
            std::set<std::uint64_t> targets;
            bool all_valid = true;
            // Unpinned candidates (the only users of leaf_bits) exist only for
            // an integer leaf: bounded_candidates follows trunc / and / zext.
            unsigned leaf_bits = slice.leaf != nullptr && slice.leaf->getType()->isIntegerTy()
                                     ? slice.leaf->getType()->getIntegerBitWidth()
                                     : 0;
            // Only values its known bits allow (`and x, 4` is 0 or 4).
            llvm::KnownBits known = llvm::computeKnownBits(candidate.value, data_layout);
            std::uint64_t feasible = 0;
            auto evaluate_at = [&](llvm::Value *v, const llvm::APInt &b) -> llvm::Constant * {
                if (candidate.pinned)
                    return evaluator.eval_pinned(v, candidate.value, llvm::ConstantInt::get(candidate.value->getType(), b));
                // A leaf value that makes the bounded value `b`: the low bits.
                return evaluator.eval(v, llvm::ConstantInt::get(slice.leaf->getType(), b.zextOrTrunc(leaf_bits)));
            };
            // The guards this candidate decides (the others filter nothing);
            // a domain past max_cases is only worth enumerating with one.
            std::vector<std::pair<llvm::Value *, bool>> deciding;
            for (const auto &guard : guards)
                if (llvm::isa_and_nonnull<llvm::ConstantInt>(evaluate_at(guard.first, candidate.range.getLower())))
                    deciding.push_back(guard);
            const bool large = (candidate.range.getUpper() - candidate.range.getLower()).ugt(options.max_cases);
            if (deciding.empty() && large) continue;
            // A large domain: the deciding guards compiled once, run per value;
            // the values they let through (at most max_cases) are the domain.
            std::optional<std::vector<llvm::APInt>> domain;
            if (large) {
                FastProgram program;
                std::vector<llvm::Value *> conditions;
                for (const auto &guard : deciding) conditions.push_back(guard.first);
                llvm::Value *input = candidate.pinned ? candidate.value : static_cast<llvm::Value *>(slice.leaf);
                if (!program.compile(conditions, input)) continue;
                domain.emplace();
                for (llvm::APInt b = candidate.range.getLower(); b != candidate.range.getUpper(); ++b) {
                    if ((b & known.Zero) != 0 || (~b & known.One) != 0) continue;
                    auto values = program.run(candidate.pinned ? b : b.zextOrTrunc(leaf_bits));
                    bool reaches = true;
                    for (std::size_t i = 0; i < values.size() && reaches; ++i)
                        if (values[i] && values[i]->isOne() != deciding[i].second) reaches = false;
                    if (reaches) domain->push_back(b);
                    if (domain->size() > options.max_cases) break;
                }
                if (domain->size() > options.max_cases) continue;
            } else {
                domain.emplace();
                for (llvm::APInt b = candidate.range.getLower(); b != candidate.range.getUpper(); ++b)
                    if ((b & known.Zero) == 0 && (~b & known.One) == 0) domain->push_back(b);
            }
            for (const llvm::APInt &b : *domain) {
                auto evaluate = [&](llvm::Value *v) { return evaluate_at(v, b); };
                // A value a guard rules out never reaches the jump.
                bool reaches = true;
                for (const auto &[condition, holds] : deciding)
                    if (auto *c = llvm::dyn_cast_or_null<llvm::ConstantInt>(evaluate(condition));
                        c != nullptr && c->isOne() != holds) {
                        reaches = false;
                        break;
                    }
                if (!reaches) continue;
                if (++feasible > options.max_cases) {
                    all_valid = false;
                    break;
                }
                llvm::Constant *out_value = evaluate(target);
                auto *out = llvm::dyn_cast_or_null<llvm::ConstantInt>(out_value);
                if (out == nullptr || !image.is_executable(out->getZExtValue())) {
                    all_valid = false;
                    break;
                }
                targets.insert(out->getZExtValue());
            }
            if (!all_valid || targets.empty()) continue;
            std::vector<std::uint64_t> list(targets.begin(), targets.end());
            (classify(evaluator) ? result.tail_calls : result.tables)[site] = std::move(list);
            break;
        }

        // The table load, if any: a guest read whose address is not constant
        // (an indexed table access). Its presence means this is a genuine
        // memory-indexed table, not a constant / GOT jump.
        llvm::CallInst *table_read = nullptr;
        unsigned width = 0;
        {
            std::vector<llvm::Value *> work{target};
            std::set<llvm::Value *> visited;
            while (!work.empty()) {
                llvm::Value *v = work.back();
                work.pop_back();
                auto *inst = llvm::dyn_cast<llvm::Instruction>(v);
                if (inst == nullptr || !visited.insert(inst).second) continue;
                unsigned bits = 0;
                if (auto *c = llvm::dyn_cast<llvm::CallInst>(inst); c && is_guest_read(c, &bits) &&
                                                                    !llvm::isa<llvm::ConstantInt>(c->getArgOperand(1))) {
                    table_read = c;
                    width = bits;
                    break;
                }
                for (llvm::Value *op : inst->operands()) work.push_back(op);
            }
        }

        // Table-extent scan. Bounding the index statically covers only what
        // is known where the jump is (a flattening dispatcher's index is an
        // opaque loop variable; its known bits may reach only the first few
        // states). Instead read the table memory directly: from the table
        // load's base address, read consecutive slots — computing the target
        // from each entry — until one is not valid code. The table's extent is
        // where its entries stop being code. It runs only when the
        // conservative bounded methods left the site unresolved (an opaque /
        // unbounded index, as a flattening dispatcher produces), so a normal
        // switch — already resolved to its exact case set — is never
        // over-extended into an adjacent table of valid code addresses. Off by
        // default: assuming the index stays within the table is unsound.
        if (options.extent_scan && table_read != nullptr && (width == 32 || width == 64) &&
            result.tables.count(site) == 0 && result.tail_calls.count(site) == 0) {
                Evaluator evaluator(data_layout, image, slice.leaf);
                llvm::Value *addr = table_read->getArgOperand(1);
                // The table base: the address at index 0 (the leaf and any
                // opaque input read as 0 / their file bytes).
                llvm::Constant *zero = slice.leaf ? llvm::Constant::getNullValue(slice.leaf->getType()) : nullptr;
                evaluator.eval(target, zero);
                auto *base = llvm::dyn_cast_or_null<llvm::ConstantInt>(evaluator.eval(addr, zero));
                std::uint64_t stride = width / 8;
                std::set<std::uint64_t> targets;
                if (base != nullptr) {
                    for (std::uint64_t j = 0; j <= options.max_cases; ++j) {
                        std::uint64_t slot = base->getZExtValue() + j * stride;
                        auto *out = llvm::dyn_cast_or_null<llvm::ConstantInt>(
                            evaluator.eval_pinned(target, addr, llvm::ConstantInt::get(addr->getType(), slot)));
                        if (out == nullptr || !image.is_executable(out->getZExtValue())) break;
                        // The pin must actually route through the table slot.
                        if (evaluator.last_reads().count({slot, width}) == 0) break;
                        targets.insert(out->getZExtValue());
                    }
                }
                if (targets.size() >= 2) {
                    if (trace)
                        std::fputs(std::format("site 0x{:x}: extent scan found {} targets from base 0x{:x} stride {}\n",
                                               site, targets.size(), base->getZExtValue(), stride)
                                       .c_str(),
                                   stderr);
                    (classify(evaluator) ? result.tail_calls : result.tables)[site] =
                        std::vector<std::uint64_t>(targets.begin(), targets.end());
                }
        }

        // A single constant target: a direct or computed jump to one place (a
        // GOT / PLT tail call, or a jump whose only inputs are the image
        // bytes). Only for a genuine constant jump — never a memory-indexed
        // table, whose one entry the file bytes happen to select would be an
        // incomplete resolution (that stays unresolved for the dispatcher, or
        // is handled by the extent scan).
        if (slice.leaf == nullptr && table_read == nullptr && result.tables.count(site) == 0 &&
            result.tail_calls.count(site) == 0) {
            Evaluator evaluator(data_layout, image, nullptr);
            auto *out = llvm::dyn_cast_or_null<llvm::ConstantInt>(evaluator.eval(target, nullptr));
            if (out != nullptr && image.is_executable(out->getZExtValue()))
                (classify(evaluator) ? result.tail_calls : result.tables)[site] = {out->getZExtValue()};
        }
    }
    return result;
}

} // namespace taroo::discover
