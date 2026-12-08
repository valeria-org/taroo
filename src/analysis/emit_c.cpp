// Fail-closed C23 emitter for scalar recovered LLVM SSA (see emit_c.hpp).

#include "taroo/analysis/emit_c.hpp"

#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>

#include <cctype>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace taroo::analysis {
namespace {

bool is_c_identifier(std::string_view name) noexcept {
    if (name.empty()) return false;
    const unsigned char first = static_cast<unsigned char>(name.front());
    if (!(std::isalpha(first) || first == '_')) return false;
    for (char ch : name.substr(1)) {
        const unsigned char c = static_cast<unsigned char>(ch);
        if (!(std::isalnum(c) || c == '_')) return false;
    }
    return true;
}

unsigned width(llvm::Type *type) {
    auto *integer = llvm::dyn_cast<llvm::IntegerType>(type);
    if (!integer)
        throw std::runtime_error("C export requires scalar integer SSA; memory/vector/FP values remain");
    auto bits = integer->getBitWidth();
    if (bits != 1 && bits != 8 && bits != 16 && bits != 32 && bits != 64 && bits != 128)
        throw std::runtime_error("unsupported C integer width");
    return bits;
}

std::string c_type(llvm::Type *t, bool sign = false) {
    auto bits = width(t);
    if (bits == 1) return sign ? "int8_t" : "uint8_t";
    if (bits == 128) return sign ? "i128" : "u128";
    return std::string(sign ? "int" : "uint") + std::to_string(bits) + "_t";
}

class Emitter {
    std::ostringstream out_;
    std::map<const llvm::Value *, std::string> names_;
    std::map<const llvm::BasicBlock *, std::string> labels_;

    std::string value(const llvm::Value *v) {
        if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(v)) {
            auto integer = c->getValue();
            if (integer.getBitWidth() > 64) {
                auto hi = integer.lshr(64).trunc(64).getZExtValue();
                auto lo = integer.trunc(64).getZExtValue();
                return "(((u128)UINT64_C(" + std::to_string(hi) + ") << 64) | UINT64_C(" + std::to_string(lo) + "))";
            }
            return "UINT64_C(" + std::to_string(integer.getZExtValue()) + ")";
        }
        if (auto it = names_.find(v); it != names_.end()) return it->second;
        throw std::runtime_error("unsupported constant or nonlocal SSA value in C export");
    }

    std::string operand(const llvm::Value *v, bool sign = false) {
        if (sign && width(v->getType()) == 1) return "(-(int)" + value(v) + ")";
        if (sign)
            if (auto *constant = llvm::dyn_cast<llvm::ConstantInt>(v);
                constant && constant->getBitWidth() <= 64) {
                if (constant->getSExtValue() == std::numeric_limits<std::int64_t>::min())
                    return "(-INT64_C(9223372036854775807) - INT64_C(1))";
                return "INT64_C(" + std::to_string(constant->getSExtValue()) + ")";
            }
        if (!sign && width(v->getType()) >= 64) return value(v);
        return "((" + (sign ? c_type(v->getType(), true) : width(v->getType()) > 64 ? "u128" : "uint64_t") + ")" +
               value(v) + ")";
    }

    void edge(const llvm::BasicBlock &from, const llvm::BasicBlock *to, std::string_view indent) {
        for (const auto &phi : to->phis())
            out_ << indent << "next_" << value(&phi) << " = " << value(phi.getIncomingValueForBlock(&from)) << ";\n";
        for (const auto &phi : to->phis())
            out_ << indent << value(&phi) << " = next_" << value(&phi) << ";\n";
        out_ << indent << "goto " << labels_.at(to) << ";\n";
    }

    std::string expression(const llvm::Instruction &inst) {
        if (auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(&inst)) {
            std::string op;
            switch (binary->getOpcode()) {
            case llvm::Instruction::Add: op = "+"; break;
            case llvm::Instruction::Sub: op = "-"; break;
            case llvm::Instruction::Mul: op = "*"; break;
            case llvm::Instruction::And: op = "&"; break;
            case llvm::Instruction::Or: op = "|"; break;
            case llvm::Instruction::Xor: op = "^"; break;
            case llvm::Instruction::Shl: op = "<<"; break;
            case llvm::Instruction::LShr: op = ">>"; break;
            default: throw std::runtime_error("unsupported C binary operation: " + std::string(inst.getOpcodeName()));
            }
            return operand(inst.getOperand(0)) + " " + op + " " + operand(inst.getOperand(1));
        }
        if (auto *compare = llvm::dyn_cast<llvm::ICmpInst>(&inst)) {
            std::string relation;
            switch (compare->getPredicate()) {
            case llvm::CmpInst::ICMP_EQ: relation = "=="; break;
            case llvm::CmpInst::ICMP_NE: relation = "!="; break;
            case llvm::CmpInst::ICMP_ULT:
            case llvm::CmpInst::ICMP_SLT: relation = "<"; break;
            case llvm::CmpInst::ICMP_ULE:
            case llvm::CmpInst::ICMP_SLE: relation = "<="; break;
            case llvm::CmpInst::ICMP_UGT:
            case llvm::CmpInst::ICMP_SGT: relation = ">"; break;
            case llvm::CmpInst::ICMP_UGE:
            case llvm::CmpInst::ICMP_SGE: relation = ">="; break;
            default: throw std::runtime_error("unsupported comparison");
            }
            return operand(inst.getOperand(0), compare->isSigned()) + " " + relation + " " +
                   operand(inst.getOperand(1), compare->isSigned());
        }
        if (auto *select = llvm::dyn_cast<llvm::SelectInst>(&inst))
            return value(select->getCondition()) + " ? " + value(select->getTrueValue()) + " : " +
                   value(select->getFalseValue());
        if (llvm::isa<llvm::TruncInst, llvm::ZExtInst>(&inst)) return value(inst.getOperand(0));
        if (llvm::isa<llvm::SExtInst>(&inst)) return operand(inst.getOperand(0), true);
        if (auto *call = llvm::dyn_cast<llvm::IntrinsicInst>(&inst)) {
            if (call->getIntrinsicID() != llvm::Intrinsic::fshl && call->getIntrinsicID() != llvm::Intrinsic::fshr)
                throw std::runtime_error("unsupported C intrinsic");
            auto bits = width(inst.getType());
            bool left = call->getIntrinsicID() == llvm::Intrinsic::fshl;
            std::string count = "(" + operand(call->getArgOperand(2)) + " & " + std::to_string(bits - 1) + ")";
            std::string reverse = "((0 - " + count + ") & " + std::to_string(bits - 1) + ")";
            auto a = operand(call->getArgOperand(0)), b = operand(call->getArgOperand(1));
            return count + " ? ((" + a + " << " + (left ? count : reverse) + ") | (" + b + " >> " +
                   (left ? reverse : count) + ")) : " + (left ? a : b);
        }
        throw std::runtime_error("unsupported C instruction: " + std::string(inst.getOpcodeName()));
    }

public:
    std::string emit(const llvm::Module &module) {
        out_ << "/* Generated from recovered LLVM SSA. Clang C23; original block contracts apply.\n"
                " * Labels preserve the recovered CFG; variable names are not source names. */\n"
                "#include <stdint.h>\n"
                "typedef unsigned _BitInt(128) u128;\n"
                "typedef signed _BitInt(128) i128;\n\n";
        for (const auto &fn : module) {
            if (fn.isDeclaration()) continue;
            if (!is_c_identifier(fn.getName().str()))
                throw std::runtime_error("function name is not a C identifier: " + fn.getName().str());
            names_.clear();
            labels_.clear();
            out_ << c_type(fn.getReturnType()) << " " << fn.getName().str() << "(";
            unsigned number = 0;
            for (const auto &arg : fn.args()) {
                if (number) out_ << ", ";
                names_[&arg] = "argument" + std::to_string(number++);
                out_ << c_type(arg.getType()) << " " << names_.at(&arg);
            }
            if (!number) out_ << "void";
            out_ << ") {\n";
            number = 0;
            for (const auto &block : fn) {
                labels_[&block] = "block" + std::to_string(labels_.size());
                for (const auto &inst : block)
                    if (!inst.getType()->isVoidTy()) {
                        names_[&inst] = "v" + std::to_string(number++);
                        out_ << "  " << c_type(inst.getType()) << " " << names_.at(&inst);
                        if (llvm::isa<llvm::PHINode>(inst)) out_ << ", next_" << names_.at(&inst);
                        out_ << ";\n";
                    }
            }
            for (const auto &block : fn) {
                out_ << "\n" << labels_.at(&block) << ":\n";
                for (const auto &inst : block) {
                    if (llvm::isa<llvm::PHINode>(inst)) continue;
                    if (auto *branch = llvm::dyn_cast<llvm::BranchInst>(&inst)) {
                        if (branch->isUnconditional()) {
                            edge(block, branch->getSuccessor(0), "  ");
                        } else {
                            out_ << "  if (" << value(branch->getCondition()) << ") {\n";
                            edge(block, branch->getSuccessor(0), "    ");
                            out_ << "  } else {\n";
                            edge(block, branch->getSuccessor(1), "    ");
                            out_ << "  }\n";
                        }
                    } else if (auto *ret = llvm::dyn_cast<llvm::ReturnInst>(&inst)) {
                        if (!ret->getReturnValue()) throw std::runtime_error("void return unsupported");
                        out_ << "  return " << value(ret->getReturnValue()) << ";\n";
                    } else if (auto *call = llvm::dyn_cast<llvm::IntrinsicInst>(&inst);
                               call && call->getIntrinsicID() == llvm::Intrinsic::trap) {
                        out_ << "  __builtin_trap();\n";
                    } else if (llvm::isa<llvm::UnreachableInst>(inst)) {
                        out_ << "  __builtin_unreachable();\n";
                    } else {
                        auto text = expression(inst);
                        out_ << "  " << value(&inst) << " = ";
                        if (width(inst.getType()) == 1)
                            out_ << "(" << text << ") & 1";
                        else
                            out_ << text;
                        out_ << ";\n";
                    }
                }
            }
            out_ << "}\n\n";
        }
        return out_.str();
    }
};

} // namespace

Result<std::string> emit_c(const llvm::Module &module) {
    try {
        return Emitter().emit(module);
    } catch (const std::exception &error) {
        return make_error(ErrorCode::Unsupported, error.what());
    }
}

} // namespace taroo::analysis
