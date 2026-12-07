// taroo-ir-to-c: optional last pipeline stage, after taroo-irclean.
//
// Deliberately small, fail-closed C23 backend for scalar recovered SSA. Keeps
// the recovered CFG as labels and translates phi nodes with parallel copies.
// It does not infer source variable names or claim to reconstruct source text.
#include <llvm/ADT/SmallString.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>

#include <fstream>
#include <limits>
#include <map>
#include <print>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace {
unsigned width(llvm::Type *type) {
    auto *integer = llvm::dyn_cast<llvm::IntegerType>(type);
    if (!integer) throw std::runtime_error("C export requires scalar integer SSA; memory/vector/FP values remain");
    auto bits = integer->getBitWidth();
    if (bits != 1 && bits != 8 && bits != 16 && bits != 32 && bits != 64 && bits != 128)
        throw std::runtime_error("unsupported C integer width");
    return bits;
}
std::string type(llvm::Type *t, bool sign = false) {
    auto bits = width(t);
    if (bits == 1) return sign ? "int8_t" : "uint8_t";
    if (bits == 128) return sign ? "i128" : "u128";
    return std::string(sign ? "int" : "uint") + std::to_string(bits) + "_t";
}

class Emitter {
    std::ostringstream out;
    std::map<const llvm::Value *, std::string> names;
    std::map<const llvm::BasicBlock *, std::string> labels;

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
        if (auto it = names.find(v); it != names.end()) return it->second;
        throw std::runtime_error("unsupported constant or nonlocal SSA value in C export");
    }
    std::string operand(const llvm::Value *v, bool sign = false) {
        if (sign && width(v->getType()) == 1) return "(-(int)" + value(v) + ")";
        if (sign) if (auto *constant = llvm::dyn_cast<llvm::ConstantInt>(v);
                     constant && constant->getBitWidth() <= 64) {
            if (constant->getSExtValue() == std::numeric_limits<std::int64_t>::min())
                return "(-INT64_C(9223372036854775807) - INT64_C(1))";
            return "INT64_C(" + std::to_string(constant->getSExtValue()) + ")";
        }
        if (!sign && width(v->getType()) >= 64) return value(v);
        return "((" + (sign ? type(v->getType(), true) : width(v->getType()) > 64 ? "u128" : "uint64_t") + ")" + value(v) + ")";
    }
    void edge(const llvm::BasicBlock &from, const llvm::BasicBlock *to, std::string indent) {
        for (const auto &phi : to->phis())
            out << indent << "next_" << value(&phi) << " = " << value(phi.getIncomingValueForBlock(&from)) << ";\n";
        for (const auto &phi : to->phis()) out << indent << value(&phi) << " = next_" << value(&phi) << ";\n";
        out << indent << "goto " << labels.at(to) << ";\n";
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
            case llvm::CmpInst::ICMP_ULT: case llvm::CmpInst::ICMP_SLT: relation = "<"; break;
            case llvm::CmpInst::ICMP_ULE: case llvm::CmpInst::ICMP_SLE: relation = "<="; break;
            case llvm::CmpInst::ICMP_UGT: case llvm::CmpInst::ICMP_SGT: relation = ">"; break;
            case llvm::CmpInst::ICMP_UGE: case llvm::CmpInst::ICMP_SGE: relation = ">="; break;
            default: throw std::runtime_error("unsupported comparison");
            }
            return operand(inst.getOperand(0), compare->isSigned()) + " " + relation + " " + operand(inst.getOperand(1), compare->isSigned());
        }
        if (auto *select = llvm::dyn_cast<llvm::SelectInst>(&inst))
            return value(select->getCondition()) + " ? " + value(select->getTrueValue()) + " : " + value(select->getFalseValue());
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
            return count + " ? ((" + a + " << " + (left ? count : reverse) + ") | (" + b + " >> " + (left ? reverse : count) + ")) : " + (left ? a : b);
        }
        throw std::runtime_error("unsupported C instruction: " + std::string(inst.getOpcodeName()));
    }

public:
    std::string emit(const llvm::Module &module) {
        out << "/* Generated from recovered LLVM SSA. Clang C23; original block contracts apply.\n"
               " * Labels preserve the recovered CFG; variable names are not source names. */\n"
               "#include <stdint.h>\n"
               "typedef unsigned _BitInt(128) u128;\n"
               "typedef signed _BitInt(128) i128;\n\n";
        for (const auto &fn : module) {
            if (fn.isDeclaration()) continue;
            if (!std::regex_match(fn.getName().str(), std::regex("[A-Za-z_][A-Za-z_0-9]*")))
                throw std::runtime_error("function name is not a C identifier");
            names.clear(); labels.clear();
            out << type(fn.getReturnType()) << " " << fn.getName().str() << "(";
            unsigned number = 0;
            for (const auto &arg : fn.args()) {
                if (number) out << ", ";
                names[&arg] = "argument" + std::to_string(number++);
                out << type(arg.getType()) << " " << names.at(&arg);
            }
            if (!number) out << "void";
            out << ") {\n";
            number = 0;
            for (const auto &block : fn) {
                labels[&block] = "block" + std::to_string(labels.size());
                for (const auto &inst : block) if (!inst.getType()->isVoidTy()) {
                    names[&inst] = "v" + std::to_string(number++);
                    out << "  " << type(inst.getType()) << " " << names.at(&inst);
                    if (llvm::isa<llvm::PHINode>(inst)) out << ", next_" << names.at(&inst);
                    out << ";\n";
                }
            }
            for (const auto &block : fn) {
                out << "\n" << labels.at(&block) << ":\n";
                for (const auto &inst : block) {
                    if (llvm::isa<llvm::PHINode>(inst)) continue;
                    if (auto *branch = llvm::dyn_cast<llvm::BranchInst>(&inst)) {
                        if (branch->isUnconditional()) edge(block, branch->getSuccessor(0), "  ");
                        else {
                            out << "  if (" << value(branch->getCondition()) << ") {\n";
                            edge(block, branch->getSuccessor(0), "    ");
                            out << "  } else {\n";
                            edge(block, branch->getSuccessor(1), "    ");
                            out << "  }\n";
                        }
                    } else if (auto *ret = llvm::dyn_cast<llvm::ReturnInst>(&inst)) {
                        if (!ret->getReturnValue()) throw std::runtime_error("void return unsupported");
                        out << "  return " << value(ret->getReturnValue()) << ";\n";
                    } else if (auto *call = llvm::dyn_cast<llvm::IntrinsicInst>(&inst);
                               call && call->getIntrinsicID() == llvm::Intrinsic::trap) out << "  __builtin_trap();\n";
                    else if (llvm::isa<llvm::UnreachableInst>(inst)) out << "  __builtin_unreachable();\n";
                    else {
                        auto text = expression(inst);
                        out << "  " << value(&inst) << " = ";
                        if (width(inst.getType()) == 1) out << "(" << text << ") & 1";
                        else out << text;
                        out << ";\n";
                    }
                }
            }
            out << "}\n\n";
        }
        return out.str();
    }
};
} // namespace

int main(int argc, char **argv) {
    if (argc != 3) { std::println(stderr, "usage: taroo-ir-to-c <input.ll> <output.c>"); return 1; }
    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseIRFile(argv[1], diagnostic, context);
    if (!module) { diagnostic.print(argv[0], llvm::errs()); return 1; }
    if (llvm::verifyModule(*module, &llvm::errs())) return 1;
    try {
        auto text = Emitter().emit(*module);
        std::ofstream output(argv[2]);
        output << text;
        output.flush();
        if (!output) throw std::runtime_error("C output write failed");
    } catch (const std::exception &error) { std::println(stderr, "{}", error.what()); return 1; }
}
