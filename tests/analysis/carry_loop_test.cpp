#include "taroo/analysis/mba.hpp"
#if TAROO_HAS_DEVIRT
#include "taroo/devirt/eval.hpp"
#include "taroo/lift/state.hpp"
#endif
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <gtest/gtest.h>
#include <array>
#include <format>
#include <random>

using namespace taroo;
namespace {
const char *text = R"(
define i64 @region(ptr %state, ptr %mem) {
entry:
  %slot = getelementptr i8, ptr %state, i64 8
  %x = load i64, ptr %state, align 8
  %y = load i64, ptr %slot, align 8
  br label %loop
loop:
  %carry = phi i64 [ %y, %entry ], [ %next_carry, %loop ]
  %value = phi i64 [ %x, %entry ], [ %next_value, %loop ]
  %next_value = xor i64 %value, %carry
  %both = and i64 %carry, %value
  %next_carry = shl i64 %both, 1
  %done = icmp eq i64 %next_carry, 0
  br i1 %done, label %exit, label %loop
exit:
  store i64 %next_value, ptr %state, align 8
  ret i64 100
}
)";

std::unique_ptr<llvm::Module> parse(llvm::LLVMContext &context, std::string_view source) {
    llvm::SMDiagnostic diagnostic;
    return llvm::parseAssemblyString(source, diagnostic, context);
}

void rejects(std::string source) {
    llvm::LLVMContext context;
    auto module = parse(context, source);
    ASSERT_TRUE(module);
    ASSERT_FALSE(llvm::verifyModule(*module));
    EXPECT_EQ(analysis::simplify_carry_loops(*module->getFunction("region")), 0u);
    EXPECT_FALSE(llvm::verifyModule(*module));
}

std::string replace(std::string source, std::string_view from, std::string_view to) {
    const auto at = source.find(from);
    EXPECT_NE(at, std::string::npos);
    source.replace(at, from.size(), to);
    return source;
}
}

#if TAROO_HAS_DEVIRT
TEST(CarryLoop, ExactSummaryMatchesOriginalForLongCarryChainsAndRandomOperands) {
    llvm::LLVMContext context;
    auto before = parse(context, text), after = parse(context, text);
    ASSERT_TRUE(before); ASSERT_TRUE(after);
    EXPECT_EQ(analysis::simplify_carry_loops(*after->getFunction("region")), 1u);
    EXPECT_EQ(analysis::simplify_carry_loops(*after->getFunction("region")), 0u);
    ASSERT_FALSE(llvm::verifyModule(*after));
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    devirt::EvalOptions options; options.seed_return_address = false;
    std::mt19937_64 random(0x5a9432);
    for (unsigned test = 0; test < 192; ++test) {
        const std::uint64_t x = test < 64 ? ((std::uint64_t{1} << test) - 1) : random();
        const std::uint64_t y = test < 64 ? 1 : random();
        devirt::ByteStore original, recovered;
        for (auto *memory : {&original, &recovered}) {
            memory->write(0xdead00000000, 8, x); memory->write(0xdead00000008, 8, y);
        }
        auto a = devirt::evaluate(*before->getFunction("region"), layout, original, options);
        auto b = devirt::evaluate(*after->getFunction("region"), layout, recovered, options);
        ASSERT_TRUE(a); ASSERT_TRUE(b);
        EXPECT_EQ(a->stop, devirt::EvalStop::Dispatch); EXPECT_EQ(b->stop, devirt::EvalStop::Dispatch);
        EXPECT_EQ(original.read(0xdead00000000, 8), x + y);
        EXPECT_EQ(recovered.read(0xdead00000000, 8), x + y);
    }
}
#endif

TEST(CarryLoop, SupportsIndependentOperationOrdering) {
    auto source = replace(text,"  %next_value = xor i64 %value, %carry\n  %both = and i64 %carry, %value",
        "  %both = and i64 %carry, %value\n  %next_value = xor i64 %value, %carry");
    llvm::LLVMContext context; auto module = parse(context, source); ASSERT_TRUE(module);
    EXPECT_EQ(analysis::simplify_carry_loops(*module->getFunction("region")), 1u);
    EXPECT_FALSE(llvm::verifyModule(*module));
}

TEST(CarryLoop, RejectsEscapedCarryAndIntermediateValue) {
    rejects(replace(text,"store i64 %next_value", "store i64 %next_carry"));
    rejects(replace(text,"store i64 %next_value", "store i64 %both"));
    rejects(replace(text,"store i64 %next_value", "store i64 %value"));
}

TEST(CarryLoop, RejectsMemoryOrOtherSideEffectInsideLoop) {
    rejects(replace(text,"  %done = icmp", "  store i64 %value, ptr %state, align 8\n  %done = icmp"));
}

TEST(CarryLoop, RejectsWrongShiftAndOverflowFlags) {
    rejects(replace(text,"shl i64 %both, 1", "shl i64 %both, 2"));
    rejects(replace(text,"shl i64 %both, 1", "shl nuw i64 %both, 1"));
}

TEST(CarryLoop, RejectsWrongBackedgeAndTermination) {
    rejects(replace(text,"icmp eq i64 %next_carry, 0", "icmp ne i64 %next_carry, 0"));
    rejects(replace(text,"label %exit, label %loop", "label %loop, label %exit"));
}
