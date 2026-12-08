#include "taroo/devirt/eval.hpp"
#include "taroo/lift/state.hpp"

#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <gtest/gtest.h>

#include <format>
#include <map>
#include <string_view>

using namespace taroo;

namespace {
Result<devirt::EvalResult> float_ir(std::string_view body, devirt::ByteStore &memory,
                                  const devirt::EvalOptions &options) {
    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    const auto ir = std::format(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {{
          %bits_a = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          %bits_b = call i64 @__taroo_read_64(ptr %mem, i64 4104)
          %a = bitcast i64 %bits_a to double
          %b = bitcast i64 %bits_b to double
          {}
        }})", body);
    auto module = llvm::parseAssemblyString(ir, diagnostic, context);
    if (!module) return make_error(ErrorCode::InvalidArgument, diagnostic.getMessage().str());
    if (llvm::verifyModule(*module, &llvm::errs()))
        return make_error(ErrorCode::InvalidArgument, "invalid floating diagnostic IR");
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}
}

// The value of an exact expression with each memory input bound to the
// 8-byte word at its address.
std::uint64_t evaluate_at(const devirt::SemanticExpression &e, std::uint64_t a, std::uint64_t b) {
    std::map<std::uint64_t, llvm::APInt> values;
    for (const auto &input : e.inputs()) {
        EXPECT_TRUE(input.address && !input.opaque);
        const auto word = *input.address == 4096 ? a : b;
        values.emplace(input.id, llvm::APInt(64, word).trunc(input.width));
    }
    auto value = e.evaluate(values);
    EXPECT_TRUE(value) << value.error().message;
    return value ? value->getZExtValue() : 0;
}

// SSE arithmetic is IEEE 754 binary64, rounded to nearest even: concrete
// operands fold to the exact encoding, symbolic ones give exact expressions.
TEST(DevirtFloatSemantics, FloatingDataEffectsAreExactIeeeOperations) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    struct Case { const char *operation; std::uint64_t one_two, third; };
    // 1.0 op 2.0, and 1.0 op 3.0 (inexact: rounding is visible).
    for (const auto &[operation, one_two, third] : {Case{"fadd", 0x4008000000000000, 0x4010000000000000},
                                                   Case{"fmul", 0x4000000000000000, 0x4008000000000000},
                                                   Case{"fdiv", 0x3fe0000000000000, 0x3fd5555555555555}})
        for (bool concrete : {false, true}) {
        SCOPED_TRACE(std::format("{} concrete={}", operation, concrete));
        devirt::ByteStore memory;
        if (concrete) {
            memory.write(4096, 8, 0x3ff0000000000000ull); // 1.0
            memory.write(4104, 8, 0x4000000000000000ull); // 2.0
        }
        devirt::EvalOptions options;
        options.capture_semantics = true;
        options.capture_memory_effects = true;
        options.seed_return_address = false;
        auto result = float_ir(std::format(R"(
            %floating = {} double %a, %b
            %bits = bitcast double %floating to i64
            store i64 %bits, ptr %state
            ret i64 100
        )", operation), memory, options);
        ASSERT_TRUE(result) << result.error().message;
        EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
        EXPECT_EQ(result->next, 100u);
        ASSERT_EQ(result->semantic_writes.size(), 1u);
        const auto &effect = result->semantic_writes.front().value;
        ASSERT_TRUE(effect);
        EXPECT_TRUE(effect.exact());
        EXPECT_TRUE(result->memory_trace_complete);
        if (concrete) {
            EXPECT_EQ(memory.read(options.state_base, 8), one_two);
        } else {
            EXPECT_FALSE(memory.read(options.state_base, 8));
            EXPECT_EQ(evaluate_at(effect, 0x3ff0000000000000, 0x4000000000000000), one_two);
            EXPECT_EQ(evaluate_at(effect, 0x3ff0000000000000, 0x4008000000000000), third);
        }
    }
}

TEST(DevirtFloatSemantics, FloatingComparisonsForkOnExactPredicates) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto body = R"(
        %comparison = fcmp uno double %a, %b
        br i1 %comparison, label %unordered, label %ordered
      unordered:
        store i64 1, ptr %state
        ret i64 100
      ordered:
        store i64 0, ptr %state
        ret i64 100
    )";
    devirt::ByteStore initial;
    devirt::EvalOptions options;
    options.capture_semantics = true;
    options.capture_memory_effects = true;
    options.seed_return_address = false;
    auto fork = float_ir(body, initial, options);
    ASSERT_TRUE(fork) << fork.error().message;
    EXPECT_EQ(fork->stop, devirt::EvalStop::DataBranch);
    ASSERT_TRUE(fork->fork_expression);
    ASSERT_TRUE(fork->fork_expression.exact());
    EXPECT_EQ(evaluate_at(fork->fork_expression, 0x3ff0000000000000, 0x7ff8000000000000), 1u); // NaN
    EXPECT_EQ(evaluate_at(fork->fork_expression, 0x3ff0000000000000, 0xfff0000000000000), 0u); // -inf
    for (bool unordered : {false, true}) {
        SCOPED_TRACE(unordered);
        auto memory = initial;
        options.branch_choices = {unordered};
        auto result = float_ir(body, memory, options);
        ASSERT_TRUE(result) << result.error().message;
        EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
        ASSERT_EQ(result->guards.size(), 1u);
        EXPECT_TRUE(result->guards.front().exact());
        EXPECT_TRUE(result->memory_trace_complete);
        EXPECT_EQ(memory.read(options.state_base, 8), unordered ? 1u : 0u);
    }
}

// x86 float-to-integer conversions write the integer indefinite for a NaN or
// an out-of-range value, not a saturated one.
TEST(DevirtFloatSemantics, OutOfRangeConversionsAreIntegerIndefinite) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (const auto &[input, expected] : {std::pair{0x7ff8000000000000ull, 0x80000000ull},   // NaN
                                          std::pair{0x41e0000000000000ull, 0x80000000ull},   // 2^31
                                          std::pair{0xc1e0000000200000ull, 0x80000000ull},   // -(2^31 + 1)
                                          std::pair{0xc000000000000000ull, 0xfffffffeull}}) { // -2.0
        SCOPED_TRACE(std::format("{:#x}", input));
        devirt::ByteStore memory;
        memory.write(4096, 8, input);
        memory.write(4104, 8, 0);
        devirt::EvalOptions options;
        options.seed_return_address = false;
        auto result = float_ir(R"(
            %t = call double @llvm.trunc.f64(double %a)
            %s = call i32 @llvm.fptosi.sat.i32.f64(double %t)
            %out = fcmp uge double %t, 0x41E0000000000000
            %r = select i1 %out, i32 -2147483648, i32 %s
            %w = zext i32 %r to i64
            store i64 %w, ptr %state
            ret i64 100
          }
          declare double @llvm.trunc.f64(double)
          declare i32 @llvm.fptosi.sat.i32.f64(double)
          define void @unused() {
            ret void
        )", memory, options);
        ASSERT_TRUE(result) << result.error().message;
        EXPECT_EQ(memory.read(options.state_base, 8), expected);
    }
}
