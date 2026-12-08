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
#include <vector>

using namespace taroo;

namespace {
Result<devirt::EvalResult> evaluate_signed_ir(std::string_view ir, devirt::ByteStore &memory,
                                            const devirt::EvalOptions &options) {
    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(llvm::StringRef(ir.data(), ir.size()), diagnostic, context);
    if (!module) return make_error(ErrorCode::InvalidArgument, diagnostic.getMessage().str());
    if (llvm::verifyModule(*module, &llvm::errs()))
        return make_error(ErrorCode::InvalidArgument, "invalid signed-division test IR");
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}

std::vector<llvm::APInt> division_samples(unsigned width) {
    return {llvm::APInt(width, 0), llvm::APInt(width, 1), llvm::APInt(width, 2),
            llvm::APInt(width, 3), llvm::APInt(width, 7), llvm::APInt(width, -7, true),
            llvm::APInt::getAllOnes(width), llvm::APInt::getSignedMinValue(width),
            llvm::APInt::getSignedMinValue(width) + 1,
            llvm::APInt::getSignedMaxValue(width)};
}

void check_division_values(const devirt::SemanticExpression &value, unsigned width,
                           std::string_view operation, bool guard_overflow, bool positive_divisor) {
    ASSERT_TRUE(value.exact());
    ASSERT_EQ(value.inputs().size(), 2u);
    for (const auto &a : division_samples(width)) for (const auto &raw_b : division_samples(width)) {
        auto b = raw_b | llvm::APInt(width, 1);
        if (positive_divisor) b &= llvm::APInt::getSignedMaxValue(width);
        if (guard_overflow && a.isMinSignedValue() && b.isAllOnes()) b = llvm::APInt(width, 1);
        std::map<std::uint64_t, llvm::APInt> inputs;
        for (const auto &input : value.inputs()) {
            ASSERT_TRUE(input.address);
            ASSERT_TRUE(*input.address == 4096 || *input.address == 4104);
            inputs.emplace(input.id, *input.address == 4096 ? a : raw_b);
        }
        const auto actual = value.evaluate(inputs);
        ASSERT_TRUE(actual) << actual.error().message;
        EXPECT_EQ(*actual, operation == "sdiv" ? a.sdiv(b) : a.srem(b));
    }
}
}

TEST(DevirtSignedDivision, PositiveRuntimeDivisorsPreserveSignedQuotientsAndRemainders) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (unsigned width : {8u, 16u, 32u, 64u}) for (std::string_view operation : {"sdiv", "srem"}) {
        SCOPED_TRACE(std::format("{} i{}", operation, width));
        const auto ir = std::format(R"(
            declare i{0} @__taroo_read_{0}(ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {{
              %a = call i{0} @__taroo_read_{0}(ptr %mem, i64 4096)
              %raw = call i{0} @__taroo_read_{0}(ptr %mem, i64 4104)
              %positive = and i{0} %raw, {2}
              %b = or i{0} %positive, 1
              %value = {1} i{0} %a, %b
              store i{0} %value, ptr %state
              ret i64 100
            }})", width, operation, llvm::APInt::getSignedMaxValue(width).getZExtValue());
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_signed_ir(ir, memory, options);
        ASSERT_TRUE(result) << result.error().message;
        ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch);
        check_division_values(memory.semantic_value(options.state_base, width / 8), width, operation, false, true);
    }
}

TEST(DevirtSignedDivision, CorrelatedOverflowGuardIsExactAndRejectsUnrelatedGuards) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (bool unrelated : {false, true}) for (std::string_view operation : {"sdiv", "srem"}) {
        SCOPED_TRACE(std::format("{} unrelated={}", operation, unrelated));
        const auto ir = std::format(R"(
            declare i8 @__taroo_read_8(ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {{
              %a = call i8 @__taroo_read_8(ptr %mem, i64 4096)
              %raw = call i8 @__taroo_read_8(ptr %mem, i64 4104)
              %other = call i8 @__taroo_read_8(ptr %mem, i64 4112)
              %b = or i8 %raw, 1
              %minimum = icmp eq i8 %{1}, -128
              %minusone = icmp eq i8 %b, -1
              %overflow = and i1 %minimum, %minusone
              %safe = select i1 %overflow, i8 1, i8 %b
              %x = freeze i8 %a
              %y = freeze i8 %safe
              %value = {0} i8 %x, %y
              store i8 %value, ptr %state
              ret i64 100
            }})", operation, unrelated ? "other" : "a");
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_signed_ir(ir, memory, options);
        ASSERT_TRUE(result) << result.error().message;
        auto value = memory.semantic_value(options.state_base, 1);
        if (unrelated) EXPECT_FALSE(value.exact());
        else check_division_values(value, 8, operation, true, false);
    }
}

TEST(DevirtSignedDivision, ZeroAndMinusOneSelectGuardsSurviveMinMaxAndSignExtension) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (std::string_view operation : {"sdiv", "srem"}) {
        const auto ir = std::format(R"(
            declare i64 @__taroo_read_64(ptr, i64)
            declare i64 @llvm.umax.i64(i64, i64)
            define i64 @region(ptr %state, ptr %mem) {{
              %a = call i64 @__taroo_read_64(ptr %mem, i64 4096)
              %raw = call i64 @__taroo_read_64(ptr %mem, i64 4104)
              %b = or i64 %raw, 1
              %minusone = icmp eq i64 %b, -1
              %nonzero = call i64 @llvm.umax.i64(i64 %b, i64 1)
              %safe = select i1 %minusone, i64 1, i64 %nonzero
              %widea = sext i64 %a to i128
              %wideb = sext i64 %safe to i128
              %value = {0} i128 %widea, %wideb
              %answer = trunc i128 %value to i64
              store i64 %answer, ptr %state
              ret i64 100
            }})", operation);
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_signed_ir(ir, memory, options);
        ASSERT_TRUE(result) << result.error().message;
        auto value = memory.semantic_value(options.state_base, 8);
        ASSERT_TRUE(value.exact());
        for (const auto &a : division_samples(64)) for (const auto &raw : division_samples(64)) {
            auto b = raw | llvm::APInt(64, 1);
            if (b.isAllOnes()) b = llvm::APInt(64, 1);
            std::map<std::uint64_t, llvm::APInt> inputs;
            for (const auto &input : value.inputs()) {
                ASSERT_TRUE(input.address);
                inputs.emplace(input.id, *input.address == 4096 ? a : raw);
            }
            auto actual = value.evaluate(inputs);
            ASSERT_TRUE(actual);
            EXPECT_EQ(*actual, operation == "sdiv" ? a.sdiv(b) : a.srem(b));
        }
    }
}

TEST(DevirtSignedDivision, KnownBitsRetainPositiveQuotientAndRemainderBounds) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto ir = R"(
        declare i8 @__taroo_read_8(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %raw = call i8 @__taroo_read_8(ptr %mem, i64 4096)
          %a = and i8 %raw, 127
          %q = sdiv i8 %a, 2
          %r = srem i8 %a, 2
          %positive = icmp sge i8 %q, 0
          %bounded = icmp ult i8 %r, 2
          %good = and i1 %positive, %bounded
          br i1 %good, label %done, label %bad
        done: ret i64 100
        bad: ret i64 -1
        })";
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    auto result = evaluate_signed_ir(ir, memory, options);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(result->next, 100u);
    EXPECT_EQ(result->branches_taken, 0u);
}

TEST(DevirtSignedDivision, UnprovedDefinednessAndExactDivisibilityRemainOpaque) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (std::string_view operation : {"sdiv", "srem", "sdiv exact"})
        for (std::string_view divisor : {"%raw", "%odd", "%positive"}) {
            if (divisor == "%positive" && operation != "sdiv exact") continue;
            const auto ir = std::format(R"(
                declare i8 @__taroo_read_8(ptr, i64)
                define i64 @region(ptr %state, ptr %mem) {{
                  %a = call i8 @__taroo_read_8(ptr %mem, i64 4096)
                  %raw = call i8 @__taroo_read_8(ptr %mem, i64 4104)
                  %odd = or i8 %raw, 1
                  %positive = and i8 %odd, 127
                  %q = {0} i8 %a, {1}
                  store i8 %q, ptr %state
                  ret i64 100
                }})", operation, divisor);
            devirt::ByteStore memory;
            devirt::EvalOptions options;
            options.capture_semantics = true;
            auto result = evaluate_signed_ir(ir, memory, options);
            ASSERT_TRUE(result) << result.error().message;
            EXPECT_FALSE(memory.semantic_value(options.state_base, 1).exact());
        }
}

TEST(DevirtSignedDivision, WiderQuotientPreservesNarrowMachineOverflowFault) {
    constexpr auto ir = R"(
        declare i8 @__taroo_read_8(ptr, i64)
        declare void @__taroo_fault(ptr, ptr, i64, ptr)
        define i64 @region(ptr %state, ptr %mem) {
          %a = call i8 @__taroo_read_8(ptr %mem, i64 4096)
          %raw = call i8 @__taroo_read_8(ptr %mem, i64 4104)
          %b = or i8 %raw, 1
          %widea = sext i8 %a to i16
          %wideb = sext i8 %b to i16
          %q = sdiv i16 %widea, %wideb
          %narrow = trunc i16 %q to i8
          %restored = sext i8 %narrow to i16
          %overflow = icmp ne i16 %q, %restored
          br i1 %overflow, label %fault, label %done
        fault:
          call void @__taroo_fault(ptr %state, ptr %mem, i64 123, ptr null)
          ret i64 -1
        done:
          store i8 %narrow, ptr %state
          ret i64 100
        })";
    for (unsigned dividend : {0u, 127u, 128u, 129u}) {
        devirt::ByteStore memory;
        memory.write(4096, 1, dividend);
        memory.write(4104, 1, 255);
        devirt::EvalOptions options;
        auto result = evaluate_signed_ir(ir, memory, options);
        ASSERT_TRUE(result) << result.error().message;
        EXPECT_EQ(result->stop, dividend == 128 ? devirt::EvalStop::Fault : devirt::EvalStop::Dispatch);
    }
    if (devirt::symbolic_evaluation_available()) {
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_signed_ir(ir, memory, options);
        ASSERT_TRUE(result) << result.error().message;
        EXPECT_EQ(result->stop, devirt::EvalStop::DataBranch);
    }
}

TEST(DevirtSignedDivision, ConcreteUndefinedInputsDoNotBecomeWrappedReturns) {
    for (std::string_view operation : {"sdiv", "srem"}) {
        const auto ir = std::format(R"(
            define i64 @region(ptr %state, ptr %mem) {{
              %q = {0} i8 -128, -1
              store i8 %q, ptr %state
              ret i64 100
            }})", operation);
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        auto result = evaluate_signed_ir(ir, memory, options);
        ASSERT_TRUE(result) << result.error().message;
        EXPECT_EQ(result->stop, devirt::EvalStop::Fault);
    }
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    auto result = evaluate_signed_ir(R"(
        define i64 @region(ptr %state, ptr %mem) {
          %q = sdiv exact i8 3, 2
          store i8 %q, ptr %state
          ret i64 100
        })", memory, options);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->stop, devirt::EvalStop::Fault);
}

TEST(DevirtSignedDivision, PoisonFreezeCannotCertifyDivisionEvenThroughKnownBitsAndGuards) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    // Each fragment produces a possibly poison frozen value. Its partial bits
    // or apparent constant must not become a signed-division certificate.
    const std::vector<std::pair<std::string_view, std::string_view>> fragments{
        {"%p = sext i8 poison to i16\n %a = freeze i16 %p", "%b = add i16 -1, 0"},
        {"%a = add i16 7, 0", "%p = sext i8 poison to i16\n %b = freeze i16 %p"},
        {"%p = and i16 poison, 0\n %a = freeze i16 %p", "%b = add i16 3, 0"},
        {"%a = add i16 7, 0", "%p = and i16 poison, 1\n %b = freeze i16 %p"},
        {"%a = add i16 7, 0", R"(
          %p = and i16 poison, 1
          %f = freeze i16 %p
          %m = call i16 @llvm.umax.i16(i16 %f, i16 1)
          %zero = icmp eq i16 %m, 0
          %b = select i1 %zero, i16 1, i16 %m)"},
        {R"(
          %x = call i8 @__taroo_read_8(ptr %mem, i64 4096)
          %poison = add nsw i8 %x, 1
          %p = sext i8 %poison to i16
          %a = freeze i16 %p)", "%b = add i16 -1, 0"},
    };
    for (std::string_view operation : {"sdiv", "srem"}) for (const auto &[a, b] : fragments) {
        SCOPED_TRACE(std::format("{} {} {}", operation, a, b));
        const auto ir = std::format(R"(
            declare i8 @__taroo_read_8(ptr, i64)
            declare i16 @llvm.umax.i16(i16, i16)
            define i64 @region(ptr %state, ptr %mem) {{
              {1}
              {2}
              %q = {0} i16 %a, %b
              store i16 %q, ptr %state
              ret i64 100
            }})", operation, a, b);
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_signed_ir(ir, memory, options);
        ASSERT_TRUE(result) << result.error().message;
        EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
        EXPECT_FALSE(memory.semantic_value(options.state_base, 2).exact());
        EXPECT_FALSE(memory.read(options.state_base, 2));
    }
}

TEST(DevirtSignedDivision, UnprovedNoWrapOperandsRemainOpaqueWithoutFreeze) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (bool concrete : {false, true}) for (std::string_view operation : {"sdiv", "srem"}) {
        const auto ir = std::format(R"(
            declare i8 @__taroo_read_8(ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {{
              %x = call i8 @__taroo_read_8(ptr %mem, i64 4096)
              %poison = add nsw i8 %x, 1
              %a = sext i8 %poison to i16
              %q = {0} i16 %a, 3
              store i16 %q, ptr %state
              ret i64 100
            }})", operation);
        devirt::ByteStore memory;
        if (concrete) memory.write(4096, 1, 127);
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_signed_ir(ir, memory, options);
        ASSERT_TRUE(result) << result.error().message;
        EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
        EXPECT_FALSE(memory.semantic_value(options.state_base, 2).exact());
        EXPECT_FALSE(memory.read(options.state_base, 2));
    }
}
