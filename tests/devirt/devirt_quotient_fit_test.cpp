#include "taroo/devirt/eval.hpp"
#include "taroo/lift/state.hpp"

#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <format>
#include <map>
#include <string_view>
#include <tuple>

using namespace taroo;

namespace {
enum class Numerator { Sext, CqoReload, OtherHigh, PoisonFreeze, PoisonAdd };
enum class Divisor { Positive, Nonzero, Unknown, Zero };

std::string fit_ir(unsigned narrow, Numerator shape, Divisor divisor, bool select_quotient = false) {
    const auto wide = narrow * 2, source = std::max(narrow, 8u);
    auto read = [&](std::string_view name, unsigned address) {
        if (source == narrow) return std::format("%{} = call i{} @__taroo_read_{}(ptr %mem, i64 {})\n",
            name, source, source, address);
        return std::format("%raw_{0} = call i{1} @__taroo_read_{1}(ptr %mem, i64 {2})\n%{0} = trunc i{1} %raw_{0} to i{3}\n",
            name, source, address, narrow);
    };
    std::string definition = read("x", 4096) + read("y", 4104) + read("other", 4112);
    if (shape == Numerator::Sext) definition += std::format("%aw = sext i{} %x to i{}\n", narrow, wide);
    else if (shape == Numerator::PoisonFreeze) definition += std::format(
        "%poisonwide = sext i{} poison to i{}\n%aw = freeze i{} %poisonwide\n", narrow, wide, wide);
    else if (shape == Numerator::PoisonAdd) definition += std::format(
        "%overflow = add nsw i{0} %x, 1\n%aw = sext i{0} %overflow to i{1}\n", narrow, wide);
    else {
        definition += std::format("%sign = ashr i{} %{}, {}\n", narrow,
            shape == Numerator::OtherHigh ? "other" : "x", narrow - 1);
        std::string low = "%x", high = "%sign";
        if (shape == Numerator::CqoReload) {
            definition += std::format(R"(
                %savedlow = getelementptr i8, ptr %state, i64 64
                %savedhigh = getelementptr i8, ptr %state, i64 128
                store i{0} %x, ptr %savedlow
                store i{0} %sign, ptr %savedhigh
                %lowreload = load i{0}, ptr %savedlow
                %highreload = load i{0}, ptr %savedhigh
            )", narrow);
            low = "%lowreload"; high = "%highreload";
        }
        definition += std::format(R"(
            %lo = zext i{0} {2} to i{1}
            %hi = zext i{0} {3} to i{1}
            %shiftedhi = shl i{1} %hi, {0}
            %aw = or i{1} %lo, %shiftedhi
        )", narrow, wide, low, high);
    }
    if (divisor == Divisor::Positive) definition += std::format(
        "%yshift = lshr i{0} %y, 1\n%divisor = or i{0} %yshift, 1\n%bw = sext i{0} %divisor to i{1}\n", narrow, wide);
    else if (divisor == Divisor::Nonzero) definition += std::format(
        "%divisor = or i{0} %y, 1\n%bw = sext i{0} %divisor to i{1}\n", narrow, wide);
    else definition += std::format("%bw = sext i{} {} to i{}\n", narrow,
        divisor == Divisor::Zero ? "0" : "%y", wide);
    if (select_quotient) definition += std::format(R"(
        %negativeone = icmp eq i{0} %bw, -1
        %negated = sub i{0} 0, %aw
        %ordinary = sdiv i{0} %aw, %bw
        %q = select i1 %negativeone, i{0} %negated, i{0} %ordinary
    )", wide);
    else definition += std::format("%q = sdiv i{} %aw, %bw\n", wide);
    return std::format(R"(
        declare i{2} @__taroo_read_{2}(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {{
          {3}
          %short = trunc i{1} %q to i{0}
          %qstore = getelementptr i8, ptr %state, i64 256
          store i{0} %short, ptr %qstore
          %restored = sext i{0} %short to i{1}
          %fits = icmp eq i{1} %q, %restored
          %result = zext i1 %fits to i8
          store i8 %result, ptr %state
          ret i64 100
        }})", narrow, wide, source, definition);
}

Result<devirt::EvalResult> evaluate_fit(std::string_view ir, devirt::ByteStore &memory,
                                      const devirt::EvalOptions &options) {
    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(llvm::StringRef(ir.data(), ir.size()), diagnostic, context);
    if (!module) return make_error(ErrorCode::InvalidArgument, diagnostic.getMessage().str());
    if (llvm::verifyModule(*module, &llvm::errs()))
        return make_error(ErrorCode::InvalidArgument, "invalid quotient-fit test IR");
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}

Result<llvm::APInt> sample(const devirt::SemanticExpression &value, std::uint64_t x,
                          std::uint64_t y, std::uint64_t other = 0) {
    std::map<std::uint64_t, llvm::APInt> inputs;
    for (const auto &input : value.inputs()) {
        if (!input.address || (*input.address != 4096 && *input.address != 4104 && *input.address != 4112))
            return make_error(ErrorCode::InvalidArgument, "unexpected quotient-fit input");
        inputs.emplace(input.id, llvm::APInt(input.width,
            *input.address == 4096 ? x : *input.address == 4104 ? y : other));
    }
    return value.evaluate(inputs);
}

void expect_certified(const devirt::EvalResult &result, devirt::ByteStore &memory,
                      const devirt::EvalOptions &options) {
    ASSERT_EQ(result.stop, devirt::EvalStop::Dispatch);
    ASSERT_EQ(result.next, 100u);
    ASSERT_GE(result.semantic_writes.size(), 2u);
    EXPECT_EQ(memory.read(options.state_base, 1), 1u);
    auto value = result.semantic_writes.back().value.evaluate({});
    ASSERT_TRUE(value) << value.error().message;
    EXPECT_EQ(*value, llvm::APInt(8, 1));
}
}

TEST(DevirtQuotientFit, ExhaustiveSmallSignedInputsAndPositiveDivisorsPreserveQuotients) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (unsigned width = 2; width <= 8; ++width) {
        SCOPED_TRACE(width);
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_fit(fit_ir(width, Numerator::Sext, Divisor::Positive), memory, options);
        ASSERT_TRUE(result) << result.error().message;
        expect_certified(*result, memory, options);
        const auto &q = result->semantic_writes[result->semantic_writes.size() - 2].value;
        ASSERT_TRUE(q.exact());
        for (unsigned x = 0; x < (1u << width); ++x) for (unsigned y = 0; y < (1u << width); ++y) {
            const auto numerator = llvm::APInt(width, x);
            const auto divisor = llvm::APInt(width, (y >> 1) | 1);
            auto actual = sample(q, x, y);
            ASSERT_TRUE(actual) << actual.error().message;
            EXPECT_EQ(*actual, numerator.sdiv(divisor));
        }
    }
}

TEST(DevirtQuotientFit, CorrelatedCqoReloadsAndNativeSelectPreserveSigned64Boundaries) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (auto shape : {Numerator::Sext, Numerator::CqoReload}) for (bool conditional : {false, true}) {
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_fit(fit_ir(64, shape, Divisor::Positive, conditional), memory, options);
        ASSERT_TRUE(result) << result.error().message;
        expect_certified(*result, memory, options);
        const auto &q = result->semantic_writes[result->semantic_writes.size() - 2].value;
        ASSERT_TRUE(q.exact());
        for (std::uint64_t x : {0ull, 1ull, ~0ull, 0x8000000000000000ull, 0x7fffffffffffffffull})
            for (std::uint64_t y : {0ull, 1ull, 2ull, ~0ull, 0x8000000000000000ull}) {
                auto actual = sample(q, x, y);
                ASSERT_TRUE(actual) << actual.error().message;
                EXPECT_EQ(*actual, llvm::APInt(64, x).sdiv(llvm::APInt(64, (y >> 1) | 1)));
            }
    }
}

TEST(DevirtQuotientFit, PossibleNarrowSignedOverflowRemainsAnObservableFitFailure) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    options.capture_semantics = true;
    auto result = evaluate_fit(fit_ir(8, Numerator::Sext, Divisor::Nonzero), memory, options);
    ASSERT_TRUE(result) << result.error().message;
    ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch);
    EXPECT_FALSE(memory.read(options.state_base, 1));
    const auto &fits = result->semantic_writes.back().value;
    ASSERT_TRUE(fits.exact());
    for (auto [x, y, expected] : {std::tuple{128u, 255u, 0u}, {127u, 255u, 1u}, {128u, 1u, 1u}}) {
        auto actual = sample(fits, x, y);
        ASSERT_TRUE(actual) << actual.error().message;
        EXPECT_EQ(*actual, llvm::APInt(8, expected));
    }
}

TEST(DevirtQuotientFit, ZeroAndUnprovedDivisorsAreNotCertified) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (auto divisor : {Divisor::Zero, Divisor::Unknown}) {
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_fit(fit_ir(8, Numerator::Sext, divisor), memory, options);
        ASSERT_TRUE(result) << result.error().message;
        ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch);
        EXPECT_FALSE(memory.read(options.state_base, 1));
        EXPECT_FALSE(result->semantic_writes.back().value.exact());
    }
    devirt::ByteStore concrete;
    concrete.write(4096, 1, 0);
    devirt::EvalOptions options;
    options.capture_semantics = true;
    auto result = evaluate_fit(fit_ir(8, Numerator::Sext, Divisor::Zero), concrete, options);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->stop, devirt::EvalStop::Fault);
}

TEST(DevirtQuotientFit, IndependentHighWordDoesNotAcquireSignExtensionIdentity) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    options.capture_semantics = true;
    auto result = evaluate_fit(fit_ir(8, Numerator::OtherHigh, Divisor::Positive), memory, options);
    ASSERT_TRUE(result) << result.error().message;
    ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch);
    EXPECT_FALSE(memory.read(options.state_base, 1));
    const auto &fits = result->semantic_writes.back().value;
    ASSERT_TRUE(fits.exact());
    auto mismatch = sample(fits, 0, 0, 128);
    auto matching = sample(fits, 0, 0, 0);
    ASSERT_TRUE(mismatch); ASSERT_TRUE(matching);
    EXPECT_EQ(*mismatch, llvm::APInt(8, 0));
    EXPECT_EQ(*matching, llvm::APInt(8, 1));
}

TEST(DevirtQuotientFit, PoisonAndFreezeHazardsDoNotCertifyNarrowQuotients) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (auto shape : {Numerator::PoisonFreeze, Numerator::PoisonAdd}) {
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_fit(fit_ir(8, shape, Divisor::Positive), memory, options);
        ASSERT_TRUE(result) << result.error().message;
        ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch);
        EXPECT_FALSE(memory.read(options.state_base, 1));
        EXPECT_FALSE(result->semantic_writes.back().value.exact());
    }
}

TEST(DevirtQuotientFit, ComparisonOrientationPreservesIdentityAndPredicate) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto ir = fit_ir(8, Numerator::Sext, Divisor::Positive);
    const std::string comparison = "%fits = icmp eq i16 %q, %restored";
    const auto compare_at = ir.find(comparison);
    ASSERT_NE(compare_at, std::string::npos);
    ir.replace(compare_at, comparison.size(), "%fits = icmp ne i16 %restored, %q");
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    options.capture_semantics = true;
    auto result = evaluate_fit(ir, memory, options);
    ASSERT_TRUE(result) << result.error().message;
    ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(memory.read(options.state_base, 1), 0u);

    ir = fit_ir(8, Numerator::Sext, Divisor::Positive);
    const std::string truncation = "%short = trunc i16 %q to i8";
    const auto truncate_at = ir.find(truncation);
    ASSERT_NE(truncate_at, std::string::npos);
    ir.replace(truncate_at, truncation.size(), R"(
        %differentaw = sext i8 %other to i16
        %differentq = sdiv i16 %differentaw, %bw
        %short = trunc i16 %differentq to i8)");
    devirt::ByteStore distinct;
    auto different = evaluate_fit(ir, distinct, options);
    ASSERT_TRUE(different) << different.error().message;
    ASSERT_EQ(different->stop, devirt::EvalStop::Dispatch);
    EXPECT_FALSE(distinct.read(options.state_base, 1));
    const auto &fits = different->semantic_writes.back().value;
    ASSERT_TRUE(fits.exact());
    auto mismatch = sample(fits, 0, 0, 127);
    ASSERT_TRUE(mismatch) << mismatch.error().message;
    EXPECT_EQ(*mismatch, llvm::APInt(8, 0));
}
