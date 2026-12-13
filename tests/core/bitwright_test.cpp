#include "taroo/expr/bitwright.hpp"

#include <gtest/gtest.h>

using namespace taroo;

#if TAROO_HAS_BITWRIGHT

namespace {

void expect_one_way_refinement(std::string_view source, std::string_view target) {
    auto forward = expr::validate_llvm(source, target);
    ASSERT_TRUE(forward) << forward.error().message;
    EXPECT_TRUE(forward->all_valid()) << forward->text;
    EXPECT_EQ(forward->valid, 1u) << forward->text;

    auto reverse = expr::validate_llvm(target, source);
    ASSERT_TRUE(reverse) << reverse.error().message;
    EXPECT_EQ(reverse->invalid, 1u) << reverse->text;
    EXPECT_EQ(reverse->valid, 0u) << reverse->text;
    EXPECT_EQ(reverse->undecided, 0u) << reverse->text;
}

} // namespace

TEST(Bitwright, SimplifiesMaskedArithmetic) {
    auto result = expr::simplify("(x & y) + (x | y)", 64);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(*result, "x + y");
}

TEST(Bitwright, ParseErrorIsError) {
    auto result = expr::simplify("(x +", 64);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, ErrorCode::InvalidArgument);
}

TEST(Bitwright, ValidatesLlvmRefinement) {
    constexpr std::string_view module = R"(
define i64 @src(i64 %x) {
  %r = add i64 %x, %x
  ret i64 %r
}
define i64 @tgt(i64 %x) {
  %r = shl i64 %x, 1
  ret i64 %r
}
)";
    auto report = expr::validate_llvm(module);
    ASSERT_TRUE(report) << report.error().message;
    EXPECT_TRUE(report->all_valid()) << report->text;
}

TEST(Bitwright, RejectsWrongLlvmRewrite) {
    constexpr std::string_view module = R"(
define i64 @src(i64 %x) {
  %r = add i64 %x, %x
  ret i64 %r
}
define i64 @tgt(i64 %x) {
  %r = shl i64 %x, 2
  ret i64 %r
}
)";
    auto report = expr::validate_llvm(module);
    ASSERT_TRUE(report) << report.error().message;
    EXPECT_EQ(report->invalid, 1u) << report->text;
}

TEST(Bitwright, MaskingShiftCountRefinesPoison) {
    // Both shifts agree for n < 8. Only the unmasked shift produces poison
    // for an out-of-range count.
    constexpr std::string_view unmasked = R"(
define i8 @shift(i8 %x, i8 %n) {
  %r = shl i8 %x, %n
  ret i8 %r
}
)";
    constexpr std::string_view masked = R"(
define i8 @shift(i8 %x, i8 %n) {
  %amount = and i8 %n, 7
  %r = shl i8 %x, %amount
  ret i8 %r
}
)";
    expect_one_way_refinement(unmasked, masked);
}

TEST(Bitwright, GuardingDivisorRefinesUnconditionalDivision) {
    // At d == 0 the division already has undefined behavior by the time
    // select discards its quotient. Guarding the divisor yields 1 there.
    constexpr std::string_view unconditional = R"(
define i8 @divide(i8 %d) {
  %zero = icmp eq i8 %d, 0
  %q = udiv i8 1, %d
  %r = select i1 %zero, i8 1, i8 %q
  ret i8 %r
}
)";
    constexpr std::string_view guarded = R"(
define i8 @divide(i8 %d) {
  %zero = icmp eq i8 %d, 0
  %safe = select i1 %zero, i8 1, i8 %d
  %r = udiv i8 1, %safe
  ret i8 %r
}
)";
    expect_one_way_refinement(unconditional, guarded);
}

#else

TEST(Bitwright, DisabledOperationsAreUnsupported) {
    EXPECT_FALSE(expr::bitwright_available());
    auto simplified = expr::simplify("x + 0", 8);
    ASSERT_FALSE(simplified);
    EXPECT_EQ(simplified.error().code, ErrorCode::Unsupported);

    constexpr std::string_view identity = R"(
define i8 @identity(i8 %x) {
  ret i8 %x
}
)";
    auto report = expr::validate_llvm(identity, identity);
    ASSERT_FALSE(report);
    EXPECT_EQ(report.error().code, ErrorCode::Unsupported);
}

#endif
