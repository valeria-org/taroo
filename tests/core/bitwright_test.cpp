#include "taroo/expr/bitwright.hpp"

#include <gtest/gtest.h>

using namespace taroo;

namespace {

void require_bitwright() {
    if (!expr::bitwright_available()) GTEST_SKIP() << "built without bitwright";
}

} // namespace

TEST(Bitwright, SimplifiesMaskedArithmetic) {
    require_bitwright();
    auto result = expr::simplify("(x & y) + (x | y)", 64);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(*result, "x + y");
}

TEST(Bitwright, ParseErrorIsError) {
    require_bitwright();
    auto result = expr::simplify("(x +", 64);
    ASSERT_FALSE(result);
    EXPECT_EQ(result.error().code, ErrorCode::InvalidArgument);
}

TEST(Bitwright, ValidatesLlvmRefinement) {
    require_bitwright();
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
    require_bitwright();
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
