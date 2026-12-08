// Randomized differential tests for taroo's static analysis, stack promotion,
// and clean-IR lowering across x86-64 (SysV + Win64) and AArch64 at -O0..-O2.

#include "taroo/testing/analysis_difftest.hpp"

#include <gtest/gtest.h>

#include <sstream>
#include <string>
#include <vector>

using namespace taroo::testing;

namespace {

std::vector<std::string> configured_lld_dirs() {
    std::vector<std::string> dirs;
    std::string raw = TAROO_LLD_DIRS;
    std::stringstream ss(raw);
    std::string item;
    while (std::getline(ss, item, ';'))
        if (!item.empty()) dirs.push_back(item);
    return dirs;
}

AnalysisDiffOptions base_options(TargetAbi target) {
    AnalysisDiffOptions opts;
    opts.seed = 20261208;
    opts.cases = 2; // 1 frameless + 1 frame-pointer per opt level
    opts.runs_per_function = 3;
    opts.targets = {target};
    opts.opt_levels = {0, 1, 2};
    opts.clang_path = TAROO_CLANG_PATH;
    opts.lld_dirs = configured_lld_dirs();
    return opts;
}

} // namespace

TEST(AnalysisDifftest, X64SysVMatchesReferenceMachine) {
    auto report = run_analysis_difftest(base_options(TargetAbi::X64SysV));
    ASSERT_TRUE(report) << report.error().message;
    EXPECT_GT(report->signature_checked, 0u);
    EXPECT_GT(report->execution_compared, 0u);
    EXPECT_GT(report->stack_promo_compared, 0u);
    EXPECT_EQ(report->signature_mismatches, 0u) << format_report(*report);
    EXPECT_EQ(report->execution_failed, 0u) << format_report(*report);
    EXPECT_EQ(report->stack_promo_failed, 0u) << format_report(*report);
}

TEST(AnalysisDifftest, X64Win64MatchesReferenceMachine) {
    auto report = run_analysis_difftest(base_options(TargetAbi::X64Win64));
    ASSERT_TRUE(report) << report.error().message;
    EXPECT_GT(report->signature_checked, 0u);
    EXPECT_GT(report->execution_compared, 0u);
    EXPECT_GT(report->stack_promo_compared, 0u);
    EXPECT_EQ(report->signature_mismatches, 0u) << format_report(*report);
    EXPECT_EQ(report->execution_failed, 0u) << format_report(*report);
    EXPECT_EQ(report->stack_promo_failed, 0u) << format_report(*report);
}

TEST(AnalysisDifftest, AArch64SysVMatchesReferenceMachine) {
    auto report = run_analysis_difftest(base_options(TargetAbi::AArch64SysV));
    ASSERT_TRUE(report) << report.error().message;
    EXPECT_GT(report->signature_checked, 0u);
    EXPECT_GT(report->execution_compared, 0u);
    EXPECT_GT(report->stack_promo_compared, 0u);
    EXPECT_EQ(report->signature_mismatches, 0u) << format_report(*report);
    EXPECT_EQ(report->execution_failed, 0u) << format_report(*report);
    EXPECT_EQ(report->stack_promo_failed, 0u) << format_report(*report);
}
