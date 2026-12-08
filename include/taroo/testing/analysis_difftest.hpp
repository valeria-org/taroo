#pragma once

// Randomized C differential tester for taroo's static analysis and clean-IR
// pipeline (discover -> lift_program -> analyze -> lift_clean, plus
// promote_stack).
//
// Each case generates a small freestanding C module containing a DAG of
// functions covering:
//   - 0..10 arguments including stack arguments (Win64, SysV64, AAPCS64)
//   - integer, floating-point (float/double), and pointer parameters/returns
//   - local arrays (constant and dynamic indexing) and address-taken locals
//   - direct calls, multi-call register pressure, and tail calls
//   - frame-pointer (-fno-omit-frame-pointer) and frameless leaf/non-leaf code
//
// Every generated module is compiled with Clang for x86-64 (SysV and Win64)
// and AArch64 at -O0, -O1 and -O2. For each binary, the harness checks:
//   1. Recovered signatures and ABI conformance against the C prototypes.
//   2. Cleaned native IR (lift_clean) JIT execution against archsem::Machine
//      on random inputs (works cross-arch, including AArch64 on x86-64 hosts).
//   3. Stack-promoted state-passing IR execution against archsem::Machine,
//      while aggregating StackPromotionStats rejection counts.

#include "taroo/analysis/stack_promotion.hpp"
#include "taroo/core/error.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace taroo::testing {

enum class TargetAbi { X64SysV, X64Win64, AArch64SysV };
std::string_view to_string(TargetAbi target) noexcept;

struct AnalysisDiffOptions {
    std::uint64_t seed = 1;
    std::size_t cases = 2;             // generated C modules per (target x opt_level)
    std::size_t runs_per_function = 4; // random input vectors per function
    std::vector<TargetAbi> targets = {TargetAbi::X64SysV, TargetAbi::X64Win64, TargetAbi::AArch64SysV};
    std::vector<int> opt_levels = {0, 1, 2};
    std::string clang_path;            // empty: locate "clang" on PATH
    std::vector<std::string> lld_dirs; // passed as -B<dir> alongside -fuse-ld=lld
    bool check_signatures = true;
    bool check_clean_execution = true;
    bool check_stack_promotion = true;
    bool keep_failures = false;        // retain failing .c / binary files on disk
    std::string work_dir;              // empty: system temp directory
};

struct AnalysisDiffReport {
    std::size_t programs = 0;
    std::size_t functions = 0;
    std::size_t signature_checked = 0;
    std::size_t signature_mismatches = 0;
    std::size_t execution_compared = 0;
    std::size_t execution_passed = 0;
    std::size_t execution_failed = 0;
    std::size_t stack_promo_compared = 0;
    std::size_t stack_promo_passed = 0;
    std::size_t stack_promo_failed = 0;
    analysis::StackPromotionStats stack_promotion;
    std::map<std::string, std::size_t> skipped;
    std::vector<std::string> failures;
};

Result<AnalysisDiffReport> run_analysis_difftest(const AnalysisDiffOptions &options);
std::string format_report(const AnalysisDiffReport &report);

} // namespace taroo::testing
