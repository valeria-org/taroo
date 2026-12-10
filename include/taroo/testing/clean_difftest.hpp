#pragma once

// Differential testing of the clean IR (analysis::lift_clean) against the
// state-passing lift of the same functions (itself checked against
// archsem's reference machine by difftest): each candidate is JIT-compiled
// both ways and called with the same random arguments; the results must
// agree.
//
// Candidates are the conforming native functions that return, are not
// variadic, take no vector parameters and reach (also through their callees)
// no C runtime routine other than the memcpy / memset / memmove / memcmp /
// strlen / wcslen family, which the state side models over guest memory.
// Imports are stubs returning zero on both sides; pointer parameters get
// zeroed or linked scratch buffers.
//
// Runs that cannot be judged are counted under CleanDiffReport::skipped with
// the reason: a fault on both sides, a result that depends on the stack
// address, the state side's block budget, an opaque call, an indirect call
// to no lifted function, a timeout, ...
//
// With CleanDiffOptions::through_c the clean side is the clean IR translated
// to C (analysis::emit_c) and compiled back to LLVM IR by clang: the same
// comparison then checks the C backend.
//
// Each clean call is isolated: on Windows it runs on a thread of its own,
// elsewhere in a forked child process. A fault ends only that thread or
// child, and a clean call past its timeout is abandoned. Only on Windows can
// scratch buffers sit at the state side's guest addresses.

#include "taroo/analysis/facts.hpp"
#include "taroo/core/error.hpp"
#include "taroo/discover/program.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace taroo::testing {

struct CleanDiffOptions {
    std::uint64_t seed = 1;
    std::size_t runs = 4; // argument sets per function (the second half with linked pointer buffers)
    std::size_t max_functions = 500;
    bool through_c = false;  // run the clean IR's C translation, compiled by clang, instead
    std::string clang_path = {}; // empty: "clang" on PATH
    std::string keep_c = {};     // with through_c: also write the C there
};

// Counts and failure messages from one run. Every compared run ends in
// exactly one of passed or failed.
struct CleanDiffReport {
    std::size_t candidates = 0;
    std::size_t compared = 0; // function x argument-set runs judged
    std::size_t passed = 0;
    std::size_t failed = 0;
    std::map<std::string, std::size_t> skipped; // reason -> count
    std::vector<std::string> failures;
};

// Lifts `program` both ways and compares the candidates. `facts` must come
// from analysis::analyze() over the same program. Errors only when a lift or
// JIT setup fails.
Result<CleanDiffReport> run_clean_difftest(const discover::Program &program, const analysis::ProgramFacts &facts,
                                           const CleanDiffOptions &options = {});

// Human-readable summary: counts, skip reasons, then one line per failure.
std::string format_report(const CleanDiffReport &report);

} // namespace taroo::testing
