// Example 08: Differential-test all three tiers of taroo::testing against
// Architectura's reference interpreter (archsem::Machine):
//   1. Single-instruction difftests (fixed encodings + random instruction sweeps)
//   2. Whole-function state-passing difftests over a real binary's exports
//   3. Clean-IR vs state-passing difftests over recovered native signatures
//
// Usage: 08_custom_difftest_harness <binary-path>

#include "taroo/image/loader.hpp"
#include "taroo/pipeline.hpp"
#include "taroo/testing/clean_difftest.hpp"
#include "taroo/testing/difftest.hpp"

#include <cstdint>
#include <print>
#include <vector>

namespace {

taroo::testing::CandidateSource chain_sources(taroo::testing::CandidateSource first,
                                              taroo::testing::CandidateSource second) {
    return [a = std::move(first), b = std::move(second), use_second = false](
               std::vector<std::uint8_t> &bytes) mutable {
        if (!use_second) {
            if (a(bytes)) return true;
            use_second = true;
        }
        return b(bytes);
    };
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::println(stderr, "usage: {} <binary-path>", argv[0]);
        return 2;
    }

    bool all_ok = true;

    // Tier 1a: x86-64 fixed + random instruction difftest
    {
        auto fixed_x64 = taroo::testing::fixed_candidates({
            {0x48, 0x01, 0xd8},       // add rax, rbx
            {0x31, 0xc0},             // xor eax, eax
            {0x48, 0x0f, 0xaf, 0xc3}, // imul rax, rbx
        });
        auto random_x64 = taroo::testing::random_candidates(taroo::Arch::X86_64, 42, 100);
        auto report = taroo::testing::run_difftest(
            {.arch = taroo::Arch::X86_64, .seed = 42, .states = 2},
            chain_sources(std::move(fixed_x64), std::move(random_x64)));
        if (!report) {
            std::println(stderr, "x86-64 instruction difftest failed: {}", report.error().message);
            return 1;
        }
        std::println("=== Tier 1a: x86-64 Instructions ===\n{}",
                     taroo::testing::format_report(*report));
        if (report->failed > 0) all_ok = false;
    }

    // Tier 1b: AArch64 fixed + random instruction difftest
    {
        auto fixed_a64 = taroo::testing::fixed_candidates({
            {0x00, 0x00, 0x01, 0x8b}, // add x0, x0, x1
            {0x00, 0x20, 0x14, 0x1b}, // mul w0, w0, w20
        });
        auto random_a64 = taroo::testing::random_candidates(taroo::Arch::AArch64, 42, 50);
        auto report = taroo::testing::run_difftest(
            {.arch = taroo::Arch::AArch64, .seed = 42, .states = 2},
            chain_sources(std::move(fixed_a64), std::move(random_a64)));
        if (!report) {
            std::println(stderr, "AArch64 instruction difftest failed: {}", report.error().message);
            return 1;
        }
        std::println("\n=== Tier 1b: AArch64 Instructions ===\n{}",
                     taroo::testing::format_report(*report));
        if (report->failed > 0) all_ok = false;
    }

    // Tier 2: Whole-function state-passing difftest vs archsem::Machine
    auto image = taroo::image::load_file(argv[1]);
    if (!image) {
        std::println(stderr, "load failed: {}", image.error().message);
        return 1;
    }
    std::vector<std::uint64_t> entries;
    for (const auto &exp : image->exports()) {
        if (exp.forwarder.empty() && image->is_executable(exp.address))
            entries.push_back(exp.address);
    }
    if (entries.empty() && image->entry_point()) entries.push_back(*image->entry_point());

    {
        taroo::testing::DiffOptions fn_opts{
            .arch = image->arch(),
            .seed = 1,
            .states = 2,
            .optimize_ir = true,
            .abi_flags_dead = true,
        };
        auto report = taroo::testing::run_function_difftest(fn_opts, *image, entries);
        if (!report) {
            std::println(stderr, "function difftest failed: {}", report.error().message);
            return 1;
        }
        std::println("\n=== Tier 2: Whole Functions ({} exports) ===\n{}", entries.size(),
                     taroo::testing::format_report(*report));
        if (report->failed > 0) all_ok = false;
    }

    // Tier 3: Clean-IR vs state-passing difftest over recovered native signatures
    {
        auto pipe = taroo::Pipeline::load_file(argv[1]);
        if (!pipe) return 1;
        auto program = pipe->discover();
        auto facts = pipe->analyze();
        if (!program || !facts) {
            std::println(stderr, "pipeline analysis failed");
            return 1;
        }
        auto report = taroo::testing::run_clean_difftest(**program, **facts,
                                                          {.seed = 1, .runs = 4});
        if (!report) {
            std::println(stderr, "clean difftest failed: {}", report.error().message);
            return 1;
        }
        std::println("\n=== Tier 3: Clean Native IR vs State-Passing IR ===\n{}",
                     taroo::testing::format_report(*report));
        if (report->failed > 0) all_ok = false;
    }

    return all_ok ? 0 : 1;
}
