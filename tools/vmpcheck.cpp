// taroo-vmpcheck: optional standalone smoke test for VM handler lifting.
//
// Executes the lifted native handlers of one VmCorpus export concretely, one
// seed at a time, and compares the returned RAX with a hand-written C++ copy
// of the case's source formula. Optionally writes a trace CFG per seed. Does
// not load or execute the protected DLL.
#include "taroo/devirt/explore.hpp"
#include "taroo/devirt/guest_cfg.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/image/loader.hpp"
#include <llvm/IR/LLVMContext.h>
#include <bit>
#include <charconv>
#include <cstdio>
#include <format>
#include <fstream>
#include <print>

namespace {
// Entry RSP of the concrete runs. It predates taroo-vmcfg's ABI-exact default
// (0x7ffe0008, RSP = 8 mod 16 after CALL); these oracle cases do not depend
// on stack alignment, so the historical value is kept.
constexpr std::uint64_t kEntryRsp = 0x7ffe0000;
// Handler-step budgets per concrete run. VmcLoopDoWhile runs up to 128 guest
// iterations and needs a larger budget than the other cases.
constexpr std::uint64_t kMaxHandlerSteps = 30000, kMaxDoWhileHandlerSteps = 100000;
constexpr std::size_t kMaxCachedHandlers = 1024;

// Source oracles: C++ copies of the VmCorpus cases (VmcControl.cpp and
// VmcCommon.cpp in the corpus generator, which is not part of this
// repository). check_block_semantics.oracle() has the Python versions.
std::uint64_t if_ladder(std::uint64_t a) {
    const auto v = a % 1200;
    std::uint64_t t;
    switch (v / 100) {
    case 0: t = v * 3 + 1; break;
    case 1: t = v ^ 0xff; break;
    case 2: t = v + 0x9e3779b185ebca87ull; break;
    case 3: t = v * v; break;
    case 4: t = ~v; break;
    case 5: t = std::rotl(v, 7); break;
    case 6: t = v - 0x1234; break;
    case 7: t = v | 0xf0f0; break;
    case 8: t = v & 0x0f0f; break;
    case 9: t = v + a; break;
    case 10: t = v ^ a; break;
    default: t = a - v; break;
    }
    return t ^ (v << 8);
}

std::uint64_t const_trip(std::uint64_t a) {
    for (unsigned i = 0; i < 64; ++i) {
        a = a * 0x100000001b3ull + i;
        a ^= a >> 29;
    }
    return a;
}

std::uint64_t do_while(std::uint64_t a) {
    constexpr std::uint64_t rounds[]{0x9E3779B185EBCA87ull, 0xC2B2AE3D27D4EB4Full,
        0x165667B19E3779F9ull, 0x85EBCA77C2B2AE63ull, 0x27D4EB2F165667C5ull,
        0x94D049BB133111EBull, 0xBF58476D1CE4E5B9ull, 0xD1342543DE82EF95ull};
    unsigned i = 0;
    do { a = std::rotr(a ^ rounds[i & 7], 7) + i; ++i; } while ((a & 7) != 0 && i < 128);
    return a + i;
}
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::println(stderr, "usage: taroo-vmpcheck <VmCorpus.compact.dll> [--case=<export>] [--trace-prefix=<path>] [decimal seed ...]");
        return 1;
    }
    std::vector<std::uint64_t> seeds;
    std::string case_name = "VmcCfIfLadder", trace_prefix;
    for (int i = 2; i < argc; ++i) {
        std::string_view text(argv[i]);
        if (text.starts_with("--case=")) { case_name = text.substr(7); continue; }
        if (text.starts_with("--trace-prefix=")) { trace_prefix = text.substr(15); continue; }
        std::uint64_t seed = 0;
        auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), seed);
        if (error != std::errc{} || end != text.data() + text.size()) {
            std::println(stderr, "invalid unsigned decimal seed: {}", text);
            return 1;
        }
        seeds.push_back(seed);
    }
    std::uint64_t (*oracle)(std::uint64_t) = nullptr;
    if (case_name == "VmcCfIfLadder") oracle = if_ladder;
    else if (case_name == "VmcLoopConstTrip") oracle = const_trip;
    else if (case_name == "VmcLoopDoWhile") oracle = do_while;
    else { std::println(stderr, "no source oracle for {}", case_name); return 1; }
    if (seeds.empty() && case_name != "VmcCfIfLadder")
        seeds = {0, 1, 7, 99, 300, 0x8000000000000000ull, 0xffffffffffffffffull};
    if (seeds.empty()) {
        // Both sides of every ladder boundary, modulus wrap and wide inputs.
        for (std::uint64_t arm = 0; arm < 12; ++arm) {
            seeds.push_back(arm * 100);
            seeds.push_back(arm * 100 + 99);
        }
        for (auto seed : {1200ull, 1201ull, 2399ull, 2400ull,
                         0x8000000000000000ull, 0xffffffffffffffffull}) seeds.push_back(seed);
    }
    auto image = taroo::image::load_file(argv[1]);
    if (!image || image->arch() != taroo::Arch::X86_64) {
        std::println(stderr, "error: {}", image ? "expected an x86-64 image" : image.error().message);
        return 1;
    }
    std::uint64_t entry = 0;
    for (const auto &symbol : image->exports())
        if (symbol.name == case_name) entry = symbol.address;
    if (!entry) { std::println(stderr, "error: {} export missing", case_name); return 1; }
    if (!taroo::devirt::symbolic_evaluation_available()) {
        std::println(stderr, "error: corpus validation requires bitwright");
        return 1;
    }
    auto lifter = taroo::sem::Lifter::create(image->arch());
    if (!lifter) { std::println(stderr, "error: {}", lifter.error().message); return 1; }
    llvm::LLVMContext context;
    taroo::lift::StateLayout layout(context, taroo::arch::RegisterFile::get(image->arch()));
    taroo::devirt::NativeHandlerCache cache(*lifter, *image, {}, kMaxCachedHandlers);
    const auto rax = *layout.registers().find("rax");
    std::size_t passed = 0;
    for (auto seed : seeds) {
        taroo::devirt::ExploreOptions options;
        options.eval.registers = taroo::devirt::concrete_registers(layout,
            {{"rsp", kEntryRsp}, {"rcx", seed}});
        options.eval.fork_indexed_reads = true;
        options.eval.trace_dispatch_dependencies = !trace_prefix.empty();
        options.max_handlers_per_path = case_name == "VmcLoopDoWhile" ? kMaxDoWhileHandlerSteps : kMaxHandlerSteps;
        options.max_evaluations = options.max_handlers_per_path;
        options.max_paths = 1; // concrete inputs must not require guessed choices
        std::vector<taroo::devirt::GuestObservation> observations;
        if (!trace_prefix.empty()) options.on_step = [&](auto segment, auto handler, const auto &, const auto &,
                                                       const auto &result, const auto &) {
            observations.push_back({segment, handler, result.stop, result.next,
                taroo::devirt::identify_bytecode_dispatch(result, *image)});
        };
        auto result = taroo::devirt::explore_paths([&](auto at, auto &memory, const auto &eval) {
            return cache.evaluate(at, memory, eval);
        }, entry, taroo::devirt::ByteStore(&*image), options);
        std::optional<std::uint64_t> actual;
        if (result && result->paths.size() == 1 && !result->truncated &&
            result->paths[0].result.stop == taroo::devirt::EvalStop::Returned) {
            const auto &registers = result->paths[0].result.registers;
            if (auto it = registers.find(rax); it != registers.end()) actual = it->second;
        }
        const auto expected = oracle(seed);
        bool ok = actual && *actual == expected;
        if (result && !trace_prefix.empty()) {
            auto cfg = taroo::devirt::recover_guest_cfg(*result, observations);
            if (cfg) {
                std::ofstream out(std::format("{}-{}.cfg.json", trace_prefix, seed));
                out << taroo::devirt::guest_cfg_json(*cfg);
                out.flush();
                if (!out) { std::println(stderr, "trace write failed"); ok = false; }
            } else { std::println(stderr, "trace recovery: {}", cfg.error().message); ok = false; }
        }
        passed += ok;
        std::println("{} {} seed={} expected={:#x} actual={} cached={}",
            ok ? "PASS" : "FAIL", case_name, seed, expected,
            actual ? std::format("{:#x}", *actual) : "unresolved", cache.size());
        if (!result) std::println("    {}", result.error().message);
        else if (!ok) for (const auto &path : result->paths) {
            std::println("    {} at {:#x}: {}", taroo::devirt::to_string(path.result.stop),
                path.address, path.result.detail);
            if (auto origin = path.result.symbolic_registers.find(rax); origin != path.result.symbolic_registers.end())
                std::println("    RAX: {}", origin->second);
        }
        std::fflush(stdout);
    }
    std::println("{}/{} inputs match the {} source oracle", passed, seeds.size(), case_name);
    return passed == seeds.size() ? 0 : 2;
}
