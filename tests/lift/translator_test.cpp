#include "taroo/arch/abi.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/lift/state.hpp"
#include "taroo/lift/translator.hpp"
#include "taroo/testing/difftest.hpp"

#include <gtest/gtest.h>

#include <llvm/IR/Function.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>

using namespace taroo;
namespace dt = taroo::testing;

namespace {

std::vector<std::uint8_t> hex(std::string_view text) {
    std::vector<std::uint8_t> out;
    for (std::size_t i = 0; i + 1 < text.size(); i += 2)
        out.push_back(static_cast<std::uint8_t>(std::stoul(std::string(text.substr(i, 2)), nullptr, 16)));
    return out;
}

void expect_clean(const dt::DiffReport &report, std::size_t min_compared) {
    EXPECT_EQ(report.failed, 0u) << dt::format_report(report);
    EXPECT_GE(report.compared, min_compared) << dt::format_report(report);
}

} // namespace

TEST(Translator, BuildsVerifiedInstructionFunction) {
    auto lifter = sem::Lifter::create(Arch::X86_64);
    ASSERT_TRUE(lifter);
    auto bytes = hex("4801d8"); // add rax, rbx
    auto fragment = lifter->lift_instruction(bytes, 0x1000);
    ASSERT_TRUE(fragment);

    llvm::LLVMContext context;
    auto module = lift::create_module(context, "t", Arch::X86_64);
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    auto fn = lift::build_instruction_function(*module, layout, *fragment, "insn");
    ASSERT_TRUE(fn) << fn.error().message;
    std::string errors;
    llvm::raw_string_ostream stream(errors);
    EXPECT_FALSE(llvm::verifyModule(*module, &stream)) << errors;
}

// Hand-picked encodings covering flags, partial registers, memory, control
// flow, division, SIMD and x87, run against archsem's reference machine.
TEST(Translator, X86MatchesReferenceMachine) {
    std::vector<std::vector<std::uint8_t>> encodings;
    for (std::string_view h : {
             "4801d8",       // add rax, rbx
             "01d8",         // add eax, ebx (zero-extends)
             "00e0",         // add al, ah
             "6601d8",       // add ax, bx (merges)
             "4829d8",       // sub rax, rbx
             "4811d8",       // adc rax, rbx
             "4819d8",       // sbb rax, rbx
             "4821d8",       // and rax, rbx
             "4831c0",       // xor rax, rax
             "48f7e3",       // mul rbx (128-bit product)
             "48f7f3",       // div rbx
             "48f7fb",       // idiv rbx
             "48d3e0",       // shl rax, cl
             "48d3f8",       // sar rax, cl
             "48d3c0",       // rol rax, cl
             "480fafc3",     // imul rax, rbx
             "480fbcc3",     // bsf rax, rbx
             "f3480fb8c3",   // popcnt rax, rbx
             "480fc8",       // bswap rax
             "480f44c3",     // cmove rax, rbx
             "0f94c0",       // sete al
             "488b03",       // mov rax, [rbx]
             "488903",       // mov [rbx], rax
             "50",           // push rax
             "58",           // pop rax
             "c3",           // ret
             "e800000000",   // call +0
             "7405",         // je +5
             "ffe0",         // jmp rax
             "ff13",         // call [rbx]
             "f00fb10b",     // lock cmpxchg [rbx], ecx
             "480fc103",     // xadd [rbx], rax
             "660fefc1",     // pxor xmm0, xmm1
             "660ffec1",     // paddd xmm0, xmm1
             "c5f9fec1",     // vpaddd xmm0, xmm0, xmm1 (zeroes upper)
             "f20f58c1",     // addsd xmm0, xmm1
             "f30f59c1",     // mulss xmm0, xmm1
             "f20f2cc1",     // cvttsd2si eax, xmm1
             "660f2ec1",     // ucomisd xmm0, xmm1
             "0f0b",         // ud2 (fault)
         })
        encodings.push_back(hex(h));
    dt::DiffOptions options;
    options.arch = Arch::X86_64;
    options.states = 4;
    auto report = dt::run_difftest(options, dt::fixed_candidates(encodings));
    ASSERT_TRUE(report) << report.error().message;
    expect_clean(*report, 100);
}

TEST(Translator, AArch64MatchesReferenceMachine) {
    std::vector<std::vector<std::uint8_t>> encodings;
    for (std::string_view h : {
             "2000028b", // add x0, x1, x2
             "200002ab", // adds x0, x1, x2
             "2000020b", // add w0, w1, w2 (zero-extends)
             "200002cb", // sub x0, x1, x2
             "200002eb", // subs x0, x1, x2
             "20089a1a", // csel w0, w1, w26, eq
             "207c029b", // mul x0, x1, x2
             "200cc29a", // sdiv x0, x1, x2
             "2020c29a", // lsl x0, x1, x2
             "200040f9", // ldr x0, [x1]
             "200000f9", // str x0, [x1]
             "20044029", // ldp w0, w1, [x1]
             "c0035fd6", // ret
             "00000094", // bl +0
             "20000054", // b.eq +4
             "2028611e", // fadd s0, s1, s1
             "2028611e", // fadd s0, s1, s1
             "20c0601e", // fabs d0, d1
             "2020621e", // fcmp s1, s2
             "0084a24e", // add v0.4s, v0.4s, v2.4s
             "00d4a04e", // fadd v0.4s, v0.4s, v0.4s
         })
        encodings.push_back(hex(h));
    dt::DiffOptions options;
    options.arch = Arch::AArch64;
    options.states = 4;
    auto report = dt::run_difftest(options, dt::fixed_candidates(encodings));
    ASSERT_TRUE(report) << report.error().message;
    expect_clean(*report, 50);
}

// Opaque x86 instructions: hints lower to nothing, environment reads go
// through __taroo_environment, cpuid/xgetbv through typed wrappers answered by
// the shared deterministic model on both sides.
TEST(Translator, OpaqueX86MatchesReferenceMachine) {
    std::vector<std::vector<std::uint8_t>> encodings;
    for (std::string_view h : {
             "0f31",   // rdtsc
             "0f1808", // prefetchnta [rax]
             "0f01d0", // xgetbv
             "0fc7f0", // rdrand eax
         })
        encodings.push_back(hex(h));
    dt::DiffOptions options;
    options.arch = Arch::X86_64;
    options.states = 4;
    auto report = dt::run_difftest(options, dt::fixed_candidates(encodings));
    ASSERT_TRUE(report) << report.error().message;
    expect_clean(*report, 4 * 4);
}

// The reference machine stops at CPUID's serializing fence (C callers cannot
// admit it, Architectura 0.3.0) and cannot replay PAUSE's preserved form:
// both still lift, and the oracle reports a boundary, not a mismatch.
TEST(Translator, CpuidAndPauseAreOracleBoundaries) {
    dt::DiffOptions options;
    options.arch = Arch::X86_64;
    options.states = 4;
    auto report = dt::run_difftest(options, dt::fixed_candidates({hex("0fa2"), hex("f390")}));
    ASSERT_TRUE(report) << report.error().message;
    EXPECT_EQ(report->lifted, 2u) << dt::format_report(*report);
    EXPECT_EQ(report->failed, 0u) << dt::format_report(*report);
    std::size_t boundaries = 0;
    for (const auto &[reason, count] : report->skipped)
        if (reason.starts_with("oracle exit boundary")) boundaries += count;
    EXPECT_EQ(boundaries, 2u * 4u) << dt::format_report(*report);
}

// A slice of the random differential sweep (the CLI runs large ones).
TEST(Translator, RandomSweepMatchesReferenceMachine) {
    for (Arch arch : {Arch::X86_64, Arch::AArch64}) {
        dt::DiffOptions options;
        options.arch = arch;
        options.seed = 42;
        auto report = dt::run_difftest(options, dt::random_candidates(arch, 42, 1500));
        ASSERT_TRUE(report) << report.error().message;
        expect_clean(*report, 250);
    }
}

// ─── static rounding under optimization ─────────────────────────────────────

#include "taroo/lift/optimize.hpp"
#include "taroo/testing/jit_runtime.hpp"

#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/IR/Attributes.h>
#include <llvm/Support/TargetSelect.h>

#include <bit>
#include <cfenv>
#include <cmath>

namespace {

// Lifts one x86-64 instruction, optimizes it with -O2, JIT-runs it with
// xmm1 = a, xmm2 = b, and returns xmm0's low double.
double run_scalar_fp(std::string_view encoding, double a, double b, bool *strict) {
    static bool initialized = [] {
        llvm::InitializeNativeTarget();
        llvm::InitializeNativeTargetAsmPrinter();
        return true;
    }();
    (void)initialized;
    auto lifter = sem::Lifter::create(Arch::X86_64);
    auto bytes = hex(encoding);
    auto fragment = lifter->lift_instruction(bytes, 0x1000);
    EXPECT_TRUE(fragment);
    if (!fragment) return 0;

    auto context = std::make_unique<llvm::LLVMContext>();
    auto module = lift::create_module(*context, "fp", Arch::X86_64);
    const auto &file = arch::RegisterFile::get(Arch::X86_64);
    lift::StateLayout layout(*context, file);
    auto fn = lift::build_instruction_function(*module, layout, *fragment, "insn");
    EXPECT_TRUE(fn);
    if (!fn) return 0;
    *strict = (*fn)->hasFnAttribute(llvm::Attribute::StrictFP);
    lift::optimize(*module);
    std::string errors;
    llvm::raw_string_ostream stream(errors);
    EXPECT_FALSE(llvm::verifyModule(*module, &stream)) << errors;

    auto jit = llvm::orc::LLJITBuilder().create();
    EXPECT_TRUE(!!jit);
    if (!jit) return 0;
    module->setTargetTriple((*jit)->getTargetTriple());
    module->setDataLayout((*jit)->getDataLayout());
    EXPECT_FALSE(taroo::testing::define_runtime(**jit));
    EXPECT_FALSE((*jit)->addIRModule(llvm::orc::ThreadSafeModule(std::move(module), std::move(context))));
    auto symbol = (*jit)->lookup("insn");
    EXPECT_TRUE(!!symbol);
    if (!symbol) return 0;

    lift::StateBuffer state(layout);
    state.set64(*file.find("zmm1"), std::bit_cast<std::uint64_t>(a));
    state.set64(*file.find("zmm2"), std::bit_cast<std::uint64_t>(b));
    for (const arch::EnvironmentValue &env : arch::user_mode_environment(Arch::X86_64))
        state.set64(*file.find(env.reg), env.value);
    taroo::testing::JitMemory memory;
    symbol->toPtr<void *(*)(void *, void *)>()(state.data(), &memory);
    return std::bit_cast<double>(state.get64(*file.find("zmm0")));
}

} // namespace

// AVX-512 embedded rounding switches the FP environment around the
// operation; the function is strictfp so -O2 keeps the operation inside the
// switch, and the host mode is restored afterwards.
TEST(Translator, StaticRoundingSurvivesOptimization) {
    bool strict = false;
    // vaddsd {ru-sae}, xmm2, xmm1, xmm0: 1 + 1e-20 rounds up.
    EXPECT_EQ(run_scalar_fp("62f1f75858c2", 1.0, 1e-20, &strict), std::nextafter(1.0, 2.0));
    EXPECT_TRUE(strict);
    // vaddsd {rd-sae}: -1 + -1e-20 rounds down.
    EXPECT_EQ(run_scalar_fp("62f1f73858c2", -1.0, -1e-20, &strict), std::nextafter(-1.0, -2.0));
    // vaddsd {rz-sae}: 1 + 1e-20 truncates.
    EXPECT_EQ(run_scalar_fp("62f1f77858c2", 1.0, 1e-20, &strict), 1.0);
    // Plain SSE addsd uses MXCSR (round to nearest): not strict.
    EXPECT_EQ(run_scalar_fp("f20f58ca", 1.0, 1e-20, &strict), 0.0); // writes xmm1, not xmm0
    EXPECT_FALSE(strict);
    EXPECT_EQ(std::fegetround(), FE_TONEAREST);
}

// Round-to-odd (AArch64 FCVTXN) has no lowering: it is reported as
// Unsupported instead of silently rounding to nearest-even.
TEST(Translator, RoundToOddIsUnsupported) {
    auto lifter = sem::Lifter::create(Arch::AArch64);
    ASSERT_TRUE(lifter);
    auto bytes = hex("2068617e"); // fcvtxn s0, d1
    auto fragment = lifter->lift_instruction(bytes, 0x1000);
    if (!fragment) GTEST_SKIP() << fragment.error().message;
    auto ok = lift::check_translatable(*fragment);
    ASSERT_FALSE(ok);
    EXPECT_EQ(ok.error().code, ErrorCode::Unsupported);
    EXPECT_NE(ok.error().message.find("round-to-odd"), std::string::npos) << ok.error().message;

    llvm::LLVMContext context;
    auto module = lift::create_module(context, "t", Arch::AArch64);
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::AArch64));
    EXPECT_FALSE(lift::build_instruction_function(*module, layout, *fragment, "insn"));
}

// A fault hook replaces the whole fault path: no __taroo_fault call is
// emitted and the hook sees the fault's name.
TEST(Translator, FaultHookReplacesRuntimeFaultCall) {
    auto lifter = sem::Lifter::create(Arch::X86_64);
    ASSERT_TRUE(lifter);
    auto bytes = hex("48f7f3"); // div rbx: #DE on a zero divisor or an overflow
    auto fragment = lifter->lift_instruction(bytes, 0x1000);
    ASSERT_TRUE(fragment);

    llvm::LLVMContext context;
    auto module = lift::create_module(context, "t", Arch::X86_64);
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    llvm::Type *ptr = llvm::PointerType::getUnqual(context);
    auto *fn = llvm::Function::Create(llvm::FunctionType::get(ptr, {ptr, ptr}, false),
                                      llvm::Function::ExternalLinkage, "f", *module);
    llvm::Value *mem = fn->getArg(1);
    lift::Builder b(llvm::BasicBlock::Create(context, "entry", fn));
    lift::FragmentTranslator translator(*module, layout);
    std::vector<std::string> faults;
    translator.set_fault_hook([&](lift::Builder &fb, std::string_view name) {
        faults.emplace_back(name);
        fb.CreateRet(mem);
    });
    auto ok = translator.emit(b, fn->getArg(0), mem, *fragment);
    ASSERT_TRUE(ok) << ok.error().message;
    b.CreateRet(mem);
    EXPECT_FALSE(faults.empty());
    EXPECT_EQ(module->getFunction("__taroo_fault"), nullptr);
    std::string errors;
    llvm::raw_string_ostream stream(errors);
    EXPECT_FALSE(llvm::verifyModule(*module, &stream)) << errors;
}

namespace {

std::uint64_t support_symbol(std::string_view name) {
    for (const auto &[symbol, address] : taroo::testing::compiler_support_symbols())
        if (symbol == name) return address;
    return 0;
}

} // namespace

// __divti3 negates the quotient in unsigned arithmetic: INT128_MIN / 1 has
// magnitude 2^127, which does not fit a positive s128.
TEST(JitRuntime, SignedI128DivisionAtTheMinimum) {
    using s128 = __int128;
    const std::uint64_t divti3 = support_symbol("__divti3");
    const std::uint64_t modti3 = support_symbol("__modti3");
    ASSERT_NE(divti3, 0u);
    ASSERT_NE(modti3, 0u);
    auto div = reinterpret_cast<s128 (*)(s128, s128)>(divti3);
    auto mod = reinterpret_cast<s128 (*)(s128, s128)>(modti3);
    const s128 min = static_cast<s128>(static_cast<unsigned __int128>(1) << 127);
    EXPECT_TRUE(div(min, 1) == min);
    EXPECT_TRUE(div(min, 2) == static_cast<s128>(static_cast<unsigned __int128>(3) << 126)); // -2^126
    EXPECT_TRUE(div(-7, 2) == -3);
    EXPECT_TRUE(div(7, -2) == -3);
    EXPECT_TRUE(mod(-7, 2) == -1);
    EXPECT_TRUE(mod(7, -2) == 1);
}

// wcslen counts 16-bit units on every host, as the clean difftest's state
// side models it (wchar_t is 4 bytes on Linux and macOS).
TEST(JitRuntime, WcslenCountsSixteenBitUnits) {
    const std::uint64_t address = support_symbol("wcslen");
    ASSERT_NE(address, 0u);
    auto wcslen16 = reinterpret_cast<std::size_t (*)(const char16_t *)>(address);
    const char16_t text[] = u"ab\0cd";
    EXPECT_EQ(wcslen16(text), 2u);
    EXPECT_EQ(wcslen16(u""), 0u);
}
