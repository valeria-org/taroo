#include "taroo/devirt/eval.hpp"
#include "taroo/lift/state.hpp"
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <gtest/gtest.h>
#include <format>
#include <tuple>
#include <vector>

using namespace taroo;

namespace {
Result<devirt::EvalResult> run_reciprocal(std::string_view body, devirt::ByteStore &memory,
                                       const devirt::EvalOptions &options) {
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(std::format(R"(
        target datalayout = "{}"
        declare i8 @__taroo_read_8(ptr, i64)
        declare i16 @__taroo_read_16(ptr, i64)
        declare i32 @__taroo_read_32(ptr, i64)
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {{ {} }})", lift::guest_data_layout(), body), diagnostic, context);
    if (!module || llvm::verifyModule(*module))
        return make_error(ErrorCode::Internal, "invalid compound-numerator test IR");
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}

std::string compound_body(unsigned width, std::string_view multiplier, std::string_view numerator,
                          std::string_view subtractand = "%x", std::string_view extension = "zext") {
    return std::format(R"(
        %a = call i{0} @__taroo_read_{0}(ptr %mem, i64 4096)
        %b = call i{0} @__taroo_read_{0}(ptr %mem, i64 4104)
        {3}
        %wide = {5} i{0} %x to i{1}
        %product = mul i{1} %wide, {2}
        %upper = lshr i{1} %product, {0}
        %hi = trunc i{1} %upper to i{0}
        %q = lshr i{0} %hi, 1
        %twice = shl i{0} %q, 1
        %three = add i{0} %twice, %q
        %nx = xor i{0} {4}, -1
        %sum = add i{0} %nx, %three
        %r = xor i{0} %sum, -1
        %extended = zext i{0} %r to i128
        %small = trunc i128 %extended to i64
        %scaled = shl i64 %small, 3
        %address = add i64 %scaled, 8192
        %target = call i64 @__taroo_read_64(ptr %mem, i64 %address)
        ret i64 %target
    )", width, width * 2, multiplier, numerator, subtractand, extension);
}

devirt::ByteStore table() {
    devirt::ByteStore memory;
    memory.write(8192, 8, 200);
    memory.write(8200, 8, 201);
    memory.write(8208, 8, 202);
    return memory;
}

Result<llvm::APInt> guard_inputs(const devirt::SemanticExpression &guard, std::uint64_t a, std::uint64_t b) {
    std::map<std::uint64_t, llvm::APInt> inputs;
    for (const auto &input : guard.inputs()) {
        if (input.opaque || (input.address != 4096 && input.address != 4104))
            return make_error(ErrorCode::Internal, "unexpected compound-numerator input");
        inputs.emplace(input.id, llvm::APInt(64, input.address == 4096 ? a : b).trunc(input.width));
    }
    return guard.evaluate(inputs);
}
}

TEST(DevirtReciprocalNumerator, CompoundArithmeticAndNoiseRetainExactRemainderDomains) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (const auto &[width, multiplier] : std::vector<std::pair<unsigned, std::string>>{
            {8, "171"}, {16, "43691"}, {32, "2863311531"}, {64, "12297829382473034411"}}) {
        for (unsigned form = 0; form < 3; ++form) {
            SCOPED_TRACE(std::format("width {}, form {}", width, form));
            const auto numerator = form == 0 ? std::format("%x = add i{} %a, %b", width)
                : form == 1 ? std::format("%x = sub i{} %a, %b", width)
                : std::format("%nb = xor i{0} %b, -1\n%zero = and i{0} %nb, %b\n%x = add i{0} %a, %zero", width);
            const auto body = compound_body(width, multiplier, numerator);
            auto entry = table();
            devirt::EvalOptions options;
            options.fork_indexed_reads = true;
            options.max_read_addresses = 3;
            auto probe = entry;
            auto fork = run_reciprocal(body, probe, options); // CFG mode, before DAG normalization.
            ASSERT_TRUE(fork);
            ASSERT_EQ(fork->stop, devirt::EvalStop::DataBranch) << fork->detail;
            EXPECT_EQ(fork->read_choices, (std::vector<std::uint64_t>{8192, 8200, 8208}));
            for (unsigned choice = 0; choice < 3; ++choice) {
                auto path = entry;
                options.capture_semantics = options.capture_memory_effects = true;
                options.indexed_choices = {choice};
                auto result = run_reciprocal(body, path, options);
                ASSERT_TRUE(result);
                ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch) << result->detail;
                EXPECT_EQ(result->next, 200 + choice);
                EXPECT_EQ(result->indexed_choices_taken, 1u);
                EXPECT_TRUE(result->memory_trace_complete);
                ASSERT_EQ(result->guards.size(), 1u);
                for (auto a : {0ull, 1ull, 2ull, 3ull, 255ull, 65535ull, ~0ull, (1ull << 63)}) {
                    for (auto b : {0ull, 1ull, 2ull, 255ull, ~0ull}) {
                        const auto av = llvm::APInt(64, a).trunc(width), bv = llvm::APInt(64, b).trunc(width);
                        const auto x = form == 0 ? av + bv : form == 1 ? av - bv : av;
                        auto active = guard_inputs(result->guards.front(), a, b);
                        ASSERT_TRUE(active);
                        EXPECT_EQ(!active->isZero(), x.urem(llvm::APInt(width, 3)).getZExtValue() == choice);
                    }
                }
            }
        }
    }
}

TEST(DevirtReciprocalNumerator, ExhaustiveSmallCompoundNumeratorIncludesModularWraparound) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    const auto body = R"(
        %ai = call i8 @__taroo_read_8(ptr %mem, i64 4096)
        %bi = call i8 @__taroo_read_8(ptr %mem, i64 4104)
        %a = trunc i8 %ai to i4
        %b = trunc i8 %bi to i4
        %x = add i4 %a, %b
        %wide = zext i4 %x to i8
        %product = mul i8 %wide, 11
        %upper = lshr i8 %product, 4
        %hi = trunc i8 %upper to i4
        %q = lshr i4 %hi, 1
        %three = mul i4 %q, 3
        %r = sub i4 %x, %three
        %small = zext i4 %r to i64
        %scaled = shl i64 %small, 3
        %address = add i64 %scaled, 8192
        %target = call i64 @__taroo_read_64(ptr %mem, i64 %address)
        ret i64 %target
    )";
    for (unsigned choice = 0; choice < 3; ++choice) {
        auto memory = table();
        devirt::EvalOptions options;
        options.capture_semantics = options.capture_memory_effects = options.fork_indexed_reads = true;
        options.max_read_addresses = 3;
        options.indexed_choices = {choice};
        auto result = run_reciprocal(body, memory, options);
        ASSERT_TRUE(result);
        ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch) << result->detail;
        EXPECT_EQ(result->next, 200 + choice);
        ASSERT_EQ(result->guards.size(), 1u);
        for (unsigned a = 0; a < 16; ++a) for (unsigned b = 0; b < 16; ++b) {
            auto active = guard_inputs(result->guards.front(), a, b);
            ASSERT_TRUE(active);
            EXPECT_EQ(!active->isZero(), ((a + b) & 15) % 3 == choice);
        }
    }
}

TEST(DevirtReciprocalNumerator, DifferentNumeratorsSignedAndNearbyReciprocalsStayUnbounded) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    const auto numerator = "%x = add i64 %a, %b";
    for (const auto &[multiplier, subtraction, extension, limit] :
         std::vector<std::tuple<std::string, std::string, std::string, unsigned>>{
             {"12297829382473034411", "%a", "zext", 3},
             {"12297829382473034410", "%x", "zext", 3},
             {"12297829382473034412", "%x", "zext", 3},
             {"12297829382473034411", "%x", "sext", 3},
             {"12297829382473034411", "%x", "zext", 2}}) {
        auto memory = table();
        devirt::EvalOptions options;
        options.fork_indexed_reads = true;
        options.max_read_addresses = limit;
        auto result = run_reciprocal(compound_body(64, multiplier, numerator, subtraction, extension), memory, options);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, devirt::EvalStop::Unknown) << result->detail;
        EXPECT_TRUE(result->read_choices.empty());
        EXPECT_EQ(result->indexed_choices_taken, 0u);
        EXPECT_TRUE(result->guards.empty());
    }
}
