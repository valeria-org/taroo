#include "taroo/devirt/eval.hpp"
#include "taroo/lift/state.hpp"

#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <gtest/gtest.h>

#include <format>
#include <map>
#include <string_view>
#include <vector>

using namespace taroo;

namespace {
Result<devirt::EvalResult> evaluate_count_ir(std::string_view ir, devirt::ByteStore &memory,
                                          const devirt::EvalOptions &options) {
    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(llvm::StringRef(ir.data(), ir.size()), diagnostic, context);
    if (!module) return make_error(ErrorCode::InvalidArgument, diagnostic.getMessage().str());
    if (llvm::verifyModule(*module, &llvm::errs()))
        return make_error(ErrorCode::InvalidArgument, "invalid count-zero test IR");
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}

std::string count_ir(unsigned width, std::string_view operation, std::string_view definitions,
                     std::string_view operand, std::string_view flag) {
    const bool reads_input = operand == "%x" || definitions.find("%x") != std::string_view::npos;
    return std::format(R"(
        declare i{0} @__taroo_read_{0}(ptr, i64)
        declare i{0} @llvm.{1}.i{0}(i{0}, i1)
        define i64 @region(ptr %state, ptr %mem) {{
          {5}
          {2}
          %count = call i{0} @llvm.{1}.i{0}(i{0} {3}, i1 {4})
          store i{0} %count, ptr %state
          ret i64 100
        }})", width, operation, definitions, operand, flag,
        reads_input ? std::format("%x = call i{} @__taroo_read_{}(ptr %mem, i64 4096)", width, width) : "");
}

void check_count_store(const devirt::EvalResult &result, const devirt::EvalOptions &options,
                       unsigned width) {
    ASSERT_EQ(result.stop, devirt::EvalStop::Dispatch);
    ASSERT_EQ(result.next, 100u);
    ASSERT_EQ(result.semantic_writes.size(), 1u);
    EXPECT_EQ(result.semantic_writes.front().address, options.state_base);
    EXPECT_EQ(result.semantic_writes.front().bytes, width / 8);
}

void check_count_samples(const devirt::SemanticExpression &value, unsigned width,
                         std::string_view operation, bool replace_zero) {
    ASSERT_TRUE(value.exact());
    ASSERT_EQ(value.inputs().size(), 1u);
    std::vector<llvm::APInt> samples{llvm::APInt(width, 0), llvm::APInt::getAllOnes(width),
                                   llvm::APInt::getSignedMaxValue(width)};
    for (unsigned bit = 0; bit < width; ++bit) {
        auto single = llvm::APInt::getOneBitSet(width, bit);
        samples.push_back(single);
        samples.push_back(~single);
    }
    if (width == 8) for (unsigned n = 0; n < 256; ++n) samples.emplace_back(width, n);
    for (auto x : samples) {
        auto input = x;
        if (replace_zero && x.isZero()) x = llvm::APInt(width, 1);
        std::map<std::uint64_t, llvm::APInt> inputs{{value.inputs().front().id, input}};
        auto actual = value.evaluate(inputs);
        ASSERT_TRUE(actual) << actual.error().message;
        const auto expected = operation == "ctlz" ? x.countLeadingZeros() : x.countTrailingZeros();
        EXPECT_EQ(*actual, llvm::APInt(width, expected));
    }
}
}

TEST(DevirtCountZero, SymbolicZeroDefinedCountsMatchAllSmallInputsAndWideBoundaries) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (unsigned width : {8u, 16u, 32u, 64u}) for (std::string_view operation : {"ctlz", "cttz"}) {
        SCOPED_TRACE(std::format("{} i{}", operation, width));
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_count_ir(count_ir(width, operation, "", "%x", "false"), memory, options);
        ASSERT_TRUE(result) << result.error().message;
        check_count_store(*result, options, width);
        check_count_samples(memory.semantic_value(options.state_base, width / 8), width, operation, false);
    }
}

TEST(DevirtCountZero, ConcreteZeroIsDefinedOnlyWhenZeroPoisonFlagIsFalse) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (unsigned width : {8u, 64u, 128u, 512u}) for (std::string_view operation : {"ctlz", "cttz"})
        for (std::string_view flag : {"false", "true"}) {
            SCOPED_TRACE(std::format("{} i{} flag{}", operation, width, flag));
            devirt::ByteStore memory;
            devirt::EvalOptions options;
            options.capture_semantics = true;
            auto result = evaluate_count_ir(count_ir(width, operation, "", "0", flag), memory, options);
            ASSERT_TRUE(result) << result.error().message;
            check_count_store(*result, options, width);
            auto value = memory.semantic_value(options.state_base, width / 8);
            if (flag == "true") EXPECT_FALSE(value.exact());
            else {
                ASSERT_TRUE(value.exact());
                const auto &stored = result->semantic_writes.front().value;
                ASSERT_TRUE(stored.exact());
                EXPECT_TRUE(stored.inputs().empty());
                auto actual_store = stored.evaluate({});
                ASSERT_TRUE(actual_store) << actual_store.error().message;
                EXPECT_EQ(*actual_store, llvm::APInt(width, width));
                // finish() snapshots whole State registers. A partial store
                // can therefore acquire a surrounding entry-word input whose
                // known low bits fix the count; its other bits are arbitrary.
                for (unsigned pattern : {0u, 0xffu, 0xaau, 0x55u}) {
                    std::map<std::uint64_t, llvm::APInt> inputs;
                    for (const auto &input : value.inputs()) {
                        auto candidate = llvm::APInt::getSplat(input.width, llvm::APInt(8, pattern));
                        candidate = (candidate & ~(input.known.Zero | input.known.One)) | input.known.One;
                        inputs.emplace(input.id, candidate);
                    }
                    auto actual = value.evaluate(inputs);
                    ASSERT_TRUE(actual) << actual.error().message;
                    EXPECT_EQ(*actual, llvm::APInt(width, width));
                }
            }
        }
}

TEST(DevirtCountZero, PoisonOnZeroRequiresAnExactNonzeroProof) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (std::string_view operation : {"ctlz", "cttz"}) for (bool guarded : {false, true}) {
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        const auto definitions = guarded ? R"(
            %nonzero = icmp ne i8 %x, 0
            %safe = select i1 %nonzero, i8 %x, i8 1)" : "";
        auto result = evaluate_count_ir(count_ir(8, operation, definitions, guarded ? "%safe" : "%x", "true"), memory, options);
        ASSERT_TRUE(result) << result.error().message;
        check_count_store(*result, options, 8);
        auto value = memory.semantic_value(options.state_base, 1);
        if (!guarded) EXPECT_FALSE(value.exact());
        else check_count_samples(value, 8, operation, true);
    }
}

TEST(DevirtCountZero, KnownNonzeroBitsRemainCorrelatedWithTheOperand) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (std::string_view operation : {"ctlz", "cttz"}) {
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_count_ir(count_ir(64, operation, "%safe = or i64 %x, 2", "%safe", "true"), memory, options);
        ASSERT_TRUE(result) << result.error().message;
        check_count_store(*result, options, 64);
        auto value = memory.semantic_value(options.state_base, 8);
        ASSERT_TRUE(value.exact());
        ASSERT_EQ(value.inputs().size(), 1u);
        for (std::uint64_t raw : {0ull, 1ull, 4ull, 0x8000000000000000ull, ~0ull}) {
            std::map<std::uint64_t, llvm::APInt> inputs{{value.inputs().front().id, llvm::APInt(64, raw)}};
            auto actual = value.evaluate(inputs);
            ASSERT_TRUE(actual);
            auto x = llvm::APInt(64, raw | 2);
            EXPECT_EQ(*actual, llvm::APInt(64, operation == "ctlz" ? x.countLeadingZeros() : x.countTrailingZeros()));
        }
    }
}

TEST(DevirtCountZero, PoisonOperandsAndFreezeHazardsDoNotBecomeExactCounts) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (std::string_view operation : {"ctlz", "cttz"}) {
        for (std::string_view definitions : {
            "%bad = add nsw i8 127, 1",
            "%bad = freeze i8 poison",
            "%overflow = add nsw i8 127, 1\n%bad = freeze i8 %overflow"}) {
            devirt::ByteStore memory;
            devirt::EvalOptions options;
            options.capture_semantics = true;
            auto result = evaluate_count_ir(count_ir(8, operation, definitions, "%bad", "false"), memory, options);
            ASSERT_TRUE(result) << result.error().message;
            check_count_store(*result, options, 8);
            EXPECT_FALSE(memory.semantic_value(options.state_base, 1).exact());
        }
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_count_ir(count_ir(64, operation,
            "%poisonwide = sext i8 poison to i64\n%bad = freeze i64 %poisonwide", "%bad", "true"), memory, options);
        ASSERT_TRUE(result) << result.error().message;
        check_count_store(*result, options, 64);
        EXPECT_FALSE(memory.semantic_value(options.state_base, 8).exact());
    }
}

TEST(DevirtCountZero, PoisonGeneratingReturnRangeDoesNotBecomeAnExactCount) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (std::string_view operation : {"ctlz", "cttz"})
        for (std::string_view operand : {"0", "%x"}) {
            // Zero yields8, outside the asserted return range[0,8). The
            // symbolic version also admits this input and must remain opaque.
            auto ir = count_ir(8, operation, "", operand, "false");
            const auto at = ir.find("%count = call i8");
            ASSERT_NE(at, std::string::npos);
            ir.replace(at, std::string_view("%count = call i8").size(),
                "%count = call range(i8 0, 8) i8");
            devirt::ByteStore memory;
            devirt::EvalOptions options;
            options.capture_semantics = true;
            auto result = evaluate_count_ir(ir, memory, options);
            ASSERT_TRUE(result) << result.error().message;
            check_count_store(*result, options, 8);
            EXPECT_FALSE(memory.semantic_value(options.state_base, 1).exact());
        }
}

TEST(DevirtCountZero, ProvenForcedBitReturnRangesRemainExact) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (std::string_view operation : {"ctlz", "cttz"}) {
        const auto forced = operation == "cttz" ? 16u : 8u;
        auto ir = count_ir(8, operation, std::format("%forced = or i8 %x, {}", forced), "%forced", "true");
        const auto at = ir.find("%count = call i8");
        ASSERT_NE(at, std::string::npos);
        ir.replace(at, std::string_view("%count = call i8").size(), "%count = call range(i8 0, 5) i8");
        devirt::ByteStore memory;
        devirt::EvalOptions options;options.capture_semantics = true;
        auto result = evaluate_count_ir(ir, memory, options);
        ASSERT_TRUE(result) << result.error().message;
        check_count_store(*result, options, 8);
        auto value = memory.semantic_value(options.state_base, 1);
        ASSERT_TRUE(value.exact());ASSERT_EQ(value.inputs().size(),1u);
        for (unsigned x = 0; x != 256; ++x) {
            auto actual = value.evaluate({{value.inputs().front().id,llvm::APInt(8,x)}});
            ASSERT_TRUE(actual);
            const auto input = llvm::APInt(8,x | forced);
            EXPECT_EQ(*actual,llvm::APInt(8,operation == "cttz" ? input.countTrailingZeros() : input.countLeadingZeros()));
        }
        // A range excluding the forced-bit boundary must still be rejected.
        const auto range = ir.find("range(i8 0, 5)");
        ir.replace(range,std::string_view("range(i8 0, 5)").size(),"range(i8 0, 4)");
        devirt::ByteStore rejected;
        result = evaluate_count_ir(ir,rejected,options);ASSERT_TRUE(result);
        EXPECT_FALSE(rejected.semantic_value(options.state_base,1).exact());
    }
}
