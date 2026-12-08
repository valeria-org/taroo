#include "taroo/devirt/eval.hpp"
#include "taroo/devirt/block_semantics.hpp"
#include "taroo/image/loader.hpp"
#include "taroo/lift/state.hpp"

#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>
#include <gtest/gtest.h>

#include <format>
#include <algorithm>
#include <set>

using namespace taroo;

namespace {
Result<devirt::EvalResult> evaluate_exactness_ir(std::string_view ir, devirt::ByteStore &memory,
    const devirt::EvalOptions &options = {}) {
    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(llvm::StringRef(ir.data(), ir.size()), diagnostic, context);
    if (!module) return make_error(ErrorCode::InvalidArgument, diagnostic.getMessage().str());
    if (llvm::verifyModule(*module, &llvm::errs()))
        return make_error(ErrorCode::InvalidArgument, "invalid exactness test IR");
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}
}

TEST(DevirtExactness, SharedDeepArithmeticRetainsInputsAndAllBitVectorValues) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr unsigned rounds = 256;
    for (unsigned width : {8u, 64u, 128u}) {
        SCOPED_TRACE(width);
        std::string ir = std::format(R"(
            declare void @__taroo_read(ptr, i64, ptr, i64)
            declare void @__taroo_write(ptr, i64, ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {{
              %buffer = alloca i{0}
              call void @__taroo_read(ptr %mem, i64 4096, ptr %buffer, i64 {1})
              %x0 = load i{0}, ptr %buffer
        )", width, width / 8);
        for (unsigned step = 1; step <= rounds; ++step)
            ir += std::format(R"(
              %product{0} = mul i{1} %x{2}, 45
              %sum{0} = add i{1} %product{0}, 79
              %shift{0} = lshr i{1} %x{2}, 3
              %x{0} = xor i{1} %sum{0}, %shift{0}
            )", step, width, step - 1);
        ir += std::format("store i{0} %x{1}, ptr %buffer\ncall void @__taroo_write(ptr %mem, i64 8192, ptr %buffer, i64 {2})\nret i64 100\n}}", width, rounds, width / 8);
        devirt::ByteStore memory;
        auto result = evaluate_exactness_ir(ir, memory);
        ASSERT_TRUE(result) << result.error().message;
        ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch) << result->detail;
        auto value = memory.semantic_value(8192, width / 8);
        for (unsigned repeat = 0; repeat != 256; ++repeat) EXPECT_TRUE(value.exact());
        const auto inputs = value.inputs();
        ASSERT_EQ(inputs.size(), 1u);
        EXPECT_EQ(inputs[0].address, 4096u);
        EXPECT_EQ(inputs[0].width, width);
        const unsigned seeds = width == 8 ? 256 : 8;
        for (unsigned seed = 0; seed != seeds; ++seed) {
            auto input = llvm::APInt(width, seed);
            if (width > 8 && seed >= 4) input = ~input;
            auto expected = input;
            for (unsigned step = 0; step != rounds; ++step)
                expected = (expected * 45 + 79) ^ expected.lshr(3);
            auto actual = value.evaluate({{inputs[0].id, input}});
            ASSERT_TRUE(actual) << actual.error().message;
            EXPECT_EQ(*actual, expected);
        }
        EXPECT_TRUE(value.exact());
        EXPECT_EQ(value.inputs().size(), 1u);
    }
}

TEST(DevirtExactness, OpaqueAncestorsDoNotContaminateMappedInputsOrNewEpochs) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    const auto ir = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        declare i64 @opaque_value()
        define i64 @region(ptr %state, ptr %mem) {
          %input = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          %mapped = mul i64 %input, 17
          %opaque = call i64 @opaque_value()
          %sum = add i64 %mapped, %opaque
          call void @__taroo_write_64(ptr %mem, i64 8192, i64 %sum)
          call void @__taroo_write_64(ptr %mem, i64 8200, i64 %mapped)
          call void @__taroo_write_64(ptr %mem, i64 8208, i64 42)
          ret i64 100
        })";
    devirt::ByteStore memory;
    auto result = evaluate_exactness_ir(ir, memory);
    ASSERT_TRUE(result) << result.error().message;
    ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch) << result->detail;
    auto opaque = memory.semantic_value(8192, 8);
    auto mapped = memory.semantic_value(8200, 8);
    auto constant = memory.semantic_value(8208, 8);
    for (unsigned repeat = 0; repeat != 32; ++repeat) {
        EXPECT_FALSE(opaque.exact());
        EXPECT_TRUE(mapped.exact());
        EXPECT_TRUE(constant.exact());
    }
    ASSERT_EQ(opaque.inputs().size(), 2u);
    EXPECT_EQ(std::ranges::count_if(opaque.inputs(), [](const auto &input) { return input.opaque; }), 1);
    EXPECT_FALSE(opaque.exact());
    EXPECT_FALSE(devirt::SemanticExpression{}.exact());
    auto restarted = memory;
    restarted.begin_semantic_block();
    auto independent = restarted.semantic_value(8192, 8);
    EXPECT_TRUE(independent.exact()); // new block-entry bytes, not the old opaque operation
    EXPECT_FALSE(opaque.exact());
    EXPECT_TRUE(mapped.exact());
}

TEST(DevirtConjunction, ExhaustiveBooleanInputsAndIncompatibleOperands) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    const auto ir = R"(
        declare i8 @__taroo_read_8(ptr, i64)
        declare void @__taroo_write_8(ptr, i64, i8)
        define i64 @region(ptr %state, ptr %mem) {
          %x = call i8 @__taroo_read_8(ptr %mem, i64 4096)
          %a = and i8 %x, 1
          %ga = icmp ne i8 %a, 0
          br i1 %ga, label %b, label %fail
        b:
          %bbit = and i8 %x, 2
          %gb = icmp ne i8 %bbit, 0
          br i1 %gb, label %c, label %fail
        c:
          %cbit = and i8 %x, 4
          %gc = icmp ne i8 %cbit, 0
          br i1 %gc, label %success, label %fail
        success:
          %sum = add i8 %x, 9
          call void @__taroo_write_8(ptr %mem, i64 8192, i8 %sum)
          ret i64 100
        fail:
          ret i64 200
        })";
    devirt::EvalOptions options;
    options.capture_semantics = true;
    options.branch_choices = {true, true, true};
    devirt::ByteStore memory;
    auto result = evaluate_exactness_ir(ir, memory, options);
    ASSERT_TRUE(result) << result.error().message;
    ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch) << result->detail;
    ASSERT_EQ(result->guards.size(), 3u);
    const auto effect = memory.semantic_value(8192, 1);
    const auto effect_before = effect.raw_text();
    auto combined = devirt::SemanticExpression::conjunction(result->guards);
    ASSERT_TRUE(combined);
    EXPECT_EQ(combined->width(), 1u);
    EXPECT_TRUE(combined->exact());
    for (unsigned bits = 0; bits != 8; ++bits) {
        std::map<std::uint64_t, llvm::APInt> inputs;
        for (const auto &input : combined->inputs()) inputs.emplace(input.id, llvm::APInt(input.width, bits));
        bool expected = true;
        for (const auto &guard : result->guards) {
            auto predicate = guard.evaluate(inputs);
            ASSERT_TRUE(predicate);
            expected &= !predicate->isZero();
        }
        auto predicate = combined->evaluate(inputs);
        ASSERT_TRUE(predicate);
        EXPECT_EQ(!predicate->isZero(), expected);
        EXPECT_EQ(expected, bits == 7);
        auto value = effect.evaluate(inputs);
        ASSERT_TRUE(value);
        EXPECT_EQ(*value, llvm::APInt(8, bits + 9));
    }
    EXPECT_EQ(effect.raw_text(), effect_before);
    EXPECT_FALSE(devirt::SemanticExpression::conjunction({}));
    auto singleton = devirt::SemanticExpression::conjunction(std::span(result->guards).first(1));
    ASSERT_TRUE(singleton);
    EXPECT_EQ(*singleton, result->guards.front());
    std::vector<devirt::SemanticExpression> invalid{result->guards.front(), {}};
    EXPECT_FALSE(devirt::SemanticExpression::conjunction(invalid));
    invalid.back() = effect; // width eight, not a Boolean predicate
    EXPECT_FALSE(devirt::SemanticExpression::conjunction(invalid));
    devirt::ByteStore independent;
    auto other = evaluate_exactness_ir(ir, independent, options);
    ASSERT_TRUE(other);
    ASSERT_EQ(other->guards.size(), 3u);
    invalid.back() = other->guards.front(); // same numeric input address, independent arena
    EXPECT_FALSE(devirt::SemanticExpression::conjunction(invalid));
}

TEST(DevirtConjunction, SharedDeepPrefixesExportOnceAndPreserveEffects) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr unsigned rounds = 64;
    std::string ir = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %x0 = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          br label %step1
    )";
    for (unsigned step = 1; step <= rounds; ++step) {
        ir += std::format(R"(
        step{0}:
          %product{0} = mul i64 %x{1}, 45
          %sum{0} = add i64 %product{0}, 79
          %shift{0} = lshr i64 %x{1}, 3
          %x{0} = xor i64 %sum{0}, %shift{0}
          %guard{0} = icmp ult i64 %x{0}, 50000
          br i1 %guard{0}, label %{2}, label %fail
        )", step, step - 1, step == rounds ? "success" : std::format("step{}", step + 1));
    }
    ir += std::format(R"(
        success:
          call void @__taroo_write_64(ptr %mem, i64 8192, i64 %x{})
          ret i64 100
        fail:
          ret i64 200
        }})", rounds);
    devirt::EvalOptions options;
    options.capture_semantics = true;
    options.branch_choices.assign(rounds, true);
    devirt::ByteStore memory;
    auto result = evaluate_exactness_ir(ir, memory, options);
    ASSERT_TRUE(result) << result.error().message;
    ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch) << result->detail;
    ASSERT_EQ(result->guards.size(), rounds);
    const auto effect = memory.semantic_value(8192, 8);
    const auto effect_before = effect.raw_text();
    std::size_t repeated_nodes = 0;
    for (const auto &guard : result->guards) repeated_nodes += guard.node_count();
    auto combined = devirt::SemanticExpression::conjunction(result->guards);
    ASSERT_TRUE(combined);
    const auto combined_nodes = combined->node_count();
    EXPECT_LT(combined_nodes * 8, repeated_nodes);
    for (auto seed : {0ull, 1ull, 17ull, 50000ull, 0xffffffffffffffffull}) {
        std::map<std::uint64_t, llvm::APInt> inputs;
        for (const auto &input : combined->inputs()) inputs.emplace(input.id, llvm::APInt(input.width, seed));
        bool expected = true;
        for (const auto &guard : result->guards) {
            auto predicate = guard.evaluate(inputs);
            ASSERT_TRUE(predicate);
            expected &= !predicate->isZero();
        }
        auto predicate = combined->evaluate(inputs);
        ASSERT_TRUE(predicate);
        EXPECT_EQ(!predicate->isZero(), expected);
        auto expected_effect = llvm::APInt(64, seed);
        for (unsigned step = 0; step != rounds; ++step)
            expected_effect = (expected_effect * 45 + 79) ^ expected_effect.lshr(3);
        auto value = effect.evaluate(inputs);
        ASSERT_TRUE(value);
        EXPECT_EQ(*value, expected_effect);
    }
    EXPECT_EQ(effect.raw_text(), effect_before);
}

TEST(DevirtConjunction, BlockRecoveryKeepsEveryPathAndItsMemoryEffects) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    const auto ir = R"(
        declare i8 @__taroo_read_8(ptr, i64)
        declare void @__taroo_write_8(ptr, i64, i8)
        define i64 @region(ptr %state, ptr %mem) {
          %x = call i8 @__taroo_read_8(ptr %mem, i64 4096)
          %a = and i8 %x, 1
          %ga = icmp ne i8 %a, 0
          br i1 %ga, label %b, label %fail
        b:
          %bbit = and i8 %x, 2
          %gb = icmp ne i8 %bbit, 0
          br i1 %gb, label %c, label %fail
        c:
          %cbit = and i8 %x, 4
          %gc = icmp ne i8 %cbit, 0
          br i1 %gc, label %success, label %fail
        success:
          %sum = add i8 %x, 9
          call void @__taroo_write_8(ptr %mem, i64 8192, i8 %sum)
          ret i64 100
        fail:
          ret i64 200
        })";
    auto image = image::load_raw(std::vector<std::uint8_t>(0x100), Arch::X86_64, 0x1000);
    const std::vector<std::uint64_t> handlers{0x2000};
    devirt::BlockSemanticOptions options;
    options.capture_memory_effects = true;
    options.max_paths = 8;
    options.max_evaluations = 20;
    auto semantics = devirt::recover_block_semantics(
        [&](auto, auto &memory, const auto &eval) { return evaluate_exactness_ir(ir, memory, eval); },
        image, handlers, devirt::ByteStore{}, options);
    ASSERT_TRUE(semantics) << semantics.error().message;
    ASSERT_TRUE(semantics->complete);
    ASSERT_EQ(semantics->outcomes.size(), 4u);
    for (unsigned bits = 0; bits != 8; ++bits) {
        unsigned selected = 0;
        for (const auto &outcome : semantics->outcomes) {
            ASSERT_EQ(outcome.guards.size(), 1u);
            EXPECT_TRUE(outcome.exact);
            EXPECT_TRUE(outcome.memory_trace_complete);
            auto bind = [&](const auto &expression) {
                std::map<std::uint64_t, llvm::APInt> inputs;
                for (const auto &input : expression.inputs()) {
                    EXPECT_EQ(input.address, 4096u);
                    inputs.emplace(input.id, llvm::APInt(input.width, bits));
                }
                return expression.evaluate(inputs);
            };
            auto predicate = bind(outcome.guards.front());
            ASSERT_TRUE(predicate);
            if (predicate->isZero()) continue;
            ++selected;
            EXPECT_EQ(outcome.next, bits == 7 ? 100u : 200u);
            if (bits == 7) {
                ASSERT_EQ(outcome.effects.size(), 1u);
                EXPECT_EQ(outcome.effects.front().address, 8192u);
                EXPECT_EQ(outcome.effects.front().bytes, 1u);
                auto value = bind(outcome.effects.front().value);
                ASSERT_TRUE(value);
                EXPECT_EQ(*value, llvm::APInt(8, bits + 9));
                ASSERT_EQ(outcome.memory_accesses.size(), 2u);
                EXPECT_FALSE(outcome.memory_accesses.front().write);
                EXPECT_TRUE(outcome.memory_accesses.back().write);
            } else {
                EXPECT_TRUE(outcome.effects.empty());
                ASSERT_EQ(outcome.memory_accesses.size(), 1u);
                EXPECT_FALSE(outcome.memory_accesses.front().write);
            }
        }
        EXPECT_EQ(selected, 1u);
    }
}
