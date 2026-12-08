#include "taroo/devirt/block_semantics.hpp"
#include "taroo/devirt/eval.hpp"
#include "taroo/devirt/explore.hpp"
#include "taroo/image/image.hpp"
#include "taroo/lift/state.hpp"
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <gtest/gtest.h>
#include <array>
#include <format>

using namespace taroo;

namespace {
Result<devirt::EvalResult> run_indexed(std::string_view body, devirt::ByteStore &memory,
                                     const devirt::EvalOptions &options) {
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(std::format(R"(
        target datalayout = "{}"
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        declare void @__taroo_write_32(ptr, i64, i32)
        declare void @__taroo_write_16(ptr, i64, i16)
        declare void @__taroo_fault(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {{
          {}
        }})", lift::guest_data_layout(), body), diagnostic, context);
    if (!module || llvm::verifyModule(*module))
        return make_error(ErrorCode::Internal, "invalid indexed-store test IR");
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}

devirt::EvalOptions indexed_options() {
    devirt::EvalOptions options;
    options.capture_semantics = options.capture_memory_effects = options.fork_indexed_reads = true;
    options.return_address = 123;
    return options;
}

Result<llvm::APInt> evaluate_seed(const devirt::SemanticExpression &expression, std::uint64_t seed) {
    std::map<std::uint64_t, llvm::APInt> inputs;
    for (const auto &input : expression.inputs()) {
        if (input.address != 4096 || input.width != 64 || input.opaque)
            return make_error(ErrorCode::Internal, "unexpected indexed-store expression input");
        inputs.emplace(input.id, llvm::APInt(64, seed));
    }
    return expression.evaluate(inputs);
}

constexpr std::string_view single_store = R"(
    %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
    %index = and i64 %x, 3
    %offset = shl i64 %index, 2
    %address = add i64 %offset, 8192
    %payload = trunc i64 %x to i32
    call void @__taroo_write_32(ptr %mem, i64 %address, i32 %payload)
    ret i64 123
)";
}

TEST(DevirtIndexedStore, ForkHasNoWriteAndReplaySelectsOneActualAddress) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore entry;
    (void)entry.semantic_value(4096, 8); // Same immutable input identity for sibling snapshots.
    for (unsigned i = 0; i < 4; ++i) entry.write(8192 + 4 * i, 4, 0xabcdef00 + i);
    auto options = indexed_options();
    auto before = entry;
    auto fork = run_indexed(single_store, before, options);
    ASSERT_TRUE(fork);
    EXPECT_EQ(fork->stop, devirt::EvalStop::DataBranch);
    EXPECT_EQ(fork->read_choices, (std::vector<std::uint64_t>{8192, 8196, 8200, 8204}));
    EXPECT_TRUE(fork->writes.empty());
    EXPECT_TRUE(fork->semantic_writes.empty());
    EXPECT_EQ(before.written(), entry.written());
    ASSERT_EQ(fork->memory_accesses.size(), 1u);
    EXPECT_FALSE(fork->memory_accesses.front().write);
    for (unsigned choice = 0; choice < 4; ++choice) {
        options.indexed_choices = {choice};
        auto memory = entry;
        auto result = run_indexed(single_store, memory, options);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, devirt::EvalStop::Returned) << result->detail;
        EXPECT_EQ(result->indexed_choices_taken, 1u);
        ASSERT_EQ(result->indexed_writes.size(), 1u);
        EXPECT_EQ(result->indexed_writes.front().selected, choice);
        EXPECT_EQ(result->indexed_writes.front().addresses, fork->read_choices);
        ASSERT_EQ(result->writes.size(), 1u);
        EXPECT_EQ(result->writes.front().address, 8192 + choice * 4);
        ASSERT_EQ(result->semantic_writes.size(), 1u);
        ASSERT_EQ(result->memory_accesses.size(), 2u);
        EXPECT_TRUE(result->memory_trace_complete);
        EXPECT_TRUE(result->memory_accesses[1].write);
        EXPECT_EQ(result->memory_accesses[1].bytes, 4u);
        EXPECT_LT(result->memory_accesses[0].step, result->memory_accesses[1].step);
        ASSERT_EQ(result->guards.size(), 1u);
        for (unsigned seed = 0; seed < 256; ++seed) {
            auto active = evaluate_seed(result->guards.front(), seed);
            ASSERT_TRUE(active);
            EXPECT_EQ(!active->isZero(), (seed & 3) == choice);
            if ((seed & 3) != choice) continue;
            auto value = evaluate_seed(memory.semantic_value(8192 + choice * 4, 4), seed);
            ASSERT_TRUE(value);
            EXPECT_EQ(value->getZExtValue(), seed);
        }
        for (unsigned other = 0; other < 4; ++other)
            if (other != choice) EXPECT_EQ(memory.read(8192 + other * 4, 4), 0xabcdef00u + other);
    }
}

TEST(DevirtIndexedStore, EquivalentReadWriteAddressRetainsOneChoiceAndSequentialEffects) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    const auto body = R"(
        %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
        %bit = and i64 %x, 1
        %offset = shl i64 %bit, 3
        %first = add i64 %offset, 8192
        %old = call i64 @__taroo_read_64(ptr %mem, i64 %first)
        %new = add i64 %old, 1
        %same = or i64 %offset, 8192
        call void @__taroo_write_64(ptr %mem, i64 %same, i64 %new)
        %after = call i64 @__taroo_read_64(ptr %mem, i64 %first)
        ret i64 %after
    )";
    for (unsigned choice : {0u, 1u}) {
        devirt::ByteStore memory;
        memory.write(8192, 8, 10);
        memory.write(8200, 8, 20);
        auto options = indexed_options();
        options.indexed_choices = {choice};
        auto result = run_indexed(body, memory, options);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch) << result->detail;
        EXPECT_EQ(result->next, choice ? 21u : 11u);
        EXPECT_EQ(result->indexed_choices_taken, 1u);
        EXPECT_EQ(result->guards.size(), 1u);
        EXPECT_TRUE(result->memory_trace_complete);
        ASSERT_EQ(result->memory_accesses.size(), 4u);
        for (unsigned i = 1; i < 4; ++i) EXPECT_EQ(result->memory_accesses[i].address, 8192 + choice * 8);
        EXPECT_TRUE(result->memory_accesses[2].write);
        EXPECT_FALSE(result->memory_accesses[3].write);
        EXPECT_EQ(memory.read(8192 + (1 - choice) * 8, 8), choice ? 10u : 20u);
    }
}

TEST(DevirtIndexedStore, BlockReplayPreservesOverlappingWritesAndPreForkEffects) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    const auto body = R"(
        call void @__taroo_write_64(ptr %mem, i64 16384, i64 99)
        %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
        %i = and i64 %x, 1
        %oi = shl i64 %i, 2
        %ai = add i64 %oi, 8192
        call void @__taroo_write_32(ptr %mem, i64 %ai, i32 305419896)
        %upper = lshr i64 %x, 1
        %j = and i64 %upper, 1
        %oj = shl i64 %j, 2
        %aj = add i64 %oj, 8194
        call void @__taroo_write_16(ptr %mem, i64 %aj, i16 -21555)
        %after = call i64 @__taroo_read_64(ptr %mem, i64 8192)
        ret i64 123
    )";
    image::ImageBuilder builder(image::Format::Raw, Arch::X86_64, "indexed-store-test");
    auto image = std::move(builder).build();
    devirt::ByteStore entry;
    entry.write(8192, 8, 0x1122334455667788ull);
    entry.write(16384, 8, 0);
    devirt::BlockSemanticOptions options;
    options.eval = indexed_options();
    options.capture_memory_effects = true;
    const std::array<std::uint64_t, 1> handlers{100};
    auto semantics = devirt::recover_block_semantics([&](auto, auto &memory, const auto &eval) {
        return run_indexed(body, memory, eval);
    }, image, handlers, entry, options);
    ASSERT_TRUE(semantics);
    ASSERT_TRUE(semantics->complete);
    ASSERT_EQ(semantics->outcomes.size(), 4u);
    for (unsigned seed = 0; seed < 64; ++seed) {
        unsigned matches = 0;
        for (const auto &outcome : semantics->outcomes) {
            bool active = true;
            for (const auto &guard : outcome.guards) {
                auto value = evaluate_seed(guard, seed);
                ASSERT_TRUE(value);
                active &= !value->isZero();
            }
            if (!active) continue;
            ++matches;
            EXPECT_TRUE(outcome.memory_trace_complete);
            ASSERT_EQ(outcome.memory_accesses.size(), 5u);
            EXPECT_EQ(outcome.memory_accesses[0].address, 16384u);
            EXPECT_EQ(outcome.memory_accesses[2].address, 8192u + (seed & 1) * 4);
            EXPECT_EQ(outcome.memory_accesses[3].address, 8194u + ((seed >> 1) & 1) * 4);
            auto expected = entry;
            expected.write(16384, 8, 99);
            expected.write(8192 + (seed & 1) * 4, 4, 0x12345678);
            expected.write(8194 + ((seed >> 1) & 1) * 4, 2, 0xabcd);
            auto actual = entry;
            for (const auto &effect : outcome.effects) {
                auto value = evaluate_seed(effect.value, seed);
                ASSERT_TRUE(value);
                actual.write(effect.address, effect.bytes, value->getZExtValue());
            }
            EXPECT_EQ(actual.read(8192, 8), expected.read(8192, 8));
            EXPECT_EQ(actual.read(16384, 8), 99u);
            auto observed = evaluate_seed(outcome.memory_accesses.back().value, seed);
            ASSERT_TRUE(observed);
            EXPECT_EQ(observed->getZExtValue(), *expected.read(8192, 8));
        }
        EXPECT_EQ(matches, 1u);
    }
}

TEST(DevirtIndexedStore, DisabledReplayBoundsAndInvalidChoicesNeverWriteAlternatives) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (unsigned mode = 0; mode < 3; ++mode) {
        devirt::ByteStore memory;
        memory.write(8192, 8, 77);
        const auto before = memory.written();
        auto options = indexed_options();
        if (mode == 0) options.fork_indexed_reads = false;
        if (mode == 1) options.max_read_addresses = 3;
        if (mode == 2) options.indexed_choices = {4};
        auto result = run_indexed(single_store, memory, options);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, mode == 2 ? devirt::EvalStop::Unsupported : devirt::EvalStop::Unknown);
        EXPECT_EQ(result->indexed_choices_taken, 0u);
        EXPECT_TRUE(result->writes.empty());
        EXPECT_EQ(memory.written(), before);
        EXPECT_FALSE(result->memory_trace_complete);
    }
}

TEST(DevirtIndexedStore, WrappedRangeAndArchitecturalFaultRemainExplicit) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    const auto wrapping = R"(
        %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
        %bit = and i64 %x, 1
        %address = add i64 %bit, -2
        call void @__taroo_write_64(ptr %mem, i64 %address, i64 99)
        ret i64 123
    )";
    for (unsigned choice : {0u, 1u}) {
        devirt::ByteStore memory;
        auto options = indexed_options();
        options.indexed_choices = {choice};
        auto result = run_indexed(wrapping, memory, options);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, devirt::EvalStop::Unsupported);
        EXPECT_TRUE(result->writes.empty());
        EXPECT_TRUE(memory.written().empty());
        EXPECT_FALSE(result->memory_trace_complete);
    }
    const auto faulting = R"(
        %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
        %bit = and i64 %x, 1
        %address = add i64 %bit, 8192
        call void @__taroo_write_16(ptr %mem, i64 %address, i16 99)
        call void @__taroo_fault(ptr %mem, i64 0)
        call void @__taroo_write_64(ptr %mem, i64 16384, i64 777)
        ret i64 123
    )";
    devirt::ByteStore memory;
    auto options = indexed_options();
    options.indexed_choices = {1};
    auto result = run_indexed(faulting, memory, options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop, devirt::EvalStop::Fault);
    EXPECT_EQ(memory.read(8193, 2), 99u);
    EXPECT_FALSE(memory.read(16384, 8));
    ASSERT_EQ(result->writes.size(), 1u);
    ASSERT_EQ(result->memory_accesses.size(), 2u);
    EXPECT_FALSE(result->memory_trace_complete);
}
