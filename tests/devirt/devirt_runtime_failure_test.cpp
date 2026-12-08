#include "taroo/devirt/eval.hpp"
#include "taroo/lift/state.hpp"
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <gtest/gtest.h>
#include <format>

using namespace taroo;

namespace {
Result<devirt::EvalResult> run_runtime_call(std::string_view declaration, std::string_view call,
    devirt::ByteStore &memory) {
    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    const auto ir = std::format(R"(
        declare void @__taroo_write_64(ptr, i64, i64)
        {}
        define i64 @region(ptr %state, ptr %mem) {{
          call void @__taroo_write_64(ptr %mem, i64 4096, i64 17)
          {}
          call void @__taroo_write_64(ptr %mem, i64 4096, i64 99)
          ret i64 100
        }})", declaration, call);
    auto module = llvm::parseAssemblyString(ir, diagnostic, context);
    if (!module) return make_error(ErrorCode::InvalidArgument, diagnostic.getMessage().str());
    if (llvm::verifyModule(*module, &llvm::errs()))
        return make_error(ErrorCode::InvalidArgument, "invalid runtime failure test IR");
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    devirt::EvalOptions options;
    options.capture_semantics = devirt::symbolic_evaluation_available();
    options.capture_memory_effects = options.capture_semantics;
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}

void expect_stopped_effects(const devirt::EvalResult &result, const devirt::ByteStore &memory) {
    EXPECT_EQ(memory.read(4096, 8), 17u);
    EXPECT_FALSE(result.next);
    EXPECT_FALSE(result.memory_trace_complete);
    ASSERT_EQ(result.writes.size(), 1u);
    EXPECT_EQ(result.writes.front().value, 17u);
    if (devirt::symbolic_evaluation_available()) {
        ASSERT_EQ(result.semantic_writes.size(), 1u);
        ASSERT_EQ(result.memory_accesses.size(), 1u);
        EXPECT_TRUE(result.memory_accesses.front().write);
    }
}
}

// An environment read is no value recovery may assume: the time stamp is a
// labeled input of the program (an environment event), never a fallback.
TEST(DevirtRuntimeFailure, EnvironmentReadsAreInputsNeverFallbacks) {
    devirt::ByteStore memory;
    auto result = run_runtime_call("declare i64 @__taroo_environment(ptr, i32, i32, i64)",
        "%clock = call i64 @__taroo_environment(ptr %mem, i32 3, i32 0, i64 123)\n"
        "call void @__taroo_write_64(ptr %mem, i64 8192, i64 %clock)", memory);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(memory.read(4096, 8), 99u);
    EXPECT_FALSE(memory.read(8192, 8));  // no concrete clock value was invented
    if (!devirt::symbolic_evaluation_available()) return;
    const auto event = std::ranges::find_if(result->memory_accesses, [](const auto &access) {
        return access.call && access.call->environment;
    });
    ASSERT_NE(event, result->memory_accesses.end());
    EXPECT_EQ(event->call->function, "x86.rdtsc");
    const auto clock = std::ranges::find_if(result->semantic_writes, [](const auto &write) { return write.address == 8192; });
    ASSERT_NE(clock, result->semantic_writes.end());
    EXPECT_TRUE(clock->value.exact());
    const auto inputs = clock->value.inputs();
    ASSERT_EQ(inputs.size(), 1u);
    EXPECT_EQ(inputs.front().call, std::optional<std::string>("tsc0.value"));
}

TEST(DevirtRuntimeFailure, OpaqueAndTypedIntrinsicHelpersRequireModels) {
    for (const auto *name : {"__taroo_opaque", "__taroo_op.example.64"}) {
        SCOPED_TRACE(name);
        devirt::ByteStore memory;
        auto result = run_runtime_call(std::format("declare void @{}(ptr, ptr)", name),
            std::format("call void @{}(ptr %state, ptr %mem)", name), memory);
        ASSERT_TRUE(result) << result.error().message;
        EXPECT_EQ(result->stop, devirt::EvalStop::Unsupported);
        EXPECT_NE(result->detail.find("intrinsic model required: " + std::string(name)), std::string::npos);
        expect_stopped_effects(*result, memory);
    }
}

TEST(DevirtRuntimeFailure, UnmodeledStopsAndRuntimeHelpersAreUnsupported) {
    for (const auto *name : {"__taroo_stop", "__taroo_future_helper"}) {
        SCOPED_TRACE(name);
        devirt::ByteStore memory;
        auto result = run_runtime_call(std::format("declare void @{}(ptr, ptr)", name),
            std::format("call void @{}(ptr %state, ptr %mem)", name), memory);
        ASSERT_TRUE(result) << result.error().message;
        EXPECT_EQ(result->stop, devirt::EvalStop::Unsupported);
        EXPECT_NE(result->detail.find("runtime helper model required: " + std::string(name)), std::string::npos);
        expect_stopped_effects(*result, memory);
    }
}

TEST(DevirtRuntimeFailure, ArchitecturalFaultRemainsFaultAndStopsExecution) {
    devirt::ByteStore memory;
    auto result = run_runtime_call("declare void @__taroo_fault(ptr, ptr, i64, ptr)",
        "call void @__taroo_fault(ptr %state, ptr %mem, i64 4660, ptr null)", memory);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->stop, devirt::EvalStop::Fault);
    EXPECT_EQ(result->detail, "__taroo_fault");
    expect_stopped_effects(*result, memory);
}

// A handler that reads the time stamp counter and runs again later on the
// same path (the second half of a timing check) reads a new input; a replay
// from the same snapshot meets the input the first replay met.
TEST(DevirtRuntimeFailure, RepeatedTimestampReadsOnOnePathAreDistinctInputs) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto clock_of = [](devirt::ByteStore &memory) -> std::optional<std::string> {
        auto result = run_runtime_call("declare i64 @__taroo_environment(ptr, i32, i32, i64)",
            "%clock = call i64 @__taroo_environment(ptr %mem, i32 3, i32 0, i64 123)\n"
            "call void @__taroo_write_64(ptr %mem, i64 8192, i64 %clock)", memory);
        if (!result) return std::nullopt;
        const auto clock = std::ranges::find_if(result->semantic_writes,
            [](const auto &write) { return write.address == 8192; });
        if (clock == result->semantic_writes.end()) return std::nullopt;
        const auto inputs = clock->value.inputs();
        if (inputs.size() != 1) return std::nullopt;
        return inputs.front().call;
    };
    devirt::ByteStore memory;
    EXPECT_EQ(clock_of(memory), std::optional<std::string>("tsc0.value"));
    const auto snapshot = memory;
    EXPECT_EQ(clock_of(memory), std::optional<std::string>("tsc1.value"));
    auto replay = snapshot;
    EXPECT_EQ(clock_of(replay), std::optional<std::string>("tsc1.value"));
}
