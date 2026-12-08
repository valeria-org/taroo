#include "taroo/devirt/eval.hpp"
#include "taroo/lift/state.hpp"
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/SourceMgr.h>
#include <gtest/gtest.h>
#include <format>

using namespace taroo;
namespace {
constexpr std::uint64_t state_at = 0xdead00000000;
Result<devirt::EvalResult> run(std::string_view body, devirt::ByteStore &memory, bool symbolic = false) {
    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    auto text = std::format(R"(
      target datalayout = "e-m:e-p:64:64-i64:64-i128:128-n8:16:32:64-S128"
      declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)
      declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)
      declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1 immarg)
      define i64 @region(ptr %state, ptr %mem) {{
      entry:
        {}
        ret i64 100
      }})", body);
    auto module = llvm::parseAssemblyString(text, diagnostic, context);
    if (!module) return make_error(ErrorCode::InvalidArgument, diagnostic.getMessage().str());
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    devirt::EvalOptions options;
    options.seed_return_address = false;
    options.capture_semantics = symbolic;
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}
}

TEST(DevirtMemoryIntrinsic, MemsetCoversFortyByteStateRangeAndPreservesNeighbors) {
    devirt::ByteStore memory;
    for (unsigned i = 0; i < 128; ++i) memory.write(state_at + i, 1, 0x91);
    auto result = run(R"(
      %p = getelementptr i8, ptr %state, i64 72
      call void @llvm.memset.p0.i64(ptr %p, i8 0, i64 40, i1 false)
    )", memory);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
    for (unsigned i = 0; i < 128; ++i) EXPECT_EQ(memory.read(state_at + i, 1), 72 <= i && i < 112 ? 0u : 0x91u) << i;
}

TEST(DevirtMemoryIntrinsic, OverlappingMemmoveSnapshotsSourceBeforeWrites) {
    devirt::ByteStore memory;
    for (unsigned i = 0; i < 32; ++i) memory.write(state_at + i, 1, i);
    auto result = run(R"(
      %p = getelementptr i8, ptr %state, i64 4
      call void @llvm.memmove.p0.p0.i64(ptr %p, ptr %state, i64 16, i1 false)
    )", memory);
    ASSERT_TRUE(result);
    for (unsigned i = 0; i < 32; ++i) EXPECT_EQ(memory.read(state_at + i, 1), 4 <= i && i < 20 ? i - 4 : i) << i;
}

TEST(DevirtMemoryIntrinsic, StateLocalStateCopyPreservesAllWideBytes) {
    devirt::ByteStore memory;
    for (unsigned i = 0; i < 64; ++i) memory.write(state_at + i, 1, i * 3);
    auto result = run(R"(
      %buffer = alloca [64 x i8], align 16
      call void @llvm.memcpy.p0.p0.i64(ptr %buffer, ptr %state, i64 64, i1 false)
      %destination = getelementptr i8, ptr %state, i64 144
      call void @llvm.memcpy.p0.p0.i64(ptr %destination, ptr %buffer, i64 64, i1 false)
    )", memory);
    ASSERT_TRUE(result);
    for (unsigned i = 0; i < 64; ++i) EXPECT_EQ(memory.read(state_at + 144 + i, 1), i * 3u) << i;
}

TEST(DevirtMemoryIntrinsic, SymbolicSetByteIsSharedAcrossEveryDestinationByte) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    memory.forget(state_at, 1, "unknown fill byte");
    auto result = run(R"(
      %v = load i8, ptr %state, align 1
      %p = getelementptr i8, ptr %state, i64 8
      call void @llvm.memset.p0.i64(ptr %p, i8 %v, i64 8, i1 false)
    )", memory, true);
    ASSERT_TRUE(result);
    ASSERT_EQ(result->semantic_writes.size(), 8u);
    const auto inputs = result->semantic_writes.front().value.inputs();
    ASSERT_EQ(inputs.size(), 1u);
    for (const auto &write : result->semantic_writes) {
        auto value = write.value.evaluate({{inputs.front().id, llvm::APInt(8, 0xa7)}});
        ASSERT_TRUE(value); EXPECT_EQ(value->getZExtValue(), 0xa7u);
    }
}

TEST(DevirtMemoryIntrinsic, SymbolicCopyThroughLocalRetainsOriginalRegisterInput) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    memory.forget(state_at, 8, "unknown source register");
    auto result = run(R"(
      %original = load i64, ptr %state, align 8
      %buffer = alloca i64, align 8
      call void @llvm.memcpy.p0.p0.i64(ptr %buffer, ptr %state, i64 8, i1 false)
      %p = getelementptr i8, ptr %state, i64 8
      call void @llvm.memcpy.p0.p0.i64(ptr %p, ptr %buffer, i64 8, i1 false)
    )", memory, true);
    ASSERT_TRUE(result);
    ASSERT_TRUE(result->register_expressions.contains(1));
    const auto &expression = result->register_expressions.at(1);
    auto inputs = expression.inputs(); ASSERT_EQ(inputs.size(), 1u);
    auto value = expression.evaluate({{inputs.front().id, llvm::APInt(64, 0x1234abcd9876fedcull)}});
    ASSERT_TRUE(value); EXPECT_EQ(value->getZExtValue(), 0x1234abcd9876fedcull);
}

TEST(DevirtMemoryIntrinsic, UninitializedLocalSourceStopsBeforeFollowingEffect) {
    devirt::ByteStore memory;
    memory.write(state_at, 8, 17);
    auto result = run(R"(
      %buffer = alloca i64, align 8
      call void @llvm.memcpy.p0.p0.i64(ptr %state, ptr %buffer, i64 8, i1 false)
      store i64 99, ptr %state, align 8
    )", memory);
    ASSERT_TRUE(result); EXPECT_EQ(result->stop, devirt::EvalStop::Unsupported);
    EXPECT_EQ(memory.read(state_at, 8), 17u);
}

TEST(DevirtMemoryIntrinsic, OutOfBoundsLocalDestinationStopsBeforeFollowingEffect) {
    devirt::ByteStore memory;
    memory.write(state_at, 8, 17);
    auto result = run(R"(
      %buffer = alloca i64, align 8
      call void @llvm.memset.p0.i64(ptr %buffer, i8 0, i64 9, i1 false)
      store i64 99, ptr %state, align 8
    )", memory);
    ASSERT_TRUE(result); EXPECT_EQ(result->stop, devirt::EvalStop::Unsupported);
    EXPECT_EQ(memory.read(state_at, 8), 17u);
}

TEST(DevirtMemoryIntrinsic, VolatileEffectsAreRejectedAndZeroLengthNeedsNoPointer) {
    devirt::ByteStore memory;
    auto result = run("call void @llvm.memset.p0.i64(ptr %state, i8 0, i64 8, i1 true)", memory);
    ASSERT_TRUE(result); EXPECT_EQ(result->stop, devirt::EvalStop::Unsupported);
    result = run("call void @llvm.memset.p0.i64(ptr null, i8 0, i64 0, i1 false)", memory);
    ASSERT_TRUE(result); EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
}
