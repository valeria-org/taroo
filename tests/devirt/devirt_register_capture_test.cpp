#include "taroo/devirt/block_semantics.hpp"
#include "taroo/devirt/eval.hpp"
#include "taroo/image/loader.hpp"
#include "taroo/lift/state.hpp"
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>
#include <gtest/gtest.h>
#include <format>

using namespace taroo;

namespace {
std::string canonical_dag(const devirt::SemanticExpression &expression) {
    // Arena IDs differ between independent runs; compare the unsimplified
    // expression text together with exactness, width, and input origins/known bits.
    std::string out = std::format("{}:{}:{}:", expression.width(), expression.exact(), expression.raw_text());
    for (const auto &in : expression.inputs()) {
        out += std::format("[w={},op={},addr={},z={},o={}]", in.width, in.opaque,
            in.address ? std::format("{:#x}", *in.address) : "-",
            in.known.Zero.getZExtValue(), in.known.One.getZExtValue());
    }
    return out;
}

Result<devirt::EvalResult> capture_ir(std::string_view ir, devirt::ByteStore &memory,
                                   const devirt::EvalOptions &options) {
    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(llvm::StringRef(ir.data(), ir.size()), diagnostic, context);
    if (!module) return make_error(ErrorCode::InvalidArgument, diagnostic.getMessage().str());
    if (llvm::verifyModule(*module, &llvm::errs()))
        return make_error(ErrorCode::InvalidArgument, "invalid register capture fixture");
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}
constexpr auto branch_ir = R"(
    declare i64 @__taroo_read_64(ptr, i64)
    declare void @__taroo_write_64(ptr, i64, i64)
    define i64 @region(ptr %state, ptr %mem) {
      %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
      %take = icmp ult i64 %x, 128
      br i1 %take, label %yes, label %no
    yes:
      %sum = add i64 %x, 17
      call void @__taroo_write_64(ptr %mem, i64 8192, i64 %sum)
      %copy = call i64 @__taroo_read_64(ptr %mem, i64 8192)
      store i64 %copy, ptr %state
      ret i64 100
    no:
      %difference = sub i64 %x, 11
      call void @__taroo_write_64(ptr %mem, i64 8200, i64 %difference)
      store i64 %difference, ptr %state
      ret i64 100
    })";
}

TEST(DevirtRegisterCapture, OptOutPreservesGuardsWritesAndOrderedMemoryEffects) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (bool take : {false, true}) {
        SCOPED_TRACE(take);
        devirt::ByteStore full, lean;
        devirt::EvalOptions options;
        EXPECT_TRUE(options.capture_register_expressions);
        options.capture_semantics = true;
        options.capture_memory_effects = true;
        options.seed_return_address = false;
        options.branch_choices = {take};
        auto baseline = capture_ir(branch_ir, full, options);
        options.capture_register_expressions = false;
        auto result = capture_ir(branch_ir, lean, options);
        ASSERT_TRUE(baseline); ASSERT_TRUE(result);
        EXPECT_EQ(baseline->stop, devirt::EvalStop::Dispatch);
        EXPECT_EQ(result->stop, baseline->stop);
        EXPECT_EQ(result->next, baseline->next);
        EXPECT_EQ(result->registers, baseline->registers);
        EXPECT_EQ(result->symbolic_registers, baseline->symbolic_registers);
        EXPECT_EQ(result->semantic_gaps, baseline->semantic_gaps);
        EXPECT_EQ(result->branches_taken, 1u);
        EXPECT_EQ(result->memory_trace_complete, baseline->memory_trace_complete);
        EXPECT_TRUE(result->memory_trace_complete);
        EXPECT_EQ(full.written(), lean.written());
        EXPECT_FALSE(baseline->register_expressions.empty());
        EXPECT_TRUE(result->register_expressions.empty());
        EXPECT_GT(full.symbolic_node_count(), lean.symbolic_node_count());
        ASSERT_EQ(result->guards.size(), baseline->guards.size());
        for (std::size_t i = 0; i < result->guards.size(); ++i)
            EXPECT_EQ(canonical_dag(result->guards[i]), canonical_dag(baseline->guards[i]));
        ASSERT_EQ(result->semantic_writes.size(), baseline->semantic_writes.size());
        ASSERT_GE(result->semantic_writes.size(), 2u);
        for (std::size_t i = 0; i < result->semantic_writes.size(); ++i) {
            const auto &actual = result->semantic_writes[i], &expected = baseline->semantic_writes[i];
            EXPECT_EQ(actual.address, expected.address);
            EXPECT_EQ(actual.bytes, expected.bytes);
            EXPECT_EQ(canonical_dag(actual.value), canonical_dag(expected.value));
        }
        ASSERT_EQ(result->memory_accesses.size(), baseline->memory_accesses.size());
        for (std::size_t i = 0; i < result->memory_accesses.size(); ++i) {
            const auto &actual = result->memory_accesses[i], &expected = baseline->memory_accesses[i];
            EXPECT_EQ(actual.write, expected.write);
            EXPECT_EQ(actual.address, expected.address);
            EXPECT_EQ(actual.bytes, expected.bytes);
            EXPECT_EQ(actual.instruction, expected.instruction);
            EXPECT_EQ(actual.step, expected.step);
            EXPECT_EQ(canonical_dag(actual.value), canonical_dag(expected.value));
        }
    }
}

TEST(DevirtRegisterCapture, ReturnedSymbolicConstantsStillBecomeConcreteRegisters) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto ir = R"(
      declare i64 @__taroo_read_64(ptr, i64)
      define i64 @region(ptr %state, ptr %mem) {
        %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
        %zero = sub i64 %x, %x
        store i64 %zero, ptr %state
        ret i64 100
      })";
    for (bool capture : {false, true}) {
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        options.capture_register_expressions = capture;
        options.seed_return_address = false;
        options.return_address = 100;
        auto result = capture_ir(ir, memory, options);
        ASSERT_TRUE(result);
        ASSERT_EQ(result->stop, devirt::EvalStop::Returned);
        ASSERT_TRUE(result->registers.contains(0));
        EXPECT_EQ(result->registers.at(0), 0u);
        EXPECT_EQ(memory.read(options.state_base, 8), 0u);
        EXPECT_EQ(result->register_expressions.empty(), !capture);
        ASSERT_EQ(result->semantic_writes.size(), 1u);
        EXPECT_TRUE(result->semantic_writes.front().value.exact());
    }
}

TEST(DevirtRegisterCapture, BlockReplayDisablesOnlyUnusedRegisterSnapshots) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    const auto image = image::load_raw({0xc3}, Arch::X86_64, 0x5000);
    devirt::BlockSemanticOptions options;
    options.capture_memory_effects = true;
    EXPECT_TRUE(options.eval.capture_register_expressions);
    devirt::ByteStore entry(&image);
    const std::uint64_t handlers[]{0x1000, 0x1001};
    unsigned calls = 0;
    auto evaluate = [&](std::uint64_t at, devirt::ByteStore &memory, const devirt::EvalOptions &eval)
        -> Result<devirt::EvalResult> {
        ++calls;
        EXPECT_TRUE(eval.capture_semantics);
        EXPECT_TRUE(eval.capture_memory_effects);
        EXPECT_FALSE(eval.capture_register_expressions);
        return capture_ir(at == 0x1000 ? R"(
          declare i64 @__taroo_read_64(ptr, i64)
          declare void @__taroo_write_64(ptr, i64, i64)
          define i64 @region(ptr %state, ptr %mem) {
            %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
            %sum = add i64 %x, 17
            call void @__taroo_write_64(ptr %mem, i64 8192, i64 %sum)
            ret i64 4097
          })" : R"(
          declare i64 @__taroo_read_64(ptr, i64)
          declare void @__taroo_write_64(ptr, i64, i64)
          define i64 @region(ptr %state, ptr %mem) {
            %y = call i64 @__taroo_read_64(ptr %mem, i64 8192)
            %product = mul i64 %y, 3
            call void @__taroo_write_64(ptr %mem, i64 8200, i64 %product)
            ret i64 99
          })", memory, eval);
    };
    auto semantics = devirt::recover_block_semantics(evaluate, image, handlers, std::move(entry), options);
    ASSERT_TRUE(semantics);
    EXPECT_TRUE(semantics->complete);
    EXPECT_EQ(calls, 2u);
    EXPECT_TRUE(options.eval.capture_register_expressions);
    ASSERT_EQ(semantics->outcomes.size(), 1u);
    const auto &outcome = semantics->outcomes.front();
    EXPECT_TRUE(outcome.exact);
    EXPECT_TRUE(outcome.memory_trace_complete);
    ASSERT_EQ(outcome.effects.size(), 2u);
    ASSERT_EQ(outcome.memory_accesses.size(), 4u);
    EXPECT_EQ(outcome.memory_accesses[0].handler, 0x1000u);
    EXPECT_EQ(outcome.memory_accesses[2].handler, 0x1001u);
    const auto inputs = outcome.effects.back().value.inputs();
    ASSERT_EQ(inputs.size(), 1u);
    EXPECT_EQ(inputs.front().address, 4096u);
    auto actual = outcome.effects.back().value.evaluate({{inputs.front().id, llvm::APInt(64, 7)}});
    ASSERT_TRUE(actual);
    EXPECT_EQ(actual->getZExtValue(), 72u);
}
