#include "taroo/devirt/eval.hpp"
#include "taroo/devirt/explore.hpp"
#include "taroo/devirt/guest_cfg.hpp"
#include "taroo/devirt/block_semantics.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/devirt/region.hpp"
#include "taroo/devirt/summary.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/lift/state.hpp"

#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/AsmParser/Parser.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/JSON.h>
#include "taroo/image/loader.hpp"
#include "taroo/sem/lifter.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <stdexcept>
#include <format>
#include <bit>

using namespace taroo;

namespace {

image::BinaryImage load_fixture(std::string_view name) {
    auto img = image::load_file(std::filesystem::path(TAROO_FIXTURE_DIR) / name);
    // A missing fixture fails the test; dereferencing the error would crash it.
    if (!img) throw std::runtime_error(img.error().message);
    return std::move(*img);
}

std::uint64_t address_of(const image::BinaryImage &img, std::string_view name) {
    for (const auto &exp : img.exports())
        if (exp.name == name) return exp.address;
    for (const auto &symbol : img.symbols())
        if (symbol.name == name) return symbol.address;
    ADD_FAILURE() << "no symbol " << name;
    return 0;
}

Result<devirt::EvalResult> evaluate_ir(std::string_view ir, devirt::ByteStore &memory,
                                     const devirt::EvalOptions &options = {}) {
    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(llvm::StringRef(ir.data(), ir.size()), diagnostic, context);
    if (!module) return make_error(ErrorCode::InvalidArgument, diagnostic.getMessage().str());
    if (llvm::verifyModule(*module, &llvm::errs()))
        return make_error(ErrorCode::InvalidArgument, "invalid test IR");
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}

} // namespace

TEST(Devirt, ReplayInputsShareCanonicalRegisterLeavesAcrossAllTraversalModes) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    const auto rcx = *layout.registers().find("rcx");
    const auto vector = *layout.registers().find("zmm0");
    devirt::EvalOptions eval;
    const auto at = eval.state_base + layout.offset_of(rcx);
    const auto vector_at = eval.state_base + layout.offset_of(vector);
    const auto ir = std::format(R"(
        define i64 @region(ptr %state, ptr %mem) {{
          %p = getelementptr i8, ptr %state, i64 {0}
          %x = load i64, ptr %p
          %incremented = add i64 %x, 1
          store i64 %incremented, ptr %p
          %low = and i64 %x, 1
          %condition = icmp ne i64 %low, 0
          br i1 %condition, label %yes, label %no
        yes:
          ret i64 {1}
        no:
          ret i64 {1}
        }})", layout.offset_of(rcx), *eval.return_address);
    auto image = image::load_raw(std::vector<std::uint8_t>(0x100), Arch::X86_64, 0x1000);
    for (unsigned mode = 0; mode != 3; ++mode) {
        SCOPED_TRACE(mode);
        std::vector<std::uint64_t> scalar_ids, vector_ids;
        auto handler = [&](auto, devirt::ByteStore &state, const auto &options) -> Result<devirt::EvalResult> {
            auto scalar = state.semantic_value(at, 8).inputs();
            auto narrow = state.semantic_value(at + 1, 1).inputs();
            auto wide = state.semantic_value(vector_at, 64).inputs();
            EXPECT_EQ(scalar.size(), 1u);
            EXPECT_EQ(narrow.size(), 1u);
            EXPECT_EQ(wide.size(), 1u);
            if (scalar.size() != 1 || narrow.size() != 1 || wide.size() != 1)
                return make_error(ErrorCode::Internal, "missing canonical register input");
            EXPECT_EQ(scalar[0].id, narrow[0].id);
            EXPECT_EQ(scalar[0].address, at);
            EXPECT_EQ(scalar[0].width, 64u);
            EXPECT_EQ(wide[0].width, 512u);
            scalar_ids.push_back(scalar[0].id);
            vector_ids.push_back(wide[0].id);
            return evaluate_ir(ir, state, options);
        };
        if (mode == 0) {
            devirt::ExploreOptions options;
            options.state_arch = Arch::X86_64; // callback with an imageless store
            options.eval.capture_semantics = true;
            auto result = devirt::explore_paths(handler, 0x1000, devirt::ByteStore{}, options);
            ASSERT_TRUE(result) << result.error().message;
            ASSERT_EQ(result->paths.size(), 2u);
            for (const auto &path : result->paths) {
                ASSERT_EQ(path.result.guards.size(), 1u);
                EXPECT_EQ(path.result.guards[0].inputs()[0].id, scalar_ids[0]);
                auto saved = path.memory;
                auto value = saved.semantic_value(at, 8);
                for (auto input : {0u, 1u, 42u, 255u}) {
                    auto active = path.result.guards[0].evaluate({{scalar_ids[0], llvm::APInt(64, input)}});
                    ASSERT_TRUE(active);
                    if (active->isZero()) continue;
                    auto actual = value.evaluate({{scalar_ids[0], llvm::APInt(64, input)}});
                    ASSERT_TRUE(actual);
                    EXPECT_EQ(actual->getZExtValue(), input + 1u);
                }
            }
        } else if (mode == 1) {
            auto result = devirt::recover_guest_cfg(handler, image, 0x1000, devirt::ByteStore{});
            ASSERT_TRUE(result) << result.error().message;
            EXPECT_TRUE(result->exploration_complete);
            EXPECT_TRUE(result->unresolved.empty());
        } else {
            const std::vector<std::uint64_t> handlers{0x1000};
            auto result = devirt::recover_block_semantics(handler, image, handlers, devirt::ByteStore{});
            ASSERT_TRUE(result) << result.error().message;
            EXPECT_TRUE(result->complete);
            ASSERT_EQ(result->outcomes.size(), 2u);
            for (const auto &outcome : result->outcomes) {
                ASSERT_EQ(outcome.guards.size(), 1u);
                EXPECT_EQ(outcome.guards[0].inputs()[0].id, scalar_ids[0]);
            }
        }
        ASSERT_EQ(scalar_ids.size(), 3u); // original fork plus its two replays
        ASSERT_EQ(vector_ids.size(), 3u);
        EXPECT_EQ(scalar_ids[0], scalar_ids[1]);
        EXPECT_EQ(scalar_ids[0], scalar_ids[2]);
        EXPECT_EQ(vector_ids[0], vector_ids[1]);
        EXPECT_EQ(vector_ids[0], vector_ids[2]);
    }
}

TEST(Devirt, ReplayInputSeedingHonorsOverridesAndConsumesInitialReturnSeeding) {
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    const auto rcx = *layout.registers().find("rcx");
    const auto rsp = layout.registers().stack_pointer();
    devirt::ExploreOptions options;
    options.state_arch = Arch::X86_64;
    options.eval.registers = {{rcx, 42}, {rsp, 0x9000}};
    const auto at = options.eval.state_base + layout.offset_of(rcx);
    auto handler = [&](auto handler_at, devirt::ByteStore &state, const auto &) -> Result<devirt::EvalResult> {
        devirt::EvalResult result;
        if (handler_at == 0x1000) {
            EXPECT_EQ(state.read(at, 8), 42u);
            EXPECT_EQ(state.read(0x9000, 8), options.eval.return_address);
            state.write(at, 8, 99);
            state.write(0x9000, 8, 123);
            result.stop = devirt::EvalStop::Dispatch;
            result.next = 0x1010;
        } else {
            EXPECT_EQ(state.read(at, 8), 99u);
            EXPECT_EQ(state.read(0x9000, 8), 123u);
            result.stop = devirt::EvalStop::Returned;
        }
        return result;
    };
    auto result = devirt::explore_paths(handler, 0x1000, devirt::ByteStore{}, options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->evaluations, 2u);
}

TEST(Devirt, ReplayInputIdentityChangesAfterUnknownWrites) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    devirt::ExploreOptions options;
    options.state_arch = Arch::X86_64;
    const auto at = options.eval.state_base + layout.offset_of(*layout.registers().find("rcx"));
    std::vector<std::uint64_t> before_ids, after_ids;
    auto handler = [&](auto handler_at, devirt::ByteStore &state, const auto &eval) -> Result<devirt::EvalResult> {
        const auto inputs = state.semantic_value(at, 8).inputs();
        if (inputs.size() != 1) return make_error(ErrorCode::Internal, "missing unknown register");
        devirt::EvalResult result;
        if (handler_at == 0x1000) {
            before_ids.push_back(inputs[0].id);
            if (eval.branch_choices.empty()) result.stop = devirt::EvalStop::DataBranch;
            else {
                result.branches_taken = 1;
                state.forget(at, 8, "new unknown effect");
                result.stop = devirt::EvalStop::Dispatch;
                result.next = 0x1010;
            }
        } else {
            after_ids.push_back(inputs[0].id);
            result.stop = devirt::EvalStop::Returned;
        }
        return result;
    };
    auto result = devirt::explore_paths(handler, 0x1000, devirt::ByteStore{}, options);
    ASSERT_TRUE(result);
    ASSERT_EQ(before_ids.size(), 3u);
    ASSERT_EQ(after_ids.size(), 2u);
    EXPECT_EQ(before_ids[0], before_ids[1]);
    EXPECT_EQ(before_ids[0], before_ids[2]);
    for (auto id : after_ids) EXPECT_NE(id, before_ids[0]);
    EXPECT_NE(after_ids[0], after_ids[1]); // independent unknown effects remain independent
}

TEST(Devirt, ReplayInputsRemainLocalToEachSemanticBlockEpoch) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    devirt::BlockSemanticOptions options;
    const auto rcx = *layout.registers().find("rcx");
    const auto rax = *layout.registers().find("rax");
    const auto at = options.eval.state_base + layout.offset_of(rcx);
    const auto constant_at = options.eval.state_base + layout.offset_of(rax);
    devirt::ByteStore entry;
    entry.write(constant_at, 8, 37);
    const auto original_id = entry.semantic_value(at, 8).inputs()[0].id;
    const auto ir = std::format(R"(
        define i64 @region(ptr %state, ptr %mem) {{
          %p = getelementptr i8, ptr %state, i64 {0}
          %x = load i64, ptr %p
          %condition = icmp eq i64 %x, 0
          br i1 %condition, label %yes, label %no
        yes:
          ret i64 {1}
        no:
          ret i64 {1}
        }})", layout.offset_of(rcx), *options.eval.return_address);
    auto image = image::load_raw(std::vector<std::uint8_t>(0x100), Arch::X86_64, 0x1000);
    const std::vector<std::uint64_t> handlers{0x1000};
    std::vector<std::uint64_t> epoch_ids;
    for (unsigned epoch = 0; epoch != 2; ++epoch) {
        std::vector<std::uint64_t> replay_ids;
        auto handler = [&](auto, devirt::ByteStore &state, const auto &eval) {
            EXPECT_EQ(state.read(constant_at, 8), 37u);
            replay_ids.push_back(state.semantic_value(at, 8).inputs()[0].id);
            return evaluate_ir(ir, state, eval);
        };
        auto result = devirt::recover_block_semantics(handler, image, handlers, entry, options);
        ASSERT_TRUE(result) << result.error().message;
        EXPECT_TRUE(result->complete);
        ASSERT_EQ(replay_ids.size(), 3u);
        EXPECT_EQ(replay_ids[0], replay_ids[1]);
        EXPECT_EQ(replay_ids[0], replay_ids[2]);
        EXPECT_NE(replay_ids[0], original_id);
        epoch_ids.push_back(replay_ids[0]);
    }
    EXPECT_NE(epoch_ids[0], epoch_ids[1]);
    EXPECT_EQ(entry.semantic_value(at, 8).inputs()[0].id, original_id);
}

TEST(Devirt, ReplayInputMaterializationPreservesIdempotentStateJoins) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto image = image::load_raw(std::vector<std::uint8_t>(0x100), Arch::X86_64, 0x1000);
    auto handler = [&](auto, devirt::ByteStore &state, const auto &) -> Result<devirt::EvalResult> {
        auto joined = state;
        // State fields include flags and 80-bit x87 values whose padding is
        // absent from ordinary register loads, while joins use aligned words.
        EXPECT_FALSE(joined.widen_with(state));
        devirt::EvalResult result;
        result.stop = devirt::EvalStop::Returned;
        return result;
    };
    for (unsigned offset : {0u, 1u, 7u}) {
        SCOPED_TRACE(offset);
        devirt::GuestRecoveryOptions options;
        options.eval.state_base += offset;
        auto result = devirt::recover_guest_cfg(handler, image, 0x1000, devirt::ByteStore{}, options);
        ASSERT_TRUE(result);
        EXPECT_TRUE(result->exploration_complete);
    }
}

TEST(Devirt, GuestReplayUnknownRegisterLoopReachesAFixedPoint) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    const auto ir = std::format(R"(
        define i64 @region(ptr %state, ptr %mem) {{
          %p = getelementptr i8, ptr %state, i64 {0}
          %x = load i64, ptr %p
          %incremented = add i64 %x, 1
          store i64 %incremented, ptr %p
          ret i64 4096
        }})", layout.offset_of(*layout.registers().find("rax")));
    auto image = image::load_raw(std::vector<std::uint8_t>(0x100), Arch::X86_64, 0x1000);
    devirt::GuestRecoveryOptions options;
    options.max_evaluations = 8;
    auto result = devirt::recover_guest_cfg([&](auto, auto &state, const auto &eval) {
        return evaluate_ir(ir, state, eval);
    }, image, 0x1000, devirt::ByteStore{}, options);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_TRUE(result->exploration_complete);
    EXPECT_TRUE(result->unresolved.empty());
    EXPECT_LT(result->evaluations, options.max_evaluations);
    ASSERT_EQ(result->instructions.size(), 1u);
    ASSERT_EQ(result->instructions[0].edges.size(), 1u);
    EXPECT_EQ(result->instructions[0].edges[0].target, 0u);
}

TEST(Devirt, ClearLowestBitFactsProveProgressAndPreserveAllSmallWidthValues) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (unsigned width = 1; width <= 8; ++width) for (unsigned steps = 1; steps <= width; ++steps)
        for (bool addition : {false, true}) {
        SCOPED_TRACE(std::format("width={} steps={} addition={}", width, steps, addition));
        std::string ir = std::format(R"(
            declare i64 @__taroo_read_64(ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {{
              %input = call i64 @__taroo_read_64(ptr %mem, i64 4096)
              %x0 = trunc i64 %input to i{0}
            )", width);
        for (unsigned step = 1; step <= steps; ++step) {
            ir += std::format("%d{0} = {1} i{2} %x{3}, {4}\n", step,
                addition ? "add" : "sub", width, step - 1, addition ? "-1" : "1");
            // Both commutative AND orders and both decrement encodings.
            ir += step % 2 ? std::format("%x{0} = and i{1} %d{0}, %x{2}\n", step, width, step - 1)
                          : std::format("%x{0} = and i{1} %x{2}, %d{0}\n", step, width, step - 1);
        }
        ir += std::format(R"(
              %answer = zext i{0} %x{1} to i64
              store i64 %answer, ptr %state
              %low = and i{0} %x{1}, {2}
              %nonzero = icmp ne i{0} %low, 0
              br i1 %nonzero, label %wrong, label %right
            wrong:
              ret i64 200
            right:
              ret i64 100
            }})", width, steps, llvm::APInt::getLowBitsSet(width, steps).getZExtValue());
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_ir(ir, memory, options);
        ASSERT_TRUE(result) << result.error().message;
        ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch) << result->detail;
        EXPECT_EQ(result->next, 100u);
        const auto answer = memory.semantic_value(options.state_base, 8);
        ASSERT_TRUE(answer.exact());
        for (unsigned input = 0; input < (1u << width); ++input) {
            std::uint64_t expected = input;
            for (unsigned step = 0; step < steps; ++step) expected &= expected - 1;
            std::map<std::uint64_t, llvm::APInt> inputs;
            for (auto leaf : answer.inputs()) inputs.emplace(leaf.id, llvm::APInt(leaf.width, input));
            auto actual = answer.evaluate(inputs);
            ASSERT_TRUE(actual) << actual.error().message;
            EXPECT_EQ(actual->getZExtValue(), expected);
        }
    }
}

TEST(Devirt, ClearLowestBitFactsProveWideTerminationWithoutMatchingUnrelatedOperands) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (unsigned width : {16u, 31u, 32u, 64u}) {
        SCOPED_TRACE(width);
        std::string ir = R"(
            declare i64 @__taroo_read_64(ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {
              %input = call i64 @__taroo_read_64(ptr %mem, i64 4096)
            )";
        ir += width < 64 ? std::format("%x0 = trunc i64 %input to i{}\n", width)
                         : "%x0 = add i64 %input, 0\n";
        for (unsigned step = 1; step <= width; ++step)
            ir += std::format("%d{0} = sub i{1} %x{2}, 1\n%x{0} = and i{1} %x{2}, %d{0}\n",
                              step, width, step - 1);
        ir += std::format(R"(
              %nonzero = icmp ne i{0} %x{0}, 0
              br i1 %nonzero, label %wrong, label %right
            wrong:
              ret i64 200
            right:
              ret i64 100
            }})", width);
        devirt::ByteStore memory;
        auto result = evaluate_ir(ir, memory);
        ASSERT_TRUE(result) << result.error().message;
        EXPECT_EQ(result->next, 100u) << result->detail;
    }
    for (unsigned width = 1; width <= 8; ++width) {
        SCOPED_TRACE(width);
        const auto ir = std::format(R"(
            declare i64 @__taroo_read_64(ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {{
              %a = call i64 @__taroo_read_64(ptr %mem, i64 4096)
              %b = call i64 @__taroo_read_64(ptr %mem, i64 4104)
              %x = trunc i64 %a to i{0}
              %y = trunc i64 %b to i{0}
              %decrement = sub i{0} %y, 1
              %value = and i{0} %x, %decrement
              %low = and i{0} %value, 1
              %nonzero = icmp ne i{0} %low, 0
              br i1 %nonzero, label %yes, label %no
            yes:
              ret i64 200
            no:
              ret i64 100
            }})", width);
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_ir(ir, memory, options);
        ASSERT_TRUE(result) << result.error().message;
        ASSERT_EQ(result->stop, devirt::EvalStop::DataBranch) << result->detail;
        const auto predicate = result->fork_expression;
        ASSERT_TRUE(predicate.exact());
        ASSERT_EQ(predicate.inputs().size(), 2u);
        for (unsigned x = 0; x < (1u << width); ++x) for (unsigned y = 0; y < (1u << width); ++y) {
            std::map<std::uint64_t, llvm::APInt> inputs;
            for (auto leaf : predicate.inputs())
                inputs.emplace(leaf.id, llvm::APInt(leaf.width, leaf.address == 4096 ? x : y));
            auto actual = predicate.evaluate(inputs);
            ASSERT_TRUE(actual) << actual.error().message;
            EXPECT_EQ(!actual->isZero(), ((x & (y - 1)) & 1) != 0);
        }
    }
}

TEST(Devirt, ClearLowestBitFactsRespectNarrowDecrementAndSignExtension) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    std::string ir = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %x0 = call i64 @__taroo_read_64(ptr %mem, i64 4096)
        )";
    for (unsigned step = 1; step <= 64; ++step)
        ir += std::format(R"(
          %n{0} = trunc i64 %x{1} to i8
          %d{0} = sub i8 %n{0}, 1
          %wide{0} = sext i8 %d{0} to i64
          %x{0} = and i64 %x{1}, %wide{0}
        )", step, step - 1);
    ir += R"(
          %nonzero = icmp ne i64 %x64, 0
          br i1 %nonzero, label %yes, label %no
        yes:
          ret i64 200
        no:
          ret i64 100
        })";
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    options.capture_semantics = true;
    auto result = evaluate_ir(ir, memory, options);
    ASSERT_TRUE(result) << result.error().message;
    ASSERT_EQ(result->stop, devirt::EvalStop::DataBranch) << result->detail;
    const auto predicate = result->fork_expression;
    ASSERT_TRUE(predicate.exact());
    ASSERT_EQ(predicate.inputs().size(), 1u);
    for (auto input : {0ull, 1ull, 255ull, 256ull, 1ull << 63, ~0ull}) {
        std::uint64_t expected = input;
        for (unsigned step = 0; step < 64; ++step) {
            const auto narrowed = static_cast<std::uint8_t>(expected - 1);
            const auto extension = narrowed & 128 ? (static_cast<std::uint64_t>(narrowed) | ~255ull) : narrowed;
            expected &= extension;
        }
        auto actual = predicate.evaluate({{predicate.inputs()[0].id, llvm::APInt(64, input)}});
        ASSERT_TRUE(actual) << actual.error().message;
        EXPECT_EQ(!actual->isZero(), expected != 0);
    }
}

TEST(Devirt, ImportBindingsRemainSymbolicDataUntilControlTransfers) {
    const std::vector<std::uint8_t> data{0x50, 0xe8, 0x06, 0, 0, 0, 0, 0};
    image::ImageBuilder builder(image::Format::PE, Arch::X86_64, "import-test");
    builder.add_segment({"iat", 4096, 8, image::Perm::Read | image::Perm::Write, data});
    builder.add_import({"VCRUNTIME140.dll", "memset", {}, 4096, {}, false});
    auto img = std::move(builder).build();
    ASSERT_EQ(img.read_value<std::uint64_t>(4096), 0x6e850u);
    devirt::ByteStore initial(&img);
    EXPECT_FALSE(initial.read(4096, 8));
    constexpr auto copy = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %callee = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          call void @__taroo_write_64(ptr %mem, i64 8192, i64 %callee)
          call void @__taroo_write_64(ptr %mem, i64 8200, i64 12345)
          ret i64 100
        })";
    auto memory = initial;
    auto copied = evaluate_ir(copy, memory);
    ASSERT_TRUE(copied);
    EXPECT_EQ(copied->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(memory.read(8200, 8), 12345u);
    if (!devirt::symbolic_evaluation_available()) return;
    const auto pointer = memory.semantic_value(8192, 8);
    ASSERT_TRUE(pointer.exact());
    ASSERT_EQ(pointer.inputs().size(), 1u);
    EXPECT_EQ(pointer.inputs()[0].address, 4096u);
    for (auto address : {0x7ffa12345678ull, 0x7ffd98765432ull}) {
        auto actual = pointer.evaluate({{pointer.inputs()[0].id, llvm::APInt(64, address)}});
        ASSERT_TRUE(actual);
        EXPECT_EQ(actual->getZExtValue(), address);
    }
    devirt::EvalOptions options;
    options.capture_semantics = options.capture_memory_effects = true;
    auto called = evaluate_ir(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %callee = call i64 @__taroo_read_64(ptr %mem, i64 8192)
          store i64 256, ptr %state
          call void @__taroo_write_64(ptr %mem, i64 9000, i64 100)
          ret i64 %callee
        })", memory, options);
    ASSERT_TRUE(called);
    EXPECT_EQ(called->stop, devirt::EvalStop::Import) << called->detail;
    EXPECT_EQ(called->import_slot, 4096u);
    EXPECT_FALSE(called->next);
    EXPECT_EQ(memory.read(options.state_base, 8), 256u);
    EXPECT_EQ(memory.read(9000, 8), 100u);
    EXPECT_FALSE(called->memory_trace_complete); // Callee effects remain unmodeled.
    EXPECT_NE(called->detail.find("VCRUNTIME140.dll!memset"), std::string::npos);

    constexpr auto dispatch = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %callee = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          ret i64 %callee
        })";
    for (bool restart : {false, true}) {
        auto path = initial;
        if (restart) path.begin_semantic_block();
        auto result = evaluate_ir(dispatch, path);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, devirt::EvalStop::Import);
        path.write(4096, 8, 123456);
        result = evaluate_ir(dispatch, path);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
        EXPECT_EQ(result->next, 123456u);
        path.forget(4096, 8, "caller supplied replacement");
        if (restart) path.begin_semantic_block();
        result = evaluate_ir(dispatch, path);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, devirt::EvalStop::Unknown);
        EXPECT_FALSE(result->import_slot);
    }
    auto derived = initial;
    auto result = evaluate_ir(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %callee = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          %offset = add i64 %callee, 1
          ret i64 %offset
        })", derived);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop, devirt::EvalStop::Unknown);
    EXPECT_FALSE(result->import_slot);
    // A join or partial overwrite must not resurrect loader provenance when
    // block-entry symbols are rebuilt from their byte addresses.
    auto overwritten = initial;
    overwritten.forget(4097, 1, "partial replacement");
    auto joined = initial;
    EXPECT_TRUE(joined.widen_with(overwritten));
    joined.begin_semantic_block();
    result = evaluate_ir(dispatch, joined);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop, devirt::EvalStop::Unknown);
    EXPECT_FALSE(result->import_slot);
}

// An import with a library contract (EvalOptions::model_external_calls) is a
// Win64 call: the contract's bytes change, the return address is popped,
// rax is the contract's result, the volatile registers become fresh call
// values, and the run continues at the return address. Without the option,
// or for a function with no contract, the run still stops at the import.
TEST(Devirt, ExternalCallsFollowTheirLibraryContract) {
    std::vector<std::uint8_t> iat(16, 0);
    image::ImageBuilder builder(image::Format::PE, Arch::X86_64, "external-calls");
    builder.add_segment({"iat", 4096, 16, image::Perm::Read | image::Perm::Write, iat});
    builder.add_segment({"text", 0x10000, 0x100, image::Perm::Read | image::Perm::Execute,
                         std::vector<std::uint8_t>(0x100, 0xcc)});
    builder.add_import({"VCRUNTIME140.dll", "memset", {}, 4096, {}, false});
    builder.add_import({"KERNEL32.dll", "VirtualAlloc", {}, 4104, {}, false});
    auto img = std::move(builder).build();
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    devirt::EvalOptions options;
    options.model_external_calls = true;
    options.seed_return_address = false; // the test seeds its own return address
    options.capture_semantics = options.capture_memory_effects = true;
    auto reg = [&](const char *name) { return options.state_base + layout.offset_of(*layout.registers().find(name)); };
    auto call_through = [&](std::uint64_t slot, devirt::ByteStore &memory, const devirt::EvalOptions &eval) {
        return evaluate_ir(std::format(R"(
            declare i64 @__taroo_read_64(ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {{
              %callee = call i64 @__taroo_read_64(ptr %mem, i64 {})
              ret i64 %callee
            }})", slot), memory, eval);
    };
    auto seeded = [&] {
        devirt::ByteStore memory(&img);
        memory.write(reg("rsp"), 8, 0x7000);
        memory.write(0x7000, 8, 0x10010);       // return address, in the image
        memory.write(reg("rcx"), 8, 0x8000);    // dst
        memory.write(reg("rdx"), 8, 0x1241);    // c: only its low byte counts
        memory.write(reg("r8"), 8, 16);         // n
        memory.write(reg("rbx"), 8, 77);        // callee-saved
        memory.write(0x8010, 1, 0x99);          // just past the range
        return memory;
    };

    auto memory = seeded();
    auto result = call_through(4096, memory, options);
    ASSERT_TRUE(result);
    ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch) << result->detail;
    EXPECT_EQ(result->next, 0x10010u);
    for (std::uint64_t at = 0x8000; at < 0x8010; ++at) EXPECT_EQ(memory.read(at, 1), 0x41u) << at;
    EXPECT_EQ(memory.read(0x8010, 1), 0x99u);
    EXPECT_EQ(memory.read(reg("rsp"), 8), 0x7008u);
    EXPECT_EQ(memory.read(reg("rax"), 8), 0x8000u);
    EXPECT_EQ(memory.read(reg("rbx"), 8), 77u);
    EXPECT_FALSE(memory.read(reg("rcx"), 8));
    EXPECT_EQ(memory.read(reg("df"), 1), 0u);
    // The thunk's IAT load, then the call, in order.
    ASSERT_EQ(result->memory_accesses.size(), 2u);
    EXPECT_FALSE(result->memory_accesses[0].call);
    EXPECT_EQ(result->memory_accesses[0].address, 4096u);
    ASSERT_TRUE(result->memory_accesses[1].call);
    const auto &call = *result->memory_accesses[1].call;
    EXPECT_EQ(call.function, "VCRUNTIME140.dll!memset");
    EXPECT_EQ(call.return_address, 0x10010u);
    ASSERT_EQ(call.writes.size(), 1u);
    EXPECT_EQ(call.writes[0], (std::pair<std::uint64_t, std::uint64_t>{0x8000, 16}));
    // The 16 contract bytes, and the call's register effects (rax, rsp, ...).
    std::size_t in_range = 0;
    bool wrote_rsp = false;
    for (const auto &write : result->semantic_writes) {
        in_range += write.address >= 0x8000 && write.address < 0x8010;
        wrote_rsp |= write.address == reg("rsp");
    }
    EXPECT_EQ(in_range, 16u);
    EXPECT_TRUE(wrote_rsp);

    // Without the option, or for a function no contract describes, the run
    // stops at the import and nothing is written.
    auto plain = seeded();
    devirt::EvalOptions unmodeled_options;
    unmodeled_options.seed_return_address = false;
    auto stopped = call_through(4096, plain, unmodeled_options);
    ASSERT_TRUE(stopped);
    EXPECT_EQ(stopped->stop, devirt::EvalStop::Import);
    EXPECT_EQ(plain.read(0x8000, 1), std::nullopt);
    auto unknown = seeded();
    auto unmodeled = call_through(4104, unknown, options);
    ASSERT_TRUE(unmodeled);
    EXPECT_EQ(unmodeled->stop, devirt::EvalStop::Import);

    if (!devirt::symbolic_evaluation_available()) return;
    // A clobbered register is an exact call value, not an entry input.
    const auto rcx = memory.semantic_value(reg("rcx"), 8);
    ASSERT_TRUE(rcx.exact());
    ASSERT_EQ(rcx.inputs().size(), 1u);
    EXPECT_FALSE(rcx.inputs()[0].address);
    EXPECT_EQ(rcx.inputs()[0].call, "call0.rcx");
    // A symbolic fill byte: each written byte is the low byte of the entry rdx.
    auto symbolic = seeded();
    symbolic.forget(reg("rdx"), 8, "unknown fill");
    auto filled = call_through(4096, symbolic, options);
    ASSERT_TRUE(filled);
    ASSERT_EQ(filled->stop, devirt::EvalStop::Dispatch);
    const auto byte = symbolic.semantic_value(0x8007, 1);
    ASSERT_TRUE(byte.exact());
    ASSERT_EQ(byte.inputs().size(), 1u);
    EXPECT_EQ(byte.inputs()[0].address, reg("rdx"));
    auto value = byte.evaluate({{byte.inputs()[0].id, llvm::APInt(64, 0xabcdefull)}});
    ASSERT_TRUE(value);
    EXPECT_EQ(value->getZExtValue(), 0xefu);
}

TEST(Devirt, IndexedImportBindingsKeepTheirSelectedIdentity) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    image::ImageBuilder builder(image::Format::PE, Arch::X86_64, "indexed-imports");
    builder.add_segment({"iat", 4096, 16, image::Perm::Read, {}});
    builder.add_import({"crt", "first", {}, 4096, {}, false});
    builder.add_import({"crt", "second", {}, 4104, {}, false});
    auto img = std::move(builder).build();
    for (unsigned choice : {0u, 1u}) {
        devirt::ByteStore memory(&img);
        devirt::EvalOptions options;
        options.fork_indexed_reads = true;
        options.indexed_choices = {choice};
        auto result = evaluate_ir(R"(
            declare i64 @__taroo_read_64(ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {
              %input = call i64 @__taroo_read_64(ptr %mem, i64 8192)
              %bit = and i64 %input, 8
              %slot = add i64 %bit, 4096
              %callee = call i64 @__taroo_read_64(ptr %mem, i64 %slot)
              ret i64 %callee
            })", memory, options);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, devirt::EvalStop::Import) << result->detail;
        EXPECT_EQ(result->import_slot, 4096u + choice * 8);
        EXPECT_EQ(result->indexed_choices_taken, 1u);
    }
}

TEST(Devirt, ReciprocalRemainderAddressesHaveCertifiedFiniteDomains) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (const auto &[width, multiplier, shift, divisor] :
         std::vector<std::tuple<unsigned, std::string, unsigned, unsigned>>{
             {8, "171", 1, 3}, {8, "205", 2, 5},
             {64, "12297829382473034411", 2, 6}, {64, "14757395258967641293", 2, 5}}) {
        SCOPED_TRACE(width);
        SCOPED_TRACE(divisor);
        const auto ir = std::format(R"(
            declare i{0} @__taroo_read_{0}(ptr, i64)
            declare i64 @__taroo_read_64(ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {{
              %x = call i{0} @__taroo_read_{0}(ptr %mem, i64 4096)
              %wide = zext i{0} %x to i{1}
              %product = mul i{1} %wide, {2}
              %upper = lshr i{1} %product, {0}
              %hi = trunc i{1} %upper to i{0}
              %q = lshr i{0} %hi, {3}
              %dq = mul i{0} %q, {4}
              %nx = xor i{0} %x, -1
              %sum = add i{0} %nx, %dq
              %r = xor i{0} %sum, -1
              %offset = zext i{0} %r to i128
              %small = trunc i128 %offset to i64
              %scaled = shl i64 %small, 3
              %address = add i64 %scaled, 8192
              %answer = call i64 @__taroo_read_64(ptr %mem, i64 %address)
              store i64 %answer, ptr %state
              ret i64 100
            }})", width, width * 2, multiplier, shift, divisor);
        // LLVM permits one declaration per name (the 64-bit case shares it).
        auto code = ir;
        if (width == 64) code.erase(code.find("declare i64 @__taroo_read_64(ptr, i64)"),
                                   std::string("declare i64 @__taroo_read_64(ptr, i64)").size());
        devirt::ByteStore initial;
        for (unsigned i = 0; i < divisor; ++i) initial.write(8192 + i * 8, 8, 200 + i);
        devirt::EvalOptions options;
        options.capture_semantics = options.capture_memory_effects = options.fork_indexed_reads = true;
        options.max_read_addresses = divisor;
        auto probe = initial;
        auto fork = evaluate_ir(code, probe, options);
        ASSERT_TRUE(fork) << fork.error().message;
        ASSERT_EQ(fork->stop, devirt::EvalStop::DataBranch) << fork->detail;
        ASSERT_EQ(fork->read_choices.size(), divisor);
        std::vector<std::uint64_t> seeds;
        for (unsigned i = 0; i < 256; ++i) seeds.push_back(i);
        if (width == 64) {
            for (unsigned i = 0; i < 128; ++i) seeds.push_back(~std::uint64_t{i});
            for (unsigned i = 0; i < 64; ++i) seeds.push_back(std::uint64_t{1} << i);
        }
        for (unsigned choice = 0; choice < divisor; ++choice) {
            auto path = initial;
            options.indexed_choices = {choice};
            auto result = evaluate_ir(code, path, options);
            ASSERT_TRUE(result);
            ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch) << result->detail;
            ASSERT_EQ(result->guards.size(), 1u);
            EXPECT_TRUE(result->memory_trace_complete);
            EXPECT_EQ(path.read(options.state_base, 8), 200u + choice);
            const auto &guard = result->guards.front();
            ASSERT_TRUE(guard.exact());
            ASSERT_EQ(guard.inputs().size(), 1u);
            for (auto seed : seeds) {
                auto active = guard.evaluate({{guard.inputs()[0].id, llvm::APInt(64, seed).trunc(width)}});
                ASSERT_TRUE(active);
                EXPECT_EQ(!active->isZero(), seed % divisor == choice) << seed;
            }
        }
    }
}

TEST(Devirt, ReciprocalRangesRejectNearbyAndSignedLookalikes) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (const auto &[extension, multiplier, subtractand, divisor] :
         std::vector<std::tuple<std::string, std::string, std::string, unsigned>>{
             {"zext", "12297829382473034410", "%x", 6},
             {"zext", "12297829382473034412", "%x", 6},
             {"sext", "12297829382473034411", "%x", 6},
             {"zext", "12297829382473034411", "%y", 6},
             {"zext", "12297829382473034411", "%x", 5}}) {
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.max_read_addresses = 6;
        auto result = evaluate_ir(std::format(R"(
            declare i64 @__taroo_read_64(ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {{
              %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
              %y = call i64 @__taroo_read_64(ptr %mem, i64 4104)
              %wide = {0} i64 %x to i128
              %product = mul i128 %wide, {1}
              %upper = lshr i128 %product, 64
              %hi = trunc i128 %upper to i64
              %q = lshr i64 %hi, 2
              %dq = mul i64 %q, {3}
              %r = sub i64 {2}, %dq
              %scaled = shl i64 %r, 3
              %address = add i64 %scaled, 8192
              %value = call i64 @__taroo_read_64(ptr %mem, i64 %address)
              ret i64 100
            }})", extension, multiplier, subtractand, divisor), memory, options);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, devirt::EvalStop::Unknown) << result->detail;
    }
}

TEST(Devirt, UnsignedRemainderEnumerationHonorsTheAddressBudget) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto ir = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %input = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          %r = urem i64 %input, 6
          %scaled = shl i64 %r, 3
          %address = add i64 %scaled, 8192
          %answer = call i64 @__taroo_read_64(ptr %mem, i64 %address)
          ret i64 100
        })";
    devirt::ByteStore initial;
    (void)initial.semantic_value(4096, 8);
    // These copies share one arena/cache; neither a failed smaller query nor
    // a successful larger query may change the other limit's result.
    for (unsigned limit : {5u, 6u, 5u}) {
        auto memory = initial;
        devirt::EvalOptions options;
        options.fork_indexed_reads = true;
        options.max_read_addresses = limit;
        auto result = evaluate_ir(ir, memory, options);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, limit == 6 ? devirt::EvalStop::DataBranch : devirt::EvalStop::Unknown);
        EXPECT_EQ(result->read_choices.size(), limit == 6 ? 6u : 0u);
    }
}

TEST(Devirt, TruncatedReciprocalStrideStaysCorrelatedAcrossIndexedReads) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto ir = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          %wide = zext i64 %x to i128
          %product = mul i128 %wide, 14757395258967641293
          %upper = lshr i128 %product, 64
          %hi = trunc i128 %upper to i64
          %q = lshr i64 %hi, 2
          %x32 = trunc i64 %x to i32
          %fourq = mul i64 %q, 4
          %fiveq = add i64 %fourq, %q
          %dq = trunc i64 %fiveq to i32
          %r = sub i32 %x32, %dq
          %stride = add i32 %r, 1
          %bounded = icmp ult i32 %stride, 64
          br i1 %bounded, label %body, label %bad
        body:
          %next = add i32 %stride, 1
          %masked = and i32 %next, 63
          %index = zext i32 %masked to i64
          %offset = shl i64 %index, 4
          %first = add i64 %offset, 8192
          %a = call i64 @__taroo_read_64(ptr %mem, i64 %first)
          %twice = add i32 %stride, %stride
          %secondindex = zext i32 %twice to i64
          %secondoffset = shl i64 %secondindex, 4
          %second = add i64 %secondoffset, 8192
          %b = call i64 @__taroo_read_64(ptr %mem, i64 %second)
          %sum = add i64 %a, %b
          %answer = xor i64 %x, %sum
          store i64 %answer, ptr %state
          ret i64 100
        bad:
          ret i64 -1
        })";
    devirt::ByteStore initial;
    for (unsigned i = 0; i < 64; ++i) initial.write(8192 + i * 16, 8, 100 + i);
    devirt::EvalOptions options;
    options.capture_semantics = options.capture_memory_effects = options.fork_indexed_reads = true;
    options.max_read_addresses = 5;
    auto probe = initial;
    auto fork = evaluate_ir(ir, probe, options);
    ASSERT_TRUE(fork);
    ASSERT_EQ(fork->read_choices.size(), 5u) << fork->detail;
    EXPECT_EQ(fork->branches_taken, 0u);
    std::vector<std::uint64_t> seeds;
    for (unsigned i = 0; i < 256; ++i) { seeds.push_back(i); seeds.push_back(~std::uint64_t{i}); }
    for (unsigned i = 0; i < 64; ++i) seeds.push_back(std::uint64_t{1} << i);
    auto merged = initial;
    for (unsigned choice = 0; choice < 5; ++choice) {
        auto path = initial;
        options.indexed_choices = {choice};
        auto result = evaluate_ir(ir, path, options);
        ASSERT_TRUE(result);
        ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch) << result->detail;
        EXPECT_EQ(result->indexed_choices_taken, 1u);
        EXPECT_TRUE(result->memory_trace_complete);
        ASSERT_EQ(result->guards.size(), 1u);
        auto answer = path.semantic_value(options.state_base, 8);
        const auto &guard = result->guards[0];
        ASSERT_TRUE(guard.exact() && answer.exact());
        ASSERT_EQ(guard.inputs().size(), 1u);
        for (auto seed : seeds) {
            std::map<std::uint64_t, llvm::APInt> inputs{{guard.inputs()[0].id, llvm::APInt(64, seed)}};
            auto active = guard.evaluate(inputs);
            ASSERT_TRUE(active);
            EXPECT_EQ(!active->isZero(), seed % 5 == choice);
            if (!active->isZero()) {
                auto actual = answer.evaluate(inputs);
                ASSERT_TRUE(actual);
                EXPECT_EQ(actual->getZExtValue(), seed ^ (201 + 3 * (seed % 5 + 1)));
            }
        }
        if (choice == 0) merged = path;
        if (choice == 4) EXPECT_TRUE(merged.widen_with(path));
    }
    options.indexed_choices.clear();
    auto joined = evaluate_ir(ir, merged, options);
    ASSERT_TRUE(joined);
    EXPECT_EQ(joined->stop, devirt::EvalStop::DataBranch);
    EXPECT_EQ(joined->read_choices.size(), 5u); // No sibling's stride restriction survives the join.
}

TEST(Devirt, XaddUsesTheOriginalMemoryAddressWhenItsSourceAliasesTheBase) {
    for (const auto &[encoding, bytes] : std::vector<std::pair<std::vector<std::uint8_t>, unsigned>>{
             {{0x0f, 0xc0, 0x00, 0xc3}, 1},       // xadd [rax], al; ret
             {{0x66, 0x0f, 0xc1, 0x00, 0xc3}, 2}, // xadd [rax], ax; ret
             {{0x0f, 0xc1, 0x00, 0xc3}, 4},       // xadd [rax], eax; ret
             {{0x48, 0x0f, 0xc1, 0x00, 0xc3}, 8}}) {
        SCOPED_TRACE(bytes);
        auto img = image::load_raw(encoding, Arch::X86_64, 0x1000);
        auto lifter = sem::Lifter::create(img.arch());
        ASSERT_TRUE(lifter);
        llvm::LLVMContext context;
        lift::StateLayout layout(context, arch::RegisterFile::get(img.arch()));
        constexpr std::uint64_t address = 0x123400002013;
        constexpr std::uint64_t old = 0x55;
        const auto mask = bytes == 8 ? ~0ull : (1ull << (bytes * 8)) - 1;
        devirt::ByteStore memory(&img);
        memory.write(address, bytes, old);
        devirt::ExploreOptions options;
        options.eval.registers = devirt::concrete_registers(layout, {{"rsp", 0x7000}, {"rax", address}});
        auto result = devirt::explore_paths(*lifter, img, 0x1000, memory, options);
        ASSERT_TRUE(result) << result.error().message;
        ASSERT_EQ(result->paths.size(), 1u);
        const auto &path = result->paths[0];
        EXPECT_EQ(path.result.stop, devirt::EvalStop::Returned);
        EXPECT_EQ(path.memory.read(address, bytes), (address + old) & mask);
        const auto parent = bytes == 4 ? old : (address & ~mask) | old;
        EXPECT_EQ(path.result.registers.at(*layout.registers().find("rax")), parent);
        ASSERT_EQ(path.result.writes.size(), 1u);
        EXPECT_EQ(path.result.writes[0].address, address);
    }
}

TEST(Devirt, XaddPreservesTheCorpusScaledIndexAddressAndRegisterAliasOrder) {
    auto lifter = sem::Lifter::create(Arch::X86_64);
    ASSERT_TRUE(lifter);
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    // The corpus instruction: xadd [rsp+r11*8-14a958h], r11; ret.
    auto img = image::load_raw({0x4e, 0x0f, 0xc1, 0x9c, 0xdc, 0xa8, 0x56, 0xeb, 0xff, 0xc3},
                              Arch::X86_64, 0x1000);
    constexpr std::uint64_t old = 0xffffffffbd0df6b6ull;
    constexpr std::uint64_t index = 0x2952b;
    devirt::ByteStore memory(&img);
    memory.write(0x7000, 8, old);
    devirt::ExploreOptions options;
    options.eval.seed_return_address = false;
    options.eval.registers = devirt::concrete_registers(layout, {{"rsp", 0x7000}, {"r11", index}});
    options.eval.return_address = old + index;
    auto result = devirt::explore_paths(*lifter, img, 0x1000, memory, options);
    ASSERT_TRUE(result);
    ASSERT_EQ(result->paths.size(), 1u);
    const auto &path = result->paths[0];
    EXPECT_EQ(path.result.stop, devirt::EvalStop::Returned);
    EXPECT_EQ(path.memory.read(0x7000, 8), old + index);
    EXPECT_EQ(path.result.registers.at(*layout.registers().find("r11")), old);
    ASSERT_EQ(path.result.writes.size(), 1u);
    EXPECT_EQ(path.result.writes[0].address, 0x7000u);

    // Same-register operands must still write the sum last.
    auto reg_img = image::load_raw({0x48, 0x0f, 0xc1, 0xc0, 0xc3}, Arch::X86_64, 0x1000);
    options.eval = {};
    options.eval.registers = devirt::concrete_registers(layout, {{"rsp", 0x7000}, {"rax", 21}});
    auto reg = devirt::explore_paths(*lifter, reg_img, 0x1000, devirt::ByteStore(&reg_img), options);
    ASSERT_TRUE(reg);
    ASSERT_EQ(reg->paths.size(), 1u);
    EXPECT_EQ(reg->paths[0].result.stop, devirt::EvalStop::Returned);
    EXPECT_EQ(reg->paths[0].result.registers.at(*layout.registers().find("rax")), 42u);
}

TEST(Devirt, ExplorationReplaysOnlyTheForkingHandlerFromItsEntrySnapshot) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    memory.write(4096, 8, 0);
    memory.write(12288, 8, 9);
    memory.write(12296, 8, 19);
    devirt::ExploreOptions options;
    options.eval.fork_indexed_reads = true;
    options.eval.return_address = 42;
    std::map<std::uint64_t, unsigned> calls;
    std::map<std::uint64_t, unsigned> committed;
    options.on_step = [&](auto, auto at, const auto &before, const auto &, const auto &result, const auto &after) {
        ++committed[at];
        EXPECT_NE(result.stop, devirt::EvalStop::DataBranch);
        if (at == 200) {
            EXPECT_EQ(before.read(4096, 8), 1u);
            EXPECT_EQ(after.read(4096, 8), 2u);
        }
    };
    auto handler = [&](std::uint64_t at, devirt::ByteStore &state,
                       const devirt::EvalOptions &eval) -> Result<devirt::EvalResult> {
        ++calls[at];
        if (at != 100) {
            EXPECT_FALSE(eval.seed_return_address);
            EXPECT_TRUE(eval.registers.empty());
        }
        if (at == 100) return evaluate_ir(R"(
            declare void @__taroo_write_64(ptr, i64, i64)
            define i64 @region(ptr %state, ptr %mem) {
              call void @__taroo_write_64(ptr %mem, i64 4096, i64 1)
              ret i64 200
            })", state, eval);
        if (at == 200) return evaluate_ir(R"(
            declare i64 @__taroo_read_64(ptr, i64)
            declare void @__taroo_write_64(ptr, i64, i64)
            define i64 @region(ptr %state, ptr %mem) {
              %old = call i64 @__taroo_read_64(ptr %mem, i64 4096)
              %new = add i64 %old, 1
              call void @__taroo_write_64(ptr %mem, i64 4096, i64 %new)
              %guest = call i64 @__taroo_read_64(ptr %mem, i64 8192)
              %cond = icmp eq i64 %guest, 0
              %selected = select i1 %cond, i64 123, i64 456
              call void @__taroo_write_64(ptr %mem, i64 4120, i64 %selected)
              br i1 %cond, label %yes, label %no, !taroo.pc !0
            yes:
              br label %join
            no:
              br label %join
            join:
              %arm = phi i64 [100, %yes], [200, %no]
              call void @__taroo_write_64(ptr %mem, i64 4112, i64 %arm)
              %bit = and i64 %guest, 1
              %offset = shl i64 %bit, 3
              %address = add i64 %offset, 12288
              %value = call i64 @__taroo_read_64(ptr %mem, i64 %address), !taroo.pc !1
              call void @__taroo_write_64(ptr %mem, i64 4104, i64 %value)
              ret i64 300
            }
            !0 = !{i64 2001}
            !1 = !{i64 2002}
            )", state, eval);
        EXPECT_EQ(at, 300u);
        EXPECT_TRUE(eval.branch_choices.empty());
        EXPECT_TRUE(eval.indexed_choices.empty());
        return evaluate_ir("define i64 @region(ptr %state, ptr %mem) { ret i64 42 }", state, eval);
    };
    auto result = devirt::explore_paths(handler, 100, memory, options);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_FALSE(result->truncated);
    // guest==0 also proves its low bit is zero. Only the guest!=0 arm
    // can fork on the indexed read; the formerly counted fourth leaf was
    // infeasible. All committed counter updates still start from the same
    // handler-entry snapshot above.
    EXPECT_EQ(result->forks, 2u);
    EXPECT_EQ(result->evaluations, 9u);
    EXPECT_EQ(calls[100], 1u);
    EXPECT_EQ(calls[200], 5u);
    EXPECT_EQ(calls[300], 3u);
    EXPECT_EQ(committed, (std::map<std::uint64_t, unsigned>{{100, 1}, {200, 3}, {300, 3}}));
    ASSERT_EQ(result->paths.size(), 3u);
    ASSERT_EQ(result->nodes.size(), 5u);
    const auto &root = result->nodes[0];
    EXPECT_EQ(root.handler, 200u);
    EXPECT_EQ(root.branch_address, 2001u);
    ASSERT_EQ(root.edges.size(), 2u);
    for (unsigned arm = 0; arm < 2; ++arm) {
        EXPECT_EQ(root.edges[arm].choice, arm);
        EXPECT_FALSE(root.edges[arm].read_address);
        const auto &fork = result->nodes[root.edges[arm].target];
        if (arm) {
            ASSERT_TRUE(fork.path);
            EXPECT_TRUE(fork.edges.empty());
            const auto &path = result->paths[*fork.path];
            EXPECT_EQ(path.node, root.edges[arm].target);
            EXPECT_TRUE(path.branch_choices[0]);
            EXPECT_TRUE(path.indexed_choices.empty());
            EXPECT_EQ(path.memory.read(4104, 8), 9u);
            continue;
        }
        EXPECT_EQ(fork.branch_address, 2002u);
        ASSERT_EQ(fork.edges.size(), 2u);
        for (unsigned index = 0; index < 2; ++index) {
            EXPECT_EQ(fork.edges[index].read_address, 12288u + 8u * index);
            const auto &leaf = result->nodes[fork.edges[index].target];
            ASSERT_TRUE(leaf.path);
            EXPECT_TRUE(leaf.edges.empty());
            EXPECT_EQ(result->paths[*leaf.path].node, fork.edges[index].target);
            EXPECT_EQ(result->paths[*leaf.path].branch_choices[0], arm != 0);
            EXPECT_EQ(result->paths[*leaf.path].indexed_choices[0], index);
        }
    }
    auto json = llvm::json::parse(devirt::exploration_json(*result));
    ASSERT_TRUE(static_cast<bool>(json)) << llvm::toString(json.takeError());
    ASSERT_TRUE(json->getAsObject());
    EXPECT_EQ(json->getAsObject()->getString("schema"), "taroo.exploration.v1");
    EXPECT_EQ(json->getAsObject()->getArray("nodes")->size(), 5u);
    EXPECT_EQ(json->getAsObject()->getArray("paths")->size(), 3u);
    EXPECT_NE(devirt::exploration_dot(*result).find("n0 -> n1 [label=\"false\"]"), std::string::npos);
    for (const auto &path : result->paths) {
        EXPECT_EQ(path.handlers, 3u);
        EXPECT_EQ(path.result.stop, devirt::EvalStop::Returned);
        EXPECT_EQ(path.memory.read(4096, 8), 2u);
        ASSERT_EQ(path.branch_choices.size(), 1u);
        EXPECT_EQ(path.memory.read(4112, 8), path.branch_choices[0] ? 100u : 200u);
        if (path.branch_choices[0]) {
            EXPECT_TRUE(path.indexed_choices.empty());
            EXPECT_EQ(path.memory.read(4104, 8), 9u);
        } else {
            ASSERT_EQ(path.indexed_choices.size(), 1u);
            EXPECT_EQ(path.memory.read(4104, 8), path.indexed_choices[0] ? 19u : 9u);
        }
    }
    EXPECT_EQ(memory.read(4096, 8), 0u);
}

TEST(Devirt, ExplorationReportsEveryLeafWhenItsBudgetsRunOut) {
    auto fork = [](std::uint64_t, devirt::ByteStore &, const devirt::EvalOptions &eval)
        -> Result<devirt::EvalResult> {
        devirt::EvalResult result;
        result.stop = devirt::EvalStop::DataBranch;
        result.branches_taken = static_cast<std::uint32_t>(eval.branch_choices.size());
        return result;
    };
    devirt::ExploreOptions options;
    options.max_paths = 3;
    auto paths = devirt::explore_paths(fork, 100, devirt::ByteStore{}, options);
    ASSERT_TRUE(paths);
    EXPECT_TRUE(paths->truncated);
    EXPECT_EQ(paths->forks, 2u);
    EXPECT_EQ(paths->evaluations, 5u);
    ASSERT_EQ(paths->paths.size(), 3u);
    EXPECT_EQ(paths->nodes.size(), 5u);
    for (std::size_t i = 0; i < paths->paths.size(); ++i) {
        const auto &node = paths->nodes[paths->paths[i].node];
        EXPECT_EQ(node.stop, devirt::EvalStop::Budget);
        EXPECT_EQ(node.path, i);
        EXPECT_TRUE(node.edges.empty());
    }
    for (const auto &path : paths->paths)
        EXPECT_EQ(path.result.stop, devirt::EvalStop::Budget);
    options.max_paths = 64;
    options.max_evaluations = 2;
    auto evaluations = devirt::explore_paths(fork, 100, devirt::ByteStore{}, options);
    ASSERT_TRUE(evaluations);
    EXPECT_EQ(evaluations->evaluations, 2u);
    EXPECT_EQ(evaluations->paths.size(), 3u);
    for (const auto &path : evaluations->paths) {
        EXPECT_EQ(path.result.stop, devirt::EvalStop::Budget);
        EXPECT_EQ(path.handlers, 0u); // no handler completed
        EXPECT_EQ(path.address, 100u);
    }
    options.max_paths = 0;
    EXPECT_FALSE(devirt::explore_paths(fork, 100, devirt::ByteStore{}, options));
}

TEST(Devirt, ExplorationDoesNotMergeRepeatedHandlerAddressesOrLoseErrors) {
    devirt::ExploreOptions options;
    options.max_handlers_per_path = 3;
    auto loop = [](std::uint64_t at, devirt::ByteStore &memory, const devirt::EvalOptions &)
        -> Result<devirt::EvalResult> {
        memory.write(4096, 8, memory.read(4096, 8).value_or(0) + 1);
        devirt::EvalResult result;
        result.stop = devirt::EvalStop::Dispatch;
        result.next = at;
        return result;
    };
    auto result = devirt::explore_paths(loop, 100, devirt::ByteStore{}, options);
    ASSERT_TRUE(result);
    ASSERT_EQ(result->paths.size(), 1u);
    EXPECT_EQ(result->evaluations, 3u);
    EXPECT_EQ(result->paths[0].memory.read(4096, 8), 3u);
    EXPECT_EQ(result->paths[0].result.stop, devirt::EvalStop::Budget);
    auto error = devirt::explore_paths([](std::uint64_t, devirt::ByteStore &,
                                         const devirt::EvalOptions &) -> Result<devirt::EvalResult> {
        return make_error(ErrorCode::Unsupported, "test unsupported handler");
    }, 100, devirt::ByteStore{}, options);
    ASSERT_TRUE(error);
    ASSERT_EQ(error->paths.size(), 1u);
    EXPECT_EQ(error->paths[0].result.stop, devirt::EvalStop::Unsupported);
    EXPECT_EQ(error->paths[0].result.detail, "test unsupported handler");
}

TEST(Devirt, ExplorationCachesLiftedHandlersAcrossNativeBranchReplays) {
    auto img = load_fixture("vmflow-x64.dll");
    auto lifter = sem::Lifter::create(img.arch());
    ASSERT_TRUE(lifter);
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(img.arch()));
    devirt::ExploreOptions options;
    options.eval.registers = devirt::concrete_registers(layout, {{"rsp", 0x7ffe0000}});
    auto result = devirt::explore_paths(*lifter, img, address_of(img, "vmflow_branch"),
                                      devirt::ByteStore(&img), options);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->cached_handlers, 1u);
    EXPECT_EQ(result->evaluations, 3u);
    ASSERT_EQ(result->paths.size(), 2u);
    const auto rax = *layout.registers().find("rax");
    std::set<std::uint64_t> values;
    for (const auto &path : result->paths) {
        EXPECT_EQ(path.result.stop, devirt::EvalStop::Returned);
        EXPECT_EQ(path.handlers, 1u);
        values.insert(path.result.registers.at(rax));
    }
    EXPECT_EQ(values, (std::set<std::uint64_t>{7, 9}));
}

TEST(Devirt, NativeHandlerCacheKeepsIndependentInputsAndMemoryOutOfItsCode) {
    // mov rax,[rcx]; add rax,rdx; mov [rcx],rax; ret
    auto img = image::load_raw({0x48, 0x8b, 0x01, 0x48, 0x01, 0xd0,
                               0x48, 0x89, 0x01, 0xc3}, Arch::X86_64, 0x1000);
    auto lifter = sem::Lifter::create(img.arch());
    ASSERT_TRUE(lifter);
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(img.arch()));
    devirt::NativeHandlerCache cache(*lifter, img, {}, 1);
    for (auto seed : {21u, 77u}) {
        devirt::ByteStore memory(&img);
        memory.write(0x2000, 8, seed);
        devirt::EvalOptions options;
        options.registers = devirt::concrete_registers(layout,
            {{"rsp", 0x7000}, {"rcx", 0x2000}, {"rdx", seed + 1}});
        auto result = cache.evaluate(0x1000, memory, options);
        ASSERT_TRUE(result) << result.error().message;
        EXPECT_EQ(result->stop, devirt::EvalStop::Returned);
        EXPECT_EQ(result->registers.at(*layout.registers().find("rax")), 2 * seed + 1);
        EXPECT_EQ(memory.read(0x2000, 8), 2 * seed + 1);
        EXPECT_EQ(cache.size(), 1u);
    }
}

TEST(Devirt, ExplorationReportsItsNativeHandlerCacheLimit) {
    auto img = load_fixture("vmflow-x64.dll");
    auto lifter = sem::Lifter::create(img.arch());
    ASSERT_TRUE(lifter);
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(img.arch()));
    devirt::ExploreOptions options;
    options.max_cached_handlers = 1;
    options.eval.registers = devirt::concrete_registers(layout,
        {{"rsp", 0x7ffe0000}, {"rcx", 0x2000}, {"rax", 0}});
    devirt::ByteStore memory(&img);
    const auto target = address_of(img, "vmflow_plain");
    memory.write(0x2010, 8, target);
    auto result = devirt::explore_paths(*lifter, img, address_of(img, "vmflow_entry"),
                                      memory, options);
    ASSERT_TRUE(result);
    ASSERT_EQ(result->paths.size(), 1u);
    EXPECT_TRUE(result->truncated);
    EXPECT_EQ(result->cached_handlers, 1u);
    EXPECT_EQ(result->paths[0].address, target);
    EXPECT_EQ(result->paths[0].handlers, 1u);
    EXPECT_EQ(result->paths[0].result.stop, devirt::EvalStop::Budget);
    EXPECT_EQ(result->paths[0].result.detail, "handler cache budget exhausted");
}

TEST(Devirt, DispatchDependenciesFollowOpcodeAndTableThroughMemoryButExcludeUnrelatedLoads) {
    std::vector<std::uint8_t> data(256, 0);
    data[0] = 1;
    data[0x88] = 42;
    auto img = image::load_raw(data, Arch::X86_64, 0x1000);
    devirt::ByteStore memory(&img);
    devirt::EvalOptions options;
    options.trace_dispatch_dependencies = true;
    auto result = evaluate_ir(R"(
        declare i8 @__taroo_read_8(ptr, i64)
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %unrelated = call i64 @__taroo_read_64(ptr %mem, i64 4144)
          %opcode = call i8 @__taroo_read_8(ptr %mem, i64 4096)
          %index = zext i8 %opcode to i64
          %offset = mul i64 %index, 8
          %address = add i64 %offset, 4224
          %target = call i64 @__taroo_read_64(ptr %mem, i64 %address)
          call void @__taroo_write_64(ptr %mem, i64 8192, i64 %unrelated)
          call void @__taroo_write_64(ptr %mem, i64 8192, i64 %target)
          %reload = call i64 @__taroo_read_64(ptr %mem, i64 8192)
          ret i64 %reload
        })", memory, options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->next, 42u);
    ASSERT_EQ(result->dispatch_sources.size(), 2u);
    EXPECT_EQ(result->dispatch_sources[0].address, 4096u);
    EXPECT_EQ(result->dispatch_sources[1].address, 4232u);
    EXPECT_EQ(result->dispatch_sources[1].address_image_reads,
        (std::vector<std::pair<std::uint64_t, unsigned>>{{4096, 1}}));
}

TEST(Devirt, BytecodeDispatchRequiresTableAndAddressDependencyEvidence) {
    auto image = image::load_raw(std::vector<std::uint8_t>(1024), Arch::X86_64, 0x1000);
    devirt::EvalResult result;
    result.stop = devirt::EvalStop::Dispatch;
    result.next = 0x1100;
    result.registers[0] = 0x1080;
    result.reads = {{0x1000, 1}, {0x1084, 4}, {0x1001, 1}};
    result.dispatch_sources.push_back({0x1084, 4, 0x80, {}, false, true, {{0x1000, 1}}});
    auto dispatch = devirt::identify_bytecode_dispatch(result, image);
    ASSERT_TRUE(dispatch);
    EXPECT_EQ(dispatch->bytecode, 0x1000u); // ignores the unrelated later image read
    EXPECT_EQ(dispatch->table, 0x1080u);
    EXPECT_EQ(dispatch->opcode, 1u);
    result.dispatch_sources[0].address_image_reads.clear();
    EXPECT_FALSE(devirt::identify_bytecode_dispatch(result, image));
    result.dispatch_sources[0].address_image_reads = {{0x1000, 1}};
    result.registers.clear();
    EXPECT_FALSE(devirt::identify_bytecode_dispatch(result, image));
}

TEST(Devirt, GuestCfgJoinsBytecodeLocationsAndKeepsSharedHandlersSeparate) {
    devirt::ExploreResult exploration;
    exploration.entry = 100;
    exploration.nodes.resize(3);
    exploration.nodes[0].edges = {{1, 0, {}}, {2, 1, {}}};
    exploration.paths.resize(2);
    for (std::size_t i = 0; i < 2; ++i) {
        exploration.paths[i].result.stop = devirt::EvalStop::Returned;
        exploration.paths[i].node = i + 1;
        exploration.paths[i].handlers = 4;
        exploration.nodes[i + 1].path = i;
    }
    auto dispatch = [](std::uint64_t pc, std::uint64_t handler) { return devirt::BytecodeDispatch{pc, 0x5000, handler, 7}; };
    using S = devirt::EvalStop;
    std::vector<devirt::GuestObservation> observations{
        {0, 100, S::Dispatch, 200, dispatch(0x1000, 200)},
        {1, 200, S::Dispatch, 300, dispatch(0x1001, 300)},
        {1, 300, S::Dispatch, 400, dispatch(0x1003, 400)},
        {1, 400, S::Returned, {}, {}},
        {2, 200, S::Dispatch, 300, dispatch(0x1002, 300)},
        {2, 300, S::Dispatch, 400, dispatch(0x1003, 400)},
        {2, 400, S::Returned, {}, {}}};
    auto cfg = devirt::recover_guest_cfg(exploration, observations);
    ASSERT_TRUE(cfg) << cfg.error().message;
    EXPECT_TRUE(cfg->exploration_complete);
    EXPECT_EQ(cfg->instructions.size(), 5u);
    EXPECT_EQ(cfg->blocks.size(), 4u);
    EXPECT_EQ(cfg->blocks[cfg->entry_block].successors.size(), 2u);
    EXPECT_EQ(std::ranges::count_if(cfg->instructions, [](const auto &i) { return i.returned; }), 1);
    EXPECT_EQ(std::ranges::count_if(cfg->instructions, [](const auto &i) { return i.handler == 300; }), 2);
    auto json = llvm::json::parse(devirt::guest_cfg_json(*cfg));
    ASSERT_TRUE(static_cast<bool>(json)) << llvm::toString(json.takeError());
    EXPECT_EQ(json->getAsObject()->getArray("blocks")->size(), 4u);
    EXPECT_NE(devirt::guest_cfg_dot(*cfg).find("bytecode 0x1003"), std::string::npos);
    exploration.paths.push_back(exploration.paths.front());
    EXPECT_FALSE(devirt::recover_guest_cfg(exploration, observations));
    exploration.paths.pop_back();
    observations.back().handler = 999;
    EXPECT_FALSE(devirt::recover_guest_cfg(exploration, observations));
}

TEST(Devirt, GuestCfgRetainsAnObservedBackEdgeWithoutHidingBudgetExhaustion) {
    devirt::ExploreResult exploration;
    exploration.entry = 100;
    exploration.nodes.resize(1);
    exploration.paths.resize(1);
    exploration.nodes[0].path = 0;
    exploration.truncated = true;
    auto dispatch = devirt::BytecodeDispatch{0x1000, 0x5000, 200, 7};
    std::vector<devirt::GuestObservation> observations{
        {0, 100, devirt::EvalStop::Dispatch, 200, dispatch},
        {0, 200, devirt::EvalStop::Dispatch, 200, dispatch},
        {0, 200, devirt::EvalStop::Dispatch, 200, dispatch}};
    auto cfg = devirt::recover_guest_cfg(exploration, observations);
    ASSERT_TRUE(cfg);
    EXPECT_FALSE(cfg->exploration_complete);
    ASSERT_EQ(cfg->instructions.size(), 2u);
    ASSERT_EQ(cfg->instructions[1].edges.size(), 1u);
    EXPECT_EQ(cfg->instructions[1].edges[0].target, 1u);
    ASSERT_EQ(cfg->blocks.size(), 2u);
    EXPECT_EQ(cfg->blocks[1].successors, (std::vector<std::size_t>{1}));
}

TEST(Devirt, ResolvesLazyRegisterExpressionsAtTheFunctionReturn) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    options.return_address = 7;
    auto result = evaluate_ir(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %input = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          %zero = xor i64 %input, %input
          %answer = add i64 %zero, 42
          store i64 %answer, ptr %state
          ret i64 7
        })", memory, options);
    ASSERT_TRUE(result);
    ASSERT_EQ(result->stop, devirt::EvalStop::Returned);
    EXPECT_EQ(result->registers.at(0), 42u);
}

TEST(Devirt, CapturesNativePredicatesAndExecutableOutputExpressions) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    const auto ir = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          %condition = icmp ult i64 %x, 10
          br i1 %condition, label %small, label %large
        small:
          %times = mul i64 %x, 3
          %answer = add i64 %times, 7
          call void @__taroo_write_64(ptr %mem, i64 8192, i64 %answer)
          ret i64 100
        large:
          call void @__taroo_write_64(ptr %mem, i64 8192, i64 %x)
          ret i64 200
        })";
    devirt::EvalOptions options;
    options.capture_semantics = true;
    devirt::ByteStore memory;
    auto fork = evaluate_ir(ir, memory, options);
    ASSERT_TRUE(fork);
    EXPECT_EQ(fork->stop, devirt::EvalStop::DataBranch);
    EXPECT_EQ(fork->fork_expression.width(), 1u);
    EXPECT_TRUE(fork->fork_expression.exact());
    for (bool arm : {false, true}) {
        options.branch_choices = {arm};
        auto path = memory;
        auto result = evaluate_ir(ir, path, options);
        ASSERT_TRUE(result);
        ASSERT_EQ(result->guards.size(), 1u);
        ASSERT_EQ(result->semantic_writes.size(), 1u);
        auto output = path.semantic_value(8192, 8);
        EXPECT_TRUE(output.exact());
        auto json = llvm::json::parse(output.json());
        ASSERT_TRUE(static_cast<bool>(json));
        EXPECT_TRUE(json->getAsObject()->getBoolean("exact").value_or(false));
        for (auto seed : {0ull, 9ull, 10ull, 0xffffffffffffffffull}) {
            auto bind = [&](const auto &expression) {
                std::map<std::uint64_t, llvm::APInt> inputs;
                for (const auto &input : expression.inputs()) {
                    EXPECT_EQ(input.address, 4096u);
                    inputs.emplace(input.id, llvm::APInt(input.width, seed));
                }
                return expression.evaluate(inputs);
            };
            auto guard = bind(result->guards.front());
            ASSERT_TRUE(guard);
            EXPECT_EQ(guard->getZExtValue(), static_cast<unsigned>((seed < 10) == arm));
            auto actual = bind(output);
            ASSERT_TRUE(actual);
            EXPECT_EQ(actual->getZExtValue(), arm ? seed * 3 + 7 : seed);
        }
    }
}

TEST(Devirt, IndexedPredicateSurvivesAddressSpecialization) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    memory.write(8192, 8, 100);
    memory.write(8200, 8, 200);
    devirt::EvalOptions options;
    options.capture_semantics = true;
    options.capture_memory_effects = true;
    options.fork_indexed_reads = true;
    const auto ir = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          %bit = and i64 %x, 1
          %offset = shl i64 %bit, 3
          %address = add i64 %offset, 8192
          %target = call i64 @__taroo_read_64(ptr %mem, i64 %address)
          ret i64 %target
        })";
    auto fork = evaluate_ir(ir, memory, options);
    ASSERT_TRUE(fork);
    ASSERT_EQ(fork->read_choices.size(), 2u);
    EXPECT_EQ(fork->fork_expression.width(), 64u);
    for (unsigned arm : {0u, 1u}) {
        options.indexed_choices = {arm};
        auto path = memory;
        auto result = evaluate_ir(ir, path, options);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->next, arm ? 200u : 100u);
        ASSERT_TRUE(result->memory_trace_complete);
        ASSERT_EQ(result->memory_accesses.size(), 2u);
        EXPECT_EQ(result->memory_accesses[0].address, 4096u);
        EXPECT_EQ(result->memory_accesses[1].address, arm ? 8200u : 8192u);
        EXPECT_FALSE(result->memory_accesses[1].write);
        ASSERT_EQ(result->guards.size(), 1u);
        auto guard = result->guards.front();
        EXPECT_TRUE(guard.exact());
        ASSERT_EQ(guard.inputs().size(), 1u);
        for (unsigned seed = 0; seed < 8; ++seed) {
            auto actual = guard.evaluate({{guard.inputs().front().id, llvm::APInt(64, seed)}});
            ASSERT_TRUE(actual);
            EXPECT_EQ(actual->getZExtValue(), static_cast<unsigned>((seed & 1) == arm));
        }
    }
}

TEST(Devirt, IndexedAddressConstraintsRetainCorrelatedReadsAndUnconstrainedBits) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (const auto operation : {"add i64 %offset, 8192", "sub i64 8192, %offset",
                                  "xor i64 %offset, 8192", "or i64 %offset, 8192"}) {
        devirt::ByteStore initial;
        (void)initial.semantic_value(4096, 8); // Shared immutable arena across siblings.
        for (unsigned i = 0; i < 64; ++i) initial.write(7936 + i * 8, 8, 100 + i);
        devirt::EvalOptions options;
        options.capture_semantics = options.capture_memory_effects = options.fork_indexed_reads = true;
        options.max_read_addresses = 32;
        auto ir = std::format(R"(
            declare i64 @__taroo_read_64(ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {{
              %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
              %index = and i64 %x, 31
              %offset = mul i64 %index, 8
              %first = {0}
              %a = call i64 @__taroo_read_64(ptr %mem, i64 %first)
              %plus = add i64 %x, 5
              %otherindex = and i64 %plus, 31
              %otheroffset = shl i64 %otherindex, 3
              %second = add i64 %otheroffset, 8192
              %b = call i64 @__taroo_read_64(ptr %mem, i64 %second)
              %sum = add i64 %a, %b
              %answer = xor i64 %x, %sum
              store i64 %answer, ptr %state
              ret i64 100
            }})", operation);
        auto probe = initial;
        auto fork = evaluate_ir(ir, probe, options);
        ASSERT_TRUE(fork);
        ASSERT_EQ(fork->read_choices.size(), 32u);
        auto merged = initial;
        for (unsigned choice = 0; choice < 32; ++choice) {
            auto path = initial;
            options.indexed_choices = {choice};
            auto result = evaluate_ir(ir, path, options);
            ASSERT_TRUE(result) << result.error().message;
            EXPECT_EQ(result->next, 100u) << result->detail << '\n' << fork->fork_expression.json();
            EXPECT_EQ(result->indexed_choices_taken, 1u);
            EXPECT_TRUE(result->memory_trace_complete);
            ASSERT_EQ(result->guards.size(), 1u);
            ASSERT_EQ(result->memory_accesses.size(), 3u);
            const auto guard = result->guards.front(), answer = path.semantic_value(options.state_base, 8);
            ASSERT_TRUE(guard.exact() && answer.exact());
            ASSERT_EQ(guard.inputs().size(), 1u);
            for (unsigned low = 0; low < 128; ++low) {
                const std::uint64_t x = 0x9876543210000000ull | low;
                const auto address = std::string_view(operation).starts_with("sub") ? 8192 - (x & 31) * 8 : 8192 + (x & 31) * 8;
                const std::map<std::uint64_t, llvm::APInt> inputs{{guard.inputs()[0].id, llvm::APInt(64, x)}};
                auto active = guard.evaluate(inputs);
                ASSERT_TRUE(active);
                EXPECT_EQ(!active->isZero(), address == fork->read_choices[choice]);
                if (!active->isZero()) {
                    auto actual = answer.evaluate(inputs);
                    ASSERT_TRUE(actual);
                    const auto expected = x ^ ((100 + (address - 7936) / 8) + (132 + ((x + 5) & 31)));
                    EXPECT_EQ(actual->getZExtValue(), expected);
                }
            }
            if (choice == 0) merged = path;
            if (choice == 31) EXPECT_TRUE(merged.widen_with(path));
        }
        options.indexed_choices.clear();
        auto joined = evaluate_ir(ir, merged, options);
        ASSERT_TRUE(joined);
        EXPECT_EQ(joined->stop, devirt::EvalStop::DataBranch);
        EXPECT_GT(joined->read_choices.size(), 1u); // Never inherit one sibling's mask.
    }
}

TEST(Devirt, SemanticExpressionsKeepTheirArenaAndEnforceInputFacts) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::SemanticExpression expression;
    {
        devirt::ByteStore memory;
        llvm::KnownBits known(8);
        known.Zero = llvm::APInt(8, 0xfe);
        memory.write_bits(4096, known);
        expression = memory.semantic_value(4096, 1);
    }
    ASSERT_EQ(expression.inputs().size(), 1u);
    const auto id = expression.inputs().front().id;
    EXPECT_TRUE(expression.evaluate({{id, llvm::APInt(8, 1)}}));
    EXPECT_FALSE(expression.evaluate({{id, llvm::APInt(8, 2)}}));
    EXPECT_FALSE(expression.evaluate({}));
}

TEST(Devirt, MemoryTraceRejectsUnmodeledOrderingAndDirectMemory) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (const auto &operation : {
            "fence seq_cst",
            "%unused = atomicrmw add ptr %state, i64 1 seq_cst",
            "%unused = load volatile i64, ptr %state",
            "%unused = load atomic i64, ptr %state acquire, align 8",
            "%unused = load i64, ptr inttoptr (i64 4096 to ptr)"}) {
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        options.capture_memory_effects = true;
        auto result = evaluate_ir(std::string("define i64 @region(ptr %state, ptr %mem) {\n") + operation + "\nret i64 100\n}", memory, options);
        ASSERT_TRUE(result);
        EXPECT_FALSE(result->memory_trace_complete) << operation;
    }
}

TEST(Devirt, JoinedIndexedValueIsNotAnOrderedMemoryTrace) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    memory.write(8192, 8, 100);
    memory.write(8200, 8, 100);
    devirt::EvalOptions options;
    options.capture_semantics = true;
    options.capture_memory_effects = true;
    auto result = evaluate_ir(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          %bit = and i64 %x, 1
          %offset = shl i64 %bit, 3
          %address = add i64 %offset, 8192
          %target = call i64 @__taroo_read_64(ptr %mem, i64 %address)
          ret i64 %target
        })", memory, options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->next, 100u);
    EXPECT_FALSE(result->memory_trace_complete);
    ASSERT_EQ(result->memory_accesses.size(), 1u);
    EXPECT_EQ(result->memory_accesses.front().address, 4096u);
}

TEST(Devirt, SymbolicFunnelShiftsPreserveVariableCountsAndBothOperands) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (unsigned width : {8u, 16u, 24u, 32u, 64u}) for (bool left : {false, true})
        for (bool rotate : {false, true}) {
        SCOPED_TRACE(std::format("width={} left={} rotate={}", width, left, rotate));
        const auto op = left ? "fshl" : "fshr";
        auto narrow = [&](std::string_view name) {
            return width == 64 ? std::format("%{0} = add i64 %{0}64, 0\n", name)
                : std::format("%{0} = trunc i64 %{0}64 to i{1}\n", name, width);
        };
        const auto ir = std::format(R"(
            declare i64 @__taroo_read_64(ptr, i64)
            declare i{0} @llvm.{1}.i{0}(i{0}, i{0}, i{0})
            define i64 @region(ptr %state, ptr %mem) {{
              %x64 = call i64 @__taroo_read_64(ptr %mem, i64 4096)
              %y64 = call i64 @__taroo_read_64(ptr %mem, i64 4104)
              %c64 = call i64 @__taroo_read_64(ptr %mem, i64 4112)
              {2}{3}{4}
              %v = call i{0} @llvm.{1}.i{0}(i{0} %x, i{0} %{5}, i{0} %c)
              store i{0} %v, ptr %state
              ret i64 100
            }})", width, op, narrow("x"), narrow("y"), narrow("c"), rotate ? "x" : "y");
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_ir(ir, memory, options);
        ASSERT_TRUE(result) << result.error().message;
        auto value = memory.semantic_value(options.state_base, width / 8);
        ASSERT_TRUE(value.exact());
        const auto normalized = value.normalized();
        ASSERT_TRUE(normalized.exact());
        for (auto seed : {0ull, 1ull, 0x81f00dbea562390cull, ~0ull})
            for (auto count : {std::uint64_t{0}, std::uint64_t{1}, std::uint64_t(width - 1), std::uint64_t(width),
                               std::uint64_t(width + 1), std::uint64_t{255}, ~std::uint64_t{0}}) {
            const auto other = seed ^ 0xa596deadcafebeefull;
            std::map<std::uint64_t, llvm::APInt> inputs;
            for (auto input : value.inputs()) {
                ASSERT_TRUE(input.address);
                const auto v = *input.address == 4096 ? seed : *input.address == 4104 ? other : count;
                inputs.emplace(input.id, llvm::APInt(input.width, v));
            }
            auto actual = value.evaluate(inputs);
            ASSERT_TRUE(actual) << actual.error().message;
            const auto a = llvm::APInt(64, seed).trunc(width);
            const auto b = llvm::APInt(64, rotate ? seed : other).trunc(width);
            const auto by = llvm::APInt(64, count).trunc(width).urem(width);
            auto wide = a.zext(width * 2).shl(width) | b.zext(width * 2);
            const auto expected = (left ? wide.shl(by).lshr(width) : wide.lshr(by)).trunc(width);
            EXPECT_EQ(*actual, expected) << "seed=" << seed << " count=" << count;
            auto normalized_actual = normalized.evaluate(inputs);
            ASSERT_TRUE(normalized_actual);
            EXPECT_EQ(*normalized_actual, expected) << "normalized seed=" << seed << " count=" << count;
        }
    }
}

TEST(Devirt, FrozenUnsignedDivisionKeepsKnownBoundsAndExactValues) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (auto op : {"udiv", "urem"}) {
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_ir(std::format(R"(
            declare i64 @__taroo_read_64(ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {{
              %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
              %wide = zext i64 %x to i128
              %frozen = freeze i128 %wide
              %divisor = freeze i128 7
              %q = {0} i128 %frozen, %divisor
              %overflow = icmp ugt i128 %q, 18446744073709551615
              br i1 %overflow, label %fault, label %done
            fault:
              ret i64 999
            done:
              %answer = trunc i128 %q to i64
              store i64 %answer, ptr %state
              ret i64 100
            }})", op), memory, options);
        ASSERT_TRUE(result) << result.error().message;
        EXPECT_EQ(result->next, 100u); // No spurious quotient-overflow path.
        auto value = memory.semantic_value(options.state_base, 8);
        ASSERT_TRUE(value.exact());
        ASSERT_EQ(value.inputs().size(), 1u);
        for (auto seed : {0ull, 1ull, 6ull, 7ull, 8ull, 0x8000000000000000ull, ~0ull}) {
            auto actual = value.evaluate({{value.inputs().front().id, llvm::APInt(64, seed)}});
            ASSERT_TRUE(actual);
            EXPECT_EQ(actual->getZExtValue(), std::string_view(op) == "udiv" ? seed / 7 : seed % 7);
        }
    }
}

TEST(Devirt, UnprovedDivisorsAndFrozenPoisonRemainOpaque) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (auto operation : {"%v = udiv i64 %x, %y", "%v = urem i64 %x, %y", "%v = freeze i64 poison"}) {
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = true;
        auto result = evaluate_ir(std::format(R"(
            declare i64 @__taroo_read_64(ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {{
              %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
              %y = call i64 @__taroo_read_64(ptr %mem, i64 4104)
              {0}
              store i64 %v, ptr %state
              ret i64 100
            }})", operation), memory, options);
        ASSERT_TRUE(result);
        EXPECT_FALSE(memory.semantic_value(options.state_base, 8).exact());
    }
}

TEST(Devirt, WideRuntimeTransfersPreserveBytesAndOrderedEffects) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (unsigned width : {128u, 256u, 512u}) {
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = options.capture_memory_effects = true;
        // Numerically colliding guest/local addresses must remain independent.
        const auto collision = 0xdead00000000ull - width / 8 - 16;
        memory.write(collision, 8, 123);
        auto result = evaluate_ir(std::format(R"(
            declare void @__taroo_read(ptr, i64, ptr, i64)
            declare void @__taroo_write(ptr, i64, ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {{
              %buffer = alloca i{0}
              call void @__taroo_read(ptr %mem, i64 4096, ptr %buffer, i64 {1})
              %v = load i{0}, ptr %buffer
              %inverted = xor i{0} %v, -1
              store i{0} %inverted, ptr %buffer
              %overlap = getelementptr i8, ptr %buffer, i64 7
              store i16 4660, ptr %overlap, align 1
              call void @__taroo_write(ptr %mem, i64 8192, ptr %buffer, i64 {1})
              ret i64 100
            }})", width, width / 8), memory, options);
        ASSERT_TRUE(result) << result.error().message;
        EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch) << result->detail;
        EXPECT_TRUE(result->memory_trace_complete);
        ASSERT_EQ(result->memory_accesses.size(), 2u);
        EXPECT_FALSE(result->memory_accesses[0].write);
        EXPECT_TRUE(result->memory_accesses[1].write);
        EXPECT_EQ(result->memory_accesses[0].bytes, width / 8);
        ASSERT_EQ(result->semantic_writes.size(), 1u);
        EXPECT_EQ(result->semantic_writes[0].address, 8192u);
        EXPECT_EQ(memory.read(collision, 8), 123u);
        auto value = memory.semantic_value(8192, width / 8);
        ASSERT_TRUE(value.exact());
        ASSERT_EQ(value.inputs().size(), 1u);
        EXPECT_EQ(value.inputs()[0].address, 4096u);
        auto input = llvm::APInt::getBitsSet(width, 3, width - 5);
        auto expected = ~input;
        expected.insertBits(llvm::APInt(16, 4660), 56);
        auto actual = value.evaluate({{value.inputs()[0].id, input}});
        ASSERT_TRUE(actual);
        EXPECT_EQ(*actual, expected);
    }
}

TEST(Devirt, WideRuntimeTransfersRetainDispatchOriginsAndConcreteHighBits) {
    std::vector<std::uint8_t> data(256, 0);
    data[8] = 42;
    auto image = image::load_raw(data, Arch::X86_64, 4096);
    devirt::ByteStore memory(&image);
    devirt::EvalOptions options;
    options.trace_dispatch_dependencies = true;
    auto result = evaluate_ir(R"(
        declare void @__taroo_read(ptr, i64, ptr, i64)
        declare void @__taroo_write(ptr, i64, ptr, i64)
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %buffer = alloca i128
          call void @__taroo_read(ptr %mem, i64 4096, ptr %buffer, i64 16)
          %v = load i128, ptr %buffer
          store i128 %v, ptr %state
          %statewide = load i128, ptr %state
          %shifted = lshr i128 %statewide, 64
          store i128 %shifted, ptr %buffer
          call void @__taroo_write(ptr %mem, i64 8192, ptr %buffer, i64 16)
          %target = call i64 @__taroo_read_64(ptr %mem, i64 8192)
          ret i64 %target
        })", memory, options);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->next, 42u);
    EXPECT_EQ(memory.read(8192, 8), 42u);
    EXPECT_EQ(memory.read(8200, 8), 0u);
    ASSERT_EQ(result->dispatch_sources.size(), 1u);
    EXPECT_EQ(result->dispatch_sources[0].address, 4096u);
    EXPECT_EQ(result->dispatch_sources[0].bytes, 16u);
    EXPECT_TRUE(result->dispatch_sources[0].image);
}

TEST(Devirt, WideRuntimeBuffersRejectUninitializedAndOutOfBoundsAccesses) {
    for (auto operation : {
        "call void @__taroo_write(ptr %mem, i64 8192, ptr %buffer, i64 16)",
        "call void @__taroo_read(ptr %mem, i64 8192, ptr %buffer, i64 17)",
        "call void @__taroo_read(ptr %mem, i64 8192, ptr %state, i64 16)",
        "%v = load i128, ptr %buffer",
        "%end = getelementptr i8, ptr %buffer, i64 15\nstore i16 1, ptr %end, align 1"}) {
        devirt::ByteStore memory;
        devirt::EvalOptions options;
        options.capture_semantics = options.capture_memory_effects = true;
        auto result = evaluate_ir(std::format(R"(
            declare void @__taroo_read(ptr, i64, ptr, i64)
            declare void @__taroo_write(ptr, i64, ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {{
              %buffer = alloca i128
              {0}
              ret i64 100
            }})", operation), memory, options);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, devirt::EvalStop::Unsupported) << result->detail;
        EXPECT_FALSE(result->memory_trace_complete);
        EXPECT_TRUE(result->semantic_writes.empty());
    }
}

TEST(Devirt, UnsupportedSymbolicArithmeticIsExplicitlyOpaque) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    options.capture_semantics = true;
    auto result = evaluate_ir(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare i64 @unknown_operation(i64)
        define i64 @region(ptr %state, ptr %mem) {
          %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          %unknown = call i64 @unknown_operation(i64 %x)
          store i64 %unknown, ptr %state
          ret i64 100
        })", memory, options);
    ASSERT_TRUE(result);
    ASSERT_TRUE(result->register_expressions.contains(0));
    EXPECT_FALSE(result->register_expressions.at(0).exact());
}

TEST(Devirt, BlockSemanticsComposeHandlersAndOverlappingWrites) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto image = image::load_raw(std::vector<std::uint8_t>(0x100), Arch::X86_64, 0x1000);
    const auto first = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          %unused = call i64 @__taroo_read_64(ptr %mem, i64 12288), !taroo.pc !0
          %sum = add i64 %x, 7
          call void @__taroo_write_64(ptr %mem, i64 8192, i64 %sum)
          ret i64 4352
        }
        !0 = !{i64 4100}
        )";
    const auto second = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_8(ptr, i64, i8)
        declare void @__taroo_write_64(ptr, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %x = call i64 @__taroo_read_64(ptr %mem, i64 8192)
          %increment = add i64 %x, 1
          call void @__taroo_write_64(ptr %mem, i64 8192, i64 %increment)
          %condition = icmp ult i64 %increment, 100
          br i1 %condition, label %small, label %large
        small:
          call void @__taroo_write_8(ptr %mem, i64 8193, i8 42)
          ret i64 100
        large:
          ret i64 200
        })";
    auto handler = [&](auto at, auto &state, const auto &eval) {
        return evaluate_ir(at == 4096 ? first : second, state, eval);
    };
    const std::vector<std::uint64_t> handlers{4096, 4352};
    devirt::BlockSemanticOptions capture;
    capture.capture_memory_effects = true;
    auto semantics = devirt::recover_block_semantics(handler, image, handlers, devirt::ByteStore{}, capture);
    ASSERT_TRUE(semantics) << semantics.error().message;
    ASSERT_TRUE(semantics->complete);
    ASSERT_EQ(semantics->outcomes.size(), 2u);
    for (const auto &outcome : semantics->outcomes) {
        ASSERT_TRUE(outcome.memory_trace_complete);
        ASSERT_GE(outcome.memory_accesses.size(), 5u);
        EXPECT_EQ(outcome.memory_accesses[0].address, 4096u);
        EXPECT_EQ(outcome.memory_accesses[1].address, 12288u);
        EXPECT_EQ(outcome.memory_accesses[1].instruction, 4100u);
        EXPECT_EQ(outcome.memory_accesses[1].handler, 4096u);
        EXPECT_TRUE(outcome.memory_accesses[2].write);
        EXPECT_FALSE(outcome.memory_accesses[3].write);
        EXPECT_EQ(outcome.memory_accesses[3].handler, 4352u);
        EXPECT_TRUE(outcome.memory_accesses[4].write);
        ASSERT_EQ(outcome.guards.size(), 1u);
        ASSERT_EQ(outcome.effects.size(), 1u);
        EXPECT_EQ(outcome.effects[0].address, 8192u);
        EXPECT_EQ(outcome.effects[0].bytes, 8u);
        for (auto seed : {0ull, 91ull, 92ull, 0xffffffffffffffffull}) {
            const auto sum = seed + 8;
            auto bind = [&](const auto &expr) {
                std::map<std::uint64_t, llvm::APInt> inputs;
                for (const auto &input : expr.inputs()) {
                    EXPECT_EQ(input.address, 4096u);
                    inputs.emplace(input.id, llvm::APInt(input.width, seed));
                }
                return expr.evaluate(inputs);
            };
            auto guard = bind(outcome.guards.front());
            ASSERT_TRUE(guard);
            if (guard->isZero()) continue;
            EXPECT_EQ(outcome.memory_accesses.size(), sum < 100 ? 6u : 5u);
            // Overwritten values and intervening reads are immutable snapshots.
            auto first_write = bind(outcome.memory_accesses[2].value);
            auto following_read = bind(outcome.memory_accesses[3].value);
            auto last_write = bind(outcome.memory_accesses[4].value);
            ASSERT_TRUE(first_write); ASSERT_TRUE(following_read); ASSERT_TRUE(last_write);
            EXPECT_EQ(first_write->getZExtValue(), seed + 7);
            EXPECT_EQ(following_read->getZExtValue(), seed + 7);
            EXPECT_EQ(last_write->getZExtValue(), sum);
            EXPECT_EQ(outcome.next, sum < 100 ? 100u : 200u);
            auto actual = bind(outcome.effects.front().value);
            ASSERT_TRUE(actual);
            EXPECT_EQ(actual->getZExtValue(), sum < 100 ? (sum & ~0xff00ull) | 0x2a00ull : sum);
        }
    }
    auto exported = llvm::json::parse(devirt::block_semantics_json(*semantics));
    ASSERT_TRUE(static_cast<bool>(exported));
    auto *outcomes = exported->getAsObject()->getArray("outcomes");
    ASSERT_NE(outcomes, nullptr);
    EXPECT_TRUE((*outcomes)[0].getAsObject()->getBoolean("memory_trace_complete").value_or(false));
    EXPECT_NE((*outcomes)[0].getAsObject()->getArray("memory_accesses"), nullptr);
}

TEST(Devirt, LoopBlockSemanticsUseLocalInputsAndRecoverTheExitPredicate) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto image = image::load_raw(std::vector<std::uint8_t>(0x100), Arch::X86_64, 0x1000);
    const auto ir = R"(
        declare i32 @__taroo_read_32(ptr, i64)
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_32(ptr, i64, i32)
        declare void @__taroo_write_64(ptr, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %i = call i32 @__taroo_read_32(ptr %mem, i64 4096)
          %acc = call i64 @__taroo_read_64(ptr %mem, i64 4112)
          %wide = zext i32 %i to i64
          %mul = mul i64 %acc, 1099511628211
          %sum = add i64 %mul, %wide
          %shift = lshr i64 %sum, 29
          %value = xor i64 %sum, %shift
          %next = add i32 %i, 1
          call void @__taroo_write_64(ptr %mem, i64 4112, i64 %value)
          call void @__taroo_write_32(ptr %mem, i64 4096, i32 %next)
          %condition = icmp ult i32 %next, 64
          br i1 %condition, label %loop, label %exit
        loop:
          ret i64 4096
        exit:
          ret i64 4352
        })";
    devirt::ByteStore memory;
    llvm::KnownBits counter(32);
    counter.Zero = llvm::APInt(32, 0xffffff80);
    memory.write_bits(4096, counter);
    const std::vector<std::uint64_t> handlers{4096};
    auto semantics = devirt::recover_block_semantics([&](auto, auto &state, const auto &eval) {
        return evaluate_ir(ir, state, eval);
    }, image, handlers, memory);
    ASSERT_TRUE(semantics);
    ASSERT_TRUE(semantics->complete);
    ASSERT_EQ(semantics->outcomes.size(), 2u);
    for (unsigned i : {0u, 62u, 63u, 64u, 127u}) for (auto acc : {0ull, 1ull, 0xffffffffffffffffull}) {
        unsigned matching = 0;
        auto bind = [&](const auto &expr) {
            std::map<std::uint64_t, llvm::APInt> inputs;
            for (const auto &input : expr.inputs()) {
                EXPECT_TRUE(input.address == 4096u || input.address == 4112u);
                inputs.emplace(input.id, llvm::APInt(input.width, input.address == 4096u ? i : acc));
            }
            return expr.evaluate(inputs);
        };
        for (const auto &outcome : semantics->outcomes) {
            ASSERT_EQ(outcome.guards.size(), 1u);
            auto guard = bind(outcome.guards[0]);
            ASSERT_TRUE(guard);
            if (guard->isZero()) continue;
            ++matching;
            EXPECT_EQ(outcome.next, i + 1 < 64 ? 4096u : 4352u);
            for (const auto &effect : outcome.effects) {
                auto actual = bind(effect.value);
                ASSERT_TRUE(actual);
                auto sum = acc * 0x100000001b3ull + i;
                EXPECT_EQ(actual->getZExtValue(), effect.address == 4096 ? i + 1 : sum ^ (sum >> 29));
            }
        }
        EXPECT_EQ(matching, 1u);
    }
}

TEST(Devirt, BlockSemanticsReuseEquivalentIndexedPredicates) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto image = image::load_raw(std::vector<std::uint8_t>(0x100), Arch::X86_64, 0x1000);
    devirt::ByteStore memory;
    for (unsigned i = 0; i < 4; ++i) memory.write(8192 + i * 8, 8, 100 + i);
    const auto ir = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %x = call i64 @__taroo_read_64(ptr %mem, i64 16384)
          %bit = and i64 %x, 3
          %multiply = mul i64 %bit, 8
          %first = add i64 %multiply, 8192
          %a = call i64 @__taroo_read_64(ptr %mem, i64 %first)
          %shift = shl i64 %bit, 3
          %second = add i64 %shift, 8192
          %b = call i64 @__taroo_read_64(ptr %mem, i64 %second)
          %sum = add i64 %a, %b
          ret i64 %sum
        })";
    const std::vector<std::uint64_t> handlers{4096};
    devirt::BlockSemanticOptions options;
    options.max_paths = 4;
    auto semantics = devirt::recover_block_semantics([&](auto, auto &state, const auto &eval) {
        return evaluate_ir(ir, state, eval);
    }, image, handlers, memory, options);
    ASSERT_TRUE(semantics);
    EXPECT_TRUE(semantics->complete);
    ASSERT_EQ(semantics->outcomes.size(), 4u);
    for (const auto &outcome : semantics->outcomes) {
        ASSERT_EQ(outcome.guards.size(), 1u);
        EXPECT_EQ(*outcome.next % 2, 0u);
    }
}

TEST(Devirt, BlockSemanticsDoNotHideUnknownCallsOrBudgetExhaustion) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto image = image::load_raw(std::vector<std::uint8_t>(0x100), Arch::X86_64, 0x1000);
    const auto ir = R"(
        declare void @unknown_side_effect()
        define i64 @region(ptr %state, ptr %mem) {
          call void @unknown_side_effect()
          ret i64 4352
        })";
    auto handler = [&](auto, auto &state, const auto &eval) { return evaluate_ir(ir, state, eval); };
    const std::vector<std::uint64_t> handlers{4096, 4352};
    auto semantics = devirt::recover_block_semantics(handler, image, handlers, devirt::ByteStore{});
    ASSERT_TRUE(semantics);
    EXPECT_FALSE(semantics->complete);
    ASSERT_EQ(semantics->outcomes.size(), 1u);
    EXPECT_FALSE(semantics->outcomes[0].gaps.empty());
    devirt::BlockSemanticOptions limited;
    limited.max_evaluations = 1;
    auto partial = devirt::recover_block_semantics(handler, image, handlers, devirt::ByteStore{}, limited);
    ASSERT_TRUE(partial);
    EXPECT_FALSE(partial->complete);
    EXPECT_EQ(partial->outcomes[0].stop, devirt::EvalStop::Budget);
}

TEST(Devirt, GuestStateWideningIsMonotoneAndPreservesStableBytes) {
    devirt::ByteStore header, back;
    header.write(0x1000, 8, 0x1122334400ull);
    back.write(0x1000, 8, 0x1122334401ull);
    EXPECT_TRUE(header.widen_with(back));
    EXPECT_FALSE(header.read(0x1000, 1));
    EXPECT_EQ(header.read(0x1001, 7), 0x11223344ull);
    EXPECT_FALSE(header.widen_with(back));
    back.write(0x1000, 8, 0x11223344ffull);
    EXPECT_TRUE(header.widen_with(back));
    EXPECT_FALSE(header.widen_with(back));
    auto copy = header;
    copy.write(0x1001, 1, 99);
    EXPECT_TRUE(header.widen_with(copy));
    EXPECT_FALSE(header.read(0x1001, 1));
    EXPECT_FALSE(header.widen_with(copy));
}

TEST(Devirt, GuestStateJoinDoesNotMistakeEqualValueSetsForEqualCorrelations) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (unsigned width : {32u, 64u}) {
        SCOPED_TRACE(width);
        devirt::ByteStore memory;
        const auto initialize = std::format(R"(
            declare i{0} @__taroo_read_{0}(ptr, i64)
            declare void @__taroo_write_{0}(ptr, i64, i{0})
            define i64 @region(ptr %state, ptr %mem) {{
              %input = call i{0} @__taroo_read_{0}(ptr %mem, i64 12288)
              %bit = and i{0} %input, 1
              call void @__taroo_write_{0}(ptr %mem, i64 4096, i{0} %bit)
              call void @__taroo_write_{0}(ptr %mem, i64 4112, i{0} %bit)
              ret i64 7
            }})", width);
        ASSERT_TRUE(evaluate_ir(initialize, memory));
        devirt::ByteStore incoming;
        incoming.write(4096, width / 8, 0);
        incoming.write(4112, width / 8, 1);
        EXPECT_TRUE(memory.widen_with(incoming));
        const auto probe = std::format(R"(
            declare i{0} @__taroo_read_{0}(ptr, i64)
            declare i64 @__taroo_read_64(ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {{
              %a = call i{0} @__taroo_read_{0}(ptr %mem, i64 4096)
              %b = call i{0} @__taroo_read_{0}(ptr %mem, i64 4112)
              %twice = shl i{0} %b, 1
              %index = or i{0} %a, %twice
              %extend = {1}
              %offset = shl i64 %extend, 3
              %address = add i64 %offset, 20480
              %target = call i64 @__taroo_read_64(ptr %mem, i64 %address)
              ret i64 %target
            }})", width, width == 32 ? "zext i32 %index to i64" : "add i64 %index, 0");
        // Avoid duplicate declaration when the selected operand width is 64.
        auto ir = probe;
        if (width == 64) {
            const auto duplicate = ir.find("declare i64 @__taroo_read_64", ir.find("declare i64 @__taroo_read_64") + 1);
            ir.erase(duplicate, ir.find('\n', duplicate) - duplicate);
        }
        devirt::EvalOptions options;
        options.fork_indexed_reads = true;
        auto probe_memory = memory;
        auto result = evaluate_ir(ir, probe_memory, options);
        ASSERT_TRUE(result) << result.error().message;
        EXPECT_EQ(result->stop, devirt::EvalStop::DataBranch);
        // The old equal pair permits 0/3; the incoming unequal pair permits 2.
        // Losing that third alternative would make the fixed point unsound.
        for (auto address : {20480u, 20496u, 20504u})
            EXPECT_NE(std::ranges::find(result->read_choices, address), result->read_choices.end());
        EXPECT_FALSE(memory.widen_with(incoming));
    }
}

TEST(Devirt, GuestWorklistReachesAFixedPointAndDiscoversTheLoopExit) {
    auto image = image::load_raw(std::vector<std::uint8_t>(0x2000), Arch::X86_64, 0x1000);
    devirt::ByteStore memory(&image);
    memory.write(0x8000, 1, 0);
    auto handler = [&](std::uint64_t at, devirt::ByteStore &state, const devirt::EvalOptions &eval)
        -> Result<devirt::EvalResult> {
        devirt::EvalResult result;
        if (at == 0x1200) { result.stop = devirt::EvalStop::Returned; return result; }
        bool again = true;
        if (at == 0x1100) {
            auto counter = state.read(0x8000, 1);
            if (counter) again = *counter < 2;
            else if (eval.branch_choices.empty()) { result.stop = devirt::EvalStop::DataBranch; return result; }
            else { again = eval.branch_choices[0]; result.branches_taken = 1; }
            if (again) {
                if (counter) state.write(0x8000, 1, *counter + 1);
                else state.forget(0x8000, 1);
            }
        }
        const std::uint64_t opcode = again ? 0x2000 : 0x2001;
        const std::uint64_t target = again ? 0x1100 : 0x1200;
        const std::uint64_t slot = again ? 0x1004 : 0x1008;
        result.stop = devirt::EvalStop::Dispatch;
        result.next = target;
        result.registers[0] = 0x1000;
        result.reads = {{opcode, 1}, {slot, 4}};
        result.dispatch_sources.push_back({slot, 4, target - 0x1000, {}, false, true, {{opcode, 1}}});
        return result;
    };
    auto cfg = devirt::recover_guest_cfg(handler, image, 0x1000, memory);
    ASSERT_TRUE(cfg) << cfg.error().message;
    EXPECT_TRUE(cfg->exploration_complete);
    EXPECT_TRUE(cfg->unresolved.empty());
    EXPECT_LT(cfg->evaluations, 20u);
    EXPECT_GE(cfg->widened_states, 1u);
    ASSERT_EQ(cfg->instructions.size(), 3u);
    EXPECT_TRUE(cfg->instructions[2].returned);
    EXPECT_EQ(cfg->instructions[1].edges.size(), 2u);
    EXPECT_EQ(cfg->blocks.size(), 3u);
    devirt::GuestRecoveryOptions limited;
    limited.max_evaluations = 2;
    auto partial = devirt::recover_guest_cfg(handler, image, 0x1000, memory, limited);
    ASSERT_TRUE(partial);
    EXPECT_FALSE(partial->exploration_complete);
    EXPECT_FALSE(partial->unresolved.empty());
}

TEST(Devirt, GuestWorklistEndsABlockAtAPossibleReturn) {
    auto image = image::load_raw(std::vector<std::uint8_t>(0x100), Arch::X86_64, 0x1000);
    auto handler = [](std::uint64_t at, devirt::ByteStore &, const devirt::EvalOptions &eval)
        -> Result<devirt::EvalResult> {
        devirt::EvalResult result;
        result.stop = devirt::EvalStop::Returned;
        if (at == 0x1000) {
            if (eval.branch_choices.empty()) result.stop = devirt::EvalStop::DataBranch;
            else {
                result.branches_taken = 1;
                if (eval.branch_choices.front()) {
                    result.stop = devirt::EvalStop::Dispatch;
                    result.next = 0x1010;
                }
            }
        }
        return result;
    };
    auto cfg = devirt::recover_guest_cfg(handler, image, 0x1000, devirt::ByteStore(&image));
    ASSERT_TRUE(cfg) << cfg.error().message;
    EXPECT_TRUE(cfg->exploration_complete);
    ASSERT_EQ(cfg->blocks.size(), 2u);
    const auto &entry = cfg->blocks[cfg->entry_block];
    EXPECT_EQ(entry.instructions.size(), 1u);
    EXPECT_EQ(entry.successors.size(), 1u);
    EXPECT_TRUE(cfg->instructions[entry.instructions.back()].returned);
}

TEST(Devirt, PreservesKnownBitsAcrossOverlappingWrites) {
    devirt::ByteStore memory;
    llvm::KnownBits packed(32);
    packed.Zero = llvm::APInt(32, 0xffff00fe);
    packed.One = llvm::APInt(32, 0x00004200);
    memory.write_bits(0x1000, packed, "flag");
    EXPECT_FALSE(memory.read(0x1000, 4));
    EXPECT_EQ(memory.read(0x1002, 2), 0u);
    EXPECT_EQ(memory.source(0x1000), "flag");
    EXPECT_EQ(memory.read_bits(0x1000, 4), packed);
    memory.write(0x1001, 2, 0x1234);
    EXPECT_EQ(memory.read_bits(0x1000, 4).One.getZExtValue(), 0x123400u);
    EXPECT_EQ(memory.read_bits(0x1000, 4).Zero.getZExtValue(), 0xffedcbfeu);
    memory.forget(0x1001, 1);
    EXPECT_TRUE(memory.read_bits(0x1001, 1).isUnknown());
    EXPECT_EQ(memory.read(0x1002, 2), 0x12u);
    memory.write(0x1000, 1, 0x55);
    EXPECT_EQ(memory.read(0x1000, 1), 0x55u);
    EXPECT_TRUE(memory.source(0x1000).empty());
}

// Two independently owned LLVM contexts: only bit facts cross the boundary.
// Packed guest flags no longer erase the other seven bytes of a stack word.
TEST(Devirt, RecoversMaskedDataAcrossHandlerBoundaries) {
    devirt::ByteStore memory;
    auto first = evaluate_ir(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %guest = call i64 @__taroo_read_64(ptr %mem, i64 8192)
          %flag = and i64 %guest, 1
          %packed = or i64 %flag, 305419896
          call void @__taroo_write_64(ptr %mem, i64 4099, i64 %packed)
          ret i64 12288
        })", memory);
    ASSERT_TRUE(first) << first.error().message;
    EXPECT_EQ(first->stop, devirt::EvalStop::Dispatch);
    EXPECT_FALSE(memory.read(4099, 8));
    auto second = evaluate_ir(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %packed = call i64 @__taroo_read_64(ptr %mem, i64 4099)
          %target = and i64 %packed, -2
          ret i64 %target
        })", memory);
    ASSERT_TRUE(second) << second.error().message;
    EXPECT_EQ(second->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(second->next, 0x12345678u);
}

TEST(Devirt, DoesNotInventGuestBitsOrOversizedShiftFacts) {
    devirt::ByteStore memory;
    auto result = evaluate_ir(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %guest = call i64 @__taroo_read_64(ptr %mem, i64 8192)
          %count = and i64 %guest, 64
          %shifted = lshr i64 128, %count
          ret i64 %shifted
        })", memory);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->stop, devirt::EvalStop::Unknown);
    EXPECT_FALSE(result->next);
}

TEST(Devirt, StopsBeforeAnUnknownMemoryEffect) {
    devirt::ByteStore memory;
    memory.write(4096, 8, 123);
    auto result = evaluate_ir(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %address = call i64 @__taroo_read_64(ptr %mem, i64 8192)
          call void @__taroo_write_64(ptr %mem, i64 %address, i64 0)
          call void @__taroo_write_64(ptr %mem, i64 4096, i64 0)
          ret i64 12288
        })", memory);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->stop, devirt::EvalStop::Unknown);
    EXPECT_FALSE(result->next);
    EXPECT_EQ(memory.read(4096, 8), 123u);
}

TEST(Devirt, FunnelShiftRightAtZeroUsesItsSecondOperand) {
    devirt::ByteStore memory;
    auto result = evaluate_ir(R"(
        declare i64 @llvm.fshr.i64(i64, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %target = call i64 @llvm.fshr.i64(i64 7, i64 9, i64 64)
          ret i64 %target
        })", memory);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(result->next, 9u);
}

TEST(Devirt, PartialFactsContainEveryConcreteByteInput) {
    devirt::ByteStore memory;
    auto result = evaluate_ir(R"(
        declare i8 @__taroo_read_8(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        declare i64 @llvm.fshl.i64(i64, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %guest = call i8 @__taroo_read_8(ptr %mem, i64 8192)
          %low = and i8 %guest, 7
          %extended = sext i8 %low to i64
          %sum = add i64 %extended, 4660
          %rotated = call i64 @llvm.fshl.i64(i64 %sum, i64 %sum, i64 5)
          call void @__taroo_write_64(ptr %mem, i64 4099, i64 %rotated)
          ret i64 12288
        })", memory);
    ASSERT_TRUE(result) << result.error().message;
    ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch);
    const auto facts = memory.read_bits(4099, 8);
    EXPECT_FALSE(facts.isUnknown());
    EXPECT_FALSE(facts.isConstant());
    for (unsigned input = 0; input < 256; ++input) {
        const auto expected = std::rotl(std::uint64_t{input & 7} + 4660, 5);
        EXPECT_EQ(expected & facts.Zero.getZExtValue(), 0u) << input;
        EXPECT_EQ(expected & facts.One.getZExtValue(), facts.One.getZExtValue()) << input;
    }
}

TEST(Devirt, PartialFactsSurviveComparisonsSelectsAndPhis) {
    devirt::ByteStore memory;
    auto result = evaluate_ir(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
        entry:
          %guest = call i64 @__taroo_read_64(ptr %mem, i64 8192)
          %low = and i64 %guest, 7
          %bounded = icmp ult i64 %low, 8
          br i1 %bounded, label %bounded_path, label %unreachable_path
        bounded_path:
          %flag = trunc i64 %guest to i1
          %selected = select i1 %flag, i64 305419896, i64 305419897
          br label %merge
        unreachable_path:
          br label %merge
        merge:
          %joined = phi i64 [ %selected, %bounded_path ], [ 0, %unreachable_path ]
          %target = and i64 %joined, -2
          ret i64 %target
        })", memory);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(result->branches_taken, 0u);
    EXPECT_EQ(result->next, 0x12345678u);
}

TEST(Devirt, JoinsEveryAddressOfABoundedGuestRead) {
    constexpr std::string_view ir = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %guest = call i64 @__taroo_read_64(ptr %mem, i64 8192)
          %index = and i64 %guest, 24
          %address = or i64 %index, 4096
          %loaded = call i64 @__taroo_read_64(ptr %mem, i64 %address)
          %target = and i64 %loaded, -2
          ret i64 %target
        })";
    devirt::ByteStore memory;
    for (unsigned i = 0; i < 4; ++i) memory.write(4096 + i * 8, 8, 0x12345678 + (i & 1));
    auto result = evaluate_ir(ir, memory);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(result->next, 0x12345678u);
    EXPECT_EQ(result->branches_taken, 0u);
    ASSERT_EQ(result->indexed_reads.size(), 1u);
    EXPECT_EQ(result->indexed_reads[0].addresses,
              (std::vector<std::uint64_t>{4096, 4104, 4112, 4120}));
    EXPECT_EQ(result->indexed_reads[0].bytes, 8u);

    // The cap is a stop, not permission to inspect only the first addresses.
    devirt::EvalOptions limited;
    limited.max_read_addresses = 2;
    auto stopped = evaluate_ir(ir, memory, limited);
    ASSERT_TRUE(stopped) << stopped.error().message;
    EXPECT_EQ(stopped->stop, devirt::EvalStop::Unknown);
    EXPECT_TRUE(stopped->indexed_reads.empty());

    // Unknown or different alternatives must not inherit another slot's bits.
    memory.forget(4112, 8);
    auto unknown = evaluate_ir(ir, memory);
    ASSERT_TRUE(unknown) << unknown.error().message;
    EXPECT_EQ(unknown->stop, devirt::EvalStop::Unknown);
    EXPECT_FALSE(unknown->next);
    ASSERT_EQ(unknown->indexed_reads.size(), 1u);
}

TEST(Devirt, PreservesRelatedExpressionsAcrossHandlerContexts) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP() << "bitwright disabled";
    devirt::ByteStore memory;
    auto first = evaluate_ir(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %input = call i64 @__taroo_read_64(ptr %mem, i64 8192)
          %encoded = xor i64 %input, 305419896
          call void @__taroo_write_64(ptr %mem, i64 4099, i64 %encoded)
          ret i64 12288
        })", memory);
    ASSERT_TRUE(first) << first.error().message;
    ASSERT_EQ(first->stop, devirt::EvalStop::Dispatch);
    constexpr std::string_view second_ir = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %encoded = call i64 @__taroo_read_64(ptr %mem, i64 4099)
          %input = call i64 @__taroo_read_64(ptr %mem, i64 8192)
          %decoded = xor i64 %encoded, %input
          ret i64 %decoded
        })";
    auto snapshot = memory;
    auto second = evaluate_ir(second_ir, memory);
    ASSERT_TRUE(second) << second.error().message;
    EXPECT_EQ(second->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(second->next, 0x12345678u);

    // A copied memory can share the arena, but its stores cannot change the
    // original snapshot. Overwriting only part of the encoding invalidates it.
    snapshot.write(4100, 1, 0);
    auto changed = evaluate_ir(second_ir, snapshot);
    ASSERT_TRUE(changed) << changed.error().message;
    EXPECT_EQ(changed->stop, devirt::EvalStop::Unknown);
    EXPECT_FALSE(changed->next);
    auto masked = evaluate_ir(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %actual = call i64 @__taroo_read_64(ptr %mem, i64 4099)
          %input = call i64 @__taroo_read_64(ptr %mem, i64 8192)
          %encoded = xor i64 %input, 305419896
          %expected = and i64 %encoded, -65281
          %difference = xor i64 %actual, %expected
          ret i64 %difference
        })", snapshot);
    ASSERT_TRUE(masked) << masked.error().message;
    EXPECT_EQ(masked->next, 0u); // the overwritten byte is zero; every other bit is preserved
    auto unchanged = evaluate_ir(second_ir, memory);
    ASSERT_TRUE(unchanged) << unchanged.error().message;
    EXPECT_EQ(unchanged->next, 0x12345678u);
}

TEST(Devirt, IndexedReadsRetainTheirRelationshipToTheIndex) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP() << "bitwright disabled";
    devirt::ByteStore memory;
    memory.write(4096, 8, 4096 ^ 0x12345678);
    memory.write(4104, 8, 4104 ^ 0x12345678);
    auto result = evaluate_ir(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %input = call i64 @__taroo_read_64(ptr %mem, i64 8192)
          %index = and i64 %input, 8
          %address = or i64 %index, 4096
          %encoded = call i64 @__taroo_read_64(ptr %mem, i64 %address)
          %target = xor i64 %encoded, %address
          ret i64 %target
        })", memory);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch) << result->detail;
    EXPECT_EQ(result->next, 0x12345678u);
    ASSERT_EQ(result->indexed_reads.size(), 1u);
    EXPECT_EQ(result->indexed_reads.front().addresses.size(), 2u);
}

TEST(Devirt, SparseAddressSetsDoNotReadImpossibleSlots) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP() << "bitwright disabled";
    devirt::ByteStore memory;
    memory.write(4096, 8, 0x12345678);
    memory.write(4120, 8, 0x12345678);
    // 4104 and 4112 are unwritten. Independent bit masks include them, but
    // multiplying a Boolean by 24 can only give 0 or 24.
    auto result = evaluate_ir(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %input = call i64 @__taroo_read_64(ptr %mem, i64 8192)
          %flag = and i64 %input, 1
          %index = mul i64 %flag, 24
          %address = add i64 %index, 4096
          %target = call i64 @__taroo_read_64(ptr %mem, i64 %address)
          ret i64 %target
        })", memory);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch) << result->detail;
    EXPECT_EQ(result->next, 0x12345678u);
    ASSERT_EQ(result->indexed_reads.size(), 1u);
    EXPECT_EQ(result->indexed_reads.front().addresses,
              (std::vector<std::uint64_t>{4096, 4120}));
}

TEST(Devirt, ForksIndexedReadsAndRetainsTheChoiceAcrossHandlers) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP() << "bitwright disabled";
    devirt::ByteStore initial;
    initial.write(4096, 8, 0x2000);
    initial.write(4120, 8, 0x3000);
    constexpr std::string_view ir = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %input = call i64 @__taroo_read_64(ptr %mem, i64 8192)
          %flag = and i64 %input, 1
          %offset = mul i64 %flag, 24
          %address = add i64 %offset, 4096
          call void @__taroo_write_64(ptr %mem, i64 16384, i64 %address)
          %target = call i64 @__taroo_read_64(ptr %mem, i64 %address)
          ret i64 %target
        })";
    devirt::EvalOptions options;
    options.fork_indexed_reads = true;
    auto memory = initial;
    auto branch = evaluate_ir(ir, memory, options);
    ASSERT_TRUE(branch) << branch.error().message;
    EXPECT_EQ(branch->stop, devirt::EvalStop::DataBranch);
    EXPECT_EQ(branch->read_choices, (std::vector<std::uint64_t>{4096, 4120}));

    for (unsigned choice = 0; choice < 2; ++choice) {
        auto path = initial;
        options.indexed_choices = {choice};
        auto selected = evaluate_ir(ir, path, options);
        ASSERT_TRUE(selected) << selected.error().message;
        EXPECT_EQ(selected->next, choice ? 0x3000u : 0x2000u);
        EXPECT_EQ(selected->indexed_choices_taken, 1u);
        // The address was stored BEFORE the fork. The next LLVM module must
        // still see the chosen address, through the retained equality.
        auto next = evaluate_ir(R"(
            declare i64 @__taroo_read_64(ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {
              %address = call i64 @__taroo_read_64(ptr %mem, i64 16384)
              ret i64 %address
            })", path);
        ASSERT_TRUE(next) << next.error().message;
        EXPECT_EQ(next->next, choice ? 4120u : 4096u);
    }
    options.indexed_choices = {2};
    auto invalid = evaluate_ir(ir, initial, options);
    ASSERT_TRUE(invalid) << invalid.error().message;
    EXPECT_EQ(invalid->stop, devirt::EvalStop::Unsupported);
    EXPECT_EQ(invalid->indexed_choices_taken, 0u);
}

// A handler's native extent: `call` read as a jump, both arms of an opaque
// predicate followed, and the walk stopping at the computed dispatch.
TEST(Devirt, RecoversAHandlerRegion) {
    image::BinaryImage img = load_fixture("vmflow-x64.dll");
    auto lifter = sem::Lifter::create(img.arch());
    ASSERT_TRUE(lifter);

    auto region = devirt::recover_region(*lifter, img, address_of(img, "vmflow_entry"));
    ASSERT_TRUE(region) << region.error().message;

    // The `call` is followed to its target, not treated as a call, so the
    // instructions after it belong to the same region.
    const std::uint64_t entry = address_of(img, "vmflow_entry");
    bool followed = false;
    for (const auto &[address, step] : region->steps)
        if (step.synthetic_flow && step.disassembly.starts_with("call")) followed = true;
    EXPECT_TRUE(followed);
    EXPECT_GT(region->size(), 8u);
    EXPECT_EQ(region->entry, entry);

    // It ends at the computed jump and at the untaken arm of the opaque
    // predicate, which starts with PUSH ES: #UD in long mode, so a trap.
    ASSERT_EQ(region->dispatches().size(), 1u);
    ASSERT_EQ(region->exits.size(), 2u);
    ASSERT_TRUE(region->exits.contains(entry + 0x1c));
    EXPECT_EQ(region->exits.at(entry + 0x1c), devirt::RegionExit::Trap);

    // Read as an ordinary function instead, a `call` returns and the region
    // stops at the `ret` rather than running on.
    devirt::RegionOptions plain;
    plain.obfuscated_flow = false;
    auto ordinary = devirt::recover_region(*lifter, img, address_of(img, "vmflow_plain"), plain);
    ASSERT_TRUE(ordinary) << ordinary.error().message;
    EXPECT_TRUE(ordinary->complete());
    ASSERT_EQ(ordinary->exits.size(), 1u);
    EXPECT_EQ(ordinary->exits.begin()->second, devirt::RegionExit::Leave);
}

// A region as LLVM IR with the stack pointer concrete: the protector's opaque
// predicate folds, its junk goes with it, and what the function returns is
// the target the VM computed.
TEST(Devirt, LiftsARegionAndFoldsTheObfuscation) {
    image::BinaryImage img = load_fixture("vmflow-x64.dll");
    auto lifter = sem::Lifter::create(img.arch());
    ASSERT_TRUE(lifter);
    auto region = devirt::recover_region(*lifter, img, address_of(img, "vmflow_entry"));
    ASSERT_TRUE(region) << region.error().message;

    llvm::LLVMContext context;
    auto module = lift::create_module(context, "vmflow", img.arch());
    lift::StateLayout layout(context, arch::RegisterFile::get(img.arch()));
    devirt::RegionLiftOptions options;
    options.concrete = devirt::concrete_registers(layout, {{"rsp", 0x7ffe0000}});
    auto fn = devirt::lift_region(*module, layout, *lifter, img, *region, "region", options);
    ASSERT_TRUE(fn) << fn.error().message;
    ASSERT_FALSE(llvm::verifyModule(*module, &llvm::errs()));

    // One block: the opaque predicate is gone, so the junk behind it is too.
    EXPECT_EQ((*fn)->size(), 1u);

    // It returns the dispatch target, not "no answer".
    const llvm::ReturnInst *ret = nullptr;
    for (const llvm::BasicBlock &block : **fn)
        if (const auto *r = llvm::dyn_cast<llvm::ReturnInst>(block.getTerminator())) ret = r;
    ASSERT_NE(ret, nullptr);
    ASSERT_NE(ret->getReturnValue(), nullptr);
    const auto *constant = llvm::dyn_cast<llvm::ConstantInt>(ret->getReturnValue());
    EXPECT_TRUE(constant == nullptr || constant->getZExtValue() != devirt::kRegionFault);
}

// Evaluating a region: the bookkeeping comes out as numbers even where the
// optimizer cannot help, and the dispatch target is one of them.
TEST(Devirt, EvaluatesARegionToItsDispatchTarget) {
    image::BinaryImage img = load_fixture("vmflow-x64.dll");
    auto lifter = sem::Lifter::create(img.arch());
    ASSERT_TRUE(lifter);
    auto region = devirt::recover_region(*lifter, img, address_of(img, "vmflow_entry"));
    ASSERT_TRUE(region) << region.error().message;

    llvm::LLVMContext context;
    auto module = lift::create_module(context, "vmflow", img.arch());
    lift::StateLayout layout(context, arch::RegisterFile::get(img.arch()));
    // As lifted: the evaluator resolves the memory traffic itself.
    devirt::RegionLiftOptions lift_options;
    lift_options.optimize = false;
    lift_options.fold_image_reads = false;
    lift_options.stack_memory = false;
    auto fn = devirt::lift_region(*module, layout, *lifter, img, *region, "region", lift_options);
    ASSERT_TRUE(fn) << fn.error().message;

    // vmflow_entry jumps to [rcx + 0x10]; put a target there.
    constexpr std::uint64_t kContext = 0x5000'0000;
    constexpr std::uint64_t kTarget = 0x1234'5678;
    devirt::ByteStore memory(&img);
    memory.write(kContext + 0x10, 8, kTarget);
    devirt::EvalOptions options;
    options.registers = devirt::concrete_registers(
        layout, {{"rsp", 0x7ffe0000}, {"rcx", kContext}, {"rbx", 0}, {"rax", 0}});
    auto result = devirt::evaluate(**fn, layout, memory, options);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch)
        << devirt::to_string(result->stop) << ": " << result->detail;
    ASSERT_TRUE(result->next.has_value());
    EXPECT_EQ(*result->next, kTarget);
}

// A byte store reads back what was written at any alignment, which is the
// whole point: a protector reads its stack across the pushes it made.
TEST(Devirt, TheByteStoreReadsAcrossWrites) {
    devirt::ByteStore memory;
    memory.write(0x1000, 8, 0x0807060504030201ull);
    memory.write(0x1008, 8, 0x100f0e0d0c0b0a09ull);
    EXPECT_EQ(memory.read(0x1003, 4), 0x07060504ull);   // inside one write
    EXPECT_EQ(memory.read(0x1006, 4), 0x0a090807ull);   // across both
    EXPECT_FALSE(memory.read(0x2000, 1).has_value());   // nothing wrote it
    memory.forget(0x1007, 1);
    EXPECT_FALSE(memory.read(0x1006, 4).has_value());   // one unknown byte is enough
    EXPECT_EQ(memory.read(0x1008, 2), 0x0a09ull);
}

// A `ret` is a computed transfer like any other, so what tells a finished
// function from a dispatch nobody determined is the return address: seeded at
// the entry stack pointer, a transfer to it is the function returning.
TEST(Devirt, RecognizesTheFunctionReturning) {
    image::BinaryImage img = load_fixture("vmflow-x64.dll");
    auto lifter = sem::Lifter::create(img.arch());
    ASSERT_TRUE(lifter);
    auto region = devirt::recover_region(*lifter, img, address_of(img, "vmflow_plain"));
    ASSERT_TRUE(region) << region.error().message;

    llvm::LLVMContext context;
    auto module = lift::create_module(context, "vmflow", img.arch());
    lift::StateLayout layout(context, arch::RegisterFile::get(img.arch()));
    devirt::RegionLiftOptions lift_options;
    lift_options.optimize = false;
    lift_options.fold_image_reads = false;
    lift_options.stack_memory = false;
    auto fn = devirt::lift_region(*module, layout, *lifter, img, *region, "plain", lift_options);
    ASSERT_TRUE(fn) << fn.error().message;

    devirt::ByteStore memory(&img);
    devirt::EvalOptions options;
    options.registers = devirt::concrete_registers(layout, {{"rsp", 0x7ffe0000}, {"rcx", 21}});
    auto result = devirt::evaluate(**fn, layout, memory, options);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->stop, devirt::EvalStop::Returned)
        << devirt::to_string(result->stop) << ": " << result->detail;
    // ... having computed rcx + rcx on the way.
    const auto &file = arch::RegisterFile::get(img.arch());
    auto rax = file.find("rax");
    ASSERT_TRUE(rax.has_value());
    ASSERT_TRUE(result->registers.contains(*rax));
    EXPECT_EQ(result->registers.at(*rax), 42u);
}

// Which register was playing which part, read off the addresses a step used:
// the one the memory traffic sits beside is the stack pointer, and what is
// left over belongs to the bytecode pointer.
TEST(Devirt, ReadsTheRolesOffTheAddressesUsed) {
    const arch::RegisterFile &file = arch::RegisterFile::get(Arch::X86_64);
    auto r8 = file.find("r8"), r10 = file.find("r10");
    ASSERT_TRUE(r8 && r10);

    constexpr std::uint64_t kStack = 0x7ffd'0000;
    constexpr std::uint64_t kCode = 0x1801'0000;
    std::map<std::uint32_t, std::uint64_t> before{{*r10, kStack}, {*r8, kCode}};

    devirt::EvalResult step;
    step.stop = devirt::EvalStop::Dispatch;
    step.next = 0x1234;
    step.reads = {{kStack, 8}, {kStack + 8, 8}, {kCode, 2}}; // two operands, one opcode
    devirt::EvalWrite write;
    write.address = kStack + 8;
    write.bytes = 8;
    write.symbolic = "the guest's";
    step.writes = {write};
    // It consumed two slots and left one, and took two bytes of bytecode.
    step.registers = {{*r10, kStack + 8}, {*r8, kCode + 2}};

    auto summary = devirt::summarize_handler(file, 0xabc, before, step);
    EXPECT_EQ(summary.vsp, r10);
    EXPECT_EQ(summary.vip, r8);
    EXPECT_EQ(summary.vsp_delta, 8);
    EXPECT_EQ(summary.vip_delta, 2);
    EXPECT_EQ(summary.operand_bytes, 2u);
    EXPECT_TRUE(summary.pops());
    ASSERT_EQ(summary.reads.size(), 2u);
    EXPECT_EQ(summary.reads[0].offset, 0);
    EXPECT_EQ(summary.reads[1].offset, 8);
    ASSERT_EQ(summary.writes.size(), 1u);
    EXPECT_TRUE(summary.writes[0].guest_data);
}

// What a handler does to the stack, from its shape: how many slots it takes
// and leaves. Not which operation it is -- that needs the expression.
TEST(Devirt, ClassifiesHandlersByTheirStackShape) {
    auto shaped = [](std::int64_t delta, std::size_t reads, std::size_t writes,
                     unsigned operand_bytes) {
        devirt::HandlerSummary summary;
        summary.vsp_delta = delta;
        summary.operand_bytes = operand_bytes;
        summary.reads.resize(reads);
        summary.writes.resize(writes);
        return devirt::classify(summary);
    };
    EXPECT_EQ(shaped(0, 0, 0, 2), devirt::GuestOp::Decode);
    EXPECT_EQ(shaped(-8, 0, 1, 9), devirt::GuestOp::PushImm); // read past the opcode
    EXPECT_EQ(shaped(-8, 0, 1, 2), devirt::GuestOp::Push);
    EXPECT_EQ(shaped(8, 1, 0, 2), devirt::GuestOp::Pop);
    EXPECT_EQ(shaped(0, 1, 1, 2), devirt::GuestOp::Unary);
    EXPECT_EQ(shaped(8, 2, 1, 2), devirt::GuestOp::Binary); // two in, one out
}

// The guest's own branches are enumerable without solving them: the
// condition stays unknown, but each arm is an ordinary address, so asking
// for one and then the other walks both of the program's paths.
TEST(Devirt, EnumeratesThePathsOfAGuestBranch) {
    image::BinaryImage img = load_fixture("vmflow-x64.dll");
    auto lifter = sem::Lifter::create(img.arch());
    ASSERT_TRUE(lifter);
    auto region = devirt::recover_region(*lifter, img, address_of(img, "vmflow_branch"));
    ASSERT_TRUE(region) << region.error().message;

    llvm::LLVMContext context;
    auto module = lift::create_module(context, "vmflow", img.arch());
    lift::StateLayout layout(context, arch::RegisterFile::get(img.arch()));
    devirt::RegionLiftOptions lift_options;
    lift_options.optimize = false;
    lift_options.fold_image_reads = false;
    lift_options.stack_memory = false;
    auto fn = devirt::lift_region(*module, layout, *lifter, img, *region, "branch", lift_options);
    ASSERT_TRUE(fn) << fn.error().message;

    const auto &file = arch::RegisterFile::get(img.arch());
    auto rax = file.find("rax");
    ASSERT_TRUE(rax.has_value());
    // rcx is the guest's, so it is left out: the branch cannot be decided.
    auto walk = [&](std::vector<bool> choices) {
        devirt::ByteStore memory(&img);
        devirt::EvalOptions options;
        options.registers = devirt::concrete_registers(layout, {{"rsp", 0x7ffe0000}});
        options.branch_choices = std::move(choices);
        return devirt::evaluate(**fn, layout, memory, options);
    };

    auto undecided = walk({});
    ASSERT_TRUE(undecided) << undecided.error().message;
    EXPECT_EQ(undecided->stop, devirt::EvalStop::DataBranch);

    // Each arm returns its own answer, and the walk says it took a branch.
    auto taken = walk({true});
    ASSERT_TRUE(taken) << taken.error().message;
    EXPECT_EQ(taken->stop, devirt::EvalStop::Returned);
    EXPECT_EQ(taken->branches_taken, 1u);
    auto fallen = walk({false});
    ASSERT_TRUE(fallen) << fallen.error().message;
    EXPECT_EQ(fallen->stop, devirt::EvalStop::Returned);
    ASSERT_TRUE(taken->registers.contains(*rax) && fallen->registers.contains(*rax));
    const std::uint64_t one = taken->registers.at(*rax), other = fallen->registers.at(*rax);
    EXPECT_NE(one, other);
    EXPECT_TRUE((one == 7 && other == 9) || (one == 9 && other == 7))
        << one << " and " << other;
}

// A store overwrites its type's full store size: the upper half of a vector
// store must not keep the bytes an earlier integer store left there.
TEST(Devirt, NonIntegerStoresForgetTheirWholeStoreSize) {
    devirt::ByteStore memory;
    auto result = evaluate_ir(R"(
        define i64 @region(ptr %state, ptr %mem) {
          store i128 18446744073709551616, ptr %state
          store <2 x i64> <i64 1, i64 2>, ptr %state
          %high = getelementptr i8, ptr %state, i64 8
          %v = load i64, ptr %high
          ret i64 %v
        })", memory);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_FALSE(result->next) << "stale upper bytes survived the vector store";
}

// A concrete wide transfer is logged as concrete 8-byte writes, not as the
// guest's data.
TEST(Devirt, ConcreteWideWritesAreLoggedWithTheirValues) {
    devirt::ByteStore memory;
    auto result = evaluate_ir(R"(
        declare void @__taroo_write(ptr, i64, ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %buffer = alloca i128
          store i128 36893488147419103233, ptr %buffer
          call void @__taroo_write(ptr %mem, i64 8192, ptr %buffer, i64 16)
          ret i64 100
        })", memory);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch) << result->detail;
    ASSERT_EQ(result->writes.size(), 2u);
    EXPECT_EQ(result->writes[0].address, 8192u);
    EXPECT_EQ(result->writes[0].bytes, 8u);
    EXPECT_EQ(result->writes[0].value, 1u);
    EXPECT_TRUE(result->writes[0].symbolic.empty());
    EXPECT_EQ(result->writes[1].address, 8200u);
    EXPECT_EQ(result->writes[1].value, 2u);
}

namespace {

// What a lifted region returns on its non-fault path, or nullptr.
const llvm::Value *dispatch_return(const llvm::Function &fn) {
    for (const llvm::BasicBlock &block : fn)
        if (const auto *ret = llvm::dyn_cast<llvm::ReturnInst>(block.getTerminator())) {
            const llvm::Value *value = ret->getReturnValue();
            const auto *constant = llvm::dyn_cast_or_null<llvm::ConstantInt>(value);
            if (value != nullptr && !(constant && constant->getZExtValue() == devirt::kRegionFault)) return value;
        }
    return nullptr;
}

// Read-only data at 0x2000..0x2008 directly followed by writable data at
// 0x2008..0x2010, and `mov rax, [rip + disp]; jmp rax` at 0x1000 reading the
// 8 bytes at `target`.
struct StraddlingReadFixture {
    std::uint8_t code[9] = {0x48, 0x8b, 0x05, 0, 0, 0, 0, 0xff, 0xe0};
    std::uint8_t data[16] = {0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18,
                             0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28};
    std::optional<image::BinaryImage> img;
    llvm::LLVMContext context;
    std::unique_ptr<llvm::Module> module;

    explicit StraddlingReadFixture(std::uint64_t target) {
        const auto disp = static_cast<std::uint32_t>(target - 0x1007); // RIP after the MOV
        for (unsigned i = 0; i < 4; ++i) code[3 + i] = static_cast<std::uint8_t>(disp >> (8 * i));
        image::ImageBuilder builder(image::Format::PE, Arch::X86_64, "straddle");
        builder.add_segment({"text", 0x1000, sizeof(code), image::Perm::Read | image::Perm::Execute, code});
        builder.add_segment({"rdata", 0x2000, 8, image::Perm::Read, {data, 8}});
        builder.add_segment({"data", 0x2008, 8, image::Perm::Read | image::Perm::Write, {data + 8, 8}});
        img.emplace(std::move(builder).build());
    }

    std::uint64_t file_value(std::uint64_t target) const {
        std::uint64_t value = 0;
        for (unsigned i = 0; i < 8; ++i) value |= std::uint64_t{data[target - 0x2000 + i]} << (8 * i);
        return value;
    }

    const llvm::Value *lift() {
        auto lifter = sem::Lifter::create(img->arch());
        if (!lifter) return nullptr;
        auto region = devirt::recover_region(*lifter, *img, 0x1000);
        if (!region) return nullptr;
        module = lift::create_module(context, "straddle", img->arch());
        lift::StateLayout layout(context, arch::RegisterFile::get(img->arch()));
        devirt::RegionLiftOptions options;
        options.deobfuscate = false;
        auto fn = devirt::lift_region(*module, layout, *lifter, *img, *region, "region", options);
        return fn ? dispatch_return(**fn) : nullptr;
    }
};

} // namespace

// Image folding needs every byte of a read to be read-only. A read wholly in
// .rdata folds; one that runs on into adjacent writable data stays a runtime
// read, since the protector may have changed the writable part.
TEST(Devirt, ImageReadFoldingRequiresEveryByteReadOnly) {
    StraddlingReadFixture inside(0x2000);
    const auto *constant = llvm::dyn_cast_or_null<llvm::ConstantInt>(inside.lift());
    ASSERT_NE(constant, nullptr);
    EXPECT_EQ(constant->getZExtValue(), inside.file_value(0x2000));

    StraddlingReadFixture straddling(0x2004);
    const llvm::Value *value = straddling.lift();
    ASSERT_NE(value, nullptr);
    EXPECT_FALSE(llvm::isa<llvm::ConstantInt>(value));
}

// A stack slot the region never wrote still holds its runtime value: the
// stack window is seeded from memory rather than left uninitialized, so the
// read does not fold to undef. The window's keep-alive marker is gone again.
TEST(Devirt, StackWindowReadsUnwrittenSlotsFromMemory) {
    // MOV RAX,[RSP+8]; JMP RAX.
    auto image = image::load_raw({0x48, 0x8b, 0x44, 0x24, 0x08, 0xff, 0xe0}, Arch::X86_64, 0x1000);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    auto region = devirt::recover_region(*lifter, image, 0x1000);
    ASSERT_TRUE(region) << region.error().message;
    llvm::LLVMContext context;
    auto module = lift::create_module(context, "window", image.arch());
    lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
    devirt::RegionLiftOptions options;
    options.deobfuscate = false;
    options.concrete = devirt::concrete_registers(layout, {{"rsp", 0x9000}});
    auto fn = devirt::lift_region(*module, layout, *lifter, image, *region, "window", options);
    ASSERT_TRUE(fn) << fn.error().message;
    ASSERT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
    const llvm::Value *target = dispatch_return(**fn);
    ASSERT_NE(target, nullptr);
    EXPECT_FALSE(llvm::isa<llvm::Constant>(target));
    EXPECT_EQ(module->getFunction("taroo.devirt.stack_window_keepalive"), nullptr);
}

// lift_region refuses a name the module already declares instead of
// returning a function under a uniquified name.
TEST(Devirt, LiftRegionRefusesAnExistingDeclaration) {
    auto image = image::load_raw({0xff, 0xe0}, Arch::X86_64, 0x1000); // JMP RAX
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    auto region = devirt::recover_region(*lifter, image, 0x1000);
    ASSERT_TRUE(region) << region.error().message;
    llvm::LLVMContext context;
    auto module = lift::create_module(context, "declared", image.arch());
    lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
    auto *ptr = llvm::PointerType::getUnqual(context);
    llvm::Function::Create(llvm::FunctionType::get(llvm::Type::getInt64Ty(context), {ptr, ptr}, false),
                           llvm::Function::ExternalLinkage, "region", *module);
    auto fn = devirt::lift_region(*module, layout, *lifter, image, *region, "region");
    EXPECT_FALSE(fn);
    EXPECT_EQ(module->getFunction("region.1"), nullptr);
}
