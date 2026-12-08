#include "taroo/devirt/block_semantics.hpp"
#include "taroo/devirt/guest_cfg.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/image/loader.hpp"
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <format>

using namespace taroo;

namespace {
Result<devirt::EvalResult> run_dispatch(std::string_view body, devirt::ByteStore &memory,
                                      const devirt::EvalOptions &options) {
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(std::format(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {{ {} }})", body), diagnostic, context);
    if (!module || llvm::verifyModule(*module))
        return make_error(ErrorCode::Internal, "invalid dispatch-choice test IR");
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}

devirt::EvalOptions dispatch_options() {
    devirt::EvalOptions options;
    options.capture_semantics = true;
    options.capture_memory_effects = true;
    options.fork_indexed_reads = true;
    options.max_read_addresses = 32;
    options.return_address = 123;
    return options;
}

constexpr std::string_view sparse_target = R"(
    %x = call i64 @__taroo_read_64(ptr %mem, i64 32768)
    %bit0 = and i64 %x, 1
    %bit1 = and i64 %x, 2
    %first = icmp ne i64 %bit0, 0
    %second = icmp ne i64 %bit1, 0
    %tail = select i1 %second, i64 4120, i64 4320
    %target = select i1 %first, i64 4096, i64 %tail
    call void @__taroo_write_64(ptr %mem, i64 36864, i64 %x)
    call void @__taroo_write_64(ptr %mem, i64 36880, i64 %target)
    ret i64 %target
)";

Result<llvm::APInt> sample(const devirt::SemanticExpression &expression, std::uint64_t seed) {
    std::map<std::uint64_t, llvm::APInt> inputs;
    for (const auto &input : expression.inputs()) {
        if (input.opaque || input.address != 0x8000)
            return make_error(ErrorCode::Internal, "unexpected dispatch guard origin");
        inputs.emplace(input.id, llvm::APInt(input.width, seed));
    }
    return expression.evaluate(inputs);
}

bool selected(const std::vector<devirt::SemanticExpression> &guards, std::uint64_t seed) {
    for (const auto &guard : guards) {
        auto value = sample(guard, seed);
        if (!value) { ADD_FAILURE() << value.error().message; return false; }
        if (value->isZero()) return false;
    }
    return true;
}

devirt::ByteStore input_state(const image::BinaryImage *image = nullptr) {
    devirt::ByteStore memory(image);
    (void)memory.semantic_value(0x8000, 8);
    return memory;
}
}

TEST(DevirtDispatchChoice, UnboundedTargetExportsItsRawExpressionAndReplayPC) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr std::string_view body = R"(
        %x = call i64 @__taroo_read_64(ptr %mem, i64 32768)
        ret i64 %x, !taroo.pc !{i64 4096}
    )";
    auto memory=input_state();auto options=dispatch_options();
    options.fork_indexed_reads=false;
    auto stopped=run_dispatch(body,memory,options);ASSERT_TRUE(stopped);
    EXPECT_EQ(stopped->stop,devirt::EvalStop::Unknown);
    EXPECT_EQ(stopped->dispatch_address,4096u);
    ASSERT_TRUE(stopped->unresolved_target.exact());
    auto value=sample(stopped->unresolved_target,0x8123456789abcdef);
    ASSERT_TRUE(value);EXPECT_EQ(value->getZExtValue(),0x8123456789abcdef);
    auto replay_memory=input_state();options.dispatch_choices_at.emplace(4096,8192);
    auto replay=run_dispatch(body,replay_memory,options);ASSERT_TRUE(replay);
    EXPECT_EQ(replay->stop,devirt::EvalStop::Dispatch);EXPECT_EQ(replay->next,8192u);
    ASSERT_EQ(replay->guards.size(),1u);
    EXPECT_TRUE(selected(replay->guards,8192));EXPECT_FALSE(selected(replay->guards,8193));
    EXPECT_FALSE(replay->unresolved_target);
}

TEST(DevirtDispatchChoice, SparseThreeTargetDomainRetainsExactGuardsAndPayloads) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto entry = input_state();
    auto options = dispatch_options();
    auto probe = entry;
    auto fork = run_dispatch(sparse_target, probe, options);
    ASSERT_TRUE(fork);
    ASSERT_EQ(fork->stop, devirt::EvalStop::DataBranch);
    EXPECT_EQ(fork->read_choices, (std::vector<std::uint64_t>{4096, 4120, 4320}));
    ASSERT_TRUE(fork->fork_expression.exact());
    EXPECT_EQ(fork->indexed_choices_taken, 0u);
    EXPECT_TRUE(fork->indexed_reads.empty());
    std::vector<devirt::EvalResult> paths;
    for (unsigned choice = 0; choice < 3; ++choice) {
        auto memory = entry;
        options.indexed_choices = {choice};
        auto result = run_dispatch(sparse_target, memory, options);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
        EXPECT_EQ(result->next, fork->read_choices[choice]);
        EXPECT_EQ(result->indexed_choices_taken, 1u);
        EXPECT_EQ(result->branches_taken, 0u);
        ASSERT_EQ(result->guards.size(), 1u);
        ASSERT_EQ(result->semantic_writes.size(), 2u);
        ASSERT_EQ(result->memory_accesses.size(), 3u); // one actual read, two writes
        paths.push_back(std::move(*result));
    }
    for (unsigned seed = 0; seed < 256; ++seed) {
        const auto target = seed & 1 ? 4096u : seed & 2 ? 4120u : 4320u;
        unsigned count = 0;
        for (const auto &path : paths) if (selected(path.guards, seed)) {
            ++count;
            EXPECT_EQ(path.next, target);
            auto payload = sample(path.semantic_writes[0].value, seed);
            auto saved_target = sample(path.semantic_writes[1].value, seed);
            ASSERT_TRUE(payload); ASSERT_TRUE(saved_target);
            EXPECT_EQ(payload->getZExtValue(), seed);
            EXPECT_EQ(saved_target->getZExtValue(), target);
        }
        EXPECT_EQ(count, 1u);
    }
}

TEST(DevirtDispatchChoice, ExplicitUnboundedTargetIsAnAddressScopedAssumption) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr std::string_view body = R"(
        %x = call i64 @__taroo_read_64(ptr %mem, i64 32768)
        call void @__taroo_write_64(ptr %mem, i64 36864, i64 %x)
        ret i64 %x, !taroo.pc !{i64 8192}
    )";
    auto options = dispatch_options();
    options.dispatch_choices_at.emplace(8193, 4120);
    auto memory = input_state();
    auto unmatched = run_dispatch(body, memory, options);
    ASSERT_TRUE(unmatched);
    EXPECT_EQ(unmatched->stop, devirt::EvalStop::Unknown);
    EXPECT_TRUE(unmatched->dispatch_choices_taken.empty());
    options.dispatch_choices_at.emplace(8192, 4120);
    memory = input_state();
    auto result = run_dispatch(body, memory, options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(result->next, 4120u);
    EXPECT_EQ(result->dispatch_choices_taken,
              (std::vector<std::pair<std::uint64_t,std::uint64_t>>{{8192,4120}}));
    ASSERT_EQ(result->guards.size(), 1u);
    EXPECT_TRUE(result->guards.front().exact());
    EXPECT_TRUE(selected(result->guards, 4120));
    EXPECT_FALSE(selected(result->guards, 4121));
    ASSERT_EQ(result->semantic_writes.size(), 1u);
    auto payload = sample(result->semantic_writes.front().value, 9123);
    ASSERT_TRUE(payload);
    EXPECT_EQ(payload->getZExtValue(), 9123u);
    EXPECT_EQ(result->indexed_choices_taken, 0u);
}

TEST(DevirtDispatchChoice, ExplicitTargetRejectsKnownBitAndFiniteDomainConflicts) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (const auto body : {
        R"(%x = call i64 @__taroo_read_64(ptr %mem, i64 32768)
           %target = or i64 %x, 1
           ret i64 %target, !taroo.pc !{i64 8192})",
        R"(%x = call i64 @__taroo_read_64(ptr %mem, i64 32768)
           %bit = icmp ne i64 %x, 0
           %target = select i1 %bit, i64 4096, i64 4120
           ret i64 %target, !taroo.pc !{i64 8192})"}) {
        auto options = dispatch_options();
        options.dispatch_choices_at.emplace(8192, 8192);
        auto memory = input_state();
        auto result = run_dispatch(body, memory, options);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, devirt::EvalStop::Unsupported);
        EXPECT_TRUE(result->dispatch_choices_taken.empty());
        EXPECT_TRUE(result->guards.empty());
    }
}

TEST(DevirtDispatchChoice, SelectedTargetBindingsCarryIntoSubsequentMemoryReads) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto entry = input_state();
    for (auto [address, value] : {std::pair{4096u, 41u}, {4120u, 42u}, {4320u, 43u}})
        entry.write(address, 8, value);
    auto options = dispatch_options();
    for (unsigned choice = 0; choice < 3; ++choice) {
        auto memory = entry;
        options.indexed_choices = {choice};
        auto first = run_dispatch(sparse_target, memory, options);
        ASSERT_TRUE(first);
        ASSERT_EQ(first->stop, devirt::EvalStop::Dispatch);
        auto successor_options = dispatch_options();
        auto second = run_dispatch(R"(
            %saved = call i64 @__taroo_read_64(ptr %mem, i64 36880)
            %value = call i64 @__taroo_read_64(ptr %mem, i64 %saved)
            call void @__taroo_write_64(ptr %mem, i64 36872, i64 %value)
            ret i64 123
        )", memory, successor_options);
        ASSERT_TRUE(second);
        EXPECT_EQ(second->stop, devirt::EvalStop::Returned);
        EXPECT_EQ(second->indexed_choices_taken, 0u);
        ASSERT_EQ(second->reads.size(), 2u);
        EXPECT_EQ(second->reads[1].first, first->next);
        EXPECT_EQ(memory.read(0x9008, 8), 41u + choice);
        for (unsigned seed = 0; seed < 16; ++seed) if (selected(first->guards, seed)) {
            auto payload = sample(first->semantic_writes[0].value, seed);
            ASSERT_TRUE(payload);
            EXPECT_EQ(payload->getZExtValue(), seed);
        }
    }
}

TEST(DevirtDispatchChoice, ExplicitMemoryWriteChoosesOneAddressAndKeepsItsGuard) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr std::string_view body = R"(
        %x = call i64 @__taroo_read_64(ptr %mem, i64 32768)
        call void @__taroo_write_64(ptr %mem, i64 %x, i64 55), !taroo.pc !{i64 8192}
        ret i64 123
    )";
    auto options = dispatch_options();
    options.memory_choices_at.emplace(8193, 36864);
    auto memory = input_state();
    memory.write(36872, 8, 99);
    auto unmatched = run_dispatch(body, memory, options);
    ASSERT_TRUE(unmatched);
    EXPECT_EQ(unmatched->stop, devirt::EvalStop::Unknown);
    EXPECT_TRUE(unmatched->memory_choices_taken.empty());
    EXPECT_TRUE(unmatched->semantic_writes.empty());
    options.memory_choices_at.emplace(8192, 36864);
    memory = input_state(); memory.write(36872, 8, 99);
    auto result = run_dispatch(body, memory, options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop, devirt::EvalStop::Returned);
    ASSERT_EQ(result->guards.size(), 1u);
    EXPECT_TRUE(selected(result->guards, 36864));
    EXPECT_FALSE(selected(result->guards, 36872));
    EXPECT_EQ(result->memory_choices_taken,
              (std::vector<std::pair<std::uint64_t,std::uint64_t>>{{8192,36864}}));
    ASSERT_EQ(result->semantic_writes.size(), 1u);
    EXPECT_EQ(memory.read(36864, 8), 55u);
    EXPECT_EQ(memory.read(36872, 8), 99u);
    EXPECT_EQ(result->memory_accesses.size(), 2u);
    EXPECT_EQ(result->indexed_choices_taken, 0u);
}

TEST(DevirtDispatchChoice, ExplicitMemoryReadUsesSelectedValueAndRejectsConflicts) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto options = dispatch_options();
    options.memory_choices_at.emplace(8192, 36864);
    auto memory = input_state(); memory.write(36864, 8, 77);
    auto result = run_dispatch(R"(
        %x = call i64 @__taroo_read_64(ptr %mem, i64 32768)
        %value = call i64 @__taroo_read_64(ptr %mem, i64 %x), !taroo.pc !{i64 8192}
        call void @__taroo_write_64(ptr %mem, i64 36872, i64 %value)
        ret i64 123
    )", memory, options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop, devirt::EvalStop::Returned);
    ASSERT_EQ(result->guards.size(), 1u);
    EXPECT_TRUE(selected(result->guards, 36864));
    EXPECT_EQ(memory.read(36872, 8), 77u);
    for (auto target : {
        "%target = or i64 %x, 1",
        "%bit = icmp ne i64 %x, 0\n %target = select i1 %bit, i64 4096, i64 4120"}) {
        memory = input_state();
        auto body = std::format(R"(
            %x = call i64 @__taroo_read_64(ptr %mem, i64 32768)
            {}
            call void @__taroo_write_64(ptr %mem, i64 %target, i64 55), !taroo.pc !{{i64 8192}}
            ret i64 123
        )", target);
        auto conflict = run_dispatch(body, memory, options);
        ASSERT_TRUE(conflict);
        EXPECT_EQ(conflict->stop, devirt::EvalStop::Unsupported);
        EXPECT_TRUE(conflict->semantic_writes.empty());
        EXPECT_TRUE(conflict->memory_choices_taken.empty());
    }
}

TEST(DevirtDispatchChoice, AddressAndDispatchReplayShareOneOrderedChoiceStream) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr std::string_view body = R"(
        %x = call i64 @__taroo_read_64(ptr %mem, i64 32768)
        %index = and i64 %x, 1
        %offset = shl i64 %index, 3
        %address = add i64 %offset, 36864
        %read = call i64 @__taroo_read_64(ptr %mem, i64 %address)
        %bit = and i64 %x, 2
        %condition = icmp ne i64 %bit, 0
        %target = select i1 %condition, i64 4096, i64 4120
        ret i64 %target
    )";
    auto entry = input_state();
    entry.write(0x9000, 8, 55); entry.write(0x9008, 8, 66);
    auto options = dispatch_options();
    auto probe = entry;
    auto first_fork = run_dispatch(body, probe, options);
    ASSERT_TRUE(first_fork);
    EXPECT_EQ(first_fork->read_choices, (std::vector<std::uint64_t>{0x9000, 0x9008}));
    for (unsigned address_choice = 0; address_choice < 2; ++address_choice) {
        options.indexed_choices = {address_choice};
        probe = entry;
        auto second_fork = run_dispatch(body, probe, options);
        ASSERT_TRUE(second_fork);
        EXPECT_EQ(second_fork->stop, devirt::EvalStop::DataBranch);
        EXPECT_EQ(second_fork->indexed_choices_taken, 1u);
        EXPECT_EQ(second_fork->read_choices, (std::vector<std::uint64_t>{4096, 4120}));
        for (unsigned dispatch_choice = 0; dispatch_choice < 2; ++dispatch_choice) {
            options.indexed_choices = {address_choice, dispatch_choice};
            auto memory = entry;
            auto path = run_dispatch(body, memory, options);
            ASSERT_TRUE(path);
            EXPECT_EQ(path->stop, devirt::EvalStop::Dispatch);
            EXPECT_EQ(path->indexed_choices_taken, 2u);
            ASSERT_EQ(path->guards.size(), 2u);
            ASSERT_EQ(path->indexed_reads.size(), 1u);
            ASSERT_EQ(path->memory_accesses.size(), 2u);
            for (unsigned seed = 0; seed < 16; ++seed) {
                const bool expected = (seed & 1) == address_choice &&
                    dispatch_choice == (seed & 2 ? 0u : 1u);
                EXPECT_EQ(selected(path->guards, seed), expected);
            }
        }
    }
}

TEST(DevirtDispatchChoice, FaultReturnAndUnmappedTargetsAreNotFiltered) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr std::string_view body = R"(
        %x = call i64 @__taroo_read_64(ptr %mem, i64 32768)
        %bit0 = and i64 %x, 1
        %bit1 = and i64 %x, 2
        %first = icmp ne i64 %bit0, 0
        %second = icmp ne i64 %bit1, 0
        %tail = select i1 %second, i64 123, i64 21845
        %target = select i1 %first, i64 -1, i64 %tail
        ret i64 %target
    )";
    auto image = image::load_raw(std::vector<std::uint8_t>(0x100), Arch::X86_64, 0x1000);
    auto entry = input_state(&image);
    auto options = dispatch_options();
    auto probe = entry;
    auto fork = run_dispatch(body, probe, options);
    ASSERT_TRUE(fork);
    ASSERT_EQ(fork->read_choices, (std::vector<std::uint64_t>{123, 21845, ~0ull}));
    for (unsigned choice = 0; choice < 3; ++choice) {
        options.indexed_choices = {choice};
        auto memory = entry;
        auto path = run_dispatch(body, memory, options);
        ASSERT_TRUE(path);
        EXPECT_EQ(path->stop, choice == 0 ? devirt::EvalStop::Returned : choice == 1 ? devirt::EvalStop::Dispatch : devirt::EvalStop::Fault);
        ASSERT_EQ(path->guards.size(), 1u);
        if (choice == 1) {
            EXPECT_EQ(path->next, 21845u);
            EXPECT_FALSE(image.is_mapped(*path->next));
        }
    }
}

TEST(DevirtDispatchChoice, LimitsDisabledReplayAndUnboundedTargetsStayExplicit) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto entry = input_state();
    for (unsigned mode = 0; mode < 4; ++mode) {
        auto options = dispatch_options();
        if (mode == 0) options.max_read_addresses = 2;
        if (mode == 1) options.fork_indexed_reads = false;
        if (mode == 3) options.indexed_choices = {3};
        auto memory = entry;
        auto path = run_dispatch(mode == 2 ? R"(
            %target = call i64 @__taroo_read_64(ptr %mem, i64 32768)
            ret i64 %target
        )" : sparse_target, memory, options);
        ASSERT_TRUE(path);
        EXPECT_EQ(path->stop, mode == 3 ? devirt::EvalStop::Unsupported : devirt::EvalStop::Unknown);
        EXPECT_EQ(path->indexed_choices_taken, 0u);
        EXPECT_TRUE(path->read_choices.empty());
    }
}

TEST(DevirtDispatchChoice, MaskOnlyJoinCubeKeepsAllCandidatesAndInvalidSuccessors) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto image = image::load_raw(std::vector<std::uint8_t>(0x100), Arch::X86_64, 0x1000);
    devirt::ByteStore memory(&image);
    llvm::KnownBits known(64);
    known.Zero = llvm::APInt(64, 0xfffffffe7fff960full);
    known.One = llvm::APInt(64, 0x180006800ull);
    memory.write_bits(0x8000, known, "mask-only CFG join");
    constexpr std::string_view body = R"(
        %target = call i64 @__taroo_read_64(ptr %mem, i64 32768)
        ret i64 %target
    )";
    auto options = dispatch_options();
    auto probe = memory;
    auto fork = run_dispatch(body, probe, options);
    ASSERT_TRUE(fork);
    ASSERT_EQ(fork->stop, devirt::EvalStop::DataBranch);
    ASSERT_EQ(fork->read_choices.size(), 32u);
    for (auto actual : {0x1800068a0ull, 0x180006910ull, 0x180006970ull})
        EXPECT_TRUE(std::ranges::binary_search(fork->read_choices, actual));
    EXPECT_TRUE(std::ranges::binary_search(fork->read_choices, 0x180006800ull));
    options.indexed_choices = {0};
    auto invalid = run_dispatch(body, probe, options);
    ASSERT_TRUE(invalid);
    EXPECT_EQ(invalid->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(invalid->next, 0x180006800ull);
    EXPECT_FALSE(image.is_mapped(*invalid->next));
    devirt::GuestRecoveryOptions recovery;
    recovery.eval.max_read_addresses = 32;
    auto cfg = devirt::recover_guest_cfg([&](auto at, auto &state, const auto &eval) -> Result<devirt::EvalResult> {
        if (at == 0x1000) return run_dispatch(body, state, eval);
        if (at == 0x1800068a0 || at == 0x180006910 || at == 0x180006970) {
            devirt::EvalResult result; result.stop = devirt::EvalStop::Returned; return result;
        }
        return make_error(ErrorCode::Unsupported, "unmapped or unsupported indirect successor");
    }, image, 0x1000, memory, recovery);
    ASSERT_TRUE(cfg);
    EXPECT_FALSE(cfg->exploration_complete);
    EXPECT_EQ(cfg->instructions[0].edges.size(), 32u);
    EXPECT_EQ(cfg->unresolved.size(), 29u);
}

TEST(DevirtDispatchChoice, PoisonAndUnsafeFreezeCannotInventBoundedControlDomains) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (auto body : {R"(
            %target = and i64 poison, 3
            ret i64 %target
        )", R"(
            %masked = and i64 poison, 3
            %target = freeze i64 %masked
            ret i64 %target
        )"}) {
        devirt::ByteStore memory;
        auto result = run_dispatch(body, memory, dispatch_options());
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, devirt::EvalStop::Unknown);
        EXPECT_TRUE(result->read_choices.empty());
        EXPECT_FALSE(result->fork_expression);
    }
}
