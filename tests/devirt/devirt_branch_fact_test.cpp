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
Result<devirt::EvalResult> branch_fact_ir(std::string_view body, devirt::ByteStore &memory,
                                        const devirt::EvalOptions &options) {
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(std::format(R"(
        declare i8 @__taroo_read_8(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {{ {} }})", body), diagnostic, context);
    if (!module || llvm::verifyModule(*module))
        return make_error(ErrorCode::Internal, "invalid branch-fact test IR");
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}

devirt::ByteStore branch_memory() {
    devirt::ByteStore memory;
    (void)memory.semantic_value(0x2000, 1);
    for (unsigned i = 0; i < 8; ++i) memory.write(0x1000 + 4 * i, 1, 30 + i);
    return memory;
}

devirt::EvalOptions branch_options(bool take, bool capture = true) {
    devirt::EvalOptions options;
    options.capture_semantics = capture;
    options.capture_memory_effects = capture;
    options.fork_indexed_reads = true;
    options.max_read_addresses = 16;
    options.branch_choices = {take};
    return options;
}

std::string indexed_body(std::string_view predicate) {
    return std::format(R"(
        %x = call i8 @__taroo_read_8(ptr %mem, i64 8192)
        %k = and i8 %x, 7
        {}
        br i1 %condition, label %yes, label %no
    yes:
        br label %lookup
    no:
        br label %lookup
    lookup:
        %wide = zext i8 %k to i64
        %scaled = mul i64 %wide, 4
        %address = add i64 %scaled, 4096
        %byte = call i8 @__taroo_read_8(ptr %mem, i64 %address)
        %result = zext i8 %byte to i64
        ret i64 %result)", predicate);
}

bool guard_accepts(const devirt::EvalResult &result, unsigned value) {
    for (const auto &guard : result.guards) {
        std::map<std::uint64_t, llvm::APInt> inputs;
        for (const auto &input : guard.inputs()) {
            if (input.opaque || input.address != 0x2000) return false;
            inputs.emplace(input.id, llvm::APInt(input.width, value));
        }
        auto actual = guard.evaluate(inputs);
        if (!actual || actual->isZero()) return false;
    }
    return true;
}
}

TEST(DevirtBranchFacts, ComparisonRemovesOnlyContradictoryIndexedCandidate) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    const auto body = indexed_body("%condition = icmp ule i8 %k, 6");
    for (bool capture : {false, true}) {
        auto memory = branch_memory();
        auto options = branch_options(true, capture);
        auto probe = branch_fact_ir(body, memory, options);
        ASSERT_TRUE(probe);
        ASSERT_EQ(probe->stop, devirt::EvalStop::DataBranch);
        EXPECT_EQ(probe->read_choices, (std::vector<std::uint64_t>{4096, 4100, 4104, 4108, 4112, 4116, 4120}));
        EXPECT_EQ(probe->branches_taken, 1u);
        for (unsigned choice = 0; choice < 7; ++choice) {
            memory = branch_memory();
            options.indexed_choices = {choice};
            auto result = branch_fact_ir(body, memory, options);
            ASSERT_TRUE(result);
            EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
            EXPECT_EQ(result->next, 30u + choice);
            EXPECT_EQ(result->indexed_choices_taken, 1u);
            if (capture)
                for (unsigned input = 0; input < 256; ++input)
                    EXPECT_EQ(guard_accepts(*result, input), (input & 7) == choice);
        }
    }
}

TEST(DevirtBranchFacts, OppositeComparisonPathRetainsTheSeventhIndex) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto memory = branch_memory();
    auto result = branch_fact_ir(indexed_body("%condition = icmp ule i8 %k, 6"), memory, branch_options(false));
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(result->next, 37u);
    EXPECT_EQ(result->branches_taken, 1u);
    EXPECT_EQ(result->indexed_choices_taken, 0u);
    for (unsigned input = 0; input < 256; ++input)
        EXPECT_EQ(guard_accepts(*result, input), (input & 7) == 7);
}

TEST(DevirtBranchFacts, RepeatedAndOppositeConditionsCannotForceContradictoryPath) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto body = R"(
        %x = call i8 @__taroo_read_8(ptr %mem, i64 8192)
        %k = and i8 %x, 7
        %condition = icmp ule i8 %k, 6
        br i1 %condition, label %yes, label %outside
    yes:
        %opposite = xor i1 %condition, true
        br i1 %opposite, label %bad, label %inside
    bad:
        ret i64 -1
    inside:
        ret i64 100
    outside:
        ret i64 200)";
    auto memory = branch_memory();
    auto options = branch_options(true);
    options.branch_choices = {true, true};
    auto result = branch_fact_ir(body, memory, options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(result->next, 100u);
    EXPECT_EQ(result->branches_taken, 1u);
}

TEST(DevirtBranchFacts, UnsafePoisonAndFreezePredicatesKeepAllCandidates) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (const auto predicate : {
             "%condition = freeze i1 poison",
             "%overflow = add nsw i8 %x, 1\n %condition = icmp slt i8 %overflow, 0"}) {
        auto memory = branch_memory();
        auto result = branch_fact_ir(indexed_body(predicate), memory, branch_options(true));
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, devirt::EvalStop::DataBranch);
        EXPECT_EQ(result->read_choices, (std::vector<std::uint64_t>{4096, 4100, 4104, 4108, 4112, 4116, 4120, 4124}));
    }
}

TEST(DevirtBranchFacts, IndependentComparisonDoesNotRestrictUnrelatedIndex) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto memory = branch_memory();
    (void)memory.semantic_value(0x2001, 1);
    auto result = branch_fact_ir(indexed_body(R"(
        %y = call i8 @__taroo_read_8(ptr %mem, i64 8193)
        %other = and i8 %y, 7
        %condition = icmp ule i8 %other, 6)"), memory, branch_options(true));
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop, devirt::EvalStop::DataBranch);
    EXPECT_EQ(result->read_choices.size(), 8u);
}

TEST(DevirtBranchFacts, IndirectDispatchUsesTheSameConservativeContradictionCheck) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto body = R"(
        %x = call i8 @__taroo_read_8(ptr %mem, i64 8192)
        %k = and i8 %x, 7
        %condition = icmp ule i8 %k, 6
        br i1 %condition, label %yes, label %no
    yes:
        %wide = zext i8 %k to i64
        %scaled = mul i64 %wide, 4
        %target = add i64 %scaled, 4096
        ret i64 %target
    no:
        ret i64 100)";
    auto memory = branch_memory();
    auto result = branch_fact_ir(body, memory, branch_options(true));
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop, devirt::EvalStop::DataBranch);
    EXPECT_EQ(result->read_choices, (std::vector<std::uint64_t>{4096, 4100, 4104, 4108, 4112, 4116, 4120}));
}

namespace {
constexpr auto branch_fact_first_handler = R"(
    %x = call i8 @__taroo_read_8(ptr %mem, i64 8192)
    %k = and i8 %x, 7
    %condition = icmp ule i8 %k, 6
    br i1 %condition, label %yes, label %no
yes:
    ret i64 100
no:
    ret i64 200)";

constexpr auto branch_fact_second_handler = R"(
    %x = call i8 @__taroo_read_8(ptr %mem, i64 8192)
    %k = and i8 %x, 7
    %wide = zext i8 %k to i64
    %scaled = mul i64 %wide, 4
    %address = add i64 %scaled, 4096
    %byte = call i8 @__taroo_read_8(ptr %mem, i64 %address)
    %result = zext i8 %byte to i64
    ret i64 %result)";
}

TEST(DevirtBranchFacts, PathFactsPersistAcrossIndependentHandlerModules) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (bool take : {false, true}) {
        auto memory = branch_memory();
        auto first = branch_fact_ir(branch_fact_first_handler, memory, branch_options(take));
        ASSERT_TRUE(first);
        ASSERT_EQ(first->stop, devirt::EvalStop::Dispatch);
        EXPECT_EQ(first->next, take ? 100u : 200u);
        auto options = branch_options(take);
        options.branch_choices.clear();
        // The previous LLVM module/context has been destroyed; only immutable
        // expression IDs in this ByteStore may carry the path equality.
        auto second = branch_fact_ir(branch_fact_second_handler, memory, options);
        ASSERT_TRUE(second);
        EXPECT_EQ(second->branches_taken, 0u);
        if (take) {
            EXPECT_EQ(second->stop, devirt::EvalStop::DataBranch);
            EXPECT_EQ(second->read_choices, (std::vector<std::uint64_t>{4096, 4100, 4104, 4108, 4112, 4116, 4120}));
        } else {
            EXPECT_EQ(second->stop, devirt::EvalStop::Dispatch);
            EXPECT_EQ(second->next, 37u);
        }
        // A later write creates a new value at the same physical address. A
        // predicate about its old immutable input must not constrain it.
        memory.write(0x2000, 1, 7);
        auto changed = branch_fact_ir(branch_fact_second_handler, memory, options);
        ASSERT_TRUE(changed);
        EXPECT_EQ(changed->stop, devirt::EvalStop::Dispatch);
        EXPECT_EQ(changed->next, 37u);
    }
}

TEST(DevirtBranchFacts, SiblingJoinAndBlockRestartDropIncomingPredicateAssumptions) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto original = branch_memory();
    auto yes = original, no = original;
    auto yes_result = branch_fact_ir(branch_fact_first_handler, yes, branch_options(true));
    auto no_result = branch_fact_ir(branch_fact_first_handler, no, branch_options(false));
    ASSERT_TRUE(yes_result);
    ASSERT_TRUE(no_result);
    ASSERT_EQ(yes_result->next, 100u);
    ASSERT_EQ(no_result->next, 200u);
    auto joined = yes;
    EXPECT_TRUE(joined.widen_with(no));
    auto restarted = yes;
    restarted.begin_semantic_block();
    auto options = branch_options(true);
    options.branch_choices.clear();
    for (auto *memory : {&joined, &restarted}) {
        auto result = branch_fact_ir(branch_fact_second_handler, *memory, options);
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, devirt::EvalStop::DataBranch);
        EXPECT_EQ(result->read_choices, (std::vector<std::uint64_t>{4096, 4100, 4104, 4108, 4112, 4116, 4120, 4124}));
        EXPECT_EQ(result->branches_taken, 0u);
    }
}


TEST(DevirtBranchFacts, IndexedChoiceEqualityRestrictsLaterTableAcrossHandlers) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    const auto first_body = R"(
        %x = call i8 @__taroo_read_8(ptr %mem, i64 8192)
        %k = and i8 %x, 7
        %c = icmp ule i8 %k, 6
        %address = select i1 %c, i64 12288, i64 12296
        %v = call i8 @__taroo_read_8(ptr %mem, i64 %address)
        ret i64 100)";
    auto entry = branch_memory();
    entry.write(12288, 1, 10); entry.write(12296, 1, 20);
    auto inside = entry, outside = entry;
    for (unsigned choice = 0; choice < 2; ++choice) {
        auto &memory = choice ? outside : inside;
        auto options = branch_options(true);
        options.branch_choices.clear();
        options.indexed_choices = {choice};
        auto first = branch_fact_ir(first_body, memory, options);
        ASSERT_TRUE(first);
        ASSERT_EQ(first->stop, devirt::EvalStop::Dispatch);
        ASSERT_EQ(first->indexed_choices_taken, 1u);
        options.indexed_choices.clear();
        auto second = branch_fact_ir(branch_fact_second_handler, memory, options);
        ASSERT_TRUE(second);
        if (!choice) {
            EXPECT_EQ(second->stop, devirt::EvalStop::DataBranch);
            EXPECT_EQ(second->read_choices, (std::vector<std::uint64_t>{4096,4100,4104,4108,4112,4116,4120}));
        } else {
            EXPECT_EQ(second->stop, devirt::EvalStop::Dispatch);
            EXPECT_EQ(second->next, 37u);
        }
        for (unsigned input = 0; input < 256; ++input)
            EXPECT_EQ(guard_accepts(*first, input), ((input & 7) == 7) == (choice == 1));
    }
    EXPECT_TRUE(inside.widen_with(outside));
    auto options = branch_options(true); options.branch_choices.clear();
    auto joined = branch_fact_ir(branch_fact_second_handler, inside, options);
    ASSERT_TRUE(joined);
    EXPECT_EQ(joined->read_choices.size(), 8u);
}

TEST(DevirtBranchFacts, UndefinedIndexedPredicateCannotProveLaterCandidateImpossible) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto memory = branch_memory();
    memory.write(12288, 1, 10); memory.write(12296, 1, 20);
    const auto first_body = R"(
        %x = call i8 @__taroo_read_8(ptr %mem, i64 8192)
        %overflow = add nsw i8 %x, 127
        %c = icmp slt i8 %overflow, 0
        %address = select i1 %c, i64 12288, i64 12296
        %v = call i8 @__taroo_read_8(ptr %mem, i64 %address)
        ret i64 100)";
    auto options = branch_options(true); options.branch_choices.clear(); options.indexed_choices = {0};
    auto first = branch_fact_ir(first_body, memory, options);
    ASSERT_TRUE(first);
    ASSERT_EQ(first->stop, devirt::EvalStop::Dispatch);
    options.indexed_choices.clear();
    auto second = branch_fact_ir(branch_fact_second_handler, memory, options);
    ASSERT_TRUE(second);
    EXPECT_EQ(second->read_choices.size(), 8u);
}

TEST(DevirtBranchFacts, UnsafeAffineMasksCannotBorrowAnUnrelatedCheckedEqualityCertificate) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto memory = branch_memory();
    (void)memory.semantic_value(0x2100, 1);
    for (unsigned i = 0; i < 8; ++i) memory.write(12288 + 127 + i, 1, 10 + i);
    const auto first_body = R"(
        %x = call i8 @__taroo_read_8(ptr %mem, i64 8192)
        %y = call i8 @__taroo_read_8(ptr %mem, i64 8448)
        %kx = and i8 %x, 7
        %ky = and i8 %y, 7
        %equal = icmp eq i8 %kx, %ky
        br i1 %equal, label %yes, label %no
    yes:
        %overflow = add nsw i8 %kx, 127
        %wide = zext i8 %overflow to i64
        %address = add i64 %wide, 12288
        %v = call i8 @__taroo_read_8(ptr %mem, i64 %address)
        ret i64 100
    no:
        ret i64 200)";
    auto options = branch_options(true);
    options.indexed_choices = {1};
    auto first = branch_fact_ir(first_body, memory, options);
    ASSERT_TRUE(first);
    ASSERT_EQ(first->stop, devirt::EvalStop::Dispatch);
    ASSERT_EQ(first->next, 100u);
    ASSERT_EQ(first->indexed_choices_taken, 1u);
    options.branch_choices.clear(); options.indexed_choices.clear();
    // The Boolean equality is defined, but the selected affine address can
    // overflow its nsw addition. Its legacy backward masks must not become
    // certified merely because another checked predicate exists. In the old
    // filter x's unsafe low bits combined with x==y to prune y's alternatives.
    const auto second_body = R"(
        %y = call i8 @__taroo_read_8(ptr %mem, i64 8448)
        %ky = and i8 %y, 7
        %wide = zext i8 %ky to i64
        %scaled = mul i64 %wide, 4
        %address = add i64 %scaled, 4096
        %v = call i8 @__taroo_read_8(ptr %mem, i64 %address)
        %result = zext i8 %v to i64
        ret i64 %result)";
    auto second = branch_fact_ir(second_body, memory, options);
    ASSERT_TRUE(second);
    EXPECT_EQ(second->stop, devirt::EvalStop::DataBranch);
    EXPECT_EQ(second->read_choices,
        (std::vector<std::uint64_t>{4096, 4100, 4104, 4108, 4112, 4116, 4120, 4124}));
}
