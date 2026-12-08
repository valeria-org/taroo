#include "taroo/devirt/eval.hpp"
#include "taroo/lift/state.hpp"
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <gtest/gtest.h>
#include <format>
#include <map>

using namespace taroo;

namespace {
Result<devirt::EvalResult> equality_ir(std::string_view body, devirt::ByteStore &memory,
                                     const devirt::EvalOptions &options) {
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(std::format(R"(
        declare i8 @__taroo_read_8(ptr, i64)
        declare i64 @__taroo_read_64(ptr, i64)
        declare i64 @llvm.fshl.i64(i64, i64, i64)
        declare void @__taroo_fault()
        define i64 @region(ptr %state, ptr %mem) {{ {} }})", body), diagnostic, context);
    if (!module || llvm::verifyModule(*module))
        return make_error(ErrorCode::Internal, "invalid branch equality test IR");
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}

devirt::EvalOptions equality_options(std::vector<bool> choices) {
    devirt::EvalOptions options;
    options.seed_return_address = false;
    options.capture_semantics = true;
    options.fork_indexed_reads = true;
    options.max_read_addresses = 256;
    options.branch_choices = std::move(choices);
    return options;
}

bool accepts(const devirt::EvalResult &result, std::uint64_t value) {
    for (const auto &guard : result.guards) {
        std::map<std::uint64_t, llvm::APInt> inputs;
        for (const auto &input : guard.inputs()) {
            if (input.opaque || input.address != 8192) return false;
            inputs.emplace(input.id, llvm::APInt(input.width, value));
        }
        const auto actual = guard.evaluate(inputs);
        if (!actual || actual->isZero()) return false;
    }
    return true;
}

std::string lookup_body(std::string_view definitions, std::string_view comparison) {
    return std::format(R"(
        %x = call i8 @__taroo_read_8(ptr %mem, i64 8192)
        %k = and i8 %x, 7
        {}
        %condition = icmp {} 
        br i1 %condition, label %yes, label %no
    yes:
        br label %lookup
    no:
        br label %lookup
    lookup:
        %wide = zext i8 %k to i64
        %address = add i64 %wide, 4096
        %v = call i8 @__taroo_read_8(ptr %mem, i64 %address)
        %result = zext i8 %v to i64
        ret i64 %result)", definitions, comparison);
}

devirt::ByteStore table_memory() {
    devirt::ByteStore memory;
    (void)memory.semantic_value(8192, 1);
    for (unsigned i = 0; i < 8; ++i) memory.write(4096 + i, 1, 30 + i);
    return memory;
}
}

TEST(DevirtBranchEquality, EqualConstantAndInverseArithmeticSelectOnlyTheProvedIndex) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (const auto comparison : {"eq i8 %affine, 10", "eq i8 10, %affine", "ne i8 %affine, 10"}) {
        const bool take = std::string_view(comparison).starts_with("eq");
        auto memory = table_memory();
        auto result = equality_ir(lookup_body("%xor = xor i8 %k, 5\n %affine = add i8 %xor, 3",
                                              comparison), memory, equality_options({take}));
        ASSERT_TRUE(result);
        ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch);
        EXPECT_EQ(result->next, 32u); // (k xor 5)+3 == 10 => k == 2.
        EXPECT_EQ(result->branches_taken, 1u);
        EXPECT_EQ(result->indexed_choices_taken, 0u);
        for (unsigned x = 0; x < 256; ++x) EXPECT_EQ(accepts(*result, x), (x & 7) == 2);
    }
}

TEST(DevirtBranchEquality, OppositePathsRetainEveryUnequalIndex) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (const auto comparison : {"eq i8 %k, 2", "ne i8 %k, 2"}) {
        auto memory = table_memory();
        const bool take = std::string_view(comparison).starts_with("ne");
        auto result = equality_ir(lookup_body("", comparison), memory, equality_options({take}));
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, devirt::EvalStop::DataBranch);
        EXPECT_EQ(result->read_choices, (std::vector<std::uint64_t>{4096,4097,4099,4100,4101,4102,4103}));
        for (unsigned x = 0; x < 256; ++x) EXPECT_EQ(accepts(*result, x), (x & 7) != 2);
    }
}

TEST(DevirtBranchEquality, NegativeConstantUsesItsBitPatternAndOrderedCompareDoesNotBecomeEquality) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (bool equality : {false, true}) {
        devirt::ByteStore memory;
        auto body = std::format(R"(
            %x = call i8 @__taroo_read_8(ptr %mem, i64 8192)
            %first = icmp {} i8 %x, -1
            br i1 %first, label %yes, label %no
        yes:
            %second = icmp eq i8 %x, -1
            br i1 %second, label %equal, label %different
        equal: ret i64 100
        different: ret i64 200
        no: ret i64 300)", equality ? "eq" : "slt");
        auto result = equality_ir(body, memory, equality_options({true}));
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, equality ? devirt::EvalStop::Dispatch : devirt::EvalStop::DataBranch);
        if (equality) {
            EXPECT_EQ(result->next, 100u);
            EXPECT_EQ(result->branches_taken, 1u);
            for (unsigned x = 0; x < 256; ++x) EXPECT_EQ(accepts(*result, x), x == 255);
        }
    }
}

TEST(DevirtBranchEquality, PoisonAndUnsafeFreezeCannotCertifyAnOperandEquality) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (const auto definitions : {
             "%v = add nsw i8 %x, 1",
             "%v = add i8 %x, poison",
             "%overflow = add nsw i8 %x, 1\n %v = freeze i8 %overflow",
             "%frozen = freeze i8 poison\n %v = add i8 %x, %frozen"}) {
        devirt::ByteStore memory;
        auto body = std::format(R"(
            %x = call i8 @__taroo_read_8(ptr %mem, i64 8192)
            {}
            %first = icmp eq i8 %v, 0
            br i1 %first, label %yes, label %no
        yes:
            %second = icmp eq i8 %x, -1
            br i1 %second, label %equal, label %different
        equal: ret i64 100
        different: ret i64 200
        no: ret i64 300)", definitions);
        auto result = equality_ir(body, memory, equality_options({true}));
        ASSERT_TRUE(result);
        EXPECT_EQ(result->stop, devirt::EvalStop::DataBranch) << definitions;
        EXPECT_EQ(result->branches_taken, 1u);
    }
}

TEST(DevirtBranchEquality, UnsupportedDefinednessFormAndVariableComparisonStayConservative) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    auto result = equality_ir(R"(
        %x = call i8 @__taroo_read_8(ptr %mem, i64 8192)
        %v = urem i8 %x, 3
        %first = icmp eq i8 %v, 1
        br i1 %first, label %yes, label %no
    yes:
        %second = icmp eq i8 %v, 2
        br i1 %second, label %two, label %different
    two: ret i64 200
    different: ret i64 300
    no: ret i64 100)", memory, equality_options({true}));
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop, devirt::EvalStop::DataBranch);
    EXPECT_EQ(result->branches_taken, 1u);
    memory = table_memory();
    auto variable = equality_ir(lookup_body(
        "%y = call i8 @__taroo_read_8(ptr %mem, i64 8193)\n %other = and i8 %y, 7",
        "eq i8 %k, %other"), memory, equality_options({true}));
    ASSERT_TRUE(variable);
    EXPECT_EQ(variable->stop, devirt::EvalStop::DataBranch);
    EXPECT_EQ(variable->read_choices.size(), 8u);
}

namespace {
// Literal arithmetic/branches of the native cookie check at 0x180023050,
// preceded by the epilogue's XOR with its frame RSP. The failure marker models
// reaching the genuine failure helper, without assigning any host import result.
constexpr auto cookie_body = R"(
    %saved = call i64 @__taroo_read_64(ptr %mem, i64 8192)
    %cookie = xor i64 %saved, 2147352400
    %delta = add i64 %cookie, -47936899621426
    %mismatch = icmp ne i64 %delta, 0
    br i1 %mismatch, label %failure, label %equal
equal:
    %rotated = call i64 @llvm.fshl.i64(i64 %cookie, i64 %cookie, i64 16)
    %low = trunc i64 %rotated to i16
    %bad_high = icmp ne i16 %low, 0
    br i1 %bad_high, label %failure, label %ok
failure:
    call void @__taroo_fault()
    ret i64 -1
ok:
    ret i64 100)";
}

TEST(DevirtBranchEquality, CookieEqualityRulesOutTheSecondFailureButRetainsUnknownMismatch) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    auto equal_memory = memory;
    auto equal = equality_ir(cookie_body, equal_memory, equality_options({false, true}));
    ASSERT_TRUE(equal);
    ASSERT_EQ(equal->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(equal->next, 100u);
    EXPECT_EQ(equal->branches_taken, 1u);
    constexpr std::uint64_t saved_cookie = 0x2b992ddfa232ull ^ 0x7ffdff50ull;
    EXPECT_TRUE(accepts(*equal, saved_cookie));
    EXPECT_FALSE(accepts(*equal, saved_cookie ^ 1));
    auto mismatch = equality_ir(cookie_body, memory, equality_options({true}));
    ASSERT_TRUE(mismatch);
    EXPECT_EQ(mismatch->stop, devirt::EvalStop::Fault);
    EXPECT_EQ(mismatch->branches_taken, 1u);
    EXPECT_TRUE(accepts(*mismatch, saved_cookie ^ 1));
    EXPECT_FALSE(accepts(*mismatch, saved_cookie));
}

TEST(DevirtBranchEquality, EqualityPersistsAcrossHandlersButCannotConstrainAnOverwrittenValue) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto memory = table_memory();
    auto first = equality_ir(R"(
        %x = call i8 @__taroo_read_8(ptr %mem, i64 8192)
        %k = and i8 %x, 7
        %c = icmp eq i8 %k, 2
        br i1 %c, label %yes, label %no
    yes: ret i64 100
    no: ret i64 200)", memory, equality_options({true}));
    ASSERT_TRUE(first);
    ASSERT_EQ(first->stop, devirt::EvalStop::Dispatch);
    const auto second_body = R"(
        %x = call i8 @__taroo_read_8(ptr %mem, i64 8192)
        %k = and i8 %x, 7
        %wide = zext i8 %k to i64
        %address = add i64 %wide, 4096
        %v = call i8 @__taroo_read_8(ptr %mem, i64 %address)
        %result = zext i8 %v to i64
        ret i64 %result)";
    auto sibling = table_memory();
    auto joined = memory;
    EXPECT_TRUE(joined.widen_with(sibling));
    auto all = equality_ir(second_body, joined, equality_options({}));
    ASSERT_TRUE(all);
    EXPECT_EQ(all->stop, devirt::EvalStop::DataBranch);
    EXPECT_EQ(all->read_choices.size(), 8u);
    auto second = equality_ir(second_body, memory, equality_options({}));
    ASSERT_TRUE(second);
    EXPECT_EQ(second->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(second->next, 32u);
    memory.write(8192, 1, 7);
    auto changed = equality_ir(second_body, memory, equality_options({}));
    ASSERT_TRUE(changed);
    EXPECT_EQ(changed->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(changed->next, 37u);
}
