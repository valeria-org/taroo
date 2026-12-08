#include "taroo/devirt/eval.hpp"
#include "taroo/lift/state.hpp"
#include "../../src/devirt/symbolic.hpp"
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <format>
#include <iterator>

using namespace taroo;

namespace {
Result<devirt::EvalResult> run_join_ir(std::string_view body, devirt::ByteStore &memory,
                                     devirt::EvalOptions options = {}) {
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(std::format(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {{ {} }}
    )", body), diagnostic, context);
    if (!module || llvm::verifyModule(*module))
        return make_error(ErrorCode::Internal, "invalid join-finite fixture IR");
    options.seed_return_address = false;
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}

std::string stored_observed_pointer(std::string_view subtractand = "%n",
    std::uint64_t multiplier = 0xaaaaaaaaaaaaaaabull) {
    return std::format(R"(
        %a = call i64 @__taroo_read_64(ptr %mem, i64 40960)
        %b = call i64 @__taroo_read_64(ptr %mem, i64 40968)
        %b32 = trunc i64 %b to i32
        %nb32 = xor i32 %b32, -1
        %zero32 = and i32 %nb32, %b32
        %zero = zext i32 %zero32 to i64
        %one = add i64 %zero, 1
        %a8 = trunc i64 %a to i8
        %low = zext i8 %a8 to i64
        %na = xor i64 %a, -1
        %masked = and i64 %na, -2
        %odd = xor i64 %masked, -1
        %wideodd = sext i64 %odd to i128
        %square128 = mul i128 %wideodd, %wideodd
        %square = trunc i128 %square128 to i64
        %sum = add i64 %low, %square
        %n = add i64 %one, %sum
        %wide = zext i64 %n to i128
        %product = mul i128 %wide, {0}
        %upper = lshr i128 %product, 64
        %high = trunc i128 %upper to i64
        %q = lshr i64 %high, 1
        %twice = shl i64 %q, 1
        %triple = add i64 %twice, %q
        %nx = xor i64 {1}, -1
        %rsum = add i64 %nx, %triple
        %r = xor i64 %rsum, -1
        %scaled = shl i64 %r, 3
        %base = add i64 %scaled, 2147352464
        %pointer = add i64 %base, 80
        call void @__taroo_write_64(ptr %mem, i64 36864, i64 %pointer)
        ret i64 123
    )", multiplier, subtractand);
}

devirt::ByteStore join_entry() {
    devirt::ByteStore memory;
    (void)memory.semantic_value(0xa000, 8);
    (void)memory.semantic_value(0xa008, 8);
    return memory;
}
}

TEST(DevirtJoinFinite, DuplicatedVmOperandsStayEqualAndCannotInventAnOutOfBoundsStore) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (bool capture : {false, true}) {
        devirt::ByteStore memory;
        memory.write(0x9000, 8, ~0ull);
        memory.write(0x9008, 8, ~0ull);
        memory.write(0x3018, 8, 0x2b9952225d62ull);
        for (unsigned i = 1; i <= 2; ++i) {
            auto incoming = memory;
            incoming.write(0x9000, 8, ~std::uint64_t{i});
            incoming.write(0x9008, 8, ~std::uint64_t{i});
            ASSERT_TRUE(memory.widen_with(incoming));
        }
        devirt::EvalOptions options;
        options.capture_semantics = capture;
        options.fork_indexed_reads = true;
        const auto body = R"(
            %a = call i64 @__taroo_read_64(ptr %mem, i64 36864)
            %b = call i64 @__taroo_read_64(ptr %mem, i64 36872)
            %both = and i64 %a, %b
            %index = xor i64 %both, -1
            %offset = shl i64 %index, 3
            %address = add i64 %offset, 12288
            %data = call i64 @__taroo_read_64(ptr %mem, i64 40960)
            call void @__taroo_write_64(ptr %mem, i64 %address, i64 %data)
            ret i64 123)";
        auto probe_memory = memory;
        auto probe = run_join_ir(body, probe_memory, options);
        ASSERT_TRUE(probe);
        ASSERT_EQ(probe->stop, devirt::EvalStop::DataBranch);
        EXPECT_EQ(probe->read_choices, (std::vector<std::uint64_t>{0x3000, 0x3008, 0x3010}));
        EXPECT_FALSE(memory.semantic_value(0x9000, 8).exact());
        for (unsigned selected = 0; selected < 3; ++selected) {
            auto selected_memory = memory;
            options.indexed_choices = {selected};
            auto written = run_join_ir(body, selected_memory, options);
            ASSERT_TRUE(written);
            EXPECT_EQ(written->stop, devirt::EvalStop::Dispatch);
            ASSERT_EQ(written->writes.size(), 1u);
            EXPECT_EQ(written->writes.front().address, 0x3000u + 8 * selected);
            EXPECT_EQ(selected_memory.read(0x3018, 8), 0x2b9952225d62ull);
        }
        memory.write(0x9008, 8, ~std::uint64_t{4});
        options.indexed_choices.clear();
        auto changed = run_join_ir(R"(
            %a = call i64 @__taroo_read_64(ptr %mem, i64 36864)
            %b = call i64 @__taroo_read_64(ptr %mem, i64 36872)
            %both = and i64 %a, %b
            %result = xor i64 %both, -1
            ret i64 %result)", memory, options);
        ASSERT_TRUE(changed);
        EXPECT_EQ(changed->read_choices, (std::vector<std::uint64_t>{4, 5, 6}));
    }
}

TEST(DevirtJoinFinite, EqualValueSetsDoNotProveDuplicatedOperands) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    memory.write(0x9000, 8, 0);
    memory.write(0x9008, 8, 1);
    auto incoming = memory;
    incoming.write(0x9000, 8, 1);
    incoming.write(0x9008, 8, 0);
    ASSERT_TRUE(memory.widen_with(incoming));
    devirt::EvalOptions options;
    options.fork_indexed_reads = true;
    auto result = run_join_ir(R"(
        %a = call i64 @__taroo_read_64(ptr %mem, i64 36864)
        %b = call i64 @__taroo_read_64(ptr %mem, i64 36872)
        %result = xor i64 %a, %b
        ret i64 %result)", memory, options);
    ASSERT_TRUE(result);
    // Both actual predecessors have XOR one. In particular, matching
    // marginal sets must never turn this into an equality with XOR zero.
    EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(result->next, 1);
}

TEST(DevirtJoinFinite, DuplicatedNorOperandsDoNotInventZeroOrFour) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    memory.write(0x9000, 8, ~std::uint64_t{1});
    memory.write(0x9008, 8, ~std::uint64_t{1});
    for (std::uint64_t value : {2ull, 3ull, 5ull, 6ull}) {
        auto incoming = memory;
        incoming.write(0x9000, 8, ~value);
        incoming.write(0x9008, 8, ~value);
        ASSERT_TRUE(memory.widen_with(incoming));
    }
    devirt::EvalOptions options;
    options.fork_indexed_reads = true;
    auto result = run_join_ir(R"(
        %a = call i64 @__taroo_read_64(ptr %mem, i64 36864)
        %b = call i64 @__taroo_read_64(ptr %mem, i64 36872)
        %both = or i64 %a, %b
        %result = xor i64 %both, -1
        ret i64 %result)", memory, options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->read_choices, (std::vector<std::uint64_t>{1, 2, 3, 5, 6}));
}

TEST(DevirtJoinFinite, CounterAndScaledOffsetKeepTheirProvenRelation) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    memory.write(0x9000, 8, 0);
    memory.write(0x9008, 8, 8);
    for (std::uint64_t counter = 1; counter < 4; ++counter) {
        auto incoming = memory;
        incoming.write(0x9000, 8, counter);
        incoming.write(0x9008, 8, 8 * (counter + 1));
        ASSERT_TRUE(memory.widen_with(incoming));
    }
    auto result = run_join_ir(R"(
        %counter = call i64 @__taroo_read_64(ptr %mem, i64 36864)
        %offset = call i64 @__taroo_read_64(ptr %mem, i64 36872)
        %next = add i64 %counter, 1
        %expected = shl i64 %next, 3
        %difference = xor i64 %offset, %expected
        ret i64 %difference)", memory);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->next, 0);
    auto duplicate = memory;
    duplicate.write(0x9000, 8, 2);
    duplicate.write(0x9008, 8, 24);
    EXPECT_FALSE(memory.widen_with(duplicate));
}

TEST(DevirtJoinFinite, IncludedValuesCannotPreserveABrokenScaledOffsetRelation) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    memory.write(0x9000, 8, 0);
    memory.write(0x9008, 8, 8);
    for (std::uint64_t counter = 1; counter < 4; ++counter) {
        auto incoming = memory;
        incoming.write(0x9000, 8, counter);
        incoming.write(0x9008, 8, 8 * (counter + 1));
        ASSERT_TRUE(memory.widen_with(incoming));
    }
    auto broken = memory;
    broken.write(0x9000, 8, 1);
    broken.write(0x9008, 8, 32);
    EXPECT_TRUE(memory.widen_with(broken));
    devirt::EvalOptions options;
    options.fork_indexed_reads = true;
    auto result = run_join_ir(R"(
        %counter = call i64 @__taroo_read_64(ptr %mem, i64 36864)
        %offset = call i64 @__taroo_read_64(ptr %mem, i64 36872)
        %scaled = lshr i64 %offset, 3
        %index = sub i64 %scaled, 1
        %difference = xor i64 %index, %counter
        ret i64 %difference)", memory, options);
    ASSERT_TRUE(result);
    EXPECT_TRUE(std::ranges::find(result->read_choices, 2) != result->read_choices.end());
    EXPECT_FALSE(memory.widen_with(broken));
}

TEST(DevirtJoinFinite, FunctionalProofIsCompleteAndRejectsIndependentOrOversizedInputs) {
#if !TAROO_HAS_BITWRIGHT
    GTEST_SKIP();
#else
    devirt::SymbolicArena arena;
    llvm::KnownBits known(64);
    known.Zero = llvm::APInt(64, ~7ull);
    auto base = arena.fresh(known), independent = arena.fresh(known);
    auto function = arena.finite_function(base, (base * base) & base.constant(15));
    ASSERT_TRUE(function);
    ASSERT_EQ(function->size(), 8);
    for (std::uint64_t value = 0; value < 8; ++value)
        EXPECT_EQ(function->at(value), (value * value) & 15);
    EXPECT_FALSE(arena.finite_function(base, independent));
    known.Zero = llvm::APInt(64, ~127ull);
    auto oversized = arena.fresh(known);
    EXPECT_FALSE(arena.finite_function(oversized, oversized + oversized.constant(1)));
#endif
}

TEST(DevirtJoinFinite, PackedSignOperandsKeepTheirSharedConditionWithoutASmallCounter) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    llvm::KnownBits bit(64);
    bit.Zero = llvm::APInt(64, ~1ull);
    memory.write_bits(0xa000, bit, "one-bit input");
    memory.write(0x9000, 8, 0xffffffffffffffffull);
    memory.write(0x9008, 8, 0x39ffffffffffffull);
    auto incoming = memory;
    ASSERT_TRUE(run_join_ir(std::format(R"(
        %input = call i64 @__taroo_read_64(ptr %mem, i64 40960)
        %condition = icmp ne i64 %input, 0
        %left = select i1 %condition, i64 {}, i64 {}
        %right = select i1 %condition, i64 {}, i64 {}
        call void @__taroo_write_64(ptr %mem, i64 36864, i64 %left)
        call void @__taroo_write_64(ptr %mem, i64 36872, i64 %right)
        ret i64 99)", 0xffff7fffffffffffull, 0xffffffffffffffffull,
        0x397fffffffffffull, 0x39ffffffffffffull), incoming));
    ASSERT_TRUE(memory.widen_with(incoming));
    auto result = run_join_ir(R"(
        %left = call i64 @__taroo_read_64(ptr %mem, i64 36864)
        %right = call i64 @__taroo_read_64(ptr %mem, i64 36872)
        %left_byte = lshr i64 %left, 40
        %right_byte = lshr i64 %right, 40
        %difference = xor i64 %left_byte, %right_byte
        %byte = and i64 %difference, 255
        ret i64 %byte)", memory);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->next, 0);
    EXPECT_FALSE(memory.widen_with(incoming));
}

TEST(DevirtJoinFinite, UnalignedCounterCopySurvivesUnrelatedWideDependencies) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    memory.forget(0xa000, 8, "unbounded neighboring data");
    memory.write(0x9010, 8, 3);
    ASSERT_TRUE(run_join_ir(R"(
        %input = call i64 @__taroo_read_64(ptr %mem, i64 40960)
        %bit = and i64 %input, 1
        call void @__taroo_write_64(ptr %mem, i64 36864, i64 %input)
        call void @__taroo_write_64(ptr %mem, i64 36896, i64 %bit)
        call void @__taroo_write_64(ptr %mem, i64 36870, i64 3)
        ret i64 99)", memory));
    auto incoming = memory, two = incoming;
    two.write(0x9010, 8, 2);
    ASSERT_TRUE(incoming.widen_with(two));
    ASSERT_TRUE(run_join_ir(R"(
        %counter = call i64 @__taroo_read_64(ptr %mem, i64 36880)
        call void @__taroo_write_64(ptr %mem, i64 36870, i64 %counter)
        ret i64 99)", incoming));
    ASSERT_TRUE(memory.widen_with(incoming));
    auto result = run_join_ir(R"(
        %copy = call i64 @__taroo_read_64(ptr %mem, i64 36870)
        %counter = call i64 @__taroo_read_64(ptr %mem, i64 36880)
        %different = xor i64 %copy, %counter
        ret i64 %different)", memory);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->next, 0);
    EXPECT_FALSE(memory.widen_with(incoming));
}

TEST(DevirtJoinFinite, UnboundedFlagsKeepCounterDependentZeroFlagAndIndependentBits) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    memory.forget(0xa000, 8, "caller flags");
    memory.write(0x9008, 8, 3);
    const auto flags_ir = R"(
        %input = call i64 @__taroo_read_64(ptr %mem, i64 40960)
        %rest = and i64 %input, -65
        %counter = call i64 @__taroo_read_64(ptr %mem, i64 36872)
        %zero = icmp eq i64 %counter, 0
        %z = zext i1 %zero to i64
        %zf = shl i64 %z, 6
        %flags = or i64 %rest, %zf
        call void @__taroo_write_64(ptr %mem, i64 36864, i64 %flags)
        ret i64 99)";
    ASSERT_TRUE(run_join_ir(flags_ir, memory));
    auto incoming = memory;
    incoming.write(0x9008, 8, 0);
    ASSERT_TRUE(run_join_ir(flags_ir, incoming));
    ASSERT_TRUE(memory.widen_with(incoming));
    auto result = run_join_ir(R"(
        %flags = call i64 @__taroo_read_64(ptr %mem, i64 36864)
        %counter = call i64 @__taroo_read_64(ptr %mem, i64 36872)
        %zero = icmp eq i64 %counter, 0
        %z = zext i1 %zero to i64
        %zf = shl i64 %z, 6
        %actual = and i64 %flags, 64
        %wrong = xor i64 %actual, %zf
        ret i64 %wrong)", memory);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->next, 0);
    const auto flags = memory.semantic_value(0x9000, 8), counter = memory.semantic_value(0x9008, 8);
    for (auto input_value : {0ull, ~0ull, 0x0123456789abcdefull}) for (unsigned selector = 0; selector < 2; ++selector) {
        std::map<std::uint64_t, llvm::APInt> inputs;
        for (const auto &expression : {flags, counter}) for (const auto &input : expression.inputs())
            inputs.insert_or_assign(input.id, llvm::APInt(input.width, input.width == 64 ? input_value : selector));
        const auto actual_flags = flags.evaluate(inputs), actual_counter = counter.evaluate(inputs);
        ASSERT_TRUE(actual_flags); ASSERT_TRUE(actual_counter);
        EXPECT_EQ(actual_flags->getZExtValue() & ~64ull, input_value & ~64ull);
        EXPECT_EQ((actual_flags->getZExtValue() >> 6) & 1, actual_counter->isZero());
    }
    EXPECT_FALSE(memory.widen_with(incoming));
}

TEST(DevirtJoinFinite, OutputDependencyMasksDoNotTreatUnrelatedFlagBitsAsCounterInputs) {
#if !TAROO_HAS_BITWRIGHT
    GTEST_SKIP();
#else
    devirt::SymbolicArena arena;
    auto counter = arena.context.fresh_symbol(1), carry = arena.context.fresh_symbol(1);
    auto wide_counter = counter.zext(64);
    auto flags = wide_counter.bin(devirt::bw::BinOp::Shl, wide_counter.constant(6)) | carry.zext(64);
    auto mask = arena.dependent_bits(flags, counter);
    ASSERT_TRUE(mask);
    EXPECT_EQ(mask->getZExtValue(), 64);
    auto shifted = flags.bin(devirt::bw::BinOp::LShr, flags.constant(3));
    mask = arena.dependent_bits(shifted, counter);
    ASSERT_TRUE(mask);
    EXPECT_EQ(mask->getZExtValue(), 8);
    auto popcount = flags.un(devirt::bw::UnOp::Popcnt);
    mask = arena.dependent_bits(popcount, counter);
    ASSERT_TRUE(mask);
    EXPECT_TRUE((*mask)[0]);
#endif
}

TEST(DevirtJoinFinite, PartialFlagRelationsMustNotDiscardAnIncomingContradictoryFlag) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    memory.forget(0xa000, 8, "caller flags");
    const auto set_flags = R"(
        %input = call i64 @__taroo_read_64(ptr %mem, i64 40960)
        %rest = and i64 %input, -65
        %counter = call i64 @__taroo_read_64(ptr %mem, i64 36872)
        %zero = icmp eq i64 %counter, 0
        %z = zext i1 %zero to i64
        %zf = shl i64 %z, 6
        %flags = or i64 %rest, %zf
        call void @__taroo_write_64(ptr %mem, i64 36864, i64 %flags)
        ret i64 99)";
    memory.write(0x9008, 8, 3);
    ASSERT_TRUE(run_join_ir(set_flags, memory));
    auto zero = memory;
    zero.write(0x9008, 8, 0);
    ASSERT_TRUE(run_join_ir(set_flags, zero));
    ASSERT_TRUE(memory.widen_with(zero));
    auto broken = zero;
    ASSERT_TRUE(run_join_ir(R"(
        %input = call i64 @__taroo_read_64(ptr %mem, i64 40960)
        %flags = and i64 %input, -65
        call void @__taroo_write_64(ptr %mem, i64 36864, i64 %flags)
        ret i64 99)", broken));
    EXPECT_TRUE(memory.widen_with(broken));
    devirt::EvalOptions options;
    options.fork_indexed_reads = true;
    auto result = run_join_ir(R"(
        %flags = call i64 @__taroo_read_64(ptr %mem, i64 36864)
        %counter = call i64 @__taroo_read_64(ptr %mem, i64 36872)
        %actual = and i64 %flags, 64
        %flag = icmp ne i64 %actual, 0
        %zero = icmp eq i64 %counter, 0
        %wrong = xor i1 %flag, %zero
        %result = zext i1 %wrong to i64
        ret i64 %result)", memory, options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->read_choices, (std::vector<std::uint64_t>{0, 1}));
    EXPECT_FALSE(memory.widen_with(broken));
}

TEST(DevirtJoinFinite, IncludedValuesCannotRetainAnEqualityTheIncomingStateBreaks) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    memory.write(0x9000, 8, 0);
    memory.write(0x9008, 8, 0);
    auto together = memory;
    together.write(0x9000, 8, 1);
    together.write(0x9008, 8, 1);
    ASSERT_TRUE(memory.widen_with(together));
    auto split = memory;
    split.write(0x9000, 8, 0);
    split.write(0x9008, 8, 1);
    EXPECT_TRUE(memory.widen_with(split));
    devirt::EvalOptions options;
    options.fork_indexed_reads = true;
    auto result = run_join_ir(R"(
        %a = call i64 @__taroo_read_64(ptr %mem, i64 36864)
        %b = call i64 @__taroo_read_64(ptr %mem, i64 36872)
        %result = xor i64 %a, %b
        ret i64 %result)", memory, options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->read_choices, (std::vector<std::uint64_t>{0, 1}));
    EXPECT_FALSE(memory.widen_with(split));
}

TEST(DevirtJoinFinite, IncludedDuplicatePredecessorsStillReachAFixedPoint) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    memory.write(0x9000, 8, 0);
    memory.write(0x9008, 8, 0);
    auto together = memory;
    together.write(0x9000, 8, 1);
    together.write(0x9008, 8, 1);
    ASSERT_TRUE(memory.widen_with(together));
    const auto before = memory.semantic_value(0x9000, 8).text();
    EXPECT_FALSE(memory.widen_with(together));
    EXPECT_EQ(memory.semantic_value(0x9000, 8).text(), before);
}

TEST(DevirtJoinFinite, DomainSubsumptionAlsoForgetsAChangedDerivedRelation) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    memory.write(0x9000, 8, 0);
    auto one = memory;
    one.write(0x9000, 8, 1);
    ASSERT_TRUE(memory.widen_with(one));
    auto copied = run_join_ir(R"(
        %a = call i64 @__taroo_read_64(ptr %mem, i64 36864)
        %inverse = xor i64 %a, -1
        call void @__taroo_write_64(ptr %mem, i64 36872, i64 %inverse)
        ret i64 123)", memory);
    ASSERT_TRUE(copied);
    auto changed = memory;
    changed.write(0x9000, 8, 0);
    EXPECT_TRUE(memory.widen_with(changed));
    devirt::EvalOptions options;
    options.fork_indexed_reads = true;
    auto result = run_join_ir(R"(
        %a = call i64 @__taroo_read_64(ptr %mem, i64 36864)
        %b = call i64 @__taroo_read_64(ptr %mem, i64 36872)
        %inverse = xor i64 %b, -1
        %result = xor i64 %a, %inverse
        ret i64 %result)", memory, options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->read_choices, (std::vector<std::uint64_t>{0, 1}));
    EXPECT_FALSE(memory.widen_with(changed));
}

#if TAROO_HAS_BITWRIGHT
namespace {
// Exact operation shape captured at VirtualMethod instruction 275, including
// the compound numerator, low-word product and reciprocal division by three.
auto observed_pointer(devirt::SymbolicArena &arena) {
    auto a = arena.fresh(llvm::KnownBits(64));
    auto b = arena.fresh(llvm::KnownBits(64));
    auto c = [&](std::uint64_t v) { return a.constant(v); };
    const auto low_b = b.trunc(32);
    const auto zero = ((~low_b) & low_b).zext(64);
    const auto low_a = a.trunc(8).zext(64).trunc(16).zext(64).trunc(32).zext(64);
    const auto odd = (~((~a) & c(~1ull))).sext(128);
    const auto square = (odd * odd).trunc(64);
    const auto numerator = (zero + c(1)) + (low_a + square);
    const auto product = numerator.zext(128) * numerator.zext(128).constant(0xaaaaaaaaaaaaaaabull);
    const auto high = product.bin(devirt::bw::BinOp::LShr, product.constant(64)).trunc(64);
    const auto quotient = high.bin(devirt::bw::BinOp::LShr, c(1));
    const auto triple = quotient.bin(devirt::bw::BinOp::Shl, c(1)) + quotient;
    const auto remainder = ~((~numerator) + triple);
    return remainder.bin(devirt::bw::BinOp::Shl, c(3)) + c(0x7ffdff90) + c(0x50);
}
}
#endif

TEST(DevirtJoinFinite, ObservedRawPointerHasCertifiedDomainBeforeNormalization) {
#if !TAROO_HAS_BITWRIGHT
    GTEST_SKIP();
#else
    devirt::SymbolicArena arena;
    auto raw = observed_pointer(arena);
    auto normalized = arena.simplify(raw);
    auto raw_values = arena.finite(raw, 16);
    auto normalized_values = arena.finite(normalized, 16);
    ASSERT_TRUE(raw_values);
    ASSERT_TRUE(normalized_values);
    EXPECT_EQ(*raw_values, (std::vector<std::uint64_t>{0x7ffdffe0, 0x7ffdffe8, 0x7ffdfff0}));
    // Earlier bitwright releases rewrote the 3*q affine term into
    // (high & ~1) + (high >> 1), hiding the quotient certificate after
    // normalization; v0.32.36+ preserves the certified domain on both forms.
    EXPECT_EQ(*normalized_values, *raw_values);
#endif
}

TEST(DevirtJoinFinite, WidenPreservesRawCertifiedWordDomainAndReportsExistingAnalyses) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto entry = join_entry(), left = entry, right = entry;
    auto stored = run_join_ir(stored_observed_pointer(), left);
    ASSERT_TRUE(stored);
    ASSERT_EQ(stored->stop, devirt::EvalStop::Dispatch) << stored->detail;
    right.write(0x9000, 8, 0x7ffdffe8);
    EXPECT_TRUE(left.widen_with(right));
    auto domain = left.finite_word_values(0x9000);
    ASSERT_TRUE(domain);
    EXPECT_EQ(*domain, (std::vector<std::uint64_t>{0x7ffdffe0, 0x7ffdffe8, 0x7ffdfff0}));
    devirt::EvalOptions options;
    options.fork_indexed_reads = true;
    options.max_read_addresses = 3;
    auto probe = run_join_ir("%p = call i64 @__taroo_read_64(ptr %mem, i64 36864)\nret i64 %p", left, options);
    ASSERT_TRUE(probe);
    ASSERT_EQ(probe->stop, devirt::EvalStop::DataBranch) << probe->detail;
    EXPECT_EQ(probe->read_choices, (std::vector<std::uint64_t>{0x7ffdffe0, 0x7ffdffe8, 0x7ffdfff0}));
}

TEST(DevirtJoinFinite, InvalidCertificatesOversizedDomainsAndUnknownPredecessorsStayUnbounded) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    const auto oversized = R"(
        %a = call i64 @__taroo_read_64(ptr %mem, i64 40960)
        %r = urem i64 %a, 17
        %scaled = shl i64 %r, 3
        %p = add i64 %scaled, 2147352544
        call void @__taroo_write_64(ptr %mem, i64 36864, i64 %p)
        ret i64 123
    )";
    for (const auto &body : {stored_observed_pointer("%a"),
             stored_observed_pointer("%n", 0xaaaaaaaaaaaaaaaauLL), std::string(oversized),
             stored_observed_pointer()}) {
        SCOPED_TRACE(body);
        auto entry = join_entry(), left = entry, right = entry;
        auto stored = run_join_ir(body, left);
        ASSERT_TRUE(stored);
        if (body == stored_observed_pointer()) right.forget(0x9000, 8, "unknown predecessor");
        else right.write(0x9000, 8, 0x7ffdffe8);
        EXPECT_TRUE(left.widen_with(right));
        devirt::EvalOptions options;
        options.fork_indexed_reads = true;
        options.max_read_addresses = 16;
        auto probe = run_join_ir("%p = call i64 @__taroo_read_64(ptr %mem, i64 36864)\nret i64 %p", left, options);
        ASSERT_TRUE(probe);
        EXPECT_EQ(probe->stop, devirt::EvalStop::Unknown) << probe->detail;
        EXPECT_TRUE(probe->read_choices.empty());
    }
}

TEST(DevirtJoinFinite, AvailableRawAndNormalizedBoundsAreIntersected) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto entry = join_entry(), left = entry, right = entry;
    auto stored = run_join_ir(R"(
        %a = call i64 @__taroo_read_64(ptr %mem, i64 40960)
        %odd = or i64 %a, 1
        %small = and i64 %odd, 3
        %scaled = shl i64 %small, 3
        %p = add i64 %scaled, 8192
        call void @__taroo_write_64(ptr %mem, i64 36864, i64 %p)
        ret i64 123
    )", left);
    ASSERT_TRUE(stored);
    right.write(0x9000, 8, 8200);
    EXPECT_TRUE(left.widen_with(right));
    auto domain = left.finite_word_values(0x9000);
    ASSERT_TRUE(domain);
    EXPECT_EQ(*domain, (std::vector<std::uint64_t>{8200, 8216}));
}
