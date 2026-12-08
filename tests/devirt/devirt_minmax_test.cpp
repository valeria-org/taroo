#include "taroo/devirt/eval.hpp"
#include "taroo/lift/state.hpp"

#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <gtest/gtest.h>

#include <format>
#include <bit>
#include <map>
#include <string_view>
#include <vector>

using namespace taroo;

namespace {
Result<devirt::EvalResult> evaluate_minmax_ir(std::string_view ir, devirt::ByteStore &memory,
                                           const devirt::EvalOptions &options) {
    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(llvm::StringRef(ir.data(), ir.size()), diagnostic, context);
    if (!module) return make_error(ErrorCode::InvalidArgument, diagnostic.getMessage().str());
    if (llvm::verifyModule(*module, &llvm::errs()))
        return make_error(ErrorCode::InvalidArgument, "invalid min/max test IR");
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}
}

TEST(DevirtBranchVisits, RecordsConcreteVisitsBeforeAnUnresolvedVisit) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto ir=R"(
      define i64 @region(ptr %state, ptr %mem) {
      entry:
        %x = load i8, ptr %state, align 1
        %unknown = icmp ne i8 %x, 0
        br label %loop
      loop:
        %i = phi i64 [0, %entry], [%next, %body]
        %early = icmp ult i64 %i, 2
        %condition = or i1 %early, %unknown
        br i1 %condition, label %body, label %done, !taroo.pc !0
      body:
        %next = add i64 %i, 1
        br label %loop
      done:
        ret i64 1000
      }
      !0 = !{i64 273}
    )";
    devirt::EvalOptions options;
    options.capture_semantics=true;options.trace_branch_addresses={273};
    devirt::ByteStore initial;
    auto result=evaluate_minmax_ir(ir,initial,options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop,devirt::EvalStop::DataBranch);
    EXPECT_EQ(result->branch_visit,3u);
    ASSERT_EQ(result->conditional_branch_trace.size(),3u);
    for (unsigned i=0;i<2;++i) {
        EXPECT_EQ(result->conditional_branch_trace[i].visit,i+1);
        EXPECT_EQ(result->conditional_branch_trace[i].resolved,true);
        EXPECT_EQ(result->conditional_branch_trace[i].taken,true);
    }
    EXPECT_FALSE(result->conditional_branch_trace[2].taken.has_value());
    EXPECT_TRUE(result->guards.empty());

    // An address-only supplied choice is ignored on the first two resolved
    // visits and consumed on visit3. It does not name a unique dynamic branch.
    options.branch_choices_at={{273,false}};
    devirt::ByteStore selected;
    result=evaluate_minmax_ir(ir,selected,options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->next,1000u);
    EXPECT_EQ(result->conditional_branch_visits.at(273),3u);
    ASSERT_EQ(result->conditional_branch_trace.size(),3u);
    EXPECT_EQ(result->conditional_branch_trace[0].supplied,false);
    EXPECT_EQ(result->conditional_branch_trace[0].taken,true);
    EXPECT_EQ(result->conditional_branch_trace[2].taken,false);
    EXPECT_EQ(result->conditional_branch_trace[2].guard_index,0u);
    EXPECT_EQ(result->guards.size(),1u);
    options.branch_choices_at.clear();options.branch_choices_at_visit={{{273,4},false}};
    devirt::ByteStore wrong_visit;
    result=evaluate_minmax_ir(ir,wrong_visit,options);
    ASSERT_TRUE(result);EXPECT_EQ(result->stop,devirt::EvalStop::DataBranch);
    EXPECT_EQ(result->branch_visit,3u);
    EXPECT_FALSE(result->conditional_branch_trace[2].supplied.has_value());
    options.branch_choices_at_visit={{{273,3},false}};
    devirt::ByteStore exact_visit;
    result=evaluate_minmax_ir(ir,exact_visit,options);
    ASSERT_TRUE(result);EXPECT_EQ(result->next,1000u);
    EXPECT_FALSE(result->conditional_branch_trace[0].supplied.has_value());
    EXPECT_EQ(result->conditional_branch_trace[2].supplied,false);
}

TEST(DevirtMinMax, SymbolicValuesPreserveUnsignedAndSignedOrdering) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (unsigned width : {8u, 16u, 32u, 64u})
        for (std::string_view operation : {"umin", "umax", "smin", "smax"}) {
            SCOPED_TRACE(std::format("{} i{}", operation, width));
            const auto ir = std::format(R"(
                declare i{0} @__taroo_read_{0}(ptr, i64)
                declare i{0} @llvm.{1}.i{0}(i{0}, i{0})
                define i64 @region(ptr %state, ptr %mem) {{
                  %a = call i{0} @__taroo_read_{0}(ptr %mem, i64 4096)
                  %b = call i{0} @__taroo_read_{0}(ptr %mem, i64 4104)
                  %value = call i{0} @llvm.{1}.i{0}(i{0} %a, i{0} %b)
                  store i{0} %value, ptr %state
                  ret i64 100
                }})", width, operation);
            devirt::ByteStore memory;
            devirt::EvalOptions options;
            options.capture_semantics = true;
            auto result = evaluate_minmax_ir(ir, memory, options);
            ASSERT_TRUE(result) << result.error().message;
            ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch);
            auto value = memory.semantic_value(options.state_base, width / 8);
            ASSERT_TRUE(value.exact());
            ASSERT_EQ(value.inputs().size(), 2u);
            const std::vector<llvm::APInt> seeds{
                llvm::APInt(width, 0), llvm::APInt(width, 1), llvm::APInt(width, 2),
                llvm::APInt::getAllOnes(width), llvm::APInt::getSignedMinValue(width),
                llvm::APInt::getSignedMaxValue(width)};
            for (const auto &a : seeds) for (const auto &b : seeds) {
                std::map<std::uint64_t, llvm::APInt> inputs;
                for (const auto &input : value.inputs()) {
                    ASSERT_TRUE(input.address);
                    ASSERT_TRUE(*input.address == 4096 || *input.address == 4104);
                    inputs.emplace(input.id, *input.address == 4096 ? a : b);
                }
                auto actual = value.evaluate(inputs);
                ASSERT_TRUE(actual) << actual.error().message;
                const bool take_a = operation == "umin" ? a.ult(b) : operation == "umax" ? a.ugt(b)
                    : operation == "smin" ? a.slt(b) : a.sgt(b);
                EXPECT_EQ(*actual, take_a ? a : b);
            }
        }
}

TEST(DevirtMinMax, UnsignedSaturationPreservesSymbolicLaneSemantics) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    for (unsigned width : {8u, 16u, 32u, 64u})
        for (std::string_view operation : {"uadd.sat", "usub.sat"}) {
            SCOPED_TRACE(std::format("{} i{}", operation, width));
            auto ir = std::format(R"(
                declare i{0} @__taroo_read_{0}(ptr, i64)
                declare i{0} @llvm.{1}.i{0}(i{0}, i{0})
                define i64 @region(ptr %state, ptr %mem) {{
                  %a = call i{0} @__taroo_read_{0}(ptr %mem, i64 4096)
                  %b = call i{0} @__taroo_read_{0}(ptr %mem, i64 4104)
                  %value = call i{0} @llvm.{1}.i{0}(i{0} %a, i{0} %b)
                  store i{0} %value, ptr %state
                  ret i64 100
                }})", width, operation);
            devirt::ByteStore memory;
            devirt::EvalOptions options;
            options.capture_semantics = true;
            auto result = evaluate_minmax_ir(ir, memory, options);
            ASSERT_TRUE(result);
            auto value = memory.semantic_value(options.state_base, width / 8);
            ASSERT_TRUE(value.exact());
            ASSERT_EQ(value.inputs().size(), 2u);
            std::vector<llvm::APInt> seeds;
            if (width == 8) for (unsigned i = 0; i < 256; ++i) seeds.emplace_back(width, i);
            else seeds = {llvm::APInt(width, 0), llvm::APInt(width, 1), llvm::APInt(width, 2),
                llvm::APInt::getAllOnes(width), llvm::APInt::getSignedMinValue(width),
                llvm::APInt::getSignedMaxValue(width)};
            for (const auto &a : seeds) for (const auto &b : seeds) {
                std::map<std::uint64_t, llvm::APInt> inputs;
                for (const auto &input : value.inputs()) {
                    ASSERT_TRUE(input.address);
                    ASSERT_TRUE(*input.address == 4096 || *input.address == 4104);
                    inputs.emplace(input.id, *input.address == 4096 ? a : b);
                }
                const auto wide = a.zext(width + 1) + b.zext(width + 1);
                const auto expected = operation == "uadd.sat"
                    ? (wide[width] ? llvm::APInt::getAllOnes(width) : wide.trunc(width))
                    : (a.ult(b) ? llvm::APInt(width, 0) : a - b);
                auto actual = value.evaluate(inputs);
                ASSERT_TRUE(actual);
                ASSERT_EQ(*actual, expected);
            }
            // Check the concrete evaluator path separately at overflow/underflow.
            devirt::ByteStore concrete;
            concrete.write(4096, width / 8, operation == "uadd.sat" ? UINT64_MAX : 0);
            concrete.write(4104, width / 8, 1);
            auto evaluated = evaluate_minmax_ir(ir, concrete, options);
            ASSERT_TRUE(evaluated);
            EXPECT_EQ(concrete.read(options.state_base, width / 8), operation == "uadd.sat"
                ? llvm::APInt::getAllOnes(width).getZExtValue() : 0u);
        }
}

TEST(DevirtMinMax, KnownBitsProveDominatingOperandsAndSignedResults) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto ir = R"(
        declare i8 @__taroo_read_8(ptr, i64)
        declare i8 @llvm.umin.i8(i8, i8)
        declare i8 @llvm.umax.i8(i8, i8)
        declare i8 @llvm.smin.i8(i8, i8)
        declare i8 @llvm.smax.i8(i8, i8)
        define i64 @region(ptr %state, ptr %mem) {
          %x = call i8 @__taroo_read_8(ptr %mem, i64 4096)
          %positive = and i8 %x, 127
          %negative = or i8 %x, -128
          %umin = call i8 @llvm.umin.i8(i8 %positive, i8 -128)
          %umax = call i8 @llvm.umax.i8(i8 %negative, i8 127)
          %smin = call i8 @llvm.smin.i8(i8 %positive, i8 -1)
          %smax = call i8 @llvm.smax.i8(i8 %negative, i8 0)
          %a = icmp ult i8 %umin, -128
          %b = icmp uge i8 %umax, -128
          %c = icmp eq i8 %smin, -1
          %d = icmp eq i8 %smax, 0
          %ab = and i1 %a, %b
          %cd = and i1 %c, %d
          %good = and i1 %ab, %cd
          br i1 %good, label %done, label %bad
        done:
          ret i64 100
        bad:
          ret i64 -1
        })";
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    options.capture_semantics = true;
    auto result = evaluate_minmax_ir(ir, memory, options);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(result->next, 100u);
    EXPECT_EQ(result->branches_taken, 0u);
}

TEST(DevirtMinMax, LlvmNormalizationPreservesInputsAndWideMinMax) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto ir = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare i128 @llvm.umin.i128(i128, i128)
        define i64 @region(ptr %state, ptr %mem) {
          %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          %wide = zext i64 %x to i128
          %masked = and i128 %wide, 5368745392
          %min = call i128 @llvm.umin.i128(i128 %wide, i128 %masked)
          %same = icmp eq i128 %masked, %min
          %null = icmp eq i64 %x, 0
          %target = select i1 %null, i64 5368745392, i64 5368744163
          %result = select i1 %same, i64 %target, i64 999
          store i64 %result, ptr %state
          ret i64 100
        })";
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    options.capture_semantics = true;
    auto result = evaluate_minmax_ir(ir, memory, options);
    ASSERT_TRUE(result);
    auto raw = memory.semantic_value(options.state_base, 8);
    auto normalized = raw.normalized();
    ASSERT_TRUE(normalized.exact());
    ASSERT_EQ(normalized.inputs().size(),1u);
    EXPECT_EQ(normalized.inputs().front().address,4096u);
    for (auto seed : {0ull, 1ull, 0x123456789abcdef0ull, ~0ull}) {
        std::map<std::uint64_t,llvm::APInt> inputs{{normalized.inputs().front().id,llvm::APInt(64,seed)}};
        auto actual=normalized.evaluate(inputs);
        ASSERT_TRUE(actual);
        EXPECT_EQ(actual->getZExtValue(),seed==0 ? 5368745392ull : 5368744163ull);
    }
}

TEST(DevirtMinMax, LlvmNormalizationKeepsUnsupportedDivisionUnchanged) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto ir=R"(
        declare i64 @__taroo_read_64(ptr, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          %y = call i64 @__taroo_read_64(ptr %mem, i64 4104)
          %nonzero = or i64 %y, 1
          %value = udiv i64 %x, %nonzero
          store i64 %value, ptr %state
          ret i64 100
        })";
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    options.capture_semantics=true;
    auto result=evaluate_minmax_ir(ir,memory,options);
    ASSERT_TRUE(result);
    auto value=memory.semantic_value(options.state_base,8);
    ASSERT_TRUE(value.exact());
    EXPECT_EQ(value.raw_text(), value.normalized().raw_text());
}

TEST(DevirtMinMax, LlvmNormalizationHandlesDeepSharedExpressions) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    std::string ir = "declare i64 @__taroo_read_64(ptr, i64)\n"
        "define i64 @region(ptr %state, ptr %mem) {\n"
        "%v0 = call i64 @__taroo_read_64(ptr %mem, i64 4096)\n";
    for (unsigned n=0;n<1300;++n)
        ir += std::format("%l{0} = shl i64 %v{0}, 7\n"
            "%r{0} = lshr i64 %v{0}, 57\n%o{0} = or i64 %l{0}, %r{0}\n"
            "%v{1} = xor i64 %o{0}, {2}\n",n,n+1,12345+n);
    ir += "store i64 %v1300, ptr %state\nret i64 100\n}";
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    options.capture_semantics = true;
    auto result = evaluate_minmax_ir(ir,memory,options);
    ASSERT_TRUE(result);
    ASSERT_EQ(result->stop,devirt::EvalStop::Dispatch);
    auto raw = memory.semantic_value(options.state_base,8);
    auto normalized = raw.normalized();
    ASSERT_TRUE(normalized.exact());
    ASSERT_EQ(normalized.inputs().size(),1u);
    EXPECT_NE(raw.raw_text(), normalized.raw_text());
    for (std::uint64_t seed : {0ull,1ull,0x123456789abcdef0ull,~0ull}) {
        auto expected=seed;
        for (unsigned n=0;n<1300;++n) expected=std::rotl(expected,7)^(12345+n);
        auto actual=normalized.evaluate({{normalized.inputs().front().id,llvm::APInt(64,seed)}});
        ASSERT_TRUE(actual);
        EXPECT_EQ(actual->getZExtValue(),expected);
    }
}

TEST(DevirtMinMax, LlvmAddressNormalizationPreservesWriteReadWriteOrder) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto ir = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        declare i128 @llvm.umin.i128(i128, i128)
        define i64 @region(ptr %state, ptr %mem) {
          %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          %wide = zext i64 %x to i128
          %masked = and i128 %wide, 5368745392
          %min = call i128 @llvm.umin.i128(i128 %wide, i128 %masked)
          %same = icmp eq i128 %masked, %min
          %address = select i1 %same, i64 8192, i64 12288
          call void @__taroo_write_64(ptr %mem, i64 %address, i64 77)
          %loaded = call i64 @__taroo_read_64(ptr %mem, i64 %address)
          call void @__taroo_write_64(ptr %mem, i64 %address, i64 88)
          store i64 %loaded, ptr %state
          ret i64 100
        })";
    devirt::EvalOptions options;
    options.capture_semantics = options.capture_memory_effects = true;
    options.fork_indexed_reads = true;
    options.normalize_expressions = true;
    for (unsigned rounds : {1u,3u}) {
    options.prove_constants = devirt::constant_proving_available();
    options.constant_proof_rounds = rounds;
    options.constant_root_timeout_ms = 100;
    devirt::ByteStore memory;
    auto result = evaluate_minmax_ir(ir, memory, options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
    EXPECT_EQ(memory.read(options.state_base,8),77u);
    EXPECT_EQ(memory.read(8192,8),88u);
    EXPECT_FALSE(memory.read(12288,8));
    EXPECT_EQ(result->indexed_choices_taken,0u);
    std::vector<bool> operations;
    for (const auto &event : result->memory_accesses)
        if (event.address == 8192) operations.push_back(event.write);
    EXPECT_EQ(operations,(std::vector<bool>{true,false,true}));
    }
}

TEST(DevirtMinMax, LlvmAddressNormalizationKeepsRealInputChoice) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto ir = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          %null = icmp eq i64 %x, 0
          %address = select i1 %null, i64 8192, i64 12288
          call void @__taroo_write_64(ptr %mem, i64 %address, i64 77)
          ret i64 100
        })";
    devirt::EvalOptions options;
    options.capture_semantics = options.fork_indexed_reads = options.normalize_expressions = true;
    for (unsigned rounds : {1u,3u}) {
    options.prove_constants = devirt::constant_proving_available();
    options.constant_proof_rounds = rounds;
    options.constant_root_timeout_ms = 100;
    devirt::ByteStore memory;
    auto result = evaluate_minmax_ir(ir, memory, options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop, devirt::EvalStop::DataBranch);
    EXPECT_EQ(result->read_choices,(std::vector<std::uint64_t>{8192,12288}));
    EXPECT_FALSE(memory.read(8192,8));
    EXPECT_FALSE(memory.read(12288,8));
    EXPECT_TRUE(result->fork_expression.exact());
    }
}

TEST(DevirtMinMax, NonzeroRuntimeDivisorSurvivesUnsignedMaximumGuard) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto ir = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare i64 @llvm.umax.i64(i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          %y = call i64 @__taroo_read_64(ptr %mem, i64 4104)
          %divisor = or i64 %y, 1
          %safe = call i64 @llvm.umax.i64(i64 %divisor, i64 1)
          %numerator = zext i64 %x to i128
          %denominator = zext i64 %safe to i128
          %a = freeze i128 %numerator
          %b = freeze i128 %denominator
          %q = udiv i128 %a, %b
          %overflow = icmp ugt i128 %q, 18446744073709551615
          br i1 %overflow, label %bad, label %done
        bad:
          ret i64 -1
        done:
          %answer = trunc i128 %q to i64
          store i64 %answer, ptr %state
          ret i64 100
        })";
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    options.capture_semantics = true;
    auto result = evaluate_minmax_ir(ir, memory, options);
    ASSERT_TRUE(result) << result.error().message;
    ASSERT_EQ(result->stop, devirt::EvalStop::Dispatch);
    ASSERT_EQ(result->next, 100u);
    EXPECT_EQ(result->branches_taken, 0u);
    auto value = memory.semantic_value(options.state_base, 8);
    ASSERT_TRUE(value.exact());
    ASSERT_EQ(value.inputs().size(), 2u);
    for (auto x : {0ull, 1ull, 0x8000000000000000ull, ~0ull})
        for (auto y : {0ull, 1ull, 2ull, 0x8000000000000000ull, ~0ull}) {
            std::map<std::uint64_t, llvm::APInt> inputs;
            for (const auto &input : value.inputs()) {
                ASSERT_TRUE(input.address);
                inputs.emplace(input.id, llvm::APInt(input.width, *input.address == 4096 ? x : y));
            }
            auto actual = value.evaluate(inputs);
            ASSERT_TRUE(actual);
            EXPECT_EQ(actual->getZExtValue(), x / (y | 1));
        }
}

TEST(DevirtMinMax, MaximumWithZeroDoesNotProveAnUnknownDivisorNonzero) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto ir = R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare i64 @llvm.umax.i64(i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
          %y = call i64 @__taroo_read_64(ptr %mem, i64 4104)
          %safe = call i64 @llvm.umax.i64(i64 %y, i64 0)
          %q = udiv i64 %x, %safe
          store i64 %q, ptr %state
          ret i64 100
        })";
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    options.capture_semantics = true;
    auto result = evaluate_minmax_ir(ir, memory, options);
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_FALSE(memory.semantic_value(options.state_base, 8).exact());
}

TEST(DevirtMinMax, SolverProvesPolynomialConstantOverAllInputs) {
    if (!devirt::constant_proving_available()) GTEST_SKIP();
    constexpr auto ir = R"(
      declare i64 @__taroo_read_64(ptr, i64)
      define i64 @region(ptr %state, ptr %mem) {
        %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
        %a = add i64 %x, 1
        %b = add i64 %x, 2
        %c = add i64 %x, 3
        %ab = mul i64 %x, %a
        %abc = mul i64 %ab, %b
        %abcd = mul i64 %abc, %c
        %low = and i64 %abcd, 7
        store i64 %low, ptr %state
        ret i64 100
      })";
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    options.capture_semantics = true;
    ASSERT_TRUE(evaluate_minmax_ir(ir,memory,options));
    auto raw=memory.semantic_value(options.state_base,8);
    std::vector<devirt::ConstantProof> proofs;
    auto proved=raw.proved_constants(&proofs);
    EXPECT_TRUE(proved.inputs().empty());
    auto value=proved.evaluate({});
    ASSERT_TRUE(value);
    EXPECT_TRUE(value->isZero());
    ASSERT_FALSE(proofs.empty());
    EXPECT_FALSE(proofs.back().query.empty());
}

TEST(DevirtMinMax, ProofCacheRechecksAndMatchesExactObligation) {
    if (!devirt::constant_proving_available()) GTEST_SKIP();
    devirt::ConstantProofCache cache;
    constexpr std::string_view theorem=R"((declare-fun x () (_ BitVec 8))
      (assert (distinct (bvxor x x) #x00)) (check-sat))";
    constexpr std::string_view false_claim=R"((declare-fun x () (_ BitVec 8))
      (assert (distinct (bvxor x x) #x01)) (check-sat))";
    EXPECT_FALSE(cache.contains(theorem));
    EXPECT_FALSE(cache.validate(false_claim));
    EXPECT_FALSE(cache.validate("(assert missing_symbol)"));
    EXPECT_EQ(cache.size(),0u);
    ASSERT_TRUE(cache.validate(theorem));
    EXPECT_EQ(cache.size(),1u);
    EXPECT_TRUE(cache.contains(theorem));
    EXPECT_EQ(cache.hits(),1u);
    EXPECT_FALSE(cache.contains(false_claim));
    EXPECT_EQ(cache.hits(),1u);
    // Even equivalent, differently printed queries require their own check.
    const auto reformatted=std::string(theorem)+"\n";
    EXPECT_FALSE(cache.contains(reformatted));
    ASSERT_TRUE(cache.validate(reformatted));
    EXPECT_TRUE(cache.contains(reformatted));
    EXPECT_EQ(cache.size(),2u);
    EXPECT_EQ(cache.hits(),2u);
}

TEST(DevirtMinMax, NormalizationPreservesUnsignedSaturation) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto ir=R"(
      declare i8 @__taroo_read_8(ptr, i64)
      declare i8 @llvm.umin.i8(i8, i8)
      define i64 @region(ptr %state, ptr %mem) {
        %a = call i8 @__taroo_read_8(ptr %mem, i64 4096)
        %b = call i8 @__taroo_read_8(ptr %mem, i64 4104)
        %minimum = call i8 @llvm.umin.i8(i8 %a, i8 %b)
        %difference = sub i8 %a, %minimum
        %sum = add i8 %a, %b
        %overflow = icmp ult i8 %sum, %a
        %clamped = select i1 %overflow, i8 -1, i8 %sum
        %low = zext i8 %difference to i16
        %high = zext i8 %clamped to i16
        %shifted = shl i16 %high, 8
        %out = or i16 %shifted, %low
        store i16 %out, ptr %state
        ret i64 100
      })";
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    options.capture_semantics=true;
    ASSERT_TRUE(evaluate_minmax_ir(ir,memory,options));
    auto raw=memory.semantic_value(options.state_base,2);
    auto normalized=raw.normalized();
    ASSERT_TRUE(normalized.exact());
    ASSERT_EQ(normalized.inputs().size(),2u);
    // O3 recognizes a-min(a,b) as llvm.usub.sat; successful lowering changes
    // the DAG to a saturating compare/select without abandoning the roundtrip.
    EXPECT_NE(raw.raw_text(), normalized.raw_text());
    for(unsigned a=0;a<256;++a) for(unsigned b=0;b<256;++b) {
        std::map<std::uint64_t,llvm::APInt> inputs;
        for(const auto &input:normalized.inputs()) {
            ASSERT_TRUE(input.address);
            inputs.emplace(input.id,llvm::APInt(8,*input.address==4096 ? a:b));
        }
        auto value=normalized.evaluate(inputs);
        ASSERT_TRUE(value);
        EXPECT_EQ(value->getZExtValue(),(a>=b ? a-b : 0u)|(std::min(a+b,255u)<<8));
    }
}

TEST(DevirtMinMax, NormalizedReplayGuardsRemainPathLocal) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto original=R"(
      declare i64 @__taroo_read_64(ptr, i64)
      define i64 @region(ptr %state, ptr %mem) {
        %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
        %sign = ashr i64 %x, 63
        %flip = xor i64 %x, %sign
        %absolute = sub i64 %flip, %sign
        %condition = icmp eq i64 %absolute, 0
        br i1 %condition, label %yes, label %no
      yes: ret i64 200
      no: ret i64 300
      })";
    constexpr auto repeated=R"(
      declare i64 @__taroo_read_64(ptr, i64)
      define i64 @region(ptr %state, ptr %mem) {
        %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
        %condition = icmp eq i64 %x, 0
        br i1 %condition, label %yes, label %no
      yes: ret i64 200
      no: ret i64 300
      })";
    devirt::ByteStore seed;
    seed.ensure_semantic_inputs(4096,8);
    devirt::EvalOptions options;
    options.capture_semantics=true;
    options.normalize_expressions=true;
    for(bool take:{false,true}) {
        auto path=seed;
        options.branch_choices={take};
        auto first=evaluate_minmax_ir(original,path,options);
        ASSERT_TRUE(first);
        EXPECT_EQ(first->branches_taken,1u);
        options.branch_choices.clear();
        auto next=evaluate_minmax_ir(repeated,path,options);
        ASSERT_TRUE(next);
        EXPECT_EQ(next->stop,devirt::EvalStop::Dispatch)
            << "first guard " << first->guards[0].normalized().text()
            << " repeated " << next->fork_expression.normalized().text();
        EXPECT_EQ(next->next,take ? 200u : 300u);
        EXPECT_EQ(next->branches_taken,0u);
    }
    auto unrelated=seed;
    auto result=evaluate_minmax_ir(repeated,unrelated,options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop,devirt::EvalStop::DataBranch);
    EXPECT_TRUE(result->guards.empty());
}

TEST(DevirtMinMax, AddressChoicesDoNotConsumeUnrelatedBranches) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto ir=R"(
      declare i8 @__taroo_read_8(ptr, i64)
      define i64 @region(ptr %state, ptr %mem) {
        %a = call i8 @__taroo_read_8(ptr %mem, i64 4096)
        %b = call i8 @__taroo_read_8(ptr %mem, i64 4104)
        %x = icmp eq i8 %a, 0
        br i1 %x, label %second, label %no, !taroo.pc !0
      second:
        %y = icmp eq i8 %b, 0
        br i1 %y, label %yes, label %no, !taroo.pc !1
      yes:
        ret i64 200
      no:
        ret i64 300
      }
      !0 = !{i64 273}
      !1 = !{i64 546}
    )";
    devirt::EvalOptions options;
    options.capture_semantics=true;
    options.branch_choices_at={{273,true}};
    devirt::ByteStore memory;
    auto result=evaluate_minmax_ir(ir,memory,options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop,devirt::EvalStop::DataBranch);
    EXPECT_EQ(result->branch_address,546u);
    EXPECT_EQ(result->branches_taken,0u);
    ASSERT_EQ(result->address_choices_taken.size(),1u);
    EXPECT_EQ(result->address_choices_taken[0],std::make_pair(std::uint64_t{273},true));
    EXPECT_EQ(result->guards.size(),1u);

    options.branch_choices_at={{546,true}};
    devirt::ByteStore unmatched;
    result=evaluate_minmax_ir(ir,unmatched,options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->branch_address,273u);
    EXPECT_TRUE(result->address_choices_taken.empty());
    EXPECT_TRUE(result->guards.empty());

    options.branch_choices_at={{273,false}};
    devirt::ByteStore false_choice;
    result=evaluate_minmax_ir(ir,false_choice,options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->next,300u);
    ASSERT_EQ(result->address_choices_taken.size(),1u);
    EXPECT_FALSE(result->address_choices_taken[0].second);

    options.branch_choices_at={{273,true}};
    options.branch_choices={false};
    devirt::ByteStore positional;
    result=evaluate_minmax_ir(ir,positional,options);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->next,300u);
    EXPECT_EQ(result->branches_taken,1u);
    EXPECT_TRUE(result->address_choices_taken.empty());
}

TEST(DevirtMinMax, NormalizationPreservesTotalAbsoluteValue) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr auto ir=R"(
      declare i8 @__taroo_read_8(ptr, i64)
      define i64 @region(ptr %state, ptr %mem) {
        %a = call i8 @__taroo_read_8(ptr %mem, i64 4096)
        %sign = ashr i8 %a, 7
        %flipped = xor i8 %a, %sign
        %absolute = sub i8 %flipped, %sign
        store i8 %absolute, ptr %state
        ret i64 100
      })";
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    options.capture_semantics=true;
    ASSERT_TRUE(evaluate_minmax_ir(ir,memory,options));
    auto raw=memory.semantic_value(options.state_base,1);
    auto normalized=raw.normalized();
    ASSERT_TRUE(normalized.exact());
    ASSERT_EQ(normalized.inputs().size(),1u);
    EXPECT_NE(raw.raw_text(), normalized.raw_text());
    for(unsigned x=0;x<256;++x) {
        auto value=normalized.evaluate({{normalized.inputs()[0].id,llvm::APInt(8,x)}});
        ASSERT_TRUE(value);
        EXPECT_EQ(value->getZExtValue(), x < 128 ? x : ((256-x)&255));
    }
}

TEST(DevirtMinMax, SolverDoesNotTrustSamplesOrMergeIndependentInputs) {
    if (!devirt::constant_proving_available()) GTEST_SKIP();
    constexpr auto ir = R"(
      declare i64 @__taroo_read_64(ptr, i64)
      define i64 @region(ptr %state, ptr %mem) {
        %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
        %y = call i64 @__taroo_read_64(ptr %mem, i64 4104)
        %rare = icmp eq i64 %x, 81985529216486895
        %same = icmp eq i64 %x, %y
        %a = zext i1 %rare to i64
        %b = zext i1 %same to i64
        %c = shl i64 %b, 1
        %out = or i64 %a, %c
        store i64 %out, ptr %state
        ret i64 100
      })";
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    options.capture_semantics = true;
    ASSERT_TRUE(evaluate_minmax_ir(ir,memory,options));
    auto raw=memory.semantic_value(options.state_base,8);
    auto proved=raw.proved_constants();
    ASSERT_EQ(proved.inputs().size(),2u);
    for(auto x:{0ull,0x0123456789abcdefull,~0ull})
        for(auto y:{0ull,0x0123456789abcdefull,~0ull}) {
            std::map<std::uint64_t,llvm::APInt> inputs;
            for(const auto &input:proved.inputs()) {
                ASSERT_TRUE(input.address);
                inputs.emplace(input.id,llvm::APInt(64,*input.address==4096 ? x:y));
            }
            auto value=proved.evaluate(inputs);
            ASSERT_TRUE(value);
            EXPECT_EQ(value->getZExtValue(),(x==0x0123456789abcdefull ? 1u:0u)|(x==y ? 2u:0u));
        }
}

TEST(DevirtMinMax, SolverPreservesWideVectorsAndTotalShiftSemantics) {
    if (!devirt::constant_proving_available()) GTEST_SKIP();
    constexpr auto ir = R"(
      declare i64 @__taroo_read_64(ptr, i64)
      declare i128 @llvm.fshl.i128(i128, i128, i128)
      declare i128 @llvm.ctpop.i128(i128)
      declare i128 @llvm.bswap.i128(i128)
      declare i128 @llvm.bitreverse.i128(i128)
      declare i128 @llvm.ctlz.i128(i128, i1)
      declare i128 @llvm.cttz.i128(i128, i1)
      define i64 @region(ptr %state, ptr %mem) {
        %x = call i64 @__taroo_read_64(ptr %mem, i64 4096)
        %y = call i64 @__taroo_read_64(ptr %mem, i64 4104)
        %a = sext i64 %x to i128
        %b = zext i64 %y to i128
        %rot = call i128 @llvm.fshl.i128(i128 %a, i128 %a, i128 %b)
        %swap = call i128 @llvm.bswap.i128(i128 %rot)
        %rev = call i128 @llvm.bitreverse.i128(i128 %swap)
        %pop = call i128 @llvm.ctpop.i128(i128 %rev)
        %leading = call i128 @llvm.ctlz.i128(i128 %rev, i1 false)
        %trailing = call i128 @llvm.cttz.i128(i128 %rev, i1 false)
        %counts = add i128 %leading, %trailing
        %allcounts = add i128 %counts, %pop
        %sum = add i128 %rev, %allcounts
        %shift = lshr i128 %sum, %b
        %ok = icmp ult i128 %b, 128
        %total = select i1 %ok, i128 %shift, i128 0
        store i128 %total, ptr %state
        ret i64 100
      })";
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    options.capture_semantics = true;
    ASSERT_TRUE(evaluate_minmax_ir(ir,memory,options));
    auto raw=memory.semantic_value(options.state_base,16);
    auto proved=raw.normalized().proved_constants();
    ASSERT_TRUE(proved.exact());
    for(auto x:{0ull,1ull,0x0123456789abcdefull,~0ull})
        for(auto y:{0ull,1ull,63ull,127ull,128ull,255ull,~0ull}) {
            std::map<std::uint64_t,llvm::APInt> inputs;
            for(const auto &input:raw.inputs()) {
                ASSERT_TRUE(input.address);
                inputs.emplace(input.id,llvm::APInt(input.width,*input.address==4096 ? x:y));
            }
            auto actual=proved.evaluate(inputs);
            ASSERT_TRUE(actual);
            auto a=llvm::APInt(64,x).sext(128).rotl(static_cast<unsigned>(y%128));
            a=a.byteSwap().reverseBits();
            a+=a.popcount()+a.countl_zero()+a.countr_zero();
            auto expected=y<128 ? a.lshr(static_cast<unsigned>(y)) : llvm::APInt(128,0);
            EXPECT_EQ(*actual,expected);
        }
}

TEST(DevirtMinMax, BoundaryNormalizationCarriesScalarAndWideStateWithoutGuestWrites) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    std::optional<std::uint64_t> vector_offset;
    for (std::uint32_t reg=0;reg<layout.registers().registers().size();++reg)
        if (layout.store_size_of(reg)==64) { vector_offset=layout.offset_of(reg);break; }
    ASSERT_TRUE(vector_offset);
    const auto ir=std::format(R"(
      declare i8 @__taroo_read_8(ptr, i64)
      define i64 @region(ptr %state, ptr %mem) {{
        %input = call i8 @__taroo_read_8(ptr %mem, i64 4096)
        %sign = ashr i8 %input, 7
        %flip = xor i8 %input, %sign
        %absolute = sub i8 %flip, %sign
        %scalar = zext i8 %absolute to i64
        store i64 %scalar, ptr %state
        %vectorp = getelementptr i8, ptr %state, i64 {}
        %old = load i512, ptr %vectorp
        %kept = and i512 %old, -256
        %byte = zext i8 %absolute to i512
        %wide = or i512 %kept, %byte
        store i512 %wide, ptr %vectorp
        ret i64 100
      }})",*vector_offset);
    devirt::ByteStore raw_memory,normalized_memory;
    devirt::EvalOptions options;
    options.capture_semantics=options.capture_memory_effects=true;
    auto raw_result=evaluate_minmax_ir(ir,raw_memory,options);
    ASSERT_TRUE(raw_result);
    options.normalize_state_at_boundaries=true;
    auto normalized_result=evaluate_minmax_ir(ir,normalized_memory,options);
    ASSERT_TRUE(normalized_result);
    EXPECT_EQ(normalized_result->stop,raw_result->stop);
    EXPECT_EQ(normalized_result->next,raw_result->next);
    EXPECT_EQ(normalized_result->memory_accesses.size(),raw_result->memory_accesses.size());
    EXPECT_TRUE(normalized_result->guards.empty());
    auto scalar=normalized_memory.semantic_value(options.state_base,8);
    auto wide=normalized_memory.semantic_value(options.state_base+*vector_offset,64);
    auto original_wide=raw_memory.semantic_value(options.state_base+*vector_offset,64);
    ASSERT_TRUE(wide.exact());
    ASSERT_EQ(wide.inputs().size(),2u);
    EXPECT_NE(original_wide.raw_text(), wide.raw_text());
    for (unsigned x=0;x<256;++x) {
        auto seed=llvm::APInt::getAllOnes(512).lshr(x%512);
        std::map<std::uint64_t,llvm::APInt> inputs;
        for (const auto &input:wide.inputs()) {
            ASSERT_TRUE(input.address);
            inputs.emplace(input.id,*input.address==4096 ? llvm::APInt(input.width,x) : seed);
        }
        auto actual=wide.evaluate(inputs);
        ASSERT_TRUE(actual);
        const auto absolute=x<128 ? x : ((256-x)&255);
        seed.clearLowBits(8);
        seed|=llvm::APInt(512,absolute);
        EXPECT_EQ(*actual,seed);
        auto scalar_value=scalar.evaluate(inputs);
        ASSERT_TRUE(scalar_value);
        EXPECT_EQ(scalar_value->getZExtValue(),absolute);
    }
}

// Phis take their incoming values in parallel: a loop header that swaps two
// values must not let the second phi read the first one's new value.
TEST(DevirtBranchVisits, LoopHeaderPhisSwapInParallel) {
    constexpr auto ir = R"(
      define i64 @region(ptr %state, ptr %mem) {
      entry:
        br label %loop
      loop:
        %a = phi i64 [4096, %entry], [%b, %loop]
        %b = phi i64 [8192, %entry], [%a, %loop]
        %i = phi i64 [0, %entry], [%next, %loop]
        %next = add i64 %i, 1
        %again = icmp ult i64 %next, 3
        br i1 %again, label %loop, label %done
      done:
        ret i64 %a
      }
    )";
    devirt::ByteStore memory;
    auto result = evaluate_minmax_ir(ir, memory, {});
    ASSERT_TRUE(result) << result.error().message;
    EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch) << result->detail;
    // Three visits swap twice: a = 4096, 8192, 4096.
    EXPECT_EQ(result->next, 4096u);
}
