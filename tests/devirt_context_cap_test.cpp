#include "taroo/devirt/block_semantics.hpp"
#include "taroo/devirt/guest_cfg.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/image/loader.hpp"
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <gtest/gtest.h>
#include <array>
#include <algorithm>
#if TAROO_HAS_BITWRIGHT
#include <bitwright.hpp>
#endif

using namespace taroo;

namespace {
devirt::EvalResult transfer(std::uint64_t target) {
    devirt::EvalResult result;
    result.stop = devirt::EvalStop::Dispatch;
    result.next = target;
    return result;
}

devirt::GuestRecoveryOptions cap_options(std::size_t cap) {
    devirt::GuestRecoveryOptions options;
    options.max_pointer_contexts_per_location = cap;
    options.eval.seed_return_address = false;
    return options;
}

bool permits(const llvm::KnownBits &bits, std::uint64_t value) {
    const llvm::APInt candidate(bits.getBitWidth(), value);
    return (candidate & bits.Zero).isZero() && (candidate & bits.One) == bits.One;
}

Result<devirt::GuestCfg> fan_in(const image::BinaryImage &image, std::size_t cap,
                              std::vector<devirt::ByteStore> &entries,
                              std::optional<devirt::EvalStop> widened_stop = {}) {
    devirt::ByteStore initial(&image);
    initial.write(0x8110, 8, 0xabcdef1122334455ull);
    initial.write(0x9000, 8, 99);
    return devirt::recover_guest_cfg([&](auto at, auto &memory, const auto &eval)
        -> Result<devirt::EvalResult> {
        if (at == 0x1100) {
            entries.push_back(memory);
            devirt::EvalResult result;
            result.stop = widened_stop && !memory.read(0x8000, 8)
                ? *widened_stop : devirt::EvalStop::Returned;
            result.detail = "unresolved widened pointer";
            return result;
        }
        if (eval.indexed_choices.empty()) {
            devirt::EvalResult fork;
            fork.stop = devirt::EvalStop::DataBranch;
            fork.read_choices = {0, 1, 2, 3, 4};
            return fork;
        }
        const auto arm = eval.indexed_choices.front();
        memory.write(0x8000, 8, 0x1800 + arm * 8);
        memory.write(0x8010, 8, arm * 11 + 7);
        return transfer(0x1100);
    }, image, 0x1000, std::move(initial), cap_options(cap));
}

Result<devirt::EvalResult> run_ir(std::string_view ir, devirt::ByteStore &memory,
                                const devirt::EvalOptions &options) {
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(llvm::StringRef(ir.data(), ir.size()), diagnostic, context);
    if (!module || llvm::verifyModule(*module))
        return make_error(ErrorCode::Internal, "invalid context-cap test IR");
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}

Result<devirt::EvalResult> copy_effects(devirt::ByteStore &memory,
                                      const devirt::EvalOptions &options) {
    return run_ir(R"(
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {
          %value = call i64 @__taroo_read_64(ptr %mem, i64 32784)
          call void @__taroo_write_64(ptr %mem, i64 36864, i64 %value)
          %next = add i64 %value, 1
          call void @__taroo_write_64(ptr %mem, i64 36864, i64 %next)
          ret i64 123
        })", memory, options);
}
}

TEST(DevirtContextCap, DisabledKeepsExactContextsAndEnabledBoundsPartitions) {
    auto image = image::load_raw(std::vector<std::uint8_t>(0x2000), Arch::X86_64, 0x1000);
    std::vector<devirt::ByteStore> plain_entries, capped_entries;
    auto plain = fan_in(image, 0, plain_entries);
    auto capped = fan_in(image, 2, capped_entries);
    ASSERT_TRUE(plain);
    ASSERT_TRUE(capped);
    EXPECT_TRUE(plain->exploration_complete);
    EXPECT_TRUE(capped->exploration_complete);
    EXPECT_EQ(devirt::GuestRecoveryOptions{}.max_pointer_contexts_per_location, 0u);
    EXPECT_EQ(plain->state_partitions, 6u);
    EXPECT_EQ(capped->state_partitions, 4u);
    ASSERT_EQ(plain_entries.size(), 5u);
    ASSERT_EQ(capped_entries.size(), 3u);
    EXPECT_EQ(plain->instructions.size(), capped->instructions.size());
    EXPECT_EQ(plain->instructions[0].edges.size(), capped->instructions[0].edges.size());
    EXPECT_EQ(capped->state_partitions, 4u);
    EXPECT_EQ(plain->state_partitions, 6u);
    EXPECT_GT(capped->widened_states, 0u);
    EXPECT_EQ(plain->widened_states, 0u);
    for (unsigned i = 0; i < 5; ++i) {
        EXPECT_EQ(plain_entries[i].read(0x8000, 8), 0x1800u + 8 * i);
        EXPECT_TRUE(std::ranges::any_of(capped_entries, [&](const auto &entry) {
            return permits(entry.read_bits(0x8000, 8), 0x1800 + 8 * i) &&
                   permits(entry.read_bits(0x8010, 8), 7 + 11 * i);
        }));
    }
}

TEST(DevirtContextCap, WholeMemoryJoinPreservesFinalAndOverwrittenEffects) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto image = image::load_raw(std::vector<std::uint8_t>(0x2000), Arch::X86_64, 0x1000);
    std::vector<devirt::ByteStore> entries;
    auto cfg = fan_in(image, 2, entries);
    ASSERT_TRUE(cfg);
    ASSERT_EQ(entries.size(), 3u);
    for (auto &entry : entries) {
        EXPECT_EQ(entry.read(0x8110, 8), 0xabcdef1122334455ull);
        EXPECT_EQ(entry.read(0x9000, 8), 99u);
    }
    devirt::BlockSemanticOptions options;
    options.eval.return_address = 123;
    options.capture_memory_effects = true;
    const std::array<std::uint64_t, 1> handlers{0x1100};
    auto semantics = devirt::recover_block_semantics([](auto, auto &memory, const auto &eval) {
        return copy_effects(memory, eval);
    }, image, handlers, entries.back(), options);
    ASSERT_TRUE(semantics);
    ASSERT_TRUE(semantics->complete);
    ASSERT_EQ(semantics->outcomes.size(), 1u);
    const auto &outcome = semantics->outcomes.front();
    ASSERT_EQ(outcome.effects.size(), 1u);
    EXPECT_EQ(outcome.effects[0].address, 0x9000u);
    EXPECT_EQ(outcome.effects[0].bytes, 8u);
    ASSERT_EQ(outcome.memory_accesses.size(), 3u);
    EXPECT_FALSE(outcome.memory_accesses[0].write);
    EXPECT_TRUE(outcome.memory_accesses[1].write);
    EXPECT_TRUE(outcome.memory_accesses[2].write);
    EXPECT_TRUE(outcome.memory_trace_complete);
    for (unsigned arm = 2; arm < 5; ++arm) {
        std::map<std::uint64_t, llvm::APInt> inputs;
        for (const auto &input : outcome.effects[0].value.inputs()) {
            EXPECT_FALSE(input.opaque);
            EXPECT_EQ(input.address, 0x8010u);
            inputs.emplace(input.id, llvm::APInt(input.width, 7 + arm * 11));
        }
        auto final_value = outcome.effects[0].value.evaluate(inputs);
        auto first_write = outcome.memory_accesses[1].value.evaluate(inputs);
        ASSERT_TRUE(final_value);
        ASSERT_TRUE(first_write);
        EXPECT_EQ(final_value->getZExtValue(), 8u + arm * 11);
        EXPECT_EQ(first_write->getZExtValue(), 7u + arm * 11);
    }
}

TEST(DevirtContextCap, ConcreteNativeFramesStaySeparateWhileEachFrameWidens) {
    auto image = image::load_raw(std::vector<std::uint8_t>(0x2000), Arch::X86_64, 0x1000);
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    const auto stack_pointer_address = devirt::EvalOptions{}.state_base +
        layout.offset_of(layout.registers().stack_pointer());
    const std::array<std::uint64_t, 2> payloads{0x1122334455667788ull, 0x8877665544332211ull};
    // Include frames outside the pointer-context stack window: neither their
    // RSP nor their otherwise identical pointer words may alias exact states.
    for (const auto frames : {std::array<std::uint64_t, 2>{0x10000, 0x10030},
                              std::array<std::uint64_t, 2>{0x100000000ull, 0x200000000ull}}) {
        SCOPED_TRACE(frames[0]);
        auto recover = [&](std::size_t cap, std::vector<devirt::ByteStore> &entries) {
            devirt::ByteStore initial(&image);
            initial.write(stack_pointer_address, 8, 0x10000);
            return devirt::recover_guest_cfg([&](auto at, auto &memory, const auto &eval)
                -> Result<devirt::EvalResult> {
                if (at == 0x1100) {
                    entries.push_back(memory);
                    devirt::EvalResult result;
                    result.stop = devirt::EvalStop::Returned;
                    return result;
                }
                if (eval.indexed_choices.empty()) {
                    devirt::EvalResult fork;
                    fork.stop = devirt::EvalStop::DataBranch;
                    fork.read_choices = {0, 1, 2, 3, 4, 5};
                    return fork;
                }
                const auto arm = eval.indexed_choices.front();
                const auto frame = arm / 3;
                memory.write(stack_pointer_address, 8, frames[frame]);
                memory.write(0x8000, 8, 0x1800 + (arm % 3) * 8);
                memory.write(0x8010, 8, payloads[frame]);
                return transfer(0x1100);
            }, image, 0x1000, std::move(initial), cap_options(cap));
        };
        std::vector<devirt::ByteStore> plain_entries, entries;
        auto capped = recover(1, entries);
        ASSERT_TRUE(capped);
        EXPECT_TRUE(capped->exploration_complete);
        EXPECT_EQ(capped->state_partitions, 5u);
        ASSERT_EQ(entries.size(), 4u);
        ASSERT_EQ(capped->instructions.size(), 2u);
        EXPECT_EQ(capped->state_partitions, 5u);
        EXPECT_EQ(capped->widened_states, 2u);
        for (unsigned frame = 0; frame < 2; ++frame) {
            unsigned exact = 0, joined = 0;
            for (const auto &entry : entries) {
                const auto rsp = entry.read(stack_pointer_address, 8);
                ASSERT_TRUE(rsp);
                ASSERT_TRUE(*rsp == frames[0] || *rsp == frames[1]);
                if (*rsp != frames[frame]) continue;
                EXPECT_EQ(entry.read(0x8010, 8), payloads[frame]);
                if (auto pointer = entry.read(0x8000, 8)) {
                    ++exact;
                    EXPECT_EQ(*pointer, 0x1800u);
                } else {
                    ++joined;
                    const auto bits = entry.read_bits(0x8000, 8);
                    EXPECT_TRUE(permits(bits, 0x1808));
                    EXPECT_TRUE(permits(bits, 0x1810));
                }
            }
            EXPECT_EQ(exact, 1u);
            EXPECT_EQ(joined, 1u);
        }
        // With the experiment disabled, retain the historical pointer filter:
        // nearby RSPs already partition, while far RSPs do not gain a new key.
        auto plain = recover(0, plain_entries);
        ASSERT_TRUE(plain);
        EXPECT_TRUE(plain->exploration_complete);
        EXPECT_EQ(plain->state_partitions, frames[0] == 0x10000 ? 7u : 4u);
    }
}

TEST(DevirtContextCap, OverflowIdentitySurvivesWideningAndRequeuesToFixedPoint) {
    auto image = image::load_raw(std::vector<std::uint8_t>(0x2000), Arch::X86_64, 0x1000);
    devirt::ByteStore initial(&image);
    initial.write(0x8000, 8, 0x1800);
    auto cfg = devirt::recover_guest_cfg([](auto at, auto &memory, const auto &eval)
        -> Result<devirt::EvalResult> {
        if (at == 0x1200) { devirt::EvalResult result; result.stop = devirt::EvalStop::Returned; return result; }
        if (auto pointer = memory.read(0x8000, 8)) {
            memory.write(0x8000, 8, *pointer + 8);
            return transfer(0x1100);
        }
        // The abstract loop state permits both a further iteration and an exit.
        if (eval.branch_choices.empty()) { devirt::EvalResult fork; fork.stop = devirt::EvalStop::DataBranch; return fork; }
        return transfer(eval.branch_choices.front() ? 0x1200 : 0x1100);
    }, image, 0x1100, std::move(initial), cap_options(1));
    ASSERT_TRUE(cfg);
    EXPECT_TRUE(cfg->exploration_complete);
    EXPECT_EQ(cfg->state_partitions, 3u);
    EXPECT_EQ(cfg->widened_states, 1u);
    EXPECT_LT(cfg->evaluations, 10u);
    EXPECT_EQ(cfg->instructions[0].edges.size(), 2u);
}

TEST(DevirtContextCap, DifferentNativeContinuationContextsNeverMerge) {
    auto image = image::load_raw(std::vector<std::uint8_t>(0x2000), Arch::X86_64, 0x1000);
    auto cfg = devirt::recover_guest_cfg([](auto at, auto &memory, const auto &eval)
        -> Result<devirt::EvalResult> {
        if (at == 0x1200) { devirt::EvalResult result; result.stop = devirt::EvalStop::Returned; return result; }
        if (at == 0x1100 || at == 0x1110) return transfer(0x1200);
        if (eval.branch_choices.empty()) { devirt::EvalResult fork; fork.stop = devirt::EvalStop::DataBranch; return fork; }
        const unsigned arm = eval.branch_choices.front();
        const auto target = 0x1100 + arm * 0x10;
        auto result = transfer(target);
        const std::uint64_t opcode = 0x2000 + arm, slot = 0x1004 + arm * 4;
        result.registers[0] = 0x1000;
        result.reads = {{opcode, 1}, {slot, 4}};
        result.dispatch_sources.push_back({slot, 4, target - 0x1000, {}, false, true, {{opcode, 1}}});
        memory.write(0x8000, 8, 0x1800);
        return result;
    }, image, 0x1000, devirt::ByteStore(&image), cap_options(1));
    ASSERT_TRUE(cfg);
    EXPECT_TRUE(cfg->exploration_complete);
    std::vector<std::optional<devirt::BytecodeDispatch>> contexts;
    for (const auto &instruction : cfg->instructions) if (instruction.handler == 0x1200)
        contexts.push_back(instruction.context);
    ASSERT_EQ(contexts.size(), 2u);
    ASSERT_TRUE(contexts[0]);
    ASSERT_TRUE(contexts[1]);
    EXPECT_NE(contexts[0], contexts[1]);
}

TEST(DevirtContextCap, UnknownFaultAndSparseEntryContractsRemainExplicit) {
    auto image = image::load_raw(std::vector<std::uint8_t>(0x2000), Arch::X86_64, 0x1000);
    for (auto stop : {devirt::EvalStop::Unknown, devirt::EvalStop::Fault}) {
        std::vector<devirt::ByteStore> entries;
        auto cfg = fan_in(image, 1, entries, stop);
        ASSERT_TRUE(cfg);
        EXPECT_FALSE(cfg->exploration_complete);
        ASSERT_FALSE(cfg->unresolved.empty());
        EXPECT_NE(cfg->unresolved.back().find(devirt::to_string(stop)), std::string::npos);
        EXPECT_EQ(cfg->state_partitions, 3u);
    }
    if (!devirt::symbolic_evaluation_available()) return;
    // Sparse entry domains are retained only with explicit membership guards.
    // Mask-compatible holes must reject rather than become valid executions.
    devirt::ByteStore sparse(&image), incoming(&image);
    sparse.write(0x8000, 8, 0x1800);
    incoming.write(0x8000, 8, 0x1818);
    ASSERT_TRUE(sparse.widen_with(incoming));
    const std::array<std::uint64_t, 1> handlers{0x1100};
    devirt::BlockSemanticOptions options;
    options.eval.return_address = 123;
    auto semantics = devirt::recover_block_semantics([](auto, auto &memory, const auto &eval) {
        return run_ir(R"(
            declare i64 @__taroo_read_64(ptr, i64)
            declare void @__taroo_fault(ptr, i64)
            define i64 @region(ptr %state, ptr %mem) {
              %pointer = call i64 @__taroo_read_64(ptr %mem, i64 32768)
              %first = icmp eq i64 %pointer, 6144
              %second = icmp eq i64 %pointer, 6168
              %valid = or i1 %first, %second
              br i1 %valid, label %done, label %invalid
            done:
              ret i64 123
            invalid:
              call void @__taroo_fault(ptr %state, i64 4352)
              ret i64 123
            })", memory, eval);
    }, image, handlers, sparse, options);
    ASSERT_TRUE(semantics);
    EXPECT_TRUE(semantics->complete);
    ASSERT_EQ(semantics->outcomes.size(), 1u);
    for (auto seed : {0x1800u, 0x1808u, 0x1810u, 0x1818u}) {
        unsigned selected = 0;
        for (const auto &outcome : semantics->outcomes) {
            ASSERT_EQ(outcome.guards.size(), 1u);
            std::map<std::uint64_t, llvm::APInt> inputs;
            for (const auto &input : outcome.guards[0].inputs()) {
                EXPECT_EQ(input.address, 0x8000u);
                inputs.emplace(input.id, llvm::APInt(input.width, seed));
            }
            auto guard = outcome.guards[0].evaluate(inputs);
            ASSERT_TRUE(guard);
            if (guard->isZero()) continue;
            ++selected;
            EXPECT_EQ(outcome.stop, devirt::EvalStop::Returned);
            EXPECT_TRUE(outcome.exact);
        }
        EXPECT_EQ(selected, (seed == 0x1800 || seed == 0x1818) ? 1u : 0u);
    }
}

TEST(DevirtContextCap, ArenaFailureStopsFurtherReplayAndSemanticEntryExport) {
#if !TAROO_HAS_BITWRIGHT
    GTEST_SKIP();
#else
    auto image = image::load_raw(std::vector<std::uint8_t>(0x2000), Arch::X86_64, 0x1000);
    auto options = cap_options(1);
    options.retain_block_entries = true;
    unsigned later_handler_calls = 0;
    auto cfg = devirt::recover_guest_cfg([&](auto at, auto &memory, const auto &eval)
        -> Result<devirt::EvalResult> {
        if (at == 0x1200) {
            ++later_handler_calls;
            devirt::EvalResult result; result.stop = devirt::EvalStop::Returned; return result;
        }
        if (at == 0x1100) {
            if (!memory.read(0x8000, 8))
                // The same arena guard protects widening and callback nodes.
                // Inject its typed budget error without building a million nodes.
                throw bitwright::Error(BW_ERR_ARENA_FULL, "injected node limit exhaustion");
            devirt::EvalResult result; result.stop = devirt::EvalStop::Returned; return result;
        }
        if (eval.indexed_choices.empty()) {
            devirt::EvalResult fork;
            fork.stop = devirt::EvalStop::DataBranch;
            fork.read_choices = {0, 1, 2, 3, 4, 5};
            return fork;
        }
        const auto arm = eval.indexed_choices.front();
        memory.write(0x8000, 8, 0x1800 + arm * 8);
        return transfer(arm < 3 ? 0x1100 : 0x1200);
    }, image, 0x1000, devirt::ByteStore(&image), options);
    ASSERT_TRUE(cfg);
    EXPECT_FALSE(cfg->exploration_complete);
    EXPECT_EQ(cfg->state_partitions, 5u);
    EXPECT_GE(cfg->widened_states, 2u);
    ASSERT_EQ(cfg->unresolved.size(), 1u);
    EXPECT_NE(cfg->unresolved[0].find("symbolic arena"), std::string::npos);
    EXPECT_NE(cfg->unresolved[0].find("node limit exhaustion"), std::string::npos);
    EXPECT_EQ(later_handler_calls, 0u);
    EXPECT_TRUE(cfg->block_entries.empty());
#endif
}
