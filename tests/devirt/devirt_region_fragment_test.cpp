#include "taroo/devirt/eval.hpp"
#include "taroo/devirt/explore.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/devirt/region.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/image/loader.hpp"
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>
#include <gtest/gtest.h>
#include <chrono>
#include <format>

using namespace taroo;

namespace {
constexpr std::uint64_t entry = 0x1000;
image::BinaryImage constant_image(unsigned value, std::uint64_t base = entry) {
    return image::load_raw({0xb8, static_cast<std::uint8_t>(value), 0, 0, 0, 0xc3}, Arch::X86_64, base);
}
devirt::RegionLiftOptions lifting(devirt::RegionLiftDiagnostics &stats) {
    devirt::RegionLiftOptions options;
    options.fold_image_reads = options.stack_memory = options.optimize = options.deobfuscate = false;
    options.fragment_diagnostics = &stats;
    return options;
}
std::string text(const llvm::Module &module) {
    std::string result;
    llvm::raw_string_ostream stream(result);
    module.print(stream, nullptr);
    return result;
}
void expect_same_region(const devirt::Region &actual, const devirt::Region &expected) {
    EXPECT_EQ(actual.entry, expected.entry);
    EXPECT_EQ(actual.exits, expected.exits);
    EXPECT_EQ(actual.complete(), expected.complete());
    ASSERT_EQ(actual.steps.size(), expected.steps.size());
    for (const auto &[at, step] : expected.steps) {
        const auto found = actual.steps.find(at);
        ASSERT_NE(found, actual.steps.end());
        const auto &other = found->second;
        EXPECT_EQ(other.address, step.address);
        EXPECT_EQ(other.length, step.length);
        EXPECT_EQ(other.disassembly, step.disassembly);
        EXPECT_EQ(other.successors, step.successors);
        EXPECT_EQ(other.synthetic_flow, step.synthetic_flow);
        ASSERT_EQ(other.retained.has_value(), step.retained.has_value());
        if (step.retained) {
            EXPECT_EQ(other.retained->encoding, step.retained->encoding);
            EXPECT_EQ(other.retained->arch, step.retained->arch);
            EXPECT_EQ(other.retained->optimized, step.retained->optimized);
        }
    }
}
}

TEST(DevirtRegionFragments, StaticControlCacheSeparatesCallAndReturnInterpretations) {
    // CALL entry+8; JMP entry+10; padding; NOP; RET; RET.
    // Obfuscated flow follows the call; ordinary flow follows its return site.
    auto image = image::load_raw({0xe8,0x03,0,0,0, 0xeb,0x03, 0x90,0x90,0xc3,0xc3}, Arch::X86_64, entry);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    devirt::RegionFragmentCache cache;
    for (bool obfuscated : {true, false, true, false}) {
        devirt::RegionOptions options;
        options.obfuscated_flow = obfuscated;
        options.retain_fragments = true;
        auto cached = devirt::recover_region(*lifter, image, entry, options, &cache);
        auto fresh = devirt::recover_region(*lifter, image, entry, options);
        ASSERT_TRUE(cached);
        ASSERT_TRUE(fresh);
        expect_same_region(*cached, *fresh);
        EXPECT_EQ(cached->steps.at(entry).synthetic_flow, obfuscated);
        EXPECT_EQ(cached->steps.at(entry).successors,
                  (std::vector<std::uint64_t>{entry + (obfuscated ? 8 : 5)}));
        EXPECT_EQ(cached->exits.at(entry + (obfuscated ? 9 : 10)),
                  obfuscated ? devirt::RegionExit::Dispatch : devirt::RegionExit::Leave);
    }
    EXPECT_GT(cache.hits(), 0u);
}

TEST(DevirtRegionFragments, StaticControlCachePreservesBoundedBranchTraversalAndTerminalExits) {
    // JZ trap; NOP; NOP; JMP ret; UD2; RET.
    auto image = image::load_raw({0x74,0x04, 0x90,0x90, 0xeb,0x02, 0x0f,0x0b, 0xc3}, Arch::X86_64, entry);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    devirt::RegionFragmentCache cache;
    auto warm = devirt::recover_region(*lifter, image, entry, {}, &cache);
    ASSERT_TRUE(warm);
    EXPECT_EQ(warm->exits.at(entry + 6), devirt::RegionExit::Trap);
    for (auto instruction_limit : {1u, 2u, 3u, 4u, 5u, 16u})
        for (auto state_limit : {1u, 2u, 3u, 4u, 5u, 16u}) {
            SCOPED_TRACE(instruction_limit);
            SCOPED_TRACE(state_limit);
            devirt::RegionOptions options;
            options.max_instructions = instruction_limit;
            options.max_states = state_limit;
            auto cached = devirt::recover_region(*lifter, image, entry, options, &cache);
            auto fresh = devirt::recover_region(*lifter, image, entry, options);
            ASSERT_TRUE(cached);
            ASSERT_TRUE(fresh);
            expect_same_region(*cached, *fresh);
        }
    // An unmapped successor is an image visit outcome, never cached control.
    auto short_image = image::load_raw({0x90}, Arch::X86_64, entry);
    auto cached = devirt::recover_region(*lifter, short_image, entry, {}, &cache);
    auto fresh = devirt::recover_region(*lifter, short_image, entry);
    ASSERT_TRUE(cached);
    ASSERT_TRUE(fresh);
    expect_same_region(*cached, *fresh);
    EXPECT_EQ(cached->exits.at(entry + 1), devirt::RegionExit::Unmapped);
}

TEST(DevirtRegionFragments, StaticControlCacheInvalidatesEncodingAndLiftModeAtCapacity) {
    auto first = image::load_raw({0xeb,0x01,0x90,0xc3,0xc3}, Arch::X86_64, entry);
    auto changed = image::load_raw({0xeb,0x02,0x90,0xc3,0xc3}, Arch::X86_64, entry);
    auto optimized = sem::Lifter::create(first.arch());
    auto raw = sem::Lifter::create(first.arch(), sem::LiftOptions{false});
    ASSERT_TRUE(optimized);
    ASSERT_TRUE(raw);
    devirt::RegionFragmentCache cache(1);
    for (unsigned run = 0; run < 6; ++run) {
        auto &image = run % 3 == 0 ? first : changed;
        auto &lifter = run % 2 ? *raw : *optimized;
        devirt::RegionOptions options;
        options.retain_fragments = true;
        options.obfuscated_flow = run % 2 != 0;
        auto cached = devirt::recover_region(lifter, image, entry, options, &cache);
        auto fresh = devirt::recover_region(lifter, image, entry, options);
        ASSERT_TRUE(cached);
        ASSERT_TRUE(fresh);
        expect_same_region(*cached, *fresh);
        EXPECT_EQ(cached->steps.at(entry).successors,
                  (std::vector<std::uint64_t>{entry + (run % 3 == 0 ? 3 : 4)}));
        EXPECT_EQ(cache.size(), 1u);
    }
    // Saturation disables insertion, not recovery or current-byte validation.
    devirt::RegionFragmentCache disabled(0);
    auto cached = devirt::recover_region(*optimized, changed, entry, {}, &disabled);
    auto fresh = devirt::recover_region(*optimized, changed, entry);
    ASSERT_TRUE(cached);
    ASSERT_TRUE(fresh);
    expect_same_region(*cached, *fresh);
    EXPECT_EQ(disabled.size(), 0u);
    EXPECT_EQ(disabled.hits(), 0u);
}

TEST(DevirtRegionFragments, DefaultsDoNotRetainAndOwnedCopiesSurviveLifterLifetime) {
    auto image = constant_image(1);
    devirt::Region saved;
    {
        auto lifter = sem::Lifter::create(image.arch());
        ASSERT_TRUE(lifter);
        auto ordinary = devirt::recover_region(*lifter, image, entry);
        ASSERT_TRUE(ordinary);
        for (const auto &[at, step] : ordinary->steps) EXPECT_FALSE(step.retained);
        devirt::RegionOptions options;
        options.retain_fragments = true;
        auto retained = devirt::recover_region(*lifter, image, entry, options);
        ASSERT_TRUE(retained);
        ASSERT_EQ(retained->steps.size(), ordinary->steps.size());
        EXPECT_EQ(retained->exits, ordinary->exits);
        for (const auto &[at, step] : retained->steps) {
            ASSERT_TRUE(step.retained);
            EXPECT_EQ(step.length, ordinary->steps.at(at).length);
            EXPECT_EQ(step.successors, ordinary->steps.at(at).successors);
            EXPECT_EQ(step.disassembly, ordinary->steps.at(at).disassembly);
        }
        saved = *retained; // copy shares immutable owners, not borrowed views
    }
    auto moved = std::move(saved);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    llvm::LLVMContext context;
    auto module = lift::create_module(context, "retained", image.arch());
    lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
    devirt::RegionLiftDiagnostics stats;
    auto fn = devirt::lift_region(*module, layout, *lifter, image, moved, "region", lifting(stats));
    ASSERT_TRUE(fn) << fn.error().message;
    EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
    EXPECT_EQ(stats.reused_fragments, moved.steps.size());
    EXPECT_EQ(stats.fresh_fragment_lifts, 0u);
}

TEST(DevirtRegionFragments, CachedTranslationMatchesFreshIRAndOrderedMemoryEffects) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    // push rbx; mov rbx,rcx; add rbx,3; write/read a stack slot; pop rbx; ret
    auto image = image::load_raw({0x53, 0x48, 0x89, 0xcb, 0x48, 0x83, 0xc3, 0x03,
        0x48, 0x89, 0x5c, 0x24, 0xf8, 0x48, 0x8b, 0x44, 0x24, 0xf8, 0x5b, 0xc3}, Arch::X86_64, entry);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    auto plain = devirt::recover_region(*lifter, image, entry);
    devirt::RegionOptions options;
    options.retain_fragments = true;
    auto retained = devirt::recover_region(*lifter, image, entry, options);
    ASSERT_TRUE(plain);
    ASSERT_TRUE(retained);
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
    auto fresh_module = lift::create_module(context, "same", image.arch());
    auto reused_module = lift::create_module(context, "same", image.arch());
    devirt::RegionLiftDiagnostics fresh_stats, reused_stats;
    auto fresh = devirt::lift_region(*fresh_module, layout, *lifter, image, *plain, "region", lifting(fresh_stats));
    auto reused = devirt::lift_region(*reused_module, layout, *lifter, image, *retained, "region", lifting(reused_stats));
    ASSERT_TRUE(fresh);
    ASSERT_TRUE(reused);
    EXPECT_FALSE(llvm::verifyModule(*fresh_module, &llvm::errs()));
    EXPECT_FALSE(llvm::verifyModule(*reused_module, &llvm::errs()));
    EXPECT_EQ(text(*fresh_module), text(*reused_module));
    EXPECT_EQ(fresh_stats.fresh_fragment_lifts, plain->size());
    EXPECT_EQ(reused_stats.reused_fragments, retained->size());
    devirt::NativeHandlerCache nameless_cache(*lifter, image);
    EXPECT_EQ(reused_stats.fresh_fragment_lifts, 0u);
    for (auto input : {0ull, 1ull, 255ull, 0x8000000000000000ull, ~0ull}) {
        SCOPED_TRACE(input);
        devirt::EvalOptions eval;
        eval.registers = devirt::concrete_registers(layout, {{"rcx", input}, {"rsp", 0x9008}, {"rbx", 0x13579}});
        eval.capture_semantics = true;
        eval.capture_memory_effects = true;
        devirt::ByteStore a(&image), b(&image);
        auto left = devirt::evaluate(**fresh, layout, a, eval);
        auto right = devirt::evaluate(**reused, layout, b, eval);
        devirt::ByteStore unnamed_memory(&image);
        auto unnamed = nameless_cache.evaluate(entry, unnamed_memory, eval);
        ASSERT_TRUE(left);
        ASSERT_TRUE(right);
        ASSERT_TRUE(unnamed);
        EXPECT_EQ(unnamed->stop, left->stop);
        EXPECT_EQ(unnamed->next, left->next);
        EXPECT_EQ(unnamed->registers, left->registers);
        EXPECT_EQ(unnamed->memory_trace_complete, left->memory_trace_complete);
        ASSERT_EQ(unnamed->memory_accesses.size(), left->memory_accesses.size());
        EXPECT_EQ(left->stop, devirt::EvalStop::Returned);
        EXPECT_EQ(right->stop, left->stop);
        EXPECT_EQ(right->next, left->next);
        EXPECT_EQ(right->registers, left->registers);
        EXPECT_EQ(right->registers.at(*layout.registers().find("rax")), input + 3);
        EXPECT_EQ(right->registers.at(*layout.registers().find("rbx")), 0x13579u);
        EXPECT_EQ(a.read(0x8ff8, 8), b.read(0x8ff8, 8));
        EXPECT_TRUE(left->memory_trace_complete);
        EXPECT_TRUE(right->memory_trace_complete);
        ASSERT_EQ(left->memory_accesses.size(), 5u);
        ASSERT_EQ(left->memory_accesses.size(), right->memory_accesses.size());
        for (std::size_t i = 0; i != left->memory_accesses.size(); ++i) {
            const auto &x = left->memory_accesses[i], &y = right->memory_accesses[i];
            EXPECT_EQ(x.write, y.write);
            EXPECT_EQ(x.address, y.address);
            EXPECT_EQ(x.bytes, y.bytes);
            EXPECT_EQ(x.instruction, y.instruction);
            EXPECT_EQ(x.step, y.step);
            auto xv = x.value.evaluate({}), yv = y.value.evaluate({});
            ASSERT_TRUE(xv);
            ASSERT_TRUE(yv);
            EXPECT_EQ(*xv, *yv);
            const auto &z = unnamed->memory_accesses[i];
            EXPECT_EQ(z.write, x.write);
            EXPECT_EQ(z.address, x.address);
            EXPECT_EQ(z.bytes, x.bytes);
            EXPECT_EQ(z.instruction, x.instruction);
            EXPECT_EQ(z.step, x.step);
            auto zv = z.value.evaluate({});
            ASSERT_TRUE(zv);
            EXPECT_EQ(*zv, *xv);
        }
    }
}

TEST(DevirtRegionFragments, StaleEncodingAndOptimizationModesFallBack) {
    auto original = constant_image(1), modified = constant_image(2);
    auto optimized = sem::Lifter::create(original.arch());
    auto unoptimized = sem::Lifter::create(original.arch(), sem::LiftOptions{false});
    ASSERT_TRUE(optimized);
    ASSERT_TRUE(unoptimized);
    devirt::RegionOptions options;
    options.retain_fragments = true;
    auto region = devirt::recover_region(*optimized, original, entry, options);
    ASSERT_TRUE(region);
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(original.arch()));
    for (unsigned mode = 0; mode != 2; ++mode) {
        auto &image = mode ? original : modified;
        auto &lifter = mode ? *unoptimized : *optimized;
        auto module = lift::create_module(context, "fallback", image.arch());
        devirt::RegionLiftDiagnostics stats;
        auto fn = devirt::lift_region(*module, layout, lifter, image, *region, "region", lifting(stats));
        ASSERT_TRUE(fn);
        EXPECT_EQ(stats.fresh_fragment_lifts, mode ? region->size() : 1u);
        EXPECT_EQ(stats.reused_fragments, mode ? 0u : 1u);
        devirt::EvalOptions eval;
        eval.registers = devirt::concrete_registers(layout, {{"rsp", 0x9008}});
        devirt::ByteStore memory(&image);
        auto evaluated = devirt::evaluate(**fn, layout, memory, eval);
        ASSERT_TRUE(evaluated);
        EXPECT_EQ(evaluated->stop, devirt::EvalStop::Returned);
        EXPECT_EQ(evaluated->registers.at(*layout.registers().find("rax")), mode ? 1u : 2u);
    }
}

TEST(DevirtRegionFragments, WrongAddressAndMissingOwnerFallBackWithoutSuppressingFault) {
    auto original = constant_image(1), relocated = constant_image(1, 0x2000);
    auto lifter = sem::Lifter::create(original.arch());
    ASSERT_TRUE(lifter);
    devirt::RegionOptions options;
    options.retain_fragments = true;
    auto region = devirt::recover_region(*lifter, original, entry, options);
    auto other = devirt::recover_region(*lifter, relocated, 0x2000, options);
    ASSERT_TRUE(region);
    ASSERT_TRUE(other);
    region->steps.at(entry).retained = other->steps.at(0x2000).retained;
    region->steps.at(entry + 5).retained->fragment.reset();
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(original.arch()));
    auto module = lift::create_module(context, "wrong-address", original.arch());
    devirt::RegionLiftDiagnostics stats;
    auto fn = devirt::lift_region(*module, layout, *lifter, original, *region, "region", lifting(stats));
    ASSERT_TRUE(fn);
    EXPECT_EQ(stats.reused_fragments, 0u);
    EXPECT_EQ(stats.fresh_fragment_lifts, region->size());
    // UD2 remains a real fault in either translation, not a skipped fragment.
    auto fault_image = image::load_raw({0x0f, 0x0b}, Arch::X86_64, entry);
    for (bool retain : {false, true}) {
        options.retain_fragments = retain;
        auto fault_region = devirt::recover_region(*lifter, fault_image, entry, options);
        ASSERT_TRUE(fault_region);
        auto fault_module = lift::create_module(context, "fault", original.arch());
        auto fault = devirt::lift_region(*fault_module, layout, *lifter, fault_image, *fault_region, "region", lifting(stats));
        ASSERT_TRUE(fault);
        devirt::ByteStore memory(&fault_image);
        auto evaluated = devirt::evaluate(**fault, layout, memory);
        ASSERT_TRUE(evaluated);
        EXPECT_EQ(evaluated->stop, devirt::EvalStop::Fault);
    }
}

TEST(DevirtRegionFragments, NativeEntriesReuseCompleteBodiesWithoutCapturingPrefixValues) {
    // MOV RAX,RCX; ADD RAX,RDX; RET. Entry+3 must start with caller RAX,
    // never execute the preceding MOV from the originally cached entry.
    auto image = image::load_raw({0x48,0x89,0xc8, 0x48,0x01,0xd0, 0xc3}, Arch::X86_64, entry);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
    devirt::NativeHandlerCache shared(*lifter, image), cold(*lifter, image);
    devirt::EvalOptions options;
    options.capture_semantics = options.capture_memory_effects = options.trace_dispatch_dependencies = true;
    options.registers = devirt::concrete_registers(layout, {{"rax",42}, {"rcx",7}, {"rdx",5}, {"rsp",0x9008}});
    devirt::ByteStore prefix(&image);
    auto first = shared.evaluate(entry, prefix, options);
    ASSERT_TRUE(first);
    EXPECT_EQ(first->registers.at(*layout.registers().find("rax")), 12u);
    ASSERT_EQ(shared.statistics().lifted_instruction_instances, 3u);
    for (auto limit : {1u, 1000u}) {
        options.max_steps = limit;
        devirt::ByteStore a(&image), b(&image);
        auto x = shared.evaluate(entry + 3, a, options);
        auto y = cold.evaluate(entry + 3, b, options);
        ASSERT_TRUE(x);
        ASSERT_TRUE(y);
        EXPECT_EQ(x->stop, y->stop);
        EXPECT_EQ(x->steps, y->steps);
        EXPECT_EQ(x->registers, y->registers);
        EXPECT_EQ(x->next, y->next);
        EXPECT_EQ(a.written(), b.written());
        EXPECT_EQ(x->memory_trace_complete, y->memory_trace_complete);
        ASSERT_EQ(x->memory_accesses.size(), y->memory_accesses.size());
        for (std::size_t i = 0; i < x->memory_accesses.size(); ++i) {
            EXPECT_EQ(x->memory_accesses[i].step, y->memory_accesses[i].step);
            EXPECT_EQ(x->memory_accesses[i].instruction, y->memory_accesses[i].instruction);
            EXPECT_EQ(x->memory_accesses[i].address, y->memory_accesses[i].address);
        }
        if (limit > 1) {
            EXPECT_EQ(x->stop, devirt::EvalStop::Returned);
            EXPECT_EQ(x->registers.at(*layout.registers().find("rax")), 47u);
        }
    }
    EXPECT_EQ(shared.size(), 2u);
    EXPECT_EQ(shared.statistics().lifted_instruction_instances, 3u);
    EXPECT_EQ(cold.statistics().lifted_instruction_instances, 2u);
    devirt::NativeHandlerCache bounded(*lifter, image, {}, 1);
    devirt::ByteStore a(&image), b(&image);
    ASSERT_TRUE(bounded.evaluate(entry, a, options));
    EXPECT_FALSE(bounded.evaluate(entry + 3, b, options));
}

TEST(DevirtRegionFragments, SharedNativeEntriesPreserveStaticDecodeFaults) {
    auto image = image::load_raw({0x48,0x89,0xc8, 0x48,0x01,0xd0, 0x0f}, Arch::X86_64, entry);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    devirt::NativeHandlerCache cache(*lifter, image);
    devirt::ByteStore a(&image), b(&image);
    ASSERT_TRUE(cache.evaluate(entry, a));
    EXPECT_EQ(cache.statistics().lifted_instruction_instances, 2u);
    auto shared = cache.evaluate(entry + 3, b);
    ASSERT_TRUE(shared);
    devirt::NativeHandlerCache cold(*lifter, image);
    devirt::ByteStore c(&image);
    auto fresh = cold.evaluate(entry + 3, c);
    ASSERT_TRUE(fresh);
    EXPECT_EQ(shared->stop, devirt::EvalStop::Fault);
    EXPECT_EQ(shared->stop, fresh->stop);
    EXPECT_EQ(shared->steps, fresh->steps);
    EXPECT_EQ(shared->registers, fresh->registers);
    EXPECT_EQ(b.written(), c.written());
    EXPECT_EQ(cache.statistics().lifted_instruction_instances, 2u);
    EXPECT_EQ(cache.statistics().shared_native_entries, 1u);
}

TEST(DevirtRegionFragments, BudgetLimitedNativeBodiesCannotProvideAlternativeEntries) {
    auto image = image::load_raw({0x48,0x89,0xc8, 0x48,0x01,0xd0, 0xc3}, Arch::X86_64, entry);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    devirt::RegionOptions options;
    options.max_instructions = 2;
    devirt::NativeHandlerCache cache(*lifter, image, options);
    devirt::ByteStore a(&image), b(&image);
    ASSERT_TRUE(cache.evaluate(entry, a));
    EXPECT_EQ(cache.statistics().reuse_rejected_budget, 1u);
    ASSERT_TRUE(cache.evaluate(entry + 3, b));
    // The fresh suffix now has room for RET, omitted by the first walk.
    EXPECT_EQ(cache.statistics().lifted_instruction_instances, 4u);
    EXPECT_EQ(cache.statistics().shared_native_entries, 0u);
}

TEST(DevirtRegionFragments, SharedIncompleteBodiesPreserveBothArmsEffectsAndBudgets) {
    // MOV RAX,RCX; TEST EDX,EDX; JZ bad; MOV [R8],RAX; RET; bad.
    // The bad arm is either a truncated instruction or unmapped memory.
    for (bool truncated : {false, true}) {
        std::vector<std::uint8_t> bytes{0x48,0x89,0xc8, 0x85,0xd2, 0x74,0x04,
            0x49,0x89,0x00, 0xc3};
        if (truncated) bytes.push_back(0x0f);
        auto image = image::load_raw(bytes, Arch::X86_64, entry);
        auto lifter = sem::Lifter::create(image.arch()); ASSERT_TRUE(lifter);
        llvm::LLVMContext context;
        lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
        devirt::NativeHandlerCache shared(*lifter, image), cold(*lifter, image);
        devirt::ByteStore prefix(&image);
        ASSERT_TRUE(shared.evaluate(entry, prefix));
        const auto construction = shared.statistics().lifted_instruction_instances;
        for (auto arm : {0u, 1u}) for (auto limit : {1u, 7u, 1000u}) {
            SCOPED_TRACE(std::format("truncated={} arm={} limit={}", truncated, arm, limit));
            devirt::EvalOptions options;
            options.max_steps = limit;
            options.capture_semantics = options.capture_memory_effects = options.trace_dispatch_dependencies = true;
            options.registers = devirt::concrete_registers(layout,
                {{"rax",42}, {"rcx",7}, {"rdx",arm}, {"rsp",0x9008}, {"r8",0xa000}});
            devirt::ByteStore a(&image), b(&image);
            auto x = shared.evaluate(entry + 3, a, options);
            auto y = cold.evaluate(entry + 3, b, options);
            ASSERT_TRUE(x); ASSERT_TRUE(y);
            EXPECT_EQ(x->stop, y->stop);
            EXPECT_EQ(x->steps, y->steps);
            EXPECT_EQ(x->registers, y->registers);
            EXPECT_EQ(x->next, y->next);
            EXPECT_EQ(a.written(), b.written());
            EXPECT_EQ(x->memory_trace_complete, y->memory_trace_complete);
            ASSERT_EQ(x->memory_accesses.size(), y->memory_accesses.size());
            for (std::size_t i = 0; i < x->memory_accesses.size(); ++i) {
                const auto &left = x->memory_accesses[i], &right = y->memory_accesses[i];
                EXPECT_EQ(left.step, right.step);
                EXPECT_EQ(left.instruction, right.instruction);
                EXPECT_EQ(left.write, right.write);
                EXPECT_EQ(left.address, right.address);
                EXPECT_EQ(left.bytes, right.bytes);
                auto lv = left.value.evaluate({}), rv = right.value.evaluate({});
                ASSERT_TRUE(lv); ASSERT_TRUE(rv); EXPECT_EQ(*lv, *rv);
            }
            if (limit == 1000) {
                EXPECT_EQ(x->stop, arm ? devirt::EvalStop::Returned : devirt::EvalStop::Fault);
                if (arm) EXPECT_EQ(a.read(0xa000, 8), 42u);
            }
        }
        EXPECT_EQ(shared.statistics().lifted_instruction_instances, construction);
        EXPECT_EQ(shared.statistics().shared_native_entries, 1u);
    }
}

TEST(DevirtRegionFragments, NativeCacheDoesNotCaptureInputStateAndColdPreparationMeasurement) {
    auto image = constant_image(7);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    devirt::NativeHandlerCache cache(*lifter, image);
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
    for (auto rsp : {0x9008u, 0xa008u}) {
        devirt::EvalOptions eval;
        eval.registers = devirt::concrete_registers(layout, {{"rsp", rsp}, {"rbx", rsp + 123}});
        devirt::ByteStore memory(&image);
        auto value = cache.evaluate(entry, memory, eval);
        ASSERT_TRUE(value);
        EXPECT_EQ(value->stop, devirt::EvalStop::Returned);
        EXPECT_EQ(value->registers.at(*layout.registers().find("rbx")), rsp + 123);
    }
    EXPECT_EQ(cache.size(), 1u);
    const auto stats = cache.statistics();
    EXPECT_EQ(stats.lifted_instruction_instances, 2u);
    EXPECT_EQ(stats.retained_fragments, 2u);
    EXPECT_EQ(stats.fragment_misses, 2u);
    EXPECT_EQ(stats.fragment_hits, 0u);
    std::vector<std::uint8_t> bytes{0x48, 0x89, 0xc8}; // mov rax,rcx
    for (unsigned i = 0; i != 64; ++i) bytes.insert(bytes.end(), {0x48, 0x83, 0xc0, 0x01});
    bytes.push_back(0xc3);
    auto sample = image::load_raw(bytes, Arch::X86_64, entry);
    double elapsed[2]{};
    std::uint64_t fresh[2]{}, reused[2]{};
    for (unsigned repeat = 0; repeat != 8; ++repeat) for (unsigned order = 0; order != 2; ++order) {
        const unsigned retain = (order + repeat) & 1;
        const auto begin = std::chrono::steady_clock::now();
        devirt::RegionOptions options;
        options.retain_fragments = retain != 0;
        auto region = devirt::recover_region(*lifter, sample, entry, options);
        ASSERT_TRUE(region);
        auto module = lift::create_module(context, "measurement", sample.arch());
        devirt::RegionLiftDiagnostics stats;
        auto fn = devirt::lift_region(*module, layout, *lifter, sample, *region, "region", lifting(stats));
        ASSERT_TRUE(fn);
        elapsed[retain] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
        fresh[retain] += stats.fresh_fragment_lifts;
        reused[retain] += stats.reused_fragments;
    }
    EXPECT_EQ(fresh[0], 8u * 66);
    EXPECT_EQ(fresh[1], 0u);
    EXPECT_EQ(reused[1], 8u * 66);
    RecordProperty("fixture_fresh_milliseconds", elapsed[0]);
    RecordProperty("fixture_retained_milliseconds", elapsed[1]);
    RecordProperty("fixture_fresh_second_lifts", fresh[0]);
    RecordProperty("fixture_retained_second_lifts", fresh[1]);
}

TEST(DevirtRegionFragments, DifferentNativePrefixesShareSuffixConstructionAndExactEffects) {
    // Two distinct MOV/JMP prefixes converge on ADD; MOV [R9],RAX; RET.
    auto image = image::load_raw({0x48,0x89,0xc8, 0xeb,0x07,
        0x48,0x89,0xd0, 0xeb,0x02, 0x90,0x90,
        0x4c,0x01,0xc0, 0x49,0x89,0x01, 0xc3}, Arch::X86_64, entry);
    auto lifter = sem::Lifter::create(image.arch()); ASSERT_TRUE(lifter);
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
    devirt::NativeHandlerCache shared(*lifter, image);
    for (auto at : {entry, entry + 5, entry}) {
        devirt::NativeHandlerCache cold(*lifter, image);
        for (auto limit : {1u, 7u, 30u, 1000u}) {
            devirt::EvalOptions options;
            options.max_steps = limit;
            options.capture_semantics = options.capture_memory_effects = options.trace_dispatch_dependencies = true;
            options.registers = devirt::concrete_registers(layout,
                {{"rcx",17}, {"rdx",9}, {"rsp",0x9008}, {"r8",5}, {"r9",0xa000}});
            devirt::ByteStore a(&image), b(&image);
            auto x = shared.evaluate(at, a, options), y = cold.evaluate(at, b, options);
            ASSERT_TRUE(x); ASSERT_TRUE(y);
            EXPECT_EQ(x->stop, y->stop);
            EXPECT_EQ(x->steps, y->steps);
            EXPECT_EQ(x->next, y->next);
            EXPECT_EQ(x->registers, y->registers);
            EXPECT_EQ(a.written(), b.written());
            EXPECT_EQ(x->memory_trace_complete, y->memory_trace_complete);
            ASSERT_EQ(x->memory_accesses.size(), y->memory_accesses.size());
            for (std::size_t i = 0; i < x->memory_accesses.size(); ++i) {
                const auto &left = x->memory_accesses[i], &right = y->memory_accesses[i];
                EXPECT_EQ(left.step, right.step); EXPECT_EQ(left.instruction, right.instruction);
                EXPECT_EQ(left.write, right.write); EXPECT_EQ(left.address, right.address);
                EXPECT_EQ(left.bytes, right.bytes);
                auto lv = left.value.evaluate({}), rv = right.value.evaluate({});
                ASSERT_TRUE(lv); ASSERT_TRUE(rv); EXPECT_EQ(*lv, *rv);
            }
            if (limit == 1000) EXPECT_EQ(a.read(0xa000, 8), at == entry ? 22u : 14u);
        }
    }
    EXPECT_EQ(shared.statistics().lifted_instruction_instances, 7u);
    EXPECT_EQ(shared.size(), 2u);
}

TEST(DevirtRegionFragments, FailedWideAppendLeavesEarlierAndLaterNativeBodiesUsable) {
    std::vector<std::uint8_t> bytes{0xb8,7,0,0,0,0xc3};
    bytes.resize(16, 0x90);
    // A wide arm needs entry allocas; the UD2 arm also creates a fault helper
    // and string global, so rejecting the append must clean up both kinds.
    bytes.insert(bytes.end(), {0x4d,0x85,0xd2, 0x74,0x09,
        0xf3,0x0f,0x6f,0x01, 0xf3,0x0f,0x7f,0x02, 0xc3, 0x0f,0x0b});
    bytes.resize(32, 0x90);
    bytes.insert(bytes.end(), {0xb8,9,0,0,0,0xc3});
    auto image = image::load_raw(bytes, Arch::X86_64, entry);
    auto lifter = sem::Lifter::create(image.arch()); ASSERT_TRUE(lifter);
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
    devirt::NativeHandlerCache shared(*lifter, image);
    for (auto offset : {0u, 16u, 0u, 32u, 16u}) {
        devirt::NativeHandlerCache cold(*lifter, image);
        devirt::EvalOptions options;
        options.capture_semantics = options.capture_memory_effects = true;
        options.registers = devirt::with_user_environment(layout, devirt::concrete_registers(layout,
            {{"rcx",0xa000}, {"rdx",0xb000}, {"rsp",0x9008}, {"r10",1}}));
        devirt::ByteStore a(&image), b(&image);
        for (auto *memory : {&a, &b}) {
            memory->write(0xa000, 8, 0x123456789abcdef0ull);
            memory->write(0xa008, 8, 0xfedcba9876543210ull);
        }
        auto x = shared.evaluate(entry + offset, a, options);
        auto y = cold.evaluate(entry + offset, b, options);
        ASSERT_TRUE(x); ASSERT_TRUE(y);
        EXPECT_EQ(x->stop, y->stop); EXPECT_EQ(x->steps, y->steps);
        EXPECT_EQ(x->registers, y->registers); EXPECT_EQ(a.written(), b.written());
        ASSERT_EQ(x->memory_accesses.size(), y->memory_accesses.size());
        for (std::size_t i = 0; i < x->memory_accesses.size(); ++i) {
            EXPECT_EQ(x->memory_accesses[i].step, y->memory_accesses[i].step);
            EXPECT_EQ(x->memory_accesses[i].instruction, y->memory_accesses[i].instruction);
            EXPECT_EQ(x->memory_accesses[i].address, y->memory_accesses[i].address);
        }
        if (offset == 16) {
            EXPECT_EQ(a.read(0xb000, 8), 0x123456789abcdef0ull);
            EXPECT_EQ(a.read(0xb008, 8), 0xfedcba9876543210ull);
        }
    }
    EXPECT_EQ(shared.size(), 3u);
}

TEST(DevirtRegionFragments, AppendedPrefixesKeepSharedLoopEdgesAndStepBudgets) {
    auto image = image::load_raw({0x48,0x89,0xc8, 0xeb,0x07,
        0x48,0x89,0xd0, 0xeb,0x02, 0x90,0x90,
        0x48,0xff,0xc0, 0x49,0xff,0xc8, 0x75,0xf8, 0xc3}, Arch::X86_64, entry);
    auto lifter = sem::Lifter::create(image.arch()); ASSERT_TRUE(lifter);
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
    devirt::NativeHandlerCache shared(*lifter, image);
    for (auto at : {entry, entry + 5, entry}) {
        devirt::NativeHandlerCache cold(*lifter, image);
        for (auto limit : {1u, 10u, 50u, 1000u}) {
            devirt::EvalOptions options;
            options.max_steps = limit;
            options.registers = devirt::concrete_registers(layout,
                {{"rcx",17}, {"rdx",9}, {"r8",2}, {"rsp",0x9008}});
            devirt::ByteStore a(&image), b(&image);
            auto x = shared.evaluate(at, a, options), y = cold.evaluate(at, b, options);
            ASSERT_TRUE(x); ASSERT_TRUE(y);
            EXPECT_EQ(x->stop, y->stop); EXPECT_EQ(x->steps, y->steps);
            EXPECT_EQ(x->registers, y->registers); EXPECT_EQ(a.written(), b.written());
            if (limit == 1000)
                EXPECT_EQ(x->registers.at(*layout.registers().find("rax")), at == entry ? 19u : 11u);
        }
    }
    EXPECT_EQ(shared.statistics().lifted_instruction_instances, 8u);
}
