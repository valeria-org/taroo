#include "taroo/devirt/eval.hpp"
#include "taroo/devirt/explore.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/devirt/region.hpp"
#include "taroo/image/loader.hpp"
#include "taroo/lift/module.hpp"
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>
#include <gtest/gtest.h>
#include <chrono>

using namespace taroo;

TEST(DevirtRawFragments, ArithmeticControlAndOrderedMemoryAgreeWithOptimizedPreparation) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    constexpr std::uint64_t entry = 0x1000;
    const std::vector<std::vector<std::uint8_t>> fixtures{
        // mov rax,rcx; add rax,rdx; adc rax,rdx; sbb rax,rcx; rol rax,13; ret
        {0x48, 0x89, 0xc8, 0x48, 0x01, 0xd0, 0x48, 0x11, 0xd0,
         0x48, 0x19, 0xc8, 0x48, 0xc1, 0xc0, 13, 0xc3},
        // cmp rcx,rdx; jne alternate; xor rax,rax; ret; alternate: mov rax,rdx; ret
        {0x48, 0x39, 0xd1, 0x75, 4, 0x48, 0x31, 0xc0, 0xc3, 0x48, 0x89, 0xd0, 0xc3},
        // push rbx; mov rbx,rcx; add rbx,3; store/load stack slot; pop rbx; ret
        {0x53, 0x48, 0x89, 0xcb, 0x48, 0x83, 0xc3, 3,
         0x48, 0x89, 0x5c, 0x24, 0xf8, 0x48, 0x8b, 0x44, 0x24, 0xf8, 0x5b, 0xc3}
    };
    double preparation_seconds[2]{};
    for (std::size_t fixture = 0; fixture < fixtures.size(); ++fixture) {
        SCOPED_TRACE(fixture);
        auto image = image::load_raw(fixtures[fixture], Arch::X86_64, entry);
        auto raw = sem::Lifter::create(image.arch(), sem::LiftOptions{false});
        auto optimized = sem::Lifter::create(image.arch());
        ASSERT_TRUE(raw);
        ASSERT_TRUE(optimized);
        llvm::LLVMContext context;
        lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
        std::unique_ptr<llvm::Module> modules[2];
        llvm::Function *functions[2]{};
        for (unsigned mode = 0; mode != 2; ++mode) {
            const auto begin = std::chrono::steady_clock::now();
            const auto &lifter = mode ? *optimized : *raw;
            devirt::RegionOptions region_options;
            region_options.retain_fragments = true;
            auto region = devirt::recover_region(lifter, image, entry, region_options);
            ASSERT_TRUE(region);
            EXPECT_TRUE(region->complete());
            modules[mode] = lift::create_module(context, "fixture", image.arch());
            devirt::RegionLiftOptions lift_options;
            lift_options.optimize = lift_options.deobfuscate = lift_options.fold_image_reads = lift_options.stack_memory = false;
            auto function = devirt::lift_region(*modules[mode], layout, lifter, image, *region, "region", lift_options);
            ASSERT_TRUE(function);
            functions[mode] = *function;
            EXPECT_FALSE(llvm::verifyModule(*modules[mode], &llvm::errs()));
            preparation_seconds[mode] += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        }
        const std::uint64_t values[]{0, 1, 3, 255, UINT64_MAX, 0x8000000000000000ull, 0x7fffffffffffffffull};
        for (auto a : values) for (auto b : values) {
            devirt::EvalOptions eval;
            eval.registers = devirt::concrete_registers(layout,
                {{"rcx", a}, {"rdx", b}, {"rsp", 0x9008}, {"rbx", 0x13579}});
            eval.capture_semantics = eval.capture_memory_effects = true;
            devirt::ByteStore raw_memory(&image), optimized_memory(&image);
            auto x = devirt::evaluate(*functions[0], layout, raw_memory, eval);
            auto y = devirt::evaluate(*functions[1], layout, optimized_memory, eval);
            ASSERT_TRUE(x);
            ASSERT_TRUE(y);
            EXPECT_EQ(x->stop, devirt::EvalStop::Returned);
            EXPECT_EQ(y->stop, x->stop);
            EXPECT_EQ(y->registers, x->registers);
            EXPECT_EQ(y->next, x->next);
            EXPECT_TRUE(x->memory_trace_complete);
            EXPECT_TRUE(y->memory_trace_complete);
            ASSERT_EQ(x->memory_accesses.size(), y->memory_accesses.size());
            for (std::size_t i = 0; i < x->memory_accesses.size(); ++i) {
                const auto &left = x->memory_accesses[i], &right = y->memory_accesses[i];
                EXPECT_EQ(left.write, right.write);
                EXPECT_EQ(left.address, right.address);
                EXPECT_EQ(left.bytes, right.bytes);
                EXPECT_EQ(left.instruction, right.instruction);
                // Local optimizers may remove pure LLVM steps. Compare actual
                // operation order, never incidental evaluator step numbers.
                auto lv = left.value.evaluate({}), rv = right.value.evaluate({});
                ASSERT_TRUE(lv);
                ASSERT_TRUE(rv);
                EXPECT_EQ(*lv, *rv);
            }
            EXPECT_EQ(raw_memory.written(), optimized_memory.written());
        }
    }
    RecordProperty("raw_preparation_seconds", preparation_seconds[0]);
    RecordProperty("optimized_preparation_seconds", preparation_seconds[1]);
}
