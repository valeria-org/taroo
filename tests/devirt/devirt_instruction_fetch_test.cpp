#include "taroo/devirt/eval.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/devirt/region.hpp"
#include "taroo/image/loader.hpp"
#include "taroo/lift/module.hpp"

#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>
#include <gtest/gtest.h>

using namespace taroo;
namespace {
constexpr std::uint64_t entry = 0x1000;
std::string ir(const llvm::Module &module) {
    std::string result;
    llvm::raw_string_ostream stream(result);
    module.print(stream, nullptr);
    return result;
}
void same_region(const devirt::Region &a, const devirt::Region &b) {
    ASSERT_EQ(a.entry, b.entry);
    ASSERT_EQ(a.exits, b.exits);
    ASSERT_EQ(a.steps.size(), b.steps.size());
    for (const auto &[at, step] : a.steps) {
        const auto &other = b.steps.at(at);
        EXPECT_EQ(step.length, other.length);
        EXPECT_EQ(step.disassembly, other.disassembly);
        EXPECT_EQ(step.successors, other.successors);
        EXPECT_EQ(step.synthetic_flow, other.synthetic_flow);
    }
}
void compare_lifting_and_effects(const image::BinaryImage &a, const image::BinaryImage &b,
                                std::uint64_t expected, std::size_t memory_events) {
    auto lifter = sem::Lifter::create(Arch::X86_64);
    ASSERT_TRUE(lifter);
    devirt::RegionOptions options;
    options.retain_fragments = true;
    devirt::RegionFragmentCache cache;
    auto ra = devirt::recover_region(*lifter, a, entry, options, &cache);
    auto rb = devirt::recover_region(*lifter, b, entry, options, &cache);
    auto fresh = devirt::recover_region(*lifter, b, entry);
    ASSERT_TRUE(ra);
    ASSERT_TRUE(rb);
    ASSERT_TRUE(fresh);
    ASSERT_TRUE(ra->complete());
    ASSERT_TRUE(rb->complete());
    same_region(*ra, *rb);
    same_region(*rb, *fresh);
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    auto ma = lift::create_module(context, "fetch", Arch::X86_64);
    auto mb = lift::create_module(context, "fetch", Arch::X86_64);
    auto mc = lift::create_module(context, "fetch", Arch::X86_64);
    devirt::RegionLiftOptions lifting;
    lifting.optimize = lifting.fold_image_reads = lifting.stack_memory = lifting.deobfuscate = false;
    auto fa = devirt::lift_region(*ma, layout, *lifter, a, *ra, "region", lifting);
    auto fb = devirt::lift_region(*mb, layout, *lifter, b, *rb, "region", lifting);
    auto fc = devirt::lift_region(*mc, layout, *lifter, b, *fresh, "region", lifting);
    ASSERT_TRUE(fa);
    ASSERT_TRUE(fb);
    ASSERT_TRUE(fc);
    EXPECT_FALSE(llvm::verifyModule(*ma, &llvm::errs()));
    EXPECT_FALSE(llvm::verifyModule(*mb, &llvm::errs()));
    EXPECT_FALSE(llvm::verifyModule(*mc, &llvm::errs()));
    EXPECT_EQ(ir(*ma), ir(*mb));
    EXPECT_EQ(ir(*mb), ir(*mc));
    devirt::EvalOptions eval;
    eval.registers = devirt::concrete_registers(layout, {{"rsp", 0x9008}, {"rcx", expected}});
    eval.capture_semantics = eval.capture_memory_effects = true;
    devirt::ByteStore memory_a(&a), memory_b(&b);
    memory_a.write(0x9008, 8, 0x12345678);
    memory_b.write(0x9008, 8, 0x12345678);
    auto ea = devirt::evaluate(**fa, layout, memory_a, eval);
    auto eb = devirt::evaluate(**fb, layout, memory_b, eval);
    ASSERT_TRUE(ea);
    ASSERT_TRUE(eb);
    EXPECT_EQ(ea->stop, devirt::EvalStop::Returned);
    EXPECT_EQ(eb->stop, devirt::EvalStop::Returned);
    EXPECT_EQ(ea->registers.at(*layout.registers().find("rax")), expected);
    EXPECT_EQ(ea->registers, eb->registers);
    ASSERT_EQ(ea->memory_accesses.size(), eb->memory_accesses.size());
    if (!devirt::symbolic_evaluation_available()) {
        EXPECT_FALSE(ea->memory_trace_complete);
        EXPECT_FALSE(eb->memory_trace_complete);
        EXPECT_TRUE(ea->memory_accesses.empty());
        return;
    }
    ASSERT_EQ(ea->memory_accesses.size(), memory_events);
    for (std::size_t i = 0; i < memory_events; ++i) {
        const auto &x = ea->memory_accesses[i], &y = eb->memory_accesses[i];
        EXPECT_EQ(x.write, y.write);
        EXPECT_EQ(x.address, y.address);
        EXPECT_EQ(x.bytes, y.bytes);
        EXPECT_EQ(x.instruction, y.instruction);
        EXPECT_EQ(x.step, y.step);
        auto xv = x.value.evaluate({}), yv = y.value.evaluate({});
        ASSERT_TRUE(xv);
        ASSERT_TRUE(yv);
        EXPECT_EQ(*xv, *yv);
    }
}
image::BinaryImage split_mov(bool zero_tail, bool gap = false) {
    auto bytes = std::make_shared<std::vector<std::uint8_t>>(
        std::initializer_list<std::uint8_t>{0xb8, 7, 0, 0, 0, 0xc3});
    image::ImageBuilder builder(image::Format::Raw, Arch::X86_64, "split");
    builder.keep_alive(bytes);
    builder.set_entry(entry);
    const auto permissions = image::Perm::Read | image::Perm::Execute;
    builder.add_segment({"first", entry, zero_tail ? 5u : 2u, permissions,
                         std::span<const std::uint8_t>(*bytes).first(2)});
    builder.add_segment({"second", entry + (zero_tail ? 5u : 2u) + (gap ? 1u : 0u),
                         32u, permissions, std::span<const std::uint8_t>(*bytes).subspan(zero_tail ? 5u : 2u)});
    return std::move(builder).build();
}
}

TEST(DevirtInstructionFetch, BulkAndShortMappedPrefixesKeepExactIRAndOrderedEffects) {
    // PUSH RCX; POP RAX; RET. The short image requires prefix fallback for
    // every fetch, while the padded image admits each full-size bulk read.
    std::vector<std::uint8_t> bytes{0x51, 0x58, 0xc3};
    auto short_image = image::load_raw(bytes, Arch::X86_64, entry);
    bytes.resize(32, 0x90);
    auto padded = image::load_raw(bytes, Arch::X86_64, entry);
    compare_lifting_and_effects(padded, short_image, 0x123456789abcdef0, 3);
}

TEST(DevirtInstructionFetch, AdjacentSegmentsAndZeroFilledOperandsMatchBackedBytes) {
    std::vector<std::uint8_t> bytes{0xb8, 7, 0, 0, 0, 0xc3};
    bytes.resize(40, 0);
    auto backed = image::load_raw(bytes, Arch::X86_64, entry);
    for (bool zero_tail : {false, true}) {
        auto split = split_mov(zero_tail);
        compare_lifting_and_effects(backed, split, 7, 1);
    }
}

TEST(DevirtInstructionFetch, MissingOperandBytesCannotBeFilledFromBeyondAnUnmappedGap) {
    auto lifter = sem::Lifter::create(Arch::X86_64);
    ASSERT_TRUE(lifter);
    devirt::RegionFragmentCache cache;
    auto full = split_mov(false);
    auto gap = split_mov(false, true);
    ASSERT_TRUE(devirt::recover_region(*lifter, full, entry, {}, &cache));
    EXPECT_FALSE(devirt::recover_region(*lifter, gap, entry));
    EXPECT_FALSE(devirt::recover_region(*lifter, gap, entry, {}, &cache));
    EXPECT_FALSE(devirt::recover_region(*lifter, gap, entry + 2));
}
