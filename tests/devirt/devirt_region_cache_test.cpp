#include "taroo/devirt/region.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/devirt/eval.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/image/loader.hpp"
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>
#include <gtest/gtest.h>
#include <chrono>

using namespace taroo;
namespace {
constexpr std::uint64_t entry = 0x1000;
void same_region(const devirt::Region &a, const devirt::Region &b) {
    ASSERT_EQ(a.entry, b.entry);
    ASSERT_EQ(a.exits, b.exits);
    ASSERT_EQ(a.steps.size(), b.steps.size());
    for (const auto &[at, x] : a.steps) {
        const auto &y = b.steps.at(at);
        EXPECT_EQ(x.address, y.address);
        EXPECT_EQ(x.length, y.length);
        EXPECT_EQ(x.disassembly, y.disassembly);
        EXPECT_EQ(x.successors, y.successors);
        EXPECT_EQ(x.synthetic_flow, y.synthetic_flow);
    }
}
std::string text(const llvm::Module &module) {
    std::string result;
    llvm::raw_string_ostream stream(result);
    module.print(stream, nullptr);
    return result;
}
}

TEST(DevirtRegionCache, OverlappingRegionsReuseExactFragmentsAndKeepBudgets) {
    auto image = image::load_raw({0x90, 0x90, 0xb8, 7, 0, 0, 0, 0xc3}, Arch::X86_64, entry);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    devirt::RegionFragmentCache cache;
    devirt::RegionOptions options;
    options.retain_fragments = true;
    auto first = devirt::recover_region(*lifter, image, entry, options, &cache);
    ASSERT_TRUE(first);
    EXPECT_EQ(cache.misses(), 4u);
    EXPECT_EQ(cache.hits(), 0u);
    auto fresh = devirt::recover_region(*lifter, image, entry + 1, options);
    auto overlapping = devirt::recover_region(*lifter, image, entry + 1, options, &cache);
    ASSERT_TRUE(fresh);
    ASSERT_TRUE(overlapping);
    same_region(*fresh, *overlapping);
    EXPECT_EQ(cache.hits(), 3u);
    EXPECT_EQ(cache.misses(), 4u);
    EXPECT_EQ(first->steps.at(entry + 2).retained->fragment,
              overlapping->steps.at(entry + 2).retained->fragment);
    options.max_instructions = 1;
    auto limited = devirt::recover_region(*lifter, image, entry, options, &cache);
    auto limited_fresh = devirt::recover_region(*lifter, image, entry, options);
    ASSERT_TRUE(limited);
    ASSERT_TRUE(limited_fresh);
    same_region(*limited_fresh, *limited);
    EXPECT_FALSE(limited->complete());
    EXPECT_EQ(limited->size(), 1u);
}

TEST(DevirtRegionCache, ChangedEncodingModeAddressAndUnmappedBytesCannotReuse) {
    auto original = image::load_raw({0xb8, 1, 0, 0, 0, 0xc3}, Arch::X86_64, entry);
    auto modified = image::load_raw({0xb8, 2, 0, 0, 0, 0xc3}, Arch::X86_64, entry);
    auto truncated = image::load_raw({0xb8, 1}, Arch::X86_64, entry);
    auto relocated = image::load_raw({0xb8, 1, 0, 0, 0, 0xc3}, Arch::X86_64, entry + 0x1000);
    auto optimized = sem::Lifter::create(original.arch());
    auto plain = sem::Lifter::create(original.arch(), sem::LiftOptions{false});
    ASSERT_TRUE(optimized);
    ASSERT_TRUE(plain);
    devirt::RegionFragmentCache cache;
    devirt::RegionOptions options;
    options.retain_fragments = true;
    auto seeded = devirt::recover_region(*optimized, original, entry, options, &cache);
    ASSERT_TRUE(seeded);
    for (unsigned which = 0; which != 3; ++which) {
        const auto &image = which == 0 ? modified : which == 1 ? original : relocated;
        const auto &lifter = which == 1 ? *plain : *optimized;
        const auto at = which == 2 ? entry + 0x1000 : entry;
        const auto misses = cache.misses();
        auto cached = devirt::recover_region(lifter, image, at, options, &cache);
        auto fresh = devirt::recover_region(lifter, image, at, options);
        ASSERT_TRUE(cached);
        ASSERT_TRUE(fresh);
        same_region(*fresh, *cached);
        EXPECT_GT(cache.misses(), misses);
    }
    auto bad = devirt::recover_region(*optimized, truncated, entry, options, &cache);
    EXPECT_FALSE(bad); // Cached five-byte MOV must not hide missing bytes.
}

TEST(DevirtRegionCache, CapacityAndCachedFaultDoNotDropInstructionsOrEffects) {
    auto image = image::load_raw({0x90, 0x90, 0x0f, 0x0b}, Arch::X86_64, entry);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    for (unsigned capacity : {0u, 1u, 4u}) {
        devirt::RegionFragmentCache cache(capacity);
        auto initial = devirt::recover_region(*lifter, image, entry, {}, &cache);
        auto warm = devirt::recover_region(*lifter, image, entry, {}, &cache);
        ASSERT_TRUE(initial);
        ASSERT_TRUE(warm);
        same_region(*initial, *warm);
        EXPECT_LE(cache.size(), capacity);
        EXPECT_EQ(warm->exits.at(entry + 2), devirt::RegionExit::Trap);
        for (const auto &[at, step] : warm->steps) EXPECT_FALSE(step.retained);
    }
    // Exact reuse also preserves a concrete ordered stack write/read pair.
    auto memory_image = image::load_raw({0x53, 0x48, 0x89, 0xcb, 0x48, 0x83, 0xc3, 3,
        0x48, 0x89, 0x5c, 0x24, 0xf8, 0x48, 0x8b, 0x44, 0x24, 0xf8, 0x5b, 0xc3}, Arch::X86_64, entry);
    devirt::RegionFragmentCache cache;
    devirt::RegionOptions options;
    options.retain_fragments = true;
    auto seed = devirt::recover_region(*lifter, memory_image, entry, options, &cache);
    auto warm = devirt::recover_region(*lifter, memory_image, entry, options, &cache);
    auto fresh = devirt::recover_region(*lifter, memory_image, entry, options);
    ASSERT_TRUE(seed);
    ASSERT_TRUE(warm);
    ASSERT_TRUE(fresh);
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(memory_image.arch()));
    auto a = lift::create_module(context, "same", memory_image.arch());
    auto b = lift::create_module(context, "same", memory_image.arch());
    devirt::RegionLiftOptions lifting;
    lifting.fold_image_reads = lifting.stack_memory = lifting.optimize = lifting.deobfuscate = false;
    auto fa = devirt::lift_region(*a, layout, *lifter, memory_image, *fresh, "region", lifting);
    auto fb = devirt::lift_region(*b, layout, *lifter, memory_image, *warm, "region", lifting);
    ASSERT_TRUE(fa);
    ASSERT_TRUE(fb);
    EXPECT_FALSE(llvm::verifyModule(*a, &llvm::errs()));
    EXPECT_FALSE(llvm::verifyModule(*b, &llvm::errs()));
    EXPECT_EQ(text(*a), text(*b));
    devirt::EvalOptions eval;
    eval.registers = devirt::concrete_registers(layout, {{"rsp", 0x9008}, {"rcx", 19}, {"rbx", 42}});
    eval.capture_semantics = eval.capture_memory_effects = true;
    devirt::ByteStore ma(&memory_image), mb(&memory_image);
    auto ea = devirt::evaluate(**fa, layout, ma, eval), eb = devirt::evaluate(**fb, layout, mb, eval);
    ASSERT_TRUE(ea);
    ASSERT_TRUE(eb);
    EXPECT_EQ(ea->stop, devirt::EvalStop::Returned);
    EXPECT_EQ(eb->stop, ea->stop);
    EXPECT_EQ(ea->registers.at(*layout.registers().find("rax")), 22u);
    EXPECT_EQ(ma.read(0x8ff8, 8), 22u);
    EXPECT_EQ(mb.read(0x8ff8, 8), 22u);
    EXPECT_EQ(eb->registers, ea->registers);
    ASSERT_EQ(eb->memory_accesses.size(), ea->memory_accesses.size());
    if (!devirt::symbolic_evaluation_available()) {
        EXPECT_FALSE(ea->memory_trace_complete);
        EXPECT_FALSE(eb->memory_trace_complete);
        EXPECT_TRUE(ea->memory_accesses.empty());
        return;
    }
    EXPECT_EQ(ea->memory_accesses.size(), 5u);
    for (std::size_t i = 0; i < ea->memory_accesses.size(); ++i) {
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

TEST(DevirtRegionCache, OverlappingSuffixPreparationRecordsActualLiftSavings) {
    std::vector<std::uint8_t> bytes;
    for (unsigned i = 0; i < 64; ++i) bytes.insert(bytes.end(), {0x48, 0x83, 0xc0, 1});
    bytes.push_back(0xc3);
    auto image = image::load_raw(bytes, Arch::X86_64, entry);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    devirt::RegionFragmentCache cache;
    double seconds[2]{};
    for (unsigned pass = 0; pass < 2; ++pass) {
        const auto start = std::chrono::steady_clock::now();
        for (unsigned i = 0; i < 8; ++i) {
            auto region = devirt::recover_region(*lifter, image, entry + i * 4, {}, pass ? &cache : nullptr);
            ASSERT_TRUE(region);
            EXPECT_TRUE(region->complete());
            EXPECT_EQ(region->size(), 65u - i);
        }
        seconds[pass] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    EXPECT_EQ(cache.misses(), 65u);
    EXPECT_EQ(cache.hits(), 427u); // 492 visited instructions, only 65 fresh lifts.
    RecordProperty("fresh_seconds", seconds[0]);
    RecordProperty("shared_seconds", seconds[1]);
    RecordProperty("fresh_instruction_lifts", 492);
    RecordProperty("shared_instruction_lifts", 65);
}
