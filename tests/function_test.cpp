#include "taroo/image/loader.hpp"
#include "taroo/lift/function.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/lift/optimize.hpp"
#include "taroo/lift/state.hpp"
#include "taroo/testing/difftest.hpp"

#include <gtest/gtest.h>

#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>

#include <filesystem>
#include <stdexcept>

using namespace taroo;
namespace dt = taroo::testing;

namespace {

image::BinaryImage load_fixture(std::string_view name) {
    auto img = image::load_file(std::filesystem::path(TAROO_FIXTURE_DIR) / name);
    // A missing fixture fails the test; dereferencing the error would crash it.
    if (!img) throw std::runtime_error(img.error().message);
    return std::move(*img);
}

std::uint64_t export_address(const image::BinaryImage &img, std::string_view suffix) {
    for (const auto &exp : img.exports())
        if (exp.name.ends_with(suffix)) return exp.address;
    ADD_FAILURE() << "no export " << suffix;
    return 0;
}

std::size_t flag_stores(const llvm::Function &fn) {
    std::size_t n = 0;
    for (const llvm::BasicBlock &block : fn)
        for (const llvm::Instruction &inst : block)
            if (auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst))
                if (store->getValueOperand()->getType()->isIntegerTy(1)) ++n;
    return n;
}

} // namespace

class FunctionFixtures : public ::testing::TestWithParam<const char *> {};

// Every seed function of each fixture, optimized with -O2, runs like archsem's
// reference machine executing the lifted CFG.
TEST_P(FunctionFixtures, OptimizedMatchesReferenceMachine) {
    image::BinaryImage img = load_fixture(GetParam());
    std::vector<std::uint64_t> entries;
    for (const auto &seed : img.seeds()) entries.push_back(seed.address);
    for (bool abi : {false, true}) {
        dt::DiffOptions options;
        options.arch = img.arch();
        options.optimize_ir = true;
        options.abi_flags_dead = abi;
        options.states = 4;
        auto report = dt::run_function_difftest(options, img, entries);
        ASSERT_TRUE(report) << report.error().message;
        EXPECT_EQ(report->failed, 0u) << dt::format_report(*report);
        EXPECT_GE(report->compared, entries.size() * 2) << dt::format_report(*report);
    }
}

INSTANTIATE_TEST_SUITE_P(Fixtures, FunctionFixtures,
                         ::testing::Values("sample-x64.so", "sample-a64.so", "sample-x64.dll",
                                           "sample-a64.dll", "sample-x64.dylib",
                                           "sample-a64.dylib"),
                         [](const auto &info) {
                             std::string name = info.param;
                             std::ranges::replace_if(
                                 name, [](char c) { return !std::isalnum(static_cast<unsigned char>(c)); },
                                 '_');
                             return name;
                         });

// Under the ABI assumption, flag computation dies at calls and returns.
TEST(FunctionTranslator, AbiModeRemovesDeadFlags) {
    image::BinaryImage img = load_fixture("sample-x64.so");
    std::uint64_t entry = export_address(img, "sample_nonleaf");
    auto lifter = sem::Lifter::create(img.arch());
    ASSERT_TRUE(lifter);
    auto function = lifter->discover(img, entry);
    ASSERT_TRUE(function) << function.error().message;

    std::size_t stores[2] = {};
    for (bool abi : {false, true}) {
        llvm::LLVMContext context;
        auto module = lift::create_module(context, "t", img.arch());
        lift::StateLayout layout(context, arch::RegisterFile::get(img.arch()));
        lift::FunctionOptions options;
        options.abi_flags_dead = abi;
        auto fn = lift::translate_function(*module, layout, *function, options);
        ASSERT_TRUE(fn) << fn.error().message;
        std::string errors;
        llvm::raw_string_ostream stream(errors);
        ASSERT_FALSE(llvm::verifyModule(*module, &stream)) << errors;
        lift::optimize(*module);
        ASSERT_FALSE(llvm::verifyModule(*module, &stream)) << errors;
        stores[abi] = flag_stores(*module->getFunction(lift::function_name(entry)));
    }
    EXPECT_GT(stores[0], 0u);
    EXPECT_EQ(stores[1], 0u);
}

TEST(FunctionTranslator, DirectCallsReferenceCalleeFunctions) {
    image::BinaryImage img = load_fixture("sample-x64.so");
    std::uint64_t entry = export_address(img, "sample_nonleaf");
    auto lifter = sem::Lifter::create(img.arch());
    ASSERT_TRUE(lifter);
    auto function = lifter->discover(img, entry);
    ASSERT_TRUE(function);
    llvm::LLVMContext context;
    auto module = lift::create_module(context, "t", img.arch());
    lift::StateLayout layout(context, arch::RegisterFile::get(img.arch()));
    ASSERT_TRUE(lift::translate_function(*module, layout, *function));
    // sample_nonleaf calls the static helper.
    std::uint64_t helper = 0;
    for (const auto &symbol : img.symbols())
        if (symbol.name == "helper") helper = symbol.address;
    ASSERT_NE(helper, 0u);
    llvm::Function *callee = module->getFunction(lift::function_name(helper));
    ASSERT_NE(callee, nullptr);
    EXPECT_TRUE(callee->isDeclaration());
    EXPECT_FALSE(callee->users().empty());
}

// A fault inside a block reaches __taroo_fault with the caller's State (the
// promoted local state written back first), not a null pointer.
TEST(FunctionTranslator, FaultsReceiveTheWrittenBackState) {
    // 0x1000: div rbx (#DE on a zero divisor); jmp rax
    image::BinaryImage img = image::load_raw({0x48, 0xf7, 0xf3, 0xff, 0xe0}, Arch::X86_64, 0x1000);
    auto lifter = sem::Lifter::create(img.arch());
    ASSERT_TRUE(lifter);
    auto function = lifter->discover(img, 0x1000);
    ASSERT_TRUE(function) << function.error().message;
    llvm::LLVMContext context;
    auto module = lift::create_module(context, "t", img.arch());
    lift::StateLayout layout(context, arch::RegisterFile::get(img.arch()));
    auto fn = lift::translate_function(*module, layout, *function);
    ASSERT_TRUE(fn) << fn.error().message;
    std::string errors;
    llvm::raw_string_ostream stream(errors);
    ASSERT_FALSE(llvm::verifyModule(*module, &stream)) << errors;

    std::size_t faults = 0;
    for (const llvm::BasicBlock &block : **fn)
        for (const llvm::Instruction &inst : block)
            if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst))
                if (call->getCalledFunction() && call->getCalledFunction()->getName() == "__taroo_fault") {
                    ++faults;
                    EXPECT_EQ(call->getArgOperand(0), (*fn)->getArg(0));
                }
    EXPECT_GE(faults, 1u);
}
