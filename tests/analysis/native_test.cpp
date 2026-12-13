// End to end: discover a program, lift it into one optimized module,
// recover native signatures, emit native wrappers, JIT them, and call the
// lifted functions with ordinary arguments.

#include "taroo/analysis/clean.hpp"
#include "taroo/analysis/facts.hpp"
#include "taroo/analysis/program_module.hpp"
#include "taroo/analysis/signature.hpp"
#include "taroo/expr/bitwright.hpp"
#include "taroo/image/loader.hpp"
#include "taroo/testing/clean_difftest.hpp"
#include "taroo/testing/jit_runtime.hpp"

#include <gtest/gtest.h>

#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>

#include <bit>
#include <filesystem>

using namespace taroo;

namespace {

std::uint64_t address_of(const image::BinaryImage &img, std::string_view name) {
    for (const auto &exp : img.exports())
        if (exp.name.ends_with(name)) return exp.address;
    return 0;
}

// Adds `i64 @call.<name>(ptr mem, i64 sp, ptr args)`: loads the arguments
// from an i64 array (FP ones as bit patterns) and calls native.<name> with
// its recovered types. FP results come back as bit patterns.
llvm::Function *trampoline(llvm::Module &module, llvm::Function *native, std::string_view name) {
    llvm::LLVMContext &ctx = module.getContext();
    llvm::Type *ptr = llvm::PointerType::getUnqual(ctx);
    llvm::Type *i64 = llvm::Type::getInt64Ty(ctx);
    auto *fn = llvm::Function::Create(llvm::FunctionType::get(i64, {ptr, i64, ptr}, false),
                                      llvm::Function::ExternalLinkage,
                                      std::format("call.{}", name), module);
    llvm::IRBuilder<> b(llvm::BasicBlock::Create(ctx, "entry", fn));
    std::vector<llvm::Value *> args{fn->getArg(0), fn->getArg(1)};
    for (unsigned i = 2; i < native->arg_size(); ++i) {
        llvm::Value *slot = b.CreateConstGEP1_64(i64, fn->getArg(2), i - 2);
        llvm::Type *type = native->getArg(i)->getType();
        llvm::Value *raw = b.CreateLoad(i64, slot);
        if (type->isFloatingPointTy())
            args.push_back(b.CreateBitCast(b.CreateTrunc(raw, b.getIntNTy(type->getPrimitiveSizeInBits())), type));
        else
            args.push_back(b.CreateTrunc(raw, type));
    }
    llvm::Value *result = b.CreateCall(native, args);
    llvm::Type *ret = native->getReturnType();
    if (ret->isVoidTy())
        b.CreateRet(b.getInt64(0));
    else if (ret->isFloatingPointTy())
        b.CreateRet(b.CreateZExt(b.CreateBitCast(result, b.getIntNTy(ret->getPrimitiveSizeInBits())), i64));
    else
        b.CreateRet(b.CreateSExt(result, i64));
    return fn;
}

class NativeProgram {
public:
    explicit NativeProgram(std::string_view fixture, bool promote_stack = false) {
        static bool initialized = [] {
            llvm::InitializeNativeTarget();
            llvm::InitializeNativeTargetAsmPrinter();
            llvm::InitializeNativeTargetAsmParser();
            return true;
        }();
        (void)initialized;

        auto img = image::load_file(std::filesystem::path(TAROO_FIXTURE_DIR) / fixture);
        if (!img) throw std::runtime_error(img.error().message);
        image_.emplace(std::move(*img));
        auto program = discover::discover_program(*image_);
        if (!program) throw std::runtime_error(program.error().message);
        program_.emplace(std::move(*program));

        context_ = std::make_unique<llvm::LLVMContext>();
        analysis::ProgramLiftOptions options;
        options.analysis_markers = true;
        options.promote_stack = promote_stack;
        auto lifted = analysis::lift_program(*context_, *program_, options);
        if (lifted) stack_promoted = lifted->stack_promoted;
        if (!lifted) throw std::runtime_error(lifted.error().message);
        module_ = std::move(lifted->module);
        facts_ = analysis::analyze(*program_, *module_);
    }

    const analysis::FunctionFacts *function(std::string_view name) const {
        std::uint64_t entry = address_of(*image_, name);
        auto it = facts_.functions.find(entry);
        return it == facts_.functions.end() ? nullptr : &it->second;
    }

    // Emits wrappers for `names`, then JIT-compiles the module.
    void compile(std::initializer_list<std::string_view> names) {
        for (std::string_view name : names) {
            const analysis::FunctionFacts *f = function(name);
            ASSERT_NE(f, nullptr) << name;
            ASSERT_TRUE(f->signature) << name;
            auto native = analysis::emit_native_wrapper(*module_, f->entry, *f->signature, name);
            ASSERT_TRUE(native) << native.error().message;
            trampoline(*module_, *native, name);
        }
        // Imports the tests do not call: stubs that return, so the module links.
        for (llvm::Function &fn : *module_)
            if (fn.isDeclaration() && fn.getName().starts_with("import.")) {
                llvm::IRBuilder<> b(llvm::BasicBlock::Create(fn.getContext(), "entry", &fn));
                b.CreateRet(fn.getArg(1));
            }
        std::string errors;
        llvm::raw_string_ostream stream(errors);
        ASSERT_FALSE(llvm::verifyModule(*module_, &stream)) << errors;

        auto jit = llvm::orc::LLJITBuilder().create();
        ASSERT_TRUE(!!jit) << llvm::toString(jit.takeError());
        jit_ = std::move(*jit);
        module_->setTargetTriple(jit_->getTargetTriple());
        module_->setDataLayout(jit_->getDataLayout());
        ASSERT_FALSE(taroo::testing::define_runtime(*jit_));
        ASSERT_FALSE(jit_->addIRModule(llvm::orc::ThreadSafeModule(std::move(module_), std::move(context_))));
    }

    std::int64_t call(std::string_view name, std::vector<std::uint64_t> args) {
        return static_cast<std::int32_t>(call_raw(name, std::move(args)));
    }

    std::uint64_t call_raw(std::string_view name, std::vector<std::uint64_t> args) {
        auto symbol = jit_->lookup(std::format("call.{}", name));
        if (!symbol) {
            ADD_FAILURE() << llvm::toString(symbol.takeError());
            return 0;
        }
        taroo::testing::JitMemory memory;
        memory.attach(*image_);
        auto fn = symbol->toPtr<std::int64_t (*)(void *, std::uint64_t, const std::uint64_t *)>();
        // The callee's entry SP as the ABI leaves it: on x86-64, just below a
        // 16-byte boundary (where `call` put the return address), so aligned
        // accesses such as MOVAPS spills to the frame do not raise #GP.
        const std::uint64_t sp = image_->arch() == Arch::X86_64 ? 0x7fff0000 - 8 : 0x7fff0000;
        return static_cast<std::uint64_t>(fn(&memory, sp, args.data()));
    }

    std::size_t stack_promoted = 0;

private:
    std::optional<image::BinaryImage> image_;
    std::optional<discover::Program> program_;
    std::unique_ptr<llvm::LLVMContext> context_;
    std::unique_ptr<llvm::Module> module_;
    analysis::ProgramFacts facts_;
    std::unique_ptr<llvm::orc::LLJIT> jit_;
};

} // namespace

class NativeFixtures : public ::testing::TestWithParam<const char *> {};

TEST_P(NativeFixtures, RecoveredSignatures) {
    NativeProgram p(GetParam());
    const auto *dispatch = p.function("program_dispatch");
    ASSERT_NE(dispatch, nullptr);
    ASSERT_TRUE(dispatch->signature);
    EXPECT_EQ(dispatch->signature->params.size(), 3u) << dispatch->prototype;
    EXPECT_TRUE(dispatch->signature->ret.has_value()) << dispatch->prototype;
    const auto *banner = p.function("program_banner");
    ASSERT_NE(banner, nullptr);
    ASSERT_TRUE(banner->signature);
    EXPECT_TRUE(banner->signature->params.empty()) << banner->prototype;
    EXPECT_TRUE(banner->signature->ret.has_value()) << banner->prototype;
}

// The lifted code, called natively, computes what the original program does.
TEST_P(NativeFixtures, LiftedFunctionsComputeOriginalResults) {
    NativeProgram p(GetParam());
    p.compile({"program_dispatch", "program_checked", "program_entry"});
    // switch cases through the resolved jump table
    EXPECT_EQ(p.call("program_dispatch", {0, 41, 0}), 42);
    EXPECT_EQ(p.call("program_dispatch", {3, 10, 2}), 6);
    EXPECT_EQ(p.call("program_dispatch", {4, 5, 0}), 21);
    EXPECT_EQ(p.call("program_dispatch", {9, 1, 1}), -1); // default
    // case 8 tail-calls through the function-pointer table: op_sub(5, 2)
    EXPECT_EQ(p.call("program_dispatch", {8, 5, 2}), 3);
    // recursion: fib(10)
    EXPECT_EQ(p.call("program_checked", {10}), 55);
    // loop + calls + tail calls: sum over i < 3 of tail(i) + fib(i) = 8 + 2
    EXPECT_EQ(p.call("program_entry", {3}), 10);
}

INSTANTIATE_TEST_SUITE_P(Fixtures, NativeFixtures,
                         ::testing::Values("program-x64.so", "program-a64.so", "program-x64.dll",
                                           "program-a64.dll"),
                         [](const auto &info) {
                             std::string name = info.param;
                             std::ranges::replace_if(
                                 name, [](char c) { return !std::isalnum(static_cast<unsigned char>(c)); },
                                 '_');
                             return name;
                         });

// REP string instructions (rep movsb / repne scasb / rep stosb) expanded
// into loops by archsem's function CFG.
class StringFixtures : public ::testing::TestWithParam<const char *> {};

TEST_P(StringFixtures, RepStringInstructions) {
    NativeProgram p(GetParam());
    p.compile({"strings_banner_length", "strings_check"});
    EXPECT_EQ(p.call("strings_banner_length", {}), 12);
    EXPECT_EQ(p.call("strings_check", {}), 116 + 12 + 'z');
}

INSTANTIATE_TEST_SUITE_P(Fixtures, StringFixtures,
                         ::testing::Values("strings-x64.so", "strings-x64.dll"),
                         [](const auto &info) {
                             std::string name = info.param;
                             std::ranges::replace_if(
                                 name, [](char c) { return !std::isalnum(static_cast<unsigned char>(c)); },
                                 '_');
                             return name;
                         });

// The same programs with private stack frames promoted to locals.
TEST_P(NativeFixtures, StackPromotedFunctionsComputeOriginalResults) {
    NativeProgram p(GetParam(), /*promote_stack=*/true);
    p.compile({"program_dispatch", "program_checked", "program_entry"});
    EXPECT_EQ(p.call("program_dispatch", {0, 41, 0}), 42);
    EXPECT_EQ(p.call("program_dispatch", {8, 5, 2}), 3);
    EXPECT_EQ(p.call("program_checked", {10}), 55);
    EXPECT_EQ(p.call("program_entry", {3}), 10);
}

TEST_P(StringFixtures, StackPromotedRepStrings) {
    NativeProgram p(GetParam(), /*promote_stack=*/true);
    p.compile({"strings_banner_length", "strings_check"});
    EXPECT_EQ(p.call("strings_banner_length", {}), 12);
    EXPECT_EQ(p.call("strings_check", {}), 116 + 12 + 'z');
}

// Function pointers in registers: `jmp rdi` / `call rax` reach the target
// through the module's dispatcher.
class CallbackFixtures : public ::testing::TestWithParam<const char *> {};

TEST_P(CallbackFixtures, RegisterIndirectCallsAndJumps) {
    for (bool promote : {false, true}) {
        NativeProgram p(GetParam(), promote);
        p.compile({"callbacks_run"});
        // twice(5) + square(5) + 1, square(5) + negate(5) + 1, negate(5) + twice(5) + 1
        EXPECT_EQ(p.call("callbacks_run", {0, 5}), 10 + 25 + 1);
        EXPECT_EQ(p.call("callbacks_run", {1, 5}), 25 - 5 + 1);
        EXPECT_EQ(p.call("callbacks_run", {2, 5}), -5 + 10 + 1);
    }
}

INSTANTIATE_TEST_SUITE_P(Fixtures, CallbackFixtures,
                         ::testing::Values("callbacks-x64.so", "callbacks-x64.dll"),
                         [](const auto &info) {
                             std::string name = info.param;
                             std::ranges::replace_if(
                                 name, [](char c) { return !std::isalnum(static_cast<unsigned char>(c)); },
                                 '_');
                             return name;
                         });

namespace {
std::uint64_t bits(double v) { return std::bit_cast<std::uint64_t>(v); }
std::uint64_t bits(float v) { return std::bit_cast<std::uint32_t>(v); }
} // namespace

// FP arguments and results: recovered in the vector registers (Win64
// positional, SysV separate counters) and passed through native wrappers.
class FloatFixtures : public ::testing::TestWithParam<const char *> {};

TEST_P(FloatFixtures, FloatSignaturesAndResults) {
    NativeProgram p(GetParam());
    const bool win64 = std::string_view(GetParam()).ends_with(".dll");
    auto prototype = [&](std::string_view name) {
        const analysis::FunctionFacts *f = p.function(name);
        return f == nullptr ? std::string("<missing>") : f->prototype;
    };
    if (win64) {
        EXPECT_EQ(prototype("fl_scale"), "f64 fl_scale(f64 xmm0, i32 rdx)");
        EXPECT_EQ(prototype("fl_mix"), "f64 fl_mix(i32 rcx, f64 xmm1, i32 r8, f64 xmm3)");
    } else {
        EXPECT_EQ(prototype("fl_scale"), "f64 fl_scale(i32 rdi, f64 xmm0)");
        EXPECT_EQ(prototype("fl_mix"), "f64 fl_mix(i32 rdi, i32 rsi, f64 xmm0, f64 xmm1)");
    }
    EXPECT_EQ(prototype("fl_sum"), "f32 fl_sum(f32 xmm0, f32 xmm1)");
    EXPECT_EQ(prototype("fl_trunc"), "i64 fl_trunc(f64 xmm0)");
    EXPECT_EQ(prototype("fl_forward"), "f64 fl_forward(f64 xmm0)");

    p.compile({"fl_scale", "fl_sum", "fl_mix", "fl_trunc", "fl_forward"});
    if (win64) {
        EXPECT_EQ(p.call_raw("fl_scale", {bits(2.5), 4}), bits(10.0));
        EXPECT_EQ(p.call_raw("fl_mix", {2, bits(1.5), 3, bits(0.5)}), bits(4.5));
    } else {
        EXPECT_EQ(p.call_raw("fl_scale", {4, bits(2.5)}), bits(10.0));
        EXPECT_EQ(p.call_raw("fl_mix", {2, 3, bits(1.5), bits(0.5)}), bits(4.5));
    }
    EXPECT_EQ(p.call_raw("fl_sum", {bits(1.5f), bits(2.25f)}), bits(3.75f));
    EXPECT_EQ(p.call_raw("fl_trunc", {bits(7.9)}), 21u);
    EXPECT_EQ(p.call_raw("fl_forward", {bits(2.0)}), bits(7.0));
}

INSTANTIATE_TEST_SUITE_P(Fixtures, FloatFixtures, ::testing::Values("floats-x64.so", "floats-x64.dll"),
                         [](const auto &info) {
                             std::string name = info.param;
                             for (char &c : name)
                                 if (!std::isalnum(static_cast<unsigned char>(c))) c = '_';
                             return name;
                         });

// Stack parameters through the native wrapper (written to guest memory).
TEST(ArgNative, StackParameters) {
    for (const char *fixture : {"args-x64.so"
#ifdef _WIN32
                                ,
                                "args-x64.dll"
#endif
         }) {
        NativeProgram p(fixture);
        p.compile({"ar_many", "ar_sum"});
        EXPECT_EQ(p.call("ar_many", {1, 2, 3, 4, 5, 6, 7, 8}), 1 + 4 + 9 + 16 + 25 + 36 + 49 + 64) << fixture;
    }
}


// Clean LLVM IR: native functions without the State or the memory token,
// JIT-compiled and called directly.
class CleanNative {
public:
    explicit CleanNative(std::string_view fixture, bool extent_scan = false) {
        static bool initialized = [] {
            llvm::InitializeNativeTarget();
            llvm::InitializeNativeTargetAsmPrinter();
            llvm::InitializeNativeTargetAsmParser();
            return true;
        }();
        (void)initialized;
        auto img = image::load_file(std::filesystem::path(TAROO_FIXTURE_DIR) / fixture);
        if (!img) throw std::runtime_error(img.error().message);
        image_.emplace(std::move(*img));
        discover::DiscoveryOptions disc_options;
        disc_options.jump_tables.extent_scan = extent_scan;
        auto program = discover::discover_program(*image_, disc_options);
        if (!program) throw std::runtime_error(program.error().message);
        program_.emplace(std::move(*program));
        llvm::LLVMContext analysis_context;
        analysis::ProgramLiftOptions options;
        options.analysis_markers = true;
        auto lifted = analysis::lift_program(analysis_context, *program_, options);
        if (!lifted) throw std::runtime_error(lifted.error().message);
        facts_ = analysis::analyze(*program_, *lifted->module);
        context_ = std::make_unique<llvm::LLVMContext>();
        auto clean = analysis::lift_clean(*context_, *program_, facts_);
        if (!clean) throw std::runtime_error(clean.error().message);
        module_ = std::move(clean->module);
    }

    // Count of AND/OR/XOR instructions in a function (0 after MBA folding
    // of a purely additive obfuscation).
    unsigned bitwise_ops(std::string_view name) const {
        unsigned count = 0;
        const llvm::Function *fn = module_->getFunction(std::string(name));
        if (fn == nullptr) return 0;
        for (const llvm::BasicBlock &block : *fn)
            for (const llvm::Instruction &inst : block)
                if (inst.getOpcode() == llvm::Instruction::And || inst.getOpcode() == llvm::Instruction::Or ||
                    inst.getOpcode() == llvm::Instruction::Xor)
                    ++count;
        return count;
    }

    // Basic-block count of a function (a de-flattened dispatcher collapses
    // to a handful of blocks; a surviving switch keeps many).
    unsigned block_count(std::string_view name) const {
        const llvm::Function *fn = module_->getFunction(std::string(name));
        return fn == nullptr ? 0 : static_cast<unsigned>(fn->size());
    }

    // Whether the module names a global or alias `name` (before compile()).
    bool has_global(std::string_view name) const { return module_->getNamedValue(std::string(name)) != nullptr; }

    // State, memory token or runtime functions left in the module.
    std::string leftovers() const {
        std::string out;
        for (const llvm::Function &fn : *module_) {
            if (fn.getName().starts_with("__taroo")) out += fn.getName().str() + " ";
            for (const llvm::Argument &arg : fn.args())
                if (arg.getName() == "state" || arg.getName() == "mem")
                    out += fn.getName().str() + ":" + arg.getName().str() + " ";
        }
        return out;
    }

    // Adds `i64 @call.<name>(ptr args)` for each function (arguments from
    // an i64 array, FP ones as bit patterns), then JIT-compiles the module.
    void compile(std::initializer_list<std::string_view> names) {
        for (std::string_view name : names) {
            llvm::Function *fn = module_->getFunction(std::string(name));
            ASSERT_NE(fn, nullptr) << name;
            llvm::LLVMContext &ctx = module_->getContext();
            llvm::Type *ptr = llvm::PointerType::getUnqual(ctx);
            llvm::Type *i64 = llvm::Type::getInt64Ty(ctx);
            auto *call = llvm::Function::Create(llvm::FunctionType::get(i64, {ptr}, false),
                                                llvm::Function::ExternalLinkage, std::format("call.{}", name),
                                                *module_);
            llvm::IRBuilder<> b(llvm::BasicBlock::Create(ctx, "entry", call));
            std::vector<llvm::Value *> args;
            for (unsigned i = 0; i < fn->arg_size(); ++i) {
                llvm::Type *type = fn->getArg(i)->getType();
                llvm::Value *raw = b.CreateLoad(i64, b.CreateConstGEP1_64(i64, call->getArg(0), i));
                if (type->isPointerTy())
                    args.push_back(b.CreateIntToPtr(raw, type));
                else if (type->isFloatingPointTy())
                    args.push_back(b.CreateBitCast(b.CreateTrunc(raw, b.getIntNTy(type->getPrimitiveSizeInBits())), type));
                else
                    args.push_back(b.CreateTrunc(raw, type));
            }
            llvm::Value *result = b.CreateCall(fn, args);
            llvm::Type *ret = fn->getReturnType();
            if (ret->isVoidTy())
                b.CreateRet(b.getInt64(0));
            else if (ret->isPointerTy())
                b.CreateRet(b.CreatePtrToInt(result, i64));
            else if (ret->isFloatingPointTy())
                b.CreateRet(b.CreateZExt(b.CreateBitCast(result, b.getIntNTy(ret->getPrimitiveSizeInBits())), i64));
            else
                b.CreateRet(b.CreateSExt(result, i64));
        }
        // Imports the fixtures leave undefined: stubs returning zero.
        for (llvm::Function &fn : *module_)
            if (fn.isDeclaration() && !fn.isIntrinsic() && !fn.getName().starts_with("taroo.")) {
                llvm::IRBuilder<> b(llvm::BasicBlock::Create(fn.getContext(), "entry", &fn));
                if (fn.getReturnType()->isVoidTy())
                    b.CreateRetVoid();
                else
                    b.CreateRet(llvm::Constant::getNullValue(fn.getReturnType()));
            }
        auto jit = llvm::orc::LLJITBuilder().create();
        ASSERT_TRUE(!!jit) << llvm::toString(jit.takeError());
        jit_ = std::move(*jit);
        module_->setTargetTriple(jit_->getTargetTriple());
        module_->setDataLayout(jit_->getDataLayout());
        ASSERT_FALSE(jit_->addIRModule(llvm::orc::ThreadSafeModule(std::move(module_), std::move(context_))));
    }

    std::uint64_t call_raw(std::string_view name, std::vector<std::uint64_t> args) {
        auto symbol = jit_->lookup(std::format("call.{}", name));
        if (!symbol) {
            ADD_FAILURE() << llvm::toString(symbol.takeError());
            return 0;
        }
        args.resize(16, 0);
        return symbol->toPtr<std::uint64_t (*)(const std::uint64_t *)>()(args.data());
    }
    std::int64_t call(std::string_view name, std::vector<std::uint64_t> args) {
        return static_cast<std::int32_t>(call_raw(name, std::move(args)));
    }

private:
    std::optional<image::BinaryImage> image_;
    std::optional<discover::Program> program_;
    analysis::ProgramFacts facts_;
    std::unique_ptr<llvm::LLVMContext> context_;
    std::unique_ptr<llvm::Module> module_;
    std::unique_ptr<llvm::orc::LLJIT> jit_;
};

int host_triple(int x) { return 3 * x; }

class CleanFixtures : public ::testing::TestWithParam<const char *> {};

TEST_P(CleanFixtures, ProgramRunsNatively) {
    CleanNative p(std::format("program-{}", GetParam()));
    EXPECT_EQ(p.leftovers(), "");
    p.compile({"program_dispatch", "program_checked", "program_entry"});
    EXPECT_EQ(p.call("program_dispatch", {0, 41, 0}), 42);
    EXPECT_EQ(p.call("program_dispatch", {3, 10, 2}), 6);
    EXPECT_EQ(p.call("program_dispatch", {4, 5, 0}), 21);
    EXPECT_EQ(p.call("program_dispatch", {9, 1, 1}), -1);
    EXPECT_EQ(p.call("program_dispatch", {8, 5, 2}), 3); // through the function-pointer table
    EXPECT_EQ(p.call("program_checked", {10}), 55);
    EXPECT_EQ(p.call("program_entry", {3}), 10);
}

TEST_P(CleanFixtures, StringsCallbacksFloatsAndStackArguments) {
    const bool win64 = std::string_view(GetParam()) == "x64.dll";
    {
        CleanNative p(std::format("strings-{}", GetParam()));
        EXPECT_EQ(p.leftovers(), "");
        p.compile({"strings_banner_length", "strings_check"});
        EXPECT_EQ(p.call("strings_banner_length", {}), 12);
        EXPECT_EQ(p.call("strings_check", {}), 116 + 12 + 'z');
    }
    {
        CleanNative p(std::format("callbacks-{}", GetParam()));
        EXPECT_EQ(p.leftovers(), "");
        p.compile({"callbacks_run", "callbacks_apply"});
        EXPECT_EQ(p.call("callbacks_run", {0, 5}), 10 + 25 + 1);
        // A host function pointer from outside (as the OS would hand one).
        EXPECT_EQ(p.call("callbacks_apply", {reinterpret_cast<std::uint64_t>(&host_triple), 5}), 15);
        EXPECT_EQ(p.call("callbacks_run", {1, 5}), 25 - 5 + 1);
        EXPECT_EQ(p.call("callbacks_run", {2, 5}), -5 + 10 + 1);
    }
    {
        CleanNative p(std::format("floats-{}", GetParam()));
        EXPECT_EQ(p.leftovers(), "");
        p.compile({"fl_scale", "fl_mix", "fl_forward"});
        EXPECT_EQ(p.call_raw("fl_scale", win64 ? std::vector<std::uint64_t>{bits(2.5), 4}
                                               : std::vector<std::uint64_t>{4, bits(2.5)}),
                  bits(10.0));
        EXPECT_EQ(p.call_raw("fl_mix", win64 ? std::vector<std::uint64_t>{2, bits(1.5), 3, bits(0.5)}
                                             : std::vector<std::uint64_t>{2, 3, bits(1.5), bits(0.5)}),
                  bits(4.5));
        EXPECT_EQ(p.call_raw("fl_forward", {bits(2.0)}), bits(7.0));
    }
    {
        CleanNative p(std::format("args-{}", GetParam()));
        // Win64: the variadic ar_sum gets a native entry taking every register
        // position (and the stack slots callers fill). SysV: it (and its PLT
        // stub) keep a state-passing body.
        if (win64)
            EXPECT_EQ(p.leftovers(), "");
        else
            EXPECT_NE(p.leftovers(), "");
        if (win64) {
            p.compile({"ar_many", "ar_many_use", "ar_sum_use", "ar_sum_use6", "ar_fsum_use"});
            EXPECT_EQ(p.call("ar_sum_use6", {7}), 7 + 2 + 3 + 4 + 5 + 6); // stack variadic arguments
            // Variadic doubles travel in the integer registers / stack slots.
            EXPECT_EQ(p.call_raw("ar_fsum_use", {bits(0.5)}), bits(0.5 + 1.5 + 2.5 + 3.0 + 4.0));
        } else {
            p.compile({"ar_many", "ar_many_use", "ar_sum_use"});
        }
        EXPECT_EQ(p.call("ar_many", {1, 2, 3, 4, 5, 6, 7, 8}), 204);
        EXPECT_EQ(p.call("ar_many_use", {}), 205);
        EXPECT_EQ(p.call("ar_sum_use", {}), 61); // through the variadic ar_sum
    }
}

INSTANTIATE_TEST_SUITE_P(Fixtures, CleanFixtures,
                         ::testing::Values("x64.so"
#ifdef _WIN32
                                           ,
                                           "x64.dll"
#endif
                                           ),
                         [](const auto &info) {
                             std::string name = info.param;
                             for (char &c : name)
                                 if (!std::isalnum(static_cast<unsigned char>(c))) c = '_';
                             return name;
                         });

#ifdef _WIN32
// Image-base-relative addressing across sections (the image base plus an
// RVA loaded at run time) stays inside the image global.
TEST(CleanNativeTest, ImageBaseRelativeAddressing) {
    CleanNative p("rva-x64.dll");
    EXPECT_EQ(p.leftovers(), "");
    p.compile({"rva_lookup", "rva_indirect"});
    EXPECT_EQ(p.call("rva_lookup", {2}), 30);
    EXPECT_EQ(p.call("rva_indirect", {0}), 40);
    EXPECT_EQ(p.call("rva_indirect", {1}), 20);
}
#endif

// OLLVM-style MBA folds back to the plain operator, and opaque predicates
// drop their bogus paths. The obfuscated results match the plain ones, and
// the folded IR keeps no bitwise operators.
TEST_P(CleanFixtures, MbaAndOpaquePredicates) {
    CleanNative p(std::format("obf-{}", GetParam()));
    EXPECT_EQ(p.leftovers(), "");
    // Check bitwright's rewrite when enabled. Execute both forms in every build.
    if (expr::bitwright_available()) {
        EXPECT_EQ(p.bitwise_ops("ob_add_mba"), 0u);
        EXPECT_EQ(p.bitwise_ops("ob_sub_mba"), 0u);
    }
    p.compile({"ob_add_plain", "ob_sub_plain", "ob_xor_plain", "ob_and_plain", "ob_add_mba", "ob_sub_mba",
               "ob_xor_mba", "ob_and_mba", "ob_opaque", "ob_opaque2", "ob_loop"});
    for (auto [a, b] : {std::pair{7u, 3u}, {0x80000000u, 0x7fffffffu}, {123456u, 654321u}, {0u, 0u}}) {
        auto args = std::vector<std::uint64_t>{a, b};
        EXPECT_EQ(p.call_raw("ob_add_mba", args), p.call_raw("ob_add_plain", args)) << a << "," << b;
        EXPECT_EQ(p.call_raw("ob_sub_mba", args), p.call_raw("ob_sub_plain", args)) << a << "," << b;
        EXPECT_EQ(p.call_raw("ob_xor_mba", args), p.call_raw("ob_xor_plain", args)) << a << "," << b;
        EXPECT_EQ(p.call_raw("ob_and_mba", args), p.call_raw("ob_and_plain", args)) << a << "," << b;
        EXPECT_EQ(p.call_raw("ob_opaque", args), p.call_raw("ob_add_plain", args)) << a << "," << b;  // real path
        EXPECT_EQ(p.call_raw("ob_opaque2", args), p.call_raw("ob_xor_plain", args)) << a << "," << b; // real path
    }
    EXPECT_EQ(p.call_raw("ob_loop", {5, 4}), 20u); // 5 added 4 times
}

// Control-flow flattening: a dispatcher-loop state machine collapses back to
// the original control flow (LLVM's SCCP + jump-threading over the
// compile-time state constants), the flattened results match the plain twins,
// and the MBA inside a flattened block folds. cf_branch_flat (flattening with
// an opaque, data-dependent dispatch state) is the hard case: its jump table
// cannot be bounded, so it keeps a state body — a documented limit.
TEST_P(CleanFixtures, ControlFlowFlattening) {
    CleanNative p(std::format("flatten-{}", GetParam()));
    // The flattened dispatcher is gone: cf_sum_flat is the closed form, as
    // few blocks as the plain twin (both small). Checked before compile(),
    // which consumes the module.
    EXPECT_LE(p.block_count("cf_sum_flat"), p.block_count("cf_sum_plain") + 1u);
    p.compile({"cf_sum_plain", "cf_sum_flat", "cf_branch_plain", "cf_bogus", "cf_const", "cf_poly_plain",
               "cf_poly_flat"});
    for (unsigned n : {0u, 1u, 5u, 100u, 0x10000u}) {
        EXPECT_EQ(p.call("cf_sum_flat", {n}), p.call("cf_sum_plain", {n})) << "sum " << n;
        EXPECT_EQ(p.call("cf_poly_flat", {3, n}), p.call("cf_poly_plain", {3, n})) << "poly " << n;
    }
    EXPECT_EQ(p.call("cf_bogus", {6, 7}), 43); // 6*7+1, bogus clone dropped
    EXPECT_EQ(static_cast<std::uint32_t>(p.call_raw("cf_const", {})), 0x9e3779b9u); // MBA constant, as a value
}

// Strings and globals: constant-offset reads of read-only data fold, the
// data the code refers to is named (a string by its text, the rest by
// address), and mutable globals keep their state across calls.
TEST_P(CleanFixtures, StringsAndGlobals) {
    const bool win64 = std::string_view(GetParam()) == "x64.dll";
    CleanNative p(std::format("globals-{}", GetParam()));
    EXPECT_EQ(p.leftovers(), "");
    // Named data needs host-domain addresses (PE; an ELF at base 0 keeps
    // guest integers).
    if (win64) EXPECT_TRUE(p.has_global("str.hello_globals"));
    EXPECT_EQ(p.block_count("gl_greeting_len"), 1u); // a constant: the literal's length
    p.compile({"gl_greeting", "gl_greeting_len", "gl_greeting_char", "gl_prime", "gl_prime3", "gl_sequence"});
    EXPECT_EQ(p.call("gl_greeting_len", {}), 14);
    EXPECT_EQ(p.call("gl_greeting_char", {1}), 'e');
    EXPECT_EQ(p.call("gl_prime", {4}), 11);
    EXPECT_EQ(p.call("gl_prime3", {}), 7);
    // counter 0 -> 2 -> 7; origin (3, 4) -> (4, 5): 7 * 100 + 4 + 5.
    EXPECT_EQ(p.call("gl_sequence", {}), 709);
    // On PE the literal's address is a host pointer to its bytes.
    if (win64)
        EXPECT_STREQ(reinterpret_cast<const char *>(p.call_raw("gl_greeting", {})), "hello, globals");
}

#ifdef _WIN32
// Compiler runtime helpers (helpers.s): __chkstk calls disappear (the frame
// size it keeps in rax is a constant), a call through the CFG dispatch
// pointer (and through a `jmp [fptr]` thunk) is an indirect call to rax — here
// devirtualized, the target being constant — and the argument the caller
// passes on unchanged reaches the callee.
TEST(CleanNativeTest, StackProbeAndCfgDispatch) {
    CleanNative p("helpers-x64.dll");
    EXPECT_EQ(p.block_count("big_frame"), 1u);
    EXPECT_EQ(p.block_count("cfg_call"), 1u);
    p.compile({"big_frame", "cfg_call", "cfg_call2", "cfg_call3"});
    EXPECT_EQ(p.call("big_frame", {7}), 14);
    EXPECT_EQ(p.call("cfg_call", {21}), 42);  // callee_double through the dispatch pointer
    EXPECT_EQ(p.call("cfg_call2", {5}), 10);  // ... through a jmp [fptr] thunk
    EXPECT_EQ(p.call("cfg_call3", {8}), 16);  // ... through a thunk jumping to that one
}
#endif

// Flattening with an opaque dispatch state: --extent-scan resolves the jump
// table, so the function becomes a conforming native (no state body) and
// computes the branch correctly.
TEST_P(CleanFixtures, OpaqueFlatteningWithExtentScan) {
    CleanNative p(std::format("flatten-{}", GetParam()), /*extent_scan=*/true);
    // Fully de-flattened: bitwright folds the opaque index, and the jump-table
    // reads from read-only memory fold, so the dispatcher loop disappears.
    if (expr::bitwright_available()) {
        EXPECT_EQ(p.block_count("cf_branch_flat"), 1u);
    }
    p.compile({"cf_branch_plain", "cf_branch_flat"});
    for (auto [a, b] : {std::pair{9u, 4u}, {4u, 9u}, {7u, 7u}, {100u, 1u}}) {
        auto args = std::vector<std::uint64_t>{a, b};
        EXPECT_EQ(p.call("cf_branch_flat", args), p.call("cf_branch_plain", args)) << a << "," << b;
    }
}

// The clean IR against the state-passing lift, called with the same random
// arguments (taroo cleantest); with `through_c`, its C translation compiled
// by clang (taroo cleantest --c).
void clean_fixtures_agree(bool through_c) {
    for (const char *fixture : {"program-x64.so", "floats-x64.so", "types-x64.so", "args-x64.so", "strings-x64.so",
                                "obf-x64.so", "flatten-x64.so", "callbacks-x64.so"
#ifdef _WIN32
                                ,
                                "program-x64.dll", "floats-x64.dll", "types-x64.dll", "args-x64.dll", "strings-x64.dll",
                                "rva-x64.dll", "obf-x64.dll", "flatten-x64.dll", "callbacks-x64.dll", "helpers-x64.dll"
#endif
         }) {
        auto img = image::load_file(std::filesystem::path(TAROO_FIXTURE_DIR) / fixture);
        ASSERT_TRUE(img) << fixture;
        auto program = discover::discover_program(*img);
        ASSERT_TRUE(program) << fixture;
        llvm::LLVMContext context;
        analysis::ProgramLiftOptions options;
        options.analysis_markers = true;
        auto lifted = analysis::lift_program(context, *program, options);
        ASSERT_TRUE(lifted) << fixture;
        auto facts = analysis::analyze(*program, *lifted->module);
        taroo::testing::CleanDiffOptions test_options;
        test_options.through_c = through_c;
        test_options.clang_path = TAROO_CLANG_PATH;
        auto report = taroo::testing::run_clean_difftest(*program, facts, test_options);
        ASSERT_TRUE(report) << fixture << ": " << report.error().message;
        EXPECT_EQ(report->failed, 0u) << fixture << "\n" << taroo::testing::format_report(*report);
        EXPECT_GT(report->compared, 0u) << fixture << "\n" << taroo::testing::format_report(*report);
    }
}

TEST(CleanDifftest, FixturesAgreeWithTheStateLift) { clean_fixtures_agree(false); }

TEST(CleanDifftest, FixturesAgreeThroughC) { clean_fixtures_agree(true); }
