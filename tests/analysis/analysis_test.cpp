#include "taroo/analysis/clean.hpp"
#include "taroo/analysis/emit_c.hpp"
#include "taroo/analysis/export.hpp"
#include "taroo/analysis/facts.hpp"
#include "taroo/analysis/program_module.hpp"
#include "taroo/analysis/stack_pointer.hpp"
#include "taroo/analysis/stack_promotion.hpp"
#include "taroo/image/loader.hpp"
#include "taroo/lift/function.hpp"
#include "taroo/pipeline.hpp"

#include <format>
#include <gtest/gtest.h>

#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/JSON.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>

#include <filesystem>
#include <stdexcept>
#include <limits>

using namespace taroo;

namespace {

image::BinaryImage load_fixture(std::string_view name) {
    auto img = image::load_file(std::filesystem::path(TAROO_FIXTURE_DIR) / name);
    // A missing fixture fails the test; dereferencing the error would crash it.
    if (!img) throw std::runtime_error(img.error().message);
    return std::move(*img);
}

std::uint64_t address_of(const image::BinaryImage &img, std::string_view name) {
    for (const auto &exp : img.exports())
        if (exp.name.ends_with(name)) return exp.address;
    for (const auto &symbol : img.symbols())
        if (symbol.name.ends_with(name)) return symbol.address;
    ADD_FAILURE() << "no " << name;
    return 0;
}

struct Analyzed {
    std::optional<image::BinaryImage> image;
    std::optional<discover::Program> program;
    llvm::LLVMContext context;
    analysis::ProgramModule lifted;
    analysis::ProgramFacts facts;
};

std::unique_ptr<Analyzed> analyze_fixture(std::string_view name) {
    auto out = std::make_unique<Analyzed>();
    out->image.emplace(load_fixture(name));
    auto program = discover::discover_program(*out->image);
    if (!program) {
        ADD_FAILURE() << program.error().message;
        return out;
    }
    out->program.emplace(std::move(*program));
    analysis::ProgramLiftOptions options;
    options.analysis_markers = true;
    auto lifted = analysis::lift_program(out->context, *out->program, options);
    if (!lifted) {
        ADD_FAILURE() << lifted.error().message;
        return out;
    }
    out->lifted = std::move(*lifted);
    out->facts = analysis::analyze(*out->program, *out->lifted.module);
    return out;
}

} // namespace

class AnalysisFixtures : public ::testing::TestWithParam<const char *> {};

TEST_P(AnalysisFixtures, LiftsWholeProgram) {
    auto a = analyze_fixture(GetParam());
    ASSERT_TRUE(a->lifted.module);
    std::string errors;
    llvm::raw_string_ostream stream(errors);
    EXPECT_FALSE(llvm::verifyModule(*a->lifted.module, &stream)) << errors;
    EXPECT_TRUE(a->lifted.failed.empty());
    EXPECT_GE(a->lifted.lifted, 8u);
}

TEST_P(AnalysisFixtures, StackAndCallGraphFacts) {
    auto a = analyze_fixture(GetParam());
    // Returning functions balance their stack: +8 on x86-64 (ret pops the
    // return address), 0 on AArch64. program_dispatch returns and also
    // tail-calls through the op table; only the returns count.
    std::int64_t expected = (*a->image).arch() == Arch::X86_64 ? 8 : 0;
    for (std::string_view name : {"program_banner", "program_dispatch"}) {
        std::uint64_t entry = address_of(*a->image, name);
        ASSERT_TRUE(a->facts.functions.contains(entry)) << name;
        const auto &f = a->facts.functions.at(entry);
        ASSERT_TRUE(f.sp_delta.has_value()) << name;
        EXPECT_EQ(*f.sp_delta, expected) << name;
    }
    // program_entry calls program_checked (directly or through a PLT stub).
    std::uint64_t entry = address_of(*a->image, "program_entry");
    ASSERT_TRUE(a->facts.functions.contains(entry));
    EXPECT_GE(a->facts.functions.at(entry).callees.size(), 2u);
    EXPECT_GT(a->facts.functions.at(entry).frame_bytes, 0);
}

TEST_P(AnalysisFixtures, StringReferencedFromBanner) {
    auto a = analyze_fixture(GetParam());
    std::uint64_t banner = address_of((*a->image), "program_banner");
    const analysis::StringInfo *text = nullptr;
    for (const auto &s : a->facts.strings)
        if (s.text == "taroo program fixture banner") text = &s;
    ASSERT_NE(text, nullptr);
    ASSERT_TRUE(a->facts.functions.contains(banner));
    bool referenced = false;
    for (const auto &x : a->facts.functions.at(banner).xrefs)
        if (x.to == text->address && x.kind == analysis::XrefKind::Address) referenced = true;
    EXPECT_TRUE(referenced);
}

TEST_P(AnalysisFixtures, ExportsValidJsonAndDot) {
    auto a = analyze_fixture(GetParam());
    auto parsed = llvm::json::parse(analysis::to_json(*a->program, a->facts));
    ASSERT_TRUE(!!parsed) << llvm::toString(parsed.takeError());
    const llvm::json::Object *root = parsed->getAsObject();
    ASSERT_NE(root, nullptr);
    ASSERT_NE(root->getArray("functions"), nullptr);
    EXPECT_EQ(root->getArray("functions")->size(), a->facts.functions.size());
    std::string dot = analysis::callgraph_dot(*a->program, a->facts);
    EXPECT_TRUE(dot.starts_with("digraph callgraph {"));
}

INSTANTIATE_TEST_SUITE_P(Fixtures, AnalysisFixtures,
                         ::testing::Values("program-x64.so", "program-a64.so", "program-x64.dll",
                                           "program-a64.dll"),
                         [](const auto &info) {
                             std::string name = info.param;
                             std::ranges::replace_if(
                                 name, [](char c) { return !std::isalnum(static_cast<unsigned char>(c)); },
                                 '_');
                             return name;
                         });

// Import calls: sample.c calls ext_func through the PLT.
TEST(Analysis, ImportCallsAreNamed) {
    image::BinaryImage img = load_fixture("sample-x64.so");
    auto program = discover::discover_program(img);
    ASSERT_TRUE(program);
    llvm::LLVMContext context;
    analysis::ProgramLiftOptions options;
    options.analysis_markers = true;
    auto lifted = analysis::lift_program(context, *program, options);
    ASSERT_TRUE(lifted);
    auto facts = analysis::analyze(*program, *lifted->module);
    std::uint64_t calls_ext = address_of(img, "sample_calls_ext");
    ASSERT_TRUE(facts.functions.contains(calls_ext));
    EXPECT_TRUE(facts.functions.at(calls_ext).imports.contains("import.ext_func"));
    EXPECT_NE(lifted->module->getFunction("import.ext_func"), nullptr);
}

// Calls and tail calls through the ExitProcess import slot end the path: the
// callers are noreturn and the code after the call is not translated.
TEST(Analysis, NoreturnImportThroughIat) {
    image::BinaryImage img = load_fixture("imports-x64.dll");
    auto program = discover::discover_program(img);
    ASSERT_TRUE(program);
    const discover::FunctionInfo *call = program->function(address_of(img, "imports_exit_call"));
    const discover::FunctionInfo *tail = program->function(address_of(img, "imports_exit_tail"));
    const discover::FunctionInfo *pid = program->function(address_of(img, "imports_pid"));
    ASSERT_TRUE(call && tail && pid);
    EXPECT_EQ(call->import_calls.size(), 1u);
    EXPECT_TRUE(call->noreturn);
    EXPECT_TRUE(tail->noreturn);
    EXPECT_FALSE(pid->noreturn);

    llvm::LLVMContext context;
    auto lifted = analysis::lift_program(context, *program, {});
    ASSERT_TRUE(lifted);
    llvm::Function *fn = lifted->module->getFunction(lift::function_name(call->entry));
    ASSERT_NE(fn, nullptr);
    // The 32-bit store to imports_after_exit is gone (the call's own
    // return-address push is a 64-bit write).
    for (llvm::BasicBlock &block : *fn)
        for (llvm::Instruction &inst : block)
            if (auto *c = llvm::dyn_cast<llvm::CallInst>(&inst))
                if (llvm::Function *callee = c->getCalledFunction())
                    EXPECT_NE(callee->getName(), "__taroo_write_32");
}

// `jmp [__imp_GetCurrentProcessId]`: a tail call through the IAT resolves
// to the import (not an unresolved indirect jump).
TEST(Analysis, ImportTailCallThroughIat) {
    image::BinaryImage img = load_fixture("imports-x64.dll");
    auto program = discover::discover_program(img);
    ASSERT_TRUE(program);
    std::uint64_t pid = address_of(img, "imports_pid");
    const discover::FunctionInfo *info = program->function(pid);
    ASSERT_NE(info, nullptr);
    EXPECT_TRUE(info->unresolved_indirect_jumps.empty());
    EXPECT_EQ(info->import_tail_calls.size(), 1u);

    llvm::LLVMContext context;
    analysis::ProgramLiftOptions options;
    options.analysis_markers = true;
    auto lifted = analysis::lift_program(context, *program, options);
    ASSERT_TRUE(lifted);
    auto facts = analysis::analyze(*program, *lifted->module);
    ASSERT_TRUE(facts.functions.contains(pid));
    EXPECT_TRUE(facts.functions.at(pid).imports.contains("import.GetCurrentProcessId"));
    ASSERT_TRUE(facts.functions.at(pid).signature);
    EXPECT_TRUE(facts.functions.at(pid).signature->ret.has_value()); // imports return values
}

// A tail call made at the entry SP (`jmp program_fib`) does not keep the
// frame in guest memory: the pushes on program_checked's other path
// (`push rax; call program_fail`, the callee inlined by then) are promoted.
TEST(Analysis, TailCallAtEntrySpAllowsStackPromotion) {
    image::BinaryImage img = load_fixture("program-x64.so");
    auto program = discover::discover_program(img);
    ASSERT_TRUE(program);
    llvm::LLVMContext context;
    analysis::ProgramLiftOptions options;
    options.promote_stack = true;
    auto lifted = analysis::lift_program(context, *program, options);
    ASSERT_TRUE(lifted);
    llvm::Function *fn = lifted->module->getFunction(lift::function_name(address_of(img, "program_checked")));
    ASSERT_NE(fn, nullptr);
    // Without promotion, both pushes stay guest memory writes.
    int writes = 0;
    for (llvm::BasicBlock &block : *fn)
        for (llvm::Instruction &inst : block)
            if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst))
                if (llvm::Function *callee = call->getCalledFunction())
                    writes += callee->getName() == "__taroo_write_64";
    EXPECT_EQ(writes, 0);
}

// Pointer parameters with their field accesses, pointers forwarded to
// callees, pointer results from callers' dereferences, and `return a`.
class TypeFixtures : public ::testing::TestWithParam<const char *> {};

TEST_P(TypeFixtures, PointersAndFields) {
    image::BinaryImage img = load_fixture(GetParam());
    auto program = discover::discover_program(img);
    ASSERT_TRUE(program);
    llvm::LLVMContext context;
    analysis::ProgramLiftOptions options;
    options.analysis_markers = true;
    auto lifted = analysis::lift_program(context, *program, options);
    ASSERT_TRUE(lifted);
    auto facts = analysis::analyze(*program, *lifted->module);
    auto signature = [&](std::string_view name) -> const analysis::Signature & {
        static const analysis::Signature none;
        auto it = facts.functions.find(address_of(img, name));
        return it == facts.functions.end() || !it->second.signature ? none : *it->second.signature;
    };
    auto fields = [&](std::string_view name, std::size_t param) {
        const analysis::Signature &sig = signature(name);
        if (param >= sig.params.size() || !sig.params[param].pointer) return std::string("<not a pointer>");
        return analysis::format_fields(sig.params[param].fields);
    };
    EXPECT_EQ(fields("ty_sum", 0), "{+0 i32 r, +4 i32 r}");
    EXPECT_EQ(fields("ty_set", 0), "{+0 i32 w, +8 i64 w}");
    EXPECT_EQ(fields("ty_forward", 0), "{+0 i32 r, +4 i32 r}"); // through ty_sum
    const analysis::Signature &pick = signature("ty_pick");
    ASSERT_TRUE(pick.ret.has_value());
    EXPECT_TRUE(pick.ret->pointer);
    ASSERT_EQ(pick.params.size(), 3u);
    EXPECT_TRUE(pick.params[0].pointer);
    EXPECT_TRUE(pick.params[1].pointer);
    EXPECT_FALSE(pick.params[2].pointer);
    ASSERT_EQ(signature("ty_use_pick").params.size(), 2u);
    EXPECT_TRUE(signature("ty_use_pick").params[0].pointer);
}

INSTANTIATE_TEST_SUITE_P(Fixtures, TypeFixtures, ::testing::Values("types-x64.so", "types-x64.dll"),
                         [](const auto &info) {
                             std::string name = info.param;
                             for (char &c : name)
                                 if (!std::isalnum(static_cast<unsigned char>(c))) c = '_';
                             return name;
                         });

// Stack parameters, variadic functions (callee prologue and caller al), and
// import prototypes from their call sites.
class ArgFixtures : public ::testing::TestWithParam<const char *> {};

TEST_P(ArgFixtures, StackParamsVariadicsAndImports) {
    image::BinaryImage img = load_fixture(GetParam());
    const bool win64 = std::string_view(GetParam()).ends_with(".dll");
    auto program = discover::discover_program(img);
    ASSERT_TRUE(program);
    llvm::LLVMContext context;
    analysis::ProgramLiftOptions options;
    options.analysis_markers = true;
    auto lifted = analysis::lift_program(context, *program, options);
    ASSERT_TRUE(lifted);
    auto facts = analysis::analyze(*program, *lifted->module);
    auto prototype = [&](std::string_view name) {
        auto it = facts.functions.find(address_of(img, name));
        return it == facts.functions.end() ? std::string("<missing>") : it->second.prototype;
    };
    if (win64) {
        EXPECT_EQ(prototype("ar_many"),
                  "i64 ar_many(i64 rcx, i64 rdx, i64 r8, i64 r9, i64 [sp+0x28], i64 [sp+0x30], i64 [sp+0x38], "
                  "i64 [sp+0x40])");
        EXPECT_EQ(prototype("ar_sum"), "i32 ar_sum(i64 rcx, ...)");
        EXPECT_EQ(prototype("ar_open"), "i32 ar_open(i64 rcx)");
        ASSERT_TRUE(facts.import_prototypes.contains("import.CreateFileW"));
        EXPECT_EQ(facts.import_prototypes.at("import.CreateFileW"),
                  "i64 CreateFileW(i64 rcx, i32 rdx, i32 r8, i32 r9, i32 [sp+0x28], i32 [sp+0x30], i64 [sp+0x38])");
        EXPECT_EQ(facts.import_prototypes.at("import.SetLastError"), "void SetLastError(i32 rcx)");
    } else {
        EXPECT_EQ(prototype("ar_many"),
                  "i64 ar_many(i64 rdi, i64 rsi, i64 rdx, i64 rcx, i64 r8, i64 r9, i64 [sp+0x8], i64 [sp+0x10])");
        EXPECT_EQ(prototype("ar_sum"), "i32 ar_sum(i32 rdi, ...)");
        EXPECT_EQ(prototype("ar_call_external"), "i64 ar_call_external()");
        ASSERT_TRUE(facts.import_prototypes.contains("import.ar_external"));
        EXPECT_EQ(facts.import_prototypes.at("import.ar_external"), "i64 ar_external(ptr rdi, i32 rsi, f64 xmm0, ...)");
    }
    EXPECT_EQ(prototype("ar_many_use"), "i64 ar_many_use()");
    EXPECT_EQ(prototype("ar_sum_use"), "i32 ar_sum_use()");
}

INSTANTIATE_TEST_SUITE_P(Fixtures, ArgFixtures,
                         ::testing::Values("args-x64.so", "args-x64.dll"),
                         [](const auto &info) {
                             std::string name = info.param;
                             for (char &c : name)
                                 if (!std::isalnum(static_cast<unsigned char>(c))) c = '_';
                             return name;
                         });

// Calling-convention conformance: preserved callee-saved registers, the
// ABI stack delta, no unexpected entry reads.
// Runtime helpers are recognized by their code, not reported as deviations.
TEST(Analysis, RuntimeHelpers) {
    image::BinaryImage img = load_fixture("helpers-x64.dll");
    auto program = discover::discover_program(img);
    ASSERT_TRUE(program);
    llvm::LLVMContext context;
    analysis::ProgramLiftOptions options;
    options.analysis_markers = true;
    auto lifted = analysis::lift_program(context, *program, options);
    ASSERT_TRUE(lifted);
    auto facts = analysis::analyze(*program, *lifted->module);
    auto helper = [&](std::string_view name) { return facts.functions.at(address_of(img, name)).helper; };
    using Helper = analysis::FunctionFacts::Helper;
    EXPECT_EQ(helper("__chkstk"), Helper::StackProbe);
    EXPECT_EQ(helper("dispatch_nop"), Helper::DispatchThunk);
    EXPECT_EQ(helper("cfg_thunk"), Helper::DispatchThunk);
    EXPECT_EQ(helper("cfg_thunk2"), Helper::DispatchThunk);
    EXPECT_EQ(helper("callee_double"), Helper::None);
    for (const char *name : {"big_frame", "cfg_call", "cfg_call2", "cfg_call3"}) {
        const analysis::FunctionFacts &f = facts.functions.at(address_of(img, name));
        EXPECT_TRUE(f.abi_conforming) << name << ": " << f.prototype;
    }
    // big_frame reads rcx after the probe (which keeps every register);
    // cfg_call passes rcx on unchanged to the dispatched callee.
    EXPECT_EQ(facts.functions.at(address_of(img, "big_frame")).prototype, "i64 big_frame(i64 rcx)");
    const analysis::Signature &call = *facts.functions.at(address_of(img, "cfg_call")).signature;
    EXPECT_TRUE(call.params.empty());
    EXPECT_FALSE(call.forwarded.empty());
}

// gcc -fipa-ra: ipa_caller reads ipa_half's double after a call to ipa_mix
// (which leaves xmm0 alone), through a copy in xmm3 kept across ipa_scale
// (whose SSE fault exits do not return): ipa_half returns a double.
TEST(Analysis, IpaRaResultKeptAcrossLocalCalls) {
    image::BinaryImage img = load_fixture("ipa_ra-x64.so");
    auto program = discover::discover_program(img);
    ASSERT_TRUE(program);
    llvm::LLVMContext context;
    analysis::ProgramLiftOptions options;
    options.analysis_markers = true;
    auto lifted = analysis::lift_program(context, *program, options);
    ASSERT_TRUE(lifted);
    auto facts = analysis::analyze(*program, *lifted->module);
    const analysis::FunctionFacts &half = facts.functions.at(address_of(img, "ipa_half"));
    ASSERT_TRUE(half.signature);
    ASSERT_TRUE(half.signature->ret);
    EXPECT_EQ(half.signature->ret->kind, analysis::ParamKind::Float);
    EXPECT_EQ(half.signature->ret->bits, 64);
}

TEST(Analysis, AbiConformance) {
    image::BinaryImage img = load_fixture("abi-x64.dll");
    auto program = discover::discover_program(img);
    ASSERT_TRUE(program);
    llvm::LLVMContext context;
    analysis::ProgramLiftOptions options;
    options.analysis_markers = true;
    auto lifted = analysis::lift_program(context, *program, options);
    ASSERT_TRUE(lifted);
    auto facts = analysis::analyze(*program, *lifted->module);
    auto deviations = [&](std::string_view name) {
        const analysis::FunctionFacts &f = facts.functions.at(address_of(img, name));
        std::string out;
        for (const std::string &d : f.abi_deviations) out += d + ";";
        return out;
    };
    EXPECT_EQ(deviations("abi_ok"), "");
    EXPECT_EQ(deviations("abi_valist"), ""); // the stack pointer is never near zero
    EXPECT_EQ(deviations("abi_long_run"), ""); // 40 nested phis of the stack pointer
    EXPECT_TRUE(facts.functions.at(address_of(img, "abi_ok")).abi_conforming);
    EXPECT_EQ(deviations("abi_clobber"), "clobbers rbx;");
    EXPECT_EQ(deviations("abi_r10"), "reads r10 at entry;");
    // Win64 xmm6..xmm15: their low 128 bits are callee-saved.
    EXPECT_EQ(deviations("abi_xmm_ok"), "");             // saves and restores xmm6
    EXPECT_EQ(deviations("abi_xmm_clobber"), "clobbers xmm7;");
    EXPECT_EQ(deviations("abi_xmm_volatile"), "");       // only xmm0..xmm5
    // A path leaving rax as it came: no result there, so none at all.
    auto returns = [&](std::string_view name) { return facts.functions.at(address_of(img, name)).signature->ret.has_value(); };
    EXPECT_FALSE(returns("abi_maybe_call"));
    EXPECT_FALSE(returns("abi_pass_on"));
    EXPECT_FALSE(returns("abi_merge"));
    EXPECT_TRUE(returns("abi_always"));
    EXPECT_TRUE(returns("abi_ret_helper"));
    // rcx + 16 passed in rdx to a function reading [rdx + 4].
    const analysis::Signature &moved = *facts.functions.at(address_of(img, "abi_moved_ptr")).signature;
    ASSERT_FALSE(moved.params.empty());
    EXPECT_TRUE(moved.params[0].pointer);
    ASSERT_EQ(moved.params[0].fields.size(), 1u);
    EXPECT_EQ(moved.params[0].fields[0].offset, 20);
    EXPECT_EQ(moved.params[0].fields[0].bits, 32);
    // rcx kept in rbx across a call, then read at +12.
    const analysis::Signature &kept = *facts.functions.at(address_of(img, "abi_kept_ptr")).signature;
    ASSERT_FALSE(kept.params.empty());
    EXPECT_TRUE(kept.params[0].pointer);
    ASSERT_EQ(kept.params[0].fields.size(), 1u);
    EXPECT_EQ(kept.params[0].fields[0].offset, 12);
    // The copy loop's source, read as [rdx - rcx + rcx'].
    const analysis::Signature &copy = *facts.functions.at(address_of(img, "abi_copy16")).signature;
    ASSERT_EQ(copy.params.size(), 2u);
    EXPECT_TRUE(copy.params[0].pointer);
    EXPECT_TRUE(copy.params[1].pointer);
    // The fixtures compiled by clang conform (floats: fl_pressure keeps
    // doubles in xmm6.. across a call, saving and restoring them).
    for (const char *fixture : {"program-x64.dll", "types-x64.dll", "floats-x64.dll", "args-x64.dll"}) {
        image::BinaryImage other = load_fixture(fixture);
        auto p = discover::discover_program(other);
        ASSERT_TRUE(p);
        llvm::LLVMContext c;
        auto l = analysis::lift_program(c, *p, options);
        ASSERT_TRUE(l);
        for (const auto &[entry, f] : analysis::analyze(*p, *l->module).functions)
            if (f.signature) EXPECT_TRUE(f.abi_conforming) << fixture << " " << f.name << ": " << f.prototype;
    }
}

// The stack a native entry reserves for its state-passing callees: recursion
// adds the budget to the bounded need of the other callees, and a recursive
// callee still counts one activation of its own frame.
TEST(Analysis, StateCalleeStackAddsRecursionBudget) {
    constexpr std::uint64_t kCall = 8; // return address
    analysis::ProgramFacts facts;
    auto add = [&](std::uint64_t entry, std::int64_t frame, std::set<std::uint64_t> callees) {
        analysis::FunctionFacts f;
        f.frame_bytes = frame;
        f.callees = std::move(callees);
        facts.functions[entry] = std::move(f);
    };
    // E calls A (non-recursive, 128 KiB frame) and B (recursive, 32 KiB frame).
    add(0xE, 0x10, {0xA, 0xB});
    add(0xA, 0x20000, {});
    add(0xB, 0x8000, {0xB});
    auto state_passing = [](std::uint64_t) { return true; };

    std::map<std::uint64_t, analysis::CalleeStack> memo;
    const std::uint64_t need = analysis::state_callee_stack(facts, 0xE, state_passing, kCall, memo);
    EXPECT_EQ(need, kCall + 0x20000 + analysis::kRecursionStackBytes);
    EXPECT_GE(need, kCall + 0x8000 + analysis::kRecursionStackBytes);

    // B alone: its first activation and its call back into itself, plus the
    // budget, even when one frame is past 16 KiB.
    add(0xF, 0x10, {0xB});
    EXPECT_EQ(analysis::state_callee_stack(facts, 0xF, state_passing, kCall, memo),
              2 * (kCall + 0x8000) + analysis::kRecursionStackBytes);

    // Without recursion the need is exact.
    std::map<std::uint64_t, analysis::CalleeStack> fresh;
    add(0xC, 0x20, {0xA});
    EXPECT_EQ(analysis::state_callee_stack(facts, 0xC, state_passing, kCall, fresh), kCall + 0x20000);
}

// ─── StackPointerAnalysis on hand-written IR ────────────────────────────────

namespace {

// The State's stack pointer field in the hand-written functions below (a
// register field, rax-like, sits at 0).
constexpr std::uint64_t kTestSpField = 32;

std::unique_ptr<llvm::Module> parse_ir(llvm::LLVMContext &context, std::string_view source) {
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(llvm::StringRef(source.data(), source.size()), diagnostic, context);
    if (!module) ADD_FAILURE() << diagnostic.getMessage().str();
    return module;
}

const llvm::Value *named(const llvm::Function &fn, std::string_view name) {
    for (const llvm::BasicBlock &block : fn)
        for (const llvm::Instruction &inst : block)
            if (inst.getName() == llvm::StringRef(name.data(), name.size())) return &inst;
    ADD_FAILURE() << "no %" << name;
    return nullptr;
}

} // namespace

// A callee that zeroes registers through a merged memset, or a wide store
// from a lower field, writes them; storing back a loaded value does not.
TEST(StackPointer, PreservesSeesMemsetAndWideStores) {
    llvm::LLVMContext context;
    auto module = parse_ir(context, R"(
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
define void @sub_1000(ptr %state, ptr %mem) {
  ret void
}
define void @sub_2000(ptr %state, ptr %mem) {
  %f = getelementptr i8, ptr %state, i64 8
  call void @llvm.memset.p0.i64(ptr %f, i8 0, i64 16, i1 false)
  ret void
}
define void @sub_3000(ptr %state, ptr %mem) {
  store i128 0, ptr %state
  ret void
}
define void @sub_4000(ptr %state, ptr %mem) {
  %f = getelementptr i8, ptr %state, i64 8
  %v = load i64, ptr %f
  store i64 %v, ptr %f
  ret void
}
)");
    ASSERT_TRUE(module);
    analysis::StackPointerAnalysis sp(*module->getFunction("sub_1000"), 0x1000, kTestSpField, 8);
    EXPECT_FALSE(sp.preserves(module->getFunction("sub_2000"), 8));
    EXPECT_FALSE(sp.preserves(module->getFunction("sub_2000"), 16));
    EXPECT_TRUE(sp.preserves(module->getFunction("sub_2000"), 0));
    EXPECT_FALSE(sp.preserves(module->getFunction("sub_3000"), 8));
    EXPECT_TRUE(sp.preserves(module->getFunction("sub_4000"), 8));
}

// `mov eax, N; sub rsp, rax` resolves through the constant stored to rax,
// unless a runtime call given the State may have changed rax in between.
TEST(StackPointer, StoredConstantEndsAtStateWritingCall) {
    llvm::LLVMContext context;
    auto module = parse_ir(context, R"(
declare void @__taroo_op.test(ptr) memory(argmem: readwrite)
define void @sub_1000(ptr %state, ptr %mem) {
  %spp = getelementptr i8, ptr %state, i64 32
  store i64 4096, ptr %state
  %n1 = load i64, ptr %state
  %sp0 = load i64, ptr %spp
  %kept = sub i64 %sp0, %n1
  call void @__taroo_op.test(ptr %state)
  %n2 = load i64, ptr %state
  %clobbered = sub i64 %sp0, %n2
  ret void
}
)");
    ASSERT_TRUE(module);
    const llvm::Function &fn = *module->getFunction("sub_1000");
    analysis::StackPointerAnalysis sp(fn, 0x1000, kTestSpField, 8);
    analysis::SpValue kept = sp.offset(named(fn, "kept"));
    ASSERT_TRUE(kept.is_const());
    EXPECT_EQ(kept.value, -4096);
    EXPECT_FALSE(sp.offset(named(fn, "clobbered")).is_const());
}

// A loop whose phis feed each other along many paths (each block joins
// the two before it, the last two join back into the first): the phis of
// the cycle are walked once each, not once per path (exponential before).
TEST(StackPointer, DensePhiCycleIsLinear) {
    constexpr int kBlocks = 64;
    std::string ir = "define void @sub_1000(ptr %state, ptr %mem) {\nentry:\n"
                     "  %spp = getelementptr i8, ptr %state, i64 32\n  %sp0 = load i64, ptr %spp\n"
                     "  br label %b0\n";
    auto block = [](int k) { return std::format("b{}", k); };
    for (int k = 0; k < kBlocks; ++k) {
        ir += std::format("{}:\n", block(k));
        if (k == 0)
            ir += std::format("  %p0 = phi i64 [ %sp0, %entry ], [ %p{0}, %b{0} ], [ %p{1}, %b{1} ]\n", kBlocks - 2,
                              kBlocks - 1);
        else if (k == 1)
            ir += "  %p1 = phi i64 [ %p0, %b0 ]\n";
        else
            ir += std::format("  %p{0} = phi i64 [ %p{1}, %b{1} ], [ %p{2}, %b{2} ]\n", k, k - 1, k - 2);
        ir += std::format("  %c{} = load i1, ptr %mem\n", k);
        if (k + 2 < kBlocks)
            ir += std::format("  br i1 %c{0}, label %b{1}, label %b{2}\n", k, k + 1, k + 2);
        else if (k + 2 == kBlocks)
            ir += std::format("  br i1 %c{0}, label %b{1}, label %b0\n", k, k + 1);
        else
            ir += std::format("  br i1 %c{0}, label %b0, label %exit\n", k);
    }
    ir += std::format("exit:\n  store i64 %p{}, ptr %spp\n  ret void\n}}\n", kBlocks - 1);
    llvm::LLVMContext context;
    auto module = parse_ir(context, ir);
    ASSERT_TRUE(module);
    const llvm::Function &fn = *module->getFunction("sub_1000");
    analysis::StackPointerAnalysis sp(fn, 0x1000, kTestSpField, 8);
    analysis::SpValue last = sp.offset(named(fn, std::format("p{}", kBlocks - 1)));
    ASSERT_TRUE(last.is_const());
    EXPECT_EQ(last.value, 0);
}

// SP offsets wrap like guest addresses (no signed overflow).
TEST(StackPointer, OffsetsWrap) {
    llvm::LLVMContext context;
    auto module = parse_ir(context, R"(
define void @sub_1000(ptr %state, ptr %mem) {
  %spp = getelementptr i8, ptr %state, i64 32
  %sp0 = load i64, ptr %spp
  %low = sub i64 %sp0, -9223372036854775808
  %high = add i64 %low, 9223372036854775807
  %back = add i64 %high, 1
  ret void
}
)");
    ASSERT_TRUE(module);
    const llvm::Function &fn = *module->getFunction("sub_1000");
    analysis::StackPointerAnalysis sp(fn, 0x1000, kTestSpField, 8);
    analysis::SpValue low = sp.offset(named(fn, "low"));
    ASSERT_TRUE(low.is_const());
    EXPECT_EQ(low.value, std::numeric_limits<std::int64_t>::min());
    analysis::SpValue back = sp.offset(named(fn, "back"));
    ASSERT_TRUE(back.is_const());
    EXPECT_EQ(back.value, 0);
}

// ─── Targeted regression tests for analysis & lifting bugs ──────────────────

namespace {

struct SynthCode {
    std::string name;
    std::uint64_t address;
    std::vector<std::uint8_t> bytes;
};

image::BinaryImage build_synth_image(image::Format fmt, Arch arch, std::uint64_t base,
                                     const std::vector<SynthCode> &fns) {
    auto buf = std::make_shared<std::vector<std::uint8_t>>(0x2000, 0x90);
    if (arch == Arch::AArch64) {
        for (std::size_t i = 0; i + 4 <= buf->size(); i += 4) {
            (*buf)[i + 0] = 0x1f;
            (*buf)[i + 1] = 0x20;
            (*buf)[i + 2] = 0x03;
            (*buf)[i + 3] = 0xd5; // nop
        }
    }
    image::ImageBuilder builder(fmt, arch, "synth");
    builder.set_image_base(base);
    for (const auto &fn : fns) {
        const std::size_t off = static_cast<std::size_t>(fn.address - base);
        std::copy(fn.bytes.begin(), fn.bytes.end(), buf->begin() + static_cast<std::ptrdiff_t>(off));
        builder.add_symbol({fn.name, fn.address, fn.bytes.size(), image::SymbolKind::Function});
        builder.add_seed(fn.address, image::SeedSource::Symbol, fn.bytes.size());
    }
    builder.add_segment({"text", base, buf->size(), image::Perm::Read | image::Perm::Execute, *buf});
    builder.keep_alive(buf);
    return std::move(builder).build();
}

std::unique_ptr<Analyzed> analyze_synth(image::BinaryImage img) {
    auto out = std::make_unique<Analyzed>();
    out->image.emplace(std::move(img));
    auto program = discover::discover_program(*out->image);
    if (!program) {
        ADD_FAILURE() << program.error().message;
        return out;
    }
    out->program.emplace(std::move(*program));
    analysis::ProgramLiftOptions options;
    options.analysis_markers = true;
    auto lifted = analysis::lift_program(out->context, *out->program, options);
    if (!lifted) {
        ADD_FAILURE() << lifted.error().message;
        return out;
    }
    out->lifted = std::move(*lifted);
    out->facts = analysis::analyze(*out->program, *out->lifted.module);
    return out;
}

} // namespace

// Regression (clean.cpp): on a base-0 ELF shared object, a dynamic pointer
// offset (`add %p, 8`) falls numerically inside [0, image_size) and must NOT
// be misclassified as `@image + %p + 8`.
TEST(Analysis, BaseZeroElfPointerOffsetIsNotImageGlobal) {
    // mov rax, [rdi + 8]; ret
    auto a = analyze_synth(build_synth_image(image::Format::ELF, Arch::X86_64, 0,
                                             {{"read_off8", 0x1000, {0x48, 0x8b, 0x47, 0x08, 0xc3}}}));
    ASSERT_TRUE(a->facts.functions.contains(0x1000));
    llvm::LLVMContext clean_ctx;
    auto clean = analysis::lift_clean(clean_ctx, *a->program, a->facts);
    ASSERT_TRUE(clean);
    std::string ir;
    llvm::raw_string_ostream os(ir);
    clean->module->print(os, nullptr);
    EXPECT_EQ(ir.find("@image"), std::string::npos) << ir;
}

// On a base-0 ELF shared object, null is not an image address: a failed
// malloc's result stays null through @taroo.guest instead of becoming
// @image (the null check after it was never taken).
TEST(Analysis, BaseZeroElfGuestKeepsNull) {
    // mov rax, [rdi]; mov rax, [rax]; ret
    auto a = analyze_synth(build_synth_image(image::Format::ELF, Arch::X86_64, 0,
                                             {{"deref2", 0x1000, {0x48, 0x8b, 0x07, 0x48, 0x8b, 0x00, 0xc3}}}));
    ASSERT_TRUE(a->facts.functions.contains(0x1000));
    llvm::LLVMContext clean_ctx;
    auto clean = analysis::lift_clean(clean_ctx, *a->program, a->facts);
    ASSERT_TRUE(clean);
    const llvm::Function *guest = clean->module->getFunction("taroo.guest");
    if (guest == nullptr || guest->isDeclaration()) GTEST_SKIP() << "no dynamic image addresses";
    std::string body;
    llvm::raw_string_ostream os(body);
    guest->print(os);
    // Before: `icmp ult i64 %0, <size>` (0 inside); now 0 is excluded, as
    // `icmp ne i64 %0, 0` or, once optimized, `(%0 - 1) ult <size - 1>`.
    EXPECT_EQ(body.find("icmp ult i64 %0,"), std::string::npos) << body;
    EXPECT_TRUE(body.find("icmp ne i64 %0, 0") != std::string::npos || body.find("add i64 %0, -1") != std::string::npos)
        << body;
}

// Regression (signature.cpp): a stack-loaded integer return value (`mov rax,
// [rsp+8]`) must NOT be erased as an alignment pop, whereas `push rax; pop rax`
// with no intervening write/escape still counts as no return value.
TEST(Analysis, StackLoadedIntegerReturnPreserved) {
    auto a = analyze_synth(build_synth_image(
        image::Format::ELF, Arch::X86_64, 0x10000,
        {
            // sub rsp, 16; mov [rsp+8], rdi; mov rax, [rsp+8]; add rsp, 16; ret
            {"ret_local",
             0x11000,
             {0x48, 0x83, 0xec, 0x10, 0x48, 0x89, 0x7c, 0x24, 0x08, 0x48, 0x8b, 0x44, 0x24, 0x08, 0x48, 0x83, 0xc4,
              0x10, 0xc3}},
            // push rax; pop rax; ret
            {"align_dummy", 0x11100, {0x50, 0x58, 0xc3}},
        }));
    const auto &ret_local = a->facts.functions.at(0x11000);
    ASSERT_TRUE(ret_local.signature);
    ASSERT_TRUE(ret_local.signature->ret.has_value()) << ret_local.prototype;
    EXPECT_EQ(ret_local.signature->ret->kind, analysis::ParamKind::Int);

    const auto &dummy = a->facts.functions.at(0x11100);
    ASSERT_TRUE(dummy.signature);
    EXPECT_FALSE(dummy.signature->ret.has_value()) << dummy.prototype;
}

// Regression (signature.cpp): integer return must not blindly override float
// return when `eax` is only a scratch value consumed by `cvtsi2sd`, and vice
// versa when `xmm0` is consumed by `cvttsd2si`.
TEST(Analysis, FloatAndIntReturnDisambiguation) {
    auto a = analyze_synth(build_synth_image(
        image::Format::ELF, Arch::X86_64, 0x10000,
        {
            // lea eax, [rdi+3]; cvtsi2sd xmm0, eax; ret
            {"ret_f64", 0x11000, {0x8d, 0x47, 0x03, 0xf2, 0x0f, 0x2a, 0xc0, 0xc3}},
            // addsd xmm0, xmm0; cvttsd2si eax, xmm0; ret
            {"ret_i32", 0x11100, {0xf2, 0x0f, 0x58, 0xc0, 0xf2, 0x0f, 0x2c, 0xc0, 0xc3}},
        }));
    const auto &f = a->facts.functions.at(0x11000);
    ASSERT_TRUE(f.signature && f.signature->ret);
    EXPECT_EQ(f.signature->ret->kind, analysis::ParamKind::Float) << f.prototype;
    EXPECT_EQ(f.signature->ret->bits, 64u) << f.prototype;

    const auto &i = a->facts.functions.at(0x11100);
    ASSERT_TRUE(i.signature && i.signature->ret);
    EXPECT_EQ(i.signature->ret->kind, analysis::ParamKind::Int) << i.prototype;
}

// UNPCKLPS packs two scalar inputs for CVTPS2PD. Only the MULPD fault
// path needs the other lanes of the temporary packed register.
TEST(Analysis, FaultStatePackingPreservesScalarArguments) {
    auto a = analyze_synth(build_synth_image(
        image::Format::ELF, Arch::X86_64, 0x10000,
        {
            // unpcklps xmm0, xmm1; cvtps2pd xmm1, xmm0; mulpd xmm1, xmm1; movapd xmm0, xmm1; ret
            {"pack", 0x11000, {0x0f, 0x14, 0xc1, 0x0f, 0x5a, 0xc8, 0x66, 0x0f, 0x59, 0xc9,
                               0x66, 0x0f, 0x28, 0xc1, 0xc3}},
            // mulpd xmm0, xmm0; ret
            {"packed", 0x11100, {0x66, 0x0f, 0x59, 0xc0, 0xc3}},
        }));
    const auto &pack = a->facts.functions.at(0x11000);
    ASSERT_TRUE(pack.signature);
    ASSERT_EQ(pack.signature->params.size(), 2u) << pack.prototype;
    for (const auto &param : pack.signature->params) {
        EXPECT_EQ(param.kind, analysis::ParamKind::Float) << pack.prototype;
        EXPECT_EQ(param.bits, 32u) << pack.prototype;
    }

    const auto &packed = a->facts.functions.at(0x11100);
    ASSERT_TRUE(packed.signature);
    ASSERT_EQ(packed.signature->params.size(), 1u) << packed.prototype;
    EXPECT_EQ(packed.signature->params[0].kind, analysis::ParamKind::Vector) << packed.prototype;
}

// Regression (signature.cpp): `f32` return width is measured at return points
// (not poisoned by mid-function `double` writes) and propagates through tail calls.
TEST(Analysis, FloatReturnWidthPropagatesThroughTailCall) {
    auto a = analyze_synth(build_synth_image(
        image::Format::ELF, Arch::X86_64, 0x10000,
        {
            // addsd xmm0, xmm0; cvtsd2ss xmm0, xmm0; ret
            {"ret_f32", 0x11000, {0xf2, 0x0f, 0x58, 0xc0, 0xf2, 0x0f, 0x5a, 0xc0, 0xc3}},
            // jmp rel32 (-0x105 -> 0x11000)
            {"tail_f32", 0x11100, {0xe9, 0xfb, 0xfe, 0xff, 0xff}},
        }));
    for (std::uint64_t addr : {std::uint64_t{0x11000}, std::uint64_t{0x11100}}) {
        const auto &f = a->facts.functions.at(addr);
        ASSERT_TRUE(f.signature && f.signature->ret) << f.name;
        EXPECT_EQ(f.signature->ret->kind, analysis::ParamKind::Float) << f.prototype;
        EXPECT_EQ(f.signature->ret->bits, 32u) << f.prototype;
    }
}

// Regression (signature.cpp): -O0 stack-spilled pointer parameters are still
// recognized as pointers, and Win64 direct reads from r8/r9 home slots do not
// falsely classify non-variadic functions as variadic.
TEST(Analysis, SpilledPointerAndWin64HomeSlots) {
    // sub rsp, 16; mov [rsp+8], rdi; mov rax, [rsp+8]; mov eax, [rax+4]; add rsp, 16; ret
    auto elf = analyze_synth(build_synth_image(
        image::Format::ELF, Arch::X86_64, 0x10000,
        {{"spilled_ptr",
          0x11000,
          {0x48, 0x83, 0xec, 0x10, 0x48, 0x89, 0x7c, 0x24, 0x08, 0x48, 0x8b, 0x44, 0x24, 0x08, 0x8b, 0x40, 0x04, 0x48,
           0x83, 0xc4, 0x10, 0xc3}}}));
    const auto &sp = elf->facts.functions.at(0x11000);
    ASSERT_TRUE(sp.signature && !sp.signature->params.empty()) << sp.prototype;
    EXPECT_TRUE(sp.signature->params[0].pointer) << sp.prototype;

    // Win64: mov [rsp+0x18], r8; mov [rsp+0x20], r9; mov rax, [rsp+0x18]; add rax, [rsp+0x20]; ret
    auto pe = analyze_synth(build_synth_image(
        image::Format::PE, Arch::X86_64, 0x140000000,
        {{"win64_home",
          0x140001000,
          {0x4c, 0x89, 0x44, 0x24, 0x18, 0x4c, 0x89, 0x4c, 0x24, 0x20, 0x48, 0x8b, 0x44, 0x24, 0x18, 0x48, 0x03, 0x44,
           0x24, 0x20, 0xc3}}}));
    const auto &wh = pe->facts.functions.at(0x140001000);
    ASSERT_TRUE(wh.signature);
    EXPECT_FALSE(wh.signature->variadic) << wh.prototype;
    EXPECT_EQ(wh.signature->params.size(), 4u) << wh.prototype;
}

// Regression (signature.cpp): Win64 scalar float saved into callee-saved xmm6
// (`movapd xmm6, xmm0`) stays `f64`, not `v128`.
TEST(Analysis, Win64ScalarFloatSavedToXmm6IsNotVector) {
    // leaf: addsd xmm0, xmm0; ret
    // caller (0x140001100):
    //   sub rsp, 0x38             ; 48 83 ec 38
    //   movaps [rsp+0x20], xmm6   ; 0f 29 74 24 20
    //   movapd xmm6, xmm0         ; 66 0f 28 f0
    //   call leaf (-0x113)        ; e8 ed fe ff ff
    //   addsd xmm0, xmm6          ; f2 0f 58 c6
    //   movaps xmm6, [rsp+0x20]   ; 0f 28 74 24 20
    //   add rsp, 0x38             ; 48 83 c4 38
    //   ret                       ; c3
    auto pe = analyze_synth(build_synth_image(
        image::Format::PE, Arch::X86_64, 0x140000000,
        {
            {"leaf", 0x140001000, {0xf2, 0x0f, 0x58, 0xc0, 0xc3}},
            {"caller",
             0x140001100,
             {0x48, 0x83, 0xec, 0x38, 0x0f, 0x29, 0x74, 0x24, 0x20, 0x66, 0x0f, 0x28, 0xf0, 0xe8, 0xed, 0xfe, 0xff,
              0xff, 0xf2, 0x0f, 0x58, 0xc6, 0x0f, 0x28, 0x74, 0x24, 0x20, 0x48, 0x83, 0xc4, 0x38, 0xc3}},
        }));
    const auto &c = pe->facts.functions.at(0x140001100);
    ASSERT_TRUE(c.signature);
    EXPECT_TRUE(c.abi_conforming) << c.prototype;
    ASSERT_EQ(c.signature->params.size(), 1u) << c.prototype;
    EXPECT_EQ(c.signature->params[0].kind, analysis::ParamKind::Float) << c.prototype;
    EXPECT_EQ(c.signature->params[0].bits, 64u) << c.prototype;
}

// Regression (translator.cpp + signature.cpp): AArch64 `ldp` pointer detection,
// `stp`/`ldp` callee-saved pair save/restore (`x29`, `d8`, `d9`), inline
// lowering of `aarch64.simd.write_extent`/`*.effects`/`ucvtf.fixed`, and
// `x0`-preserving double callee called from a forwarding caller.
TEST(Analysis, AArch64FpSroaFixedConvertAndPairSaveRestore) {
    // 0x11000 fn_ptr: ldp x10, x11, [x0]; add x0, x10, x11; ret
    // 0x11100 fn_fp:  sub sp, sp, #0x20; stp x29, x30, [sp, #0x10]; stp d9, d8, [sp];
    //                 fmov d8, #1.25; ucvtf d0, w0, #3; fadd d0, d8, d0;
    //                 ldp d9, d8, [sp]; ldp x29, x30, [sp, #0x10]; add sp, sp, #0x20; ret
    // 0x11200 fn_fwd: sub sp, sp, #0x10; str x30, [sp]; mov w0, w1;
    //                 bl fn_fp (-0x10c -> 0x11100); ldr x30, [sp]; add sp, sp, #0x10; ret
    auto a = analyze_synth(build_synth_image(
        image::Format::ELF, Arch::AArch64, 0x10000,
        {
            {"fn_ptr", 0x11000, {0x0a, 0x2c, 0x40, 0xa9, 0x40, 0x01, 0x0b, 0x8b, 0xc0, 0x03, 0x5f, 0xd6}},
            {"fn_fp",
             0x11100,
             {0xff, 0x83, 0x00, 0xd1, 0xfd, 0x7b, 0x01, 0xa9, 0xe9, 0x23, 0x00, 0x6d, 0x08, 0x90, 0x6e, 0x1e, 0x00,
              0xf4, 0x43, 0x1e, 0x00, 0x29, 0x60, 0x1e, 0xe9, 0x23, 0x40, 0x6d, 0xfd, 0x7b, 0x41, 0xa9, 0xff, 0x83,
              0x00, 0x91, 0xc0, 0x03, 0x5f, 0xd6}},
            {"fn_fwd",
             0x11200,
             {0xff, 0x43, 0x00, 0xd1, 0xfe, 0x03, 0x00, 0xf9, 0xe0, 0x03, 0x01, 0x2a, 0xbd, 0xff, 0xff, 0x97, 0xfe,
              0x03, 0x40, 0xf9, 0xff, 0x43, 0x00, 0x91, 0xc0, 0x03, 0x5f, 0xd6}},
        }));

    const auto &ptr_fn = a->facts.functions.at(0x11000);
    ASSERT_TRUE(ptr_fn.signature && !ptr_fn.signature->params.empty()) << ptr_fn.prototype;
    EXPECT_TRUE(ptr_fn.signature->params[0].pointer) << ptr_fn.prototype;

    const auto &fp_fn = a->facts.functions.at(0x11100);
    ASSERT_TRUE(fp_fn.signature && fp_fn.signature->ret) << fp_fn.prototype;
    EXPECT_TRUE(fp_fn.abi_conforming) << fp_fn.prototype;
    EXPECT_EQ(fp_fn.signature->ret->kind, analysis::ParamKind::Float) << fp_fn.prototype;
    EXPECT_EQ(fp_fn.signature->ret->bits, 64u) << fp_fn.prototype;

    const auto &fwd_fn = a->facts.functions.at(0x11200);
    ASSERT_TRUE(fwd_fn.signature && fwd_fn.signature->ret) << fwd_fn.prototype;
    EXPECT_EQ(fwd_fn.signature->ret->kind, analysis::ParamKind::Float) << fwd_fn.prototype;
    EXPECT_EQ(fwd_fn.signature->ret->bits, 64u) << fwd_fn.prototype;

    llvm::LLVMContext clean_ctx;
    auto clean = analysis::lift_clean(clean_ctx, *a->program, a->facts);
    ASSERT_TRUE(clean);
    EXPECT_EQ(clean->module->getFunction("taroo.opaque"), nullptr);
}

// StackPromotionStats accounts for every lifted function cleanly.
TEST(Analysis, StackPromotionRejectionBreakdownIsExhaustive) {
    image::BinaryImage img = load_fixture("program-x64.so");
    auto program = discover::discover_program(img);
    ASSERT_TRUE(program);
    llvm::LLVMContext ctx;
    analysis::ProgramLiftOptions opts;
    opts.optimize = true;
    opts.promote_stack = false;
    auto lifted = analysis::lift_program(ctx, *program, opts);
    ASSERT_TRUE(lifted);
    const auto st = analysis::promote_stack(*lifted->module, *program, analysis::default_calling_convention(img));
    const std::size_t accounted = st.promoted + st.rejected_escape + st.rejected_unknown_call_sp +
                                  st.rejected_callee_unknown_reach + st.rejected_callees_reach_entry +
                                  st.rejected_straddle + st.rejected_no_window_accesses + st.rejected_too_large;
    EXPECT_EQ(accounted, st.functions);
    EXPECT_GT(st.promoted, 0u);
}

TEST(Pipeline, RecompileFileAndEmitIr) {
    auto pipe = taroo::recompile_file(std::filesystem::path(TAROO_FIXTURE_DIR) / "sample-x64.dll");
    ASSERT_TRUE(pipe) << pipe.error().message;
    auto facts = pipe->analyze();
    ASSERT_TRUE(facts);
    EXPECT_GE((*facts)->functions.size(), 4u);
    auto ir = pipe->emit_ir();
    ASSERT_TRUE(ir) << ir.error().message;
    EXPECT_NE(ir->find("define"), std::string::npos);
    EXPECT_NE(ir->find("@sample_add"), std::string::npos);
    auto owned = pipe->take_clean();
    ASSERT_TRUE(owned) << owned.error().message;
    ASSERT_NE(owned->context, nullptr);
    ASSERT_NE(owned->program.module, nullptr);
    EXPECT_NE(owned->program.module->getFunction("sample_add"), nullptr);
    EXPECT_TRUE(owned->program.module->getModuleInlineAsm().empty());
}

