#include "taroo/devirt/eval.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/devirt/region.hpp"
#include "taroo/image/loader.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/lift/optimize.hpp"
#include "taroo/lift/runtime.hpp"
#include <llvm/IR/IRBuilder.h>
#include <llvm/Support/ModRef.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>
#include <gtest/gtest.h>

using namespace taroo;
namespace {
void run_call(bool change_return, bool inline_helper = false, bool optimize = true) {
    // Two calls to one helper: INC EAX; RET. The caller starts at 40 and
    // should finish at 42. An alternative helper overwrites its saved PC.
    std::vector<std::uint8_t> bytes{
        0xb8,40,0,0,0, 0xe8,6,0,0,0, 0xe8,1,0,0,0, 0xc3,
        0xff,0xc0,0xc3};
    if (change_return) {
        bytes.resize(16);
        bytes.insert(bytes.end(), {0x48,0xc7,0x04,0x24,0x34,0x12,0,0,0xc3});
    }
    auto image = image::load_raw(bytes, Arch::X86_64, 0x1000);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    devirt::RegionOptions discovery;
    discovery.retain_fragments = true;
    auto region = devirt::recover_call_region(*lifter, image, 0x1000, discovery);
    ASSERT_TRUE(region);
    ASSERT_TRUE(region->complete());
    EXPECT_TRUE(region->steps.contains(0x100a));
    EXPECT_TRUE(region->steps.contains(0x100f));
    llvm::LLVMContext context;
    auto module = lift::create_module(context, "calls", image.arch());
    lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
    devirt::RegionLiftOptions options;
    options.optimize = options.deobfuscate = options.stack_memory = options.fold_image_reads = false;
    options.inline_small_calls = inline_helper;
    options.optimize = inline_helper && optimize;
    if (!inline_helper) options.internal_dispatch_targets = {0x100a, 0x100f, 0x100a, 0xbad};
    auto fn = devirt::lift_region(*module, layout, *lifter, image, *region, "calls", options);
    ASSERT_TRUE(fn);
    ASSERT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
    devirt::ByteStore memory(&image);
    devirt::EvalOptions eval;
    eval.registers = devirt::concrete_registers(layout, {{"rsp", 0x9008}});
    auto result = devirt::evaluate(**fn, layout, memory, eval);
    ASSERT_TRUE(result);
    SCOPED_TRACE(result->detail);
    if (change_return) {
        EXPECT_EQ(result->stop, devirt::EvalStop::Dispatch);
        EXPECT_EQ(result->next, 0x1234u);
        EXPECT_EQ(result->registers.at(*layout.registers().find("rax")), 40u);
    } else {
        EXPECT_EQ(result->stop, devirt::EvalStop::Returned);
        EXPECT_EQ(result->registers.at(*layout.registers().find("rax")), 42u);
    }
}
}
TEST(NativeCallRegion, SharedHelperUsesBothActualReturnSites) { run_call(false); }
TEST(NativeCallRegion, ModifiedReturnTargetEscapesWithoutExecutingContinuation) { run_call(true); }
TEST(NativeCallRegion, InlinedHelperUsesBothActualReturnSites) { run_call(false, true); }
TEST(NativeCallRegion, InlinedModifiedReturnStillEscapes) { run_call(true, true); }
TEST(NativeCallRegion, RawInlinedHelperUsesBothActualReturnSites) { run_call(false, true, false); }
TEST(NativeCallRegion, RawInlinedModifiedReturnStillEscapes) { run_call(true, true, false); }
TEST(NativeCallRegion, RawInliningPreservesSymbolicCpuidIdentity) {
    // Read CPUID(1,0).EDX twice through a native helper and subtract. No
    // concrete CPU model is supplied; repeat reads must share symbolic data.
    auto image = image::load_raw({0xb8,1,0,0,0, 0x31,0xc9, 0xe8,19,0,0,0,
        0x89,0xd6, 0xb8,1,0,0,0, 0x31,0xc9, 0xe8,5,0,0,0,
        0x29,0xf2, 0x89,0xd0, 0xc3, 0x0f,0xa2,0xc3}, Arch::X86_64, 0x1000);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    devirt::RegionOptions discovery;
    discovery.retain_fragments = true;
    auto region = devirt::recover_call_region(*lifter, image, 0x1000, discovery);
    ASSERT_TRUE(region);
    llvm::LLVMContext context;
    auto module = lift::create_module(context, "cpuid_calls", image.arch());
    lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
    devirt::RegionLiftOptions options;
    options.optimize = options.deobfuscate = options.stack_memory = options.fold_image_reads = false;
    options.inline_small_calls = true;
    auto fn = devirt::lift_region(*module, layout, *lifter, image, *region, "cpuid_calls", options);
    ASSERT_TRUE(fn);
    ASSERT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
    unsigned cpuid_calls = 0;
    for (auto &block : **fn) for (auto &inst : block)
        if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst))
            if (auto *callee = call->getCalledFunction()) {
                cpuid_calls += callee->getName().starts_with("__taroo_op.x86.cpuid");
                EXPECT_FALSE(callee->getName().contains(".helper_"));
            }
    EXPECT_GE(cpuid_calls, 2u);
    devirt::ByteStore memory(&image);
    devirt::EvalOptions eval;
    eval.capture_semantics = eval.capture_memory_effects = true;
    eval.registers = devirt::concrete_registers(layout, {{"rsp", 0x9008}});
    auto result = devirt::evaluate(**fn, layout, memory, eval);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop, devirt::EvalStop::Returned) << result->detail;
    const auto rax = *layout.registers().find("rax");
    if (!devirt::symbolic_evaluation_available()) {
        // Without CPUID input identities, the difference remains unknown.
        EXPECT_FALSE(result->registers.contains(rax));
        EXPECT_FALSE(result->memory_trace_complete);
        return;
    }
    ASSERT_TRUE(result->registers.contains(rax));
    EXPECT_EQ(result->registers.at(rax), 0u);
    EXPECT_TRUE(result->semantic_gaps.empty());
    EXPECT_TRUE(result->memory_trace_complete);
}
TEST(NativeCallRegion, RecoveryBudgetStaysIncomplete) {
    auto image = image::load_raw({0xe8,1,0,0,0,0xc3,0xc3}, Arch::X86_64, 0x1000);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    devirt::RegionOptions options;
    options.max_instructions = 2;
    auto region = devirt::recover_call_region(*lifter, image, 0x1000, options);
    ASSERT_TRUE(region);
    EXPECT_FALSE(region->complete());
    EXPECT_EQ(region->exits.at(0x1005), devirt::RegionExit::Budget);
}

TEST(NativeCallRegion, StaticBudgetFrontierReturnsActualContinuation) {
    // INC EAX; INC EAX; RET. Discovery stops after the first instruction.
    auto image = image::load_raw({0xff,0xc0,0xff,0xc0,0xc3}, Arch::X86_64,0x1000);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    devirt::RegionOptions discovery;
    discovery.max_instructions = 1;
    auto region = devirt::recover_call_region(*lifter,image,0x1000,discovery);
    ASSERT_TRUE(region);
    ASSERT_FALSE(region->complete());
    llvm::LLVMContext context;
    auto module = lift::create_module(context,"frontier",image.arch());
    lift::StateLayout layout(context,arch::RegisterFile::get(image.arch()));
    devirt::RegionLiftOptions options;
    options.optimize = options.deobfuscate = options.stack_memory = options.fold_image_reads = false;
    options.preserve_static_frontiers = true;
    auto fn = devirt::lift_region(*module,layout,*lifter,image,*region,"first",options);
    ASSERT_TRUE(fn);
    ASSERT_FALSE(llvm::verifyModule(*module,&llvm::errs()));
    devirt::ByteStore memory(&image);
    devirt::EvalOptions eval;
    eval.registers = devirt::concrete_registers(layout,{{"rsp",0x9008},{"rax",40}});
    auto first = devirt::evaluate(**fn,layout,memory,eval);
    ASSERT_TRUE(first);
    ASSERT_EQ(first->stop,devirt::EvalStop::Dispatch);
    ASSERT_EQ(first->next,0x1002u);
    EXPECT_EQ(first->registers.at(*layout.registers().find("rax")),41u);
    auto tail = devirt::recover_call_region(*lifter,image,*first->next);
    ASSERT_TRUE(tail);
    auto next = devirt::lift_region(*module,layout,*lifter,image,*tail,"tail",options);
    ASSERT_TRUE(next);
    eval.registers.clear();
    eval.seed_return_address = false;
    auto last = devirt::evaluate(**next,layout,memory,eval);
    ASSERT_TRUE(last);
    EXPECT_EQ(last->stop,devirt::EvalStop::Returned);
    EXPECT_EQ(last->registers.at(*layout.registers().find("rax")),42u);
}

TEST(NativeCallRegion, StaticFrontierModePreservesMachineTrap) {
    auto image = image::load_raw({0x0f,0x0b},Arch::X86_64,0x1000); // UD2
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    auto region = devirt::recover_call_region(*lifter,image,0x1000);
    ASSERT_TRUE(region);
    llvm::LLVMContext context;
    auto module = lift::create_module(context,"trap",image.arch());
    lift::StateLayout layout(context,arch::RegisterFile::get(image.arch()));
    devirt::RegionLiftOptions options;
    options.optimize = options.deobfuscate = options.stack_memory = options.fold_image_reads = false;
    options.preserve_static_frontiers = true;
    auto fn = devirt::lift_region(*module,layout,*lifter,image,*region,"trap",options);
    ASSERT_TRUE(fn);
    devirt::ByteStore memory(&image);
    auto result = devirt::evaluate(**fn,layout,memory);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop,devirt::EvalStop::Fault);
}

TEST(NativeCallRegion, VectorStackRoundTripEliminatesBufferTraffic) {
    // SUB RSP,16; MOVDQU [RSP],XMM0; PXOR XMM0,XMM0;
    // MOVDQU XMM0,[RSP]; ADD RSP,16; MOV EAX,0x1234; JMP RAX.
    // A known jump avoids assuming anything about the caller's return slot.
    auto image = image::load_raw({0x48,0x83,0xec,0x10, 0xf3,0x0f,0x7f,0x04,0x24,
        0x66,0x0f,0xef,0xc0, 0xf3,0x0f,0x6f,0x04,0x24, 0x48,0x83,0xc4,0x10,
        0xb8,0x34,0x12,0,0, 0xff,0xe0}, Arch::X86_64, 0x1000);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    auto region = devirt::recover_region(*lifter, image, 0x1000);
    ASSERT_TRUE(region);
    llvm::LLVMContext context;
    auto module = lift::create_module(context, "vector", image.arch());
    lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
    devirt::RegionLiftOptions options;
    options.concrete = devirt::concrete_registers(layout, {{"rsp", 0x9008}});
    auto fn = devirt::lift_region(*module, layout, *lifter, image, *region, "vector", options);
    ASSERT_TRUE(fn);
    ASSERT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
    std::string ir;
    llvm::raw_string_ostream(ir) << **fn;
    for (const auto &block : **fn)
        for (const auto &inst : block) {
            if (auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst))
                EXPECT_FALSE(store->getValueOperand()->getType()->isIntegerTy(512)) << ir;
            if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst))
                if (auto *callee = call->getCalledFunction())
                    EXPECT_FALSE(callee->getName().starts_with("__taroo_read") ||
                        callee->getName().starts_with("__taroo_write")) << ir;
        }
}

TEST(NativeCallRegion, StackForwardsPastAReadOfUnknownMemory) {
    // PUSH 0x1234; MOV RCX,[RDX]; POP RAX; JMP RAX. The read through RDX
    // (unknown) cannot touch the stack window as far as forwarding goes, so
    // the pushed value still reaches the dispatch.
    auto image = image::load_raw({0x68,0x34,0x12,0,0, 0x48,0x8b,0x0a, 0x58, 0xff,0xe0}, Arch::X86_64, 0x1000);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    auto region = devirt::recover_region(*lifter, image, 0x1000);
    ASSERT_TRUE(region);
    llvm::LLVMContext context;
    auto module = lift::create_module(context, "unknown_read", image.arch());
    lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
    devirt::RegionLiftOptions options;
    options.concrete = devirt::concrete_registers(layout, {{"rsp", 0x9008}});
    auto fn = devirt::lift_region(*module, layout, *lifter, image, *region, "unknown_read", options);
    ASSERT_TRUE(fn);
    ASSERT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
    std::string ir;
    llvm::raw_string_ostream(ir) << **fn;
    std::vector<const llvm::ReturnInst *> returns;
    for (const auto &block : **fn)
        if (auto *ret = llvm::dyn_cast<llvm::ReturnInst>(block.getTerminator())) returns.push_back(ret);
    ASSERT_EQ(returns.size(), 1u) << ir;
    auto *target = llvm::dyn_cast<llvm::ConstantInt>(returns.front()->getReturnValue());
    ASSERT_NE(target, nullptr) << ir;
    EXPECT_EQ(target->getZExtValue(), 0x1234u) << ir;
}

TEST(NativeCallRegion, OpaqueOperationPreservesUnpassedRegisterState) {
    llvm::LLVMContext context;
    auto module = lift::create_module(context, "opaque", Arch::X86_64);
    auto *ptr = llvm::PointerType::getUnqual(context);
    auto *i64 = llvm::Type::getInt64Ty(context);
    auto *fn = llvm::Function::Create(llvm::FunctionType::get(i64, {ptr, ptr}, false),
        llvm::GlobalValue::ExternalLinkage, "probe", *module);
    fn->addParamAttr(0, llvm::Attribute::NoAlias);
    llvm::IRBuilder<> b(llvm::BasicBlock::Create(context, "entry", fn));
    auto *slot = b.CreateAlloca(i64);
    b.CreateStore(b.getInt64(42), fn->getArg(0));
    auto opaque = lift::runtime::opaque(*module);
    b.CreateCall(opaque, {llvm::ConstantPointerNull::get(ptr), fn->getArg(1),
        llvm::ConstantPointerNull::get(ptr), slot, slot});
    b.CreateRet(b.CreateLoad(i64, fn->getArg(0)));
    lift::optimize(*module);
    auto *ret = llvm::cast<llvm::ReturnInst>(fn->back().getTerminator());
    auto *constant = llvm::dyn_cast<llvm::ConstantInt>(ret->getReturnValue());
    ASSERT_NE(constant, nullptr);
    EXPECT_EQ(constant->getZExtValue(), 42u);
    bool kept = false;
    for (auto &block : *fn) for (auto &inst : block)
        if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst))
            kept |= call->getCalledFunction() && call->getCalledFunction()->getName() == "__taroo_opaque";
    EXPECT_TRUE(kept);
}

TEST(NativeCallRegion, CallerReturnSlotRemainsAnInput) {
    auto image = image::load_raw({0xc3}, Arch::X86_64, 0x1000);
    auto lifter = sem::Lifter::create(image.arch());
    ASSERT_TRUE(lifter);
    auto region = devirt::recover_region(*lifter, image, 0x1000);
    ASSERT_TRUE(region);
    llvm::LLVMContext context;
    auto module = lift::create_module(context, "return_slot", image.arch());
    lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));
    devirt::RegionLiftOptions options;
    options.inline_small_calls = true;
    options.stack_above = 0;
    options.concrete = devirt::concrete_registers(layout, {{"rsp", 0x9008}});
    auto fn = devirt::lift_region(*module, layout, *lifter, image, *region, "return_slot", options);
    ASSERT_TRUE(fn);
    devirt::ByteStore memory(&image);
    devirt::EvalOptions eval;
    eval.registers = options.concrete;
    auto result = devirt::evaluate(**fn, layout, memory, eval);
    ASSERT_TRUE(result);
    EXPECT_EQ(result->stop, devirt::EvalStop::Returned) << result->detail;
    EXPECT_EQ(result->next, eval.return_address);
}

TEST(NativeCallRegion, OpaqueOperationCanChangeExplicitRegisterState) {
    llvm::LLVMContext context;
    auto module = lift::create_module(context, "opaque_state", Arch::X86_64);
    auto *ptr = llvm::PointerType::getUnqual(context);
    auto *i64 = llvm::Type::getInt64Ty(context);
    auto *fn = llvm::Function::Create(llvm::FunctionType::get(i64, {ptr, ptr}, false),
        llvm::GlobalValue::ExternalLinkage, "probe", *module);
    fn->addParamAttr(0, llvm::Attribute::NoAlias);
    llvm::IRBuilder<> b(llvm::BasicBlock::Create(context, "entry", fn));
    auto *slot = b.CreateAlloca(i64);
    b.CreateStore(b.getInt64(42), fn->getArg(0));
    b.CreateCall(lift::runtime::opaque(*module), {fn->getArg(0), fn->getArg(1),
        llvm::ConstantPointerNull::get(ptr), slot, slot});
    b.CreateRet(b.CreateLoad(i64, fn->getArg(0)));
    lift::optimize(*module);
    auto *ret = llvm::cast<llvm::ReturnInst>(fn->back().getTerminator());
    EXPECT_TRUE(llvm::isa<llvm::LoadInst>(ret->getReturnValue()));
}
