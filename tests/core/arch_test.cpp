#include "taroo/arch/abi.hpp"
#include "taroo/arch/register_file.hpp"
#include "taroo/lift/function.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/lift/runtime.hpp"
#include "taroo/lift/state.hpp"
#include "taroo/sem/registers.hpp"

#include <gtest/gtest.h>

#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>

#include <array>
#include <functional>
#include <random>

using namespace taroo;
using arch::AliasRule;
using arch::RegKey;
using arch::RegRole;
using arch::Slice;
using arch::WriteKind;
using arch::WritePolicy;

namespace {

const arch::RegisterFile &x86() { return arch::RegisterFile::get(Arch::X86_64); }
const arch::RegisterFile &a64() { return arch::RegisterFile::get(Arch::AArch64); }

std::uint32_t reg(const arch::RegisterFile &file, std::string_view name) {
    auto index = file.find(name);
    EXPECT_TRUE(index) << name;
    return index.value_or(0);
}

Slice resolve(const arch::RegisterFile &file, RegKey key, std::uint16_t offset,
              std::uint16_t bits) {
    auto slice = file.resolve(key, offset, bits);
    EXPECT_TRUE(slice) << (slice ? "" : slice.error().message);
    return slice.value_or(Slice{});
}

} // namespace

// ─── register tables ────────────────────────────────────────────────────────

TEST(RegisterFile, X86SubRegistersResolveToParents) {
    const auto &file = x86();
    std::uint32_t rax = reg(file, "rax");
    EXPECT_EQ(resolve(file, {0, RegRole::Physical, 0}, 0, 32), (Slice{rax, 0, 32}));
    EXPECT_EQ(resolve(file, {0, RegRole::Physical, 0}, 8, 8), (Slice{rax, 8, 8})); // ah
    // Flags share cids with GPRs but are a different role.
    EXPECT_EQ(resolve(file, {0, RegRole::Flag, 4}, 0, 1).reg, reg(file, "zf"));
    EXPECT_EQ(resolve(file, {0, RegRole::Physical, 4}, 0, 64).reg, reg(file, "rsp"));
    EXPECT_EQ(resolve(file, {0, RegRole::Physical, 0x100}, 0, 128).reg, reg(file, "zmm0"));
    EXPECT_EQ(file.stack_pointer(), reg(file, "rsp"));
    EXPECT_EQ(file.program_counter(), reg(file, "rip"));
    EXPECT_EQ(file.flags().size(), 7u);
}

TEST(RegisterFile, RejectsBadAccesses) {
    const auto &file = x86();
    EXPECT_FALSE(file.resolve({0, RegRole::Physical, 0x999}, 0, 64));      // unknown
    EXPECT_FALSE(file.resolve({0, RegRole::Physical, 0}, 32, 64));         // past the end
    EXPECT_FALSE(file.resolve({0, RegRole::Flag, 1}, 0, 8));               // flag is 1 bit
    EXPECT_FALSE(file.resolve({0, RegRole::System, 0x230}, 8, 8));         // exact register
    EXPECT_FALSE(file.resolve({1, RegRole::Physical, 0}, 0, 64));          // other bank
}

TEST(RegisterFile, X86WriteKinds) {
    const auto &file = x86();
    std::uint32_t rax = reg(file, "rax"), zmm0 = reg(file, "zmm0");
    EXPECT_EQ(file.write_kind({rax, 0, 64}, WritePolicy::Default), WriteKind::Replace);
    EXPECT_EQ(file.write_kind({rax, 0, 32}, WritePolicy::Default), WriteKind::ZeroExtend);
    EXPECT_EQ(file.write_kind({rax, 0, 16}, WritePolicy::Default), WriteKind::Merge);
    EXPECT_EQ(file.write_kind({rax, 8, 8}, WritePolicy::Default), WriteKind::Merge);
    EXPECT_EQ(file.write_kind({rax, 0, 32}, WritePolicy::Merge), WriteKind::Merge);
    EXPECT_EQ(file.write_kind({zmm0, 0, 128}, WritePolicy::Default), WriteKind::Merge);
    EXPECT_EQ(file.write_kind({zmm0, 0, 128}, WritePolicy::ZeroUpper), WriteKind::ZeroExtend);
}

TEST(RegisterFile, AArch64) {
    const auto &file = a64();
    std::uint32_t x0 = reg(file, "x0"), v0 = reg(file, "v0");
    EXPECT_EQ(resolve(file, {1, RegRole::Physical, 0}, 0, 32), (Slice{x0, 0, 32}));
    EXPECT_EQ(file.write_kind({x0, 0, 32}, WritePolicy::Default), WriteKind::ZeroExtend);
    EXPECT_EQ(file.write_kind({v0, 0, 32}, WritePolicy::Default), WriteKind::ZeroExtend);
    EXPECT_EQ(file.write_kind({v0, 0, 32}, WritePolicy::Merge), WriteKind::Merge);
    EXPECT_TRUE(file.is_zero_register({1, RegRole::Physical, 32}));
    EXPECT_FALSE(file.resolve({1, RegRole::Physical, 32}, 0, 64)); // XZR is not state
    EXPECT_EQ(file.stack_pointer(), reg(file, "sp"));
    EXPECT_EQ(file.link_register(), reg(file, "x30"));
    EXPECT_EQ(resolve(file, {1, RegRole::Flag, 0x81}, 0, 1).reg, reg(file, "z"));
}

// A zero index is a constant even before simplification, for both ordinary
// loads and SME tile addressing. The base register must still be read.
TEST(RegisterFile, AArch64ZeroMemoryIndicesAreConstants) {
    auto lifter = sem::Lifter::create(Arch::AArch64, {.optimize = false});
    ASSERT_TRUE(lifter) << lifter.error().message;
    struct Load {
        std::array<std::uint8_t, 4> bytes;
        std::string_view base;
    };
    for (auto [bytes, base] : {
             Load{{0x20, 0x78, 0x7f, 0xf8}, "x1"},  // ldr x0, [x1, xzr, lsl #3]
             Load{{0x20, 0x58, 0x7f, 0xf8}, "x1"},  // ldr x0, [x1, wzr, uxtw #3]
             Load{{0x07, 0x02, 0x1f, 0xe0}, "x16"}, // ld1b {za0h.b[w12, 7]}, p0/z, [x16]
         }) {
        auto fragment = lifter->lift_instruction(bytes, 0x1000);
        ASSERT_TRUE(fragment) << fragment.error().message;
        SCOPED_TRACE(fragment->disassembly());
        bool reads_base = false;
        for (sem::Node node : fragment->nodes()) {
            if (node.kind() != sem::NodeKind::ReadReg) continue;
            EXPECT_FALSE(a64().is_zero_register(sem::key_of(node.reg())));
            if (node.reg().name() == base) reads_base = true;
        }
        EXPECT_TRUE(reads_base);
    }
}

TEST(RegisterFile, KeysAreUnique) {
    for (Arch a : {Arch::X86_64, Arch::AArch64}) {
        const auto &file = arch::RegisterFile::get(a);
        for (std::uint32_t i = 0; i < file.registers().size(); ++i)
            EXPECT_EQ(file.index_of(file.at(i).key), i) << file.at(i).name;
    }
}

// Random encodings lifted by archsem must only touch registers in the table.
TEST(RegisterFile, RandomLiftSweepHasNoUnmappedRegisters) {
    for (Arch a : {Arch::X86_64, Arch::AArch64}) {
        auto lifter = sem::Lifter::create(a);
        ASSERT_TRUE(lifter);
        sem::RegisterSweep sweep(arch::RegisterFile::get(a));
        std::mt19937_64 rng(1234);
        for (int n = 0; n < 5000; ++n) {
            std::array<std::uint8_t, 15> bytes{};
            for (auto &b : bytes) b = static_cast<std::uint8_t>(rng());
            std::size_t len = a == Arch::X86_64 ? 15 : 4;
            if (auto fragment = lifter->lift_instruction({bytes.data(), len}, 0x1000))
                sweep.add(*fragment);
        }
        EXPECT_GT(sweep.fragments(), 500u);
        for (const auto &[issue, entry] : sweep.issues())
            ADD_FAILURE() << to_string(a) << ": " << issue << " (" << entry.count << "x, e.g. "
                          << entry.example << ")";
    }
}

#ifdef ARCHSEM_REGISTER_INFO_PARENT
// With an archsem that enumerates its register files, every view it declares
// must resolve in taroo's table, and parents must agree on width.
TEST(RegisterFile, AgreesWithArchsemEnumeration) {
    for (Arch a : {Arch::X86_64, Arch::AArch64}) {
        const auto &file = arch::RegisterFile::get(a);
        archsem::RegisterFile theirs(sem::to_archsem(a));
        std::size_t count = 0;
        for (archsem::RegisterInfo info : theirs.registers()) {
            ++count;
            if (info.is_zero_register()) {
                EXPECT_TRUE(file.is_zero_register(sem::key_of(info.reg()))) << info.name();
                continue;
            }
            auto slice = sem::resolve(file, info.reg());
            if (!slice) {
                ADD_FAILURE() << to_string(a) << " " << info.name() << ": "
                              << slice.error().message;
                continue;
            }
            if (info.is_parent())
                EXPECT_EQ(file.at(slice->reg).bits, info.reg().bits())
                    << to_string(a) << " parent " << info.name();
        }
        EXPECT_GT(count, 0u);
    }
}
#endif

// ─── State layout, executed ─────────────────────────────────────────────────

namespace {

using Body = std::function<void(llvm::IRBuilder<> &, llvm::Value *, const lift::StateLayout &)>;

// JIT-compiles `void f(ptr state)` built by `body` and runs it on `buffer`.
void run(Arch guest, lift::StateBuffer &buffer, const Body &body) {
    static bool initialized = [] {
        llvm::InitializeNativeTarget();
        llvm::InitializeNativeTargetAsmPrinter();
        return true;
    }();
    (void)initialized;

    auto jit = llvm::orc::LLJITBuilder().create();
    ASSERT_TRUE(!!jit) << llvm::toString(jit.takeError());

    auto context = std::make_unique<llvm::LLVMContext>();
    auto module = lift::create_module(*context, "state_test", guest);
    lift::StateLayout layout(*context, arch::RegisterFile::get(guest));
    // Run on the host. Its data layout differs from the guest one only in
    // ways that do not move State fields; check that.
    module->setTargetTriple((*jit)->getTargetTriple());
    module->setDataLayout((*jit)->getDataLayout());
    const llvm::StructLayout *host = (*jit)->getDataLayout().getStructLayout(layout.type());
    ASSERT_EQ(host->getSizeInBytes(), layout.size());
    for (unsigned i = 0; i < layout.type()->getNumElements(); ++i)
        ASSERT_EQ(host->getElementOffset(i), layout.offset_of(i));

    auto *type = llvm::FunctionType::get(llvm::Type::getVoidTy(*context),
                                         {llvm::PointerType::getUnqual(*context)}, false);
    auto *fn = llvm::Function::Create(type, llvm::Function::ExternalLinkage, "f", *module);
    llvm::IRBuilder<> builder(llvm::BasicBlock::Create(*context, "entry", fn));
    body(builder, fn->getArg(0), layout);
    builder.CreateRetVoid();

    std::string errors;
    llvm::raw_string_ostream stream(errors);
    ASSERT_FALSE(llvm::verifyModule(*module, &stream)) << errors;

    auto added = (*jit)->addIRModule(
        llvm::orc::ThreadSafeModule(std::move(module), std::move(context)));
    ASSERT_FALSE(added) << llvm::toString(std::move(added));
    auto symbol = (*jit)->lookup("f");
    ASSERT_TRUE(!!symbol) << llvm::toString(symbol.takeError());
    symbol->toPtr<void (*)(void *)>()(buffer.data());
}

} // namespace

TEST(StateLayout, FieldsAndOffsets) {
    llvm::LLVMContext context;
    for (Arch a : {Arch::X86_64, Arch::AArch64}) {
        const auto &file = arch::RegisterFile::get(a);
        lift::StateLayout layout(context, file);
        EXPECT_EQ(layout.type()->getNumElements(), file.registers().size());
        for (std::uint32_t i = 1; i < file.registers().size(); ++i)
            EXPECT_LT(layout.offset_of(i - 1), layout.offset_of(i));
        EXPECT_GE(layout.size(), layout.offset_of(file.registers().size() - 1));
    }
}

TEST(StateLayout, X86GprSliceWrites) {
    const auto &file = x86();
    llvm::LLVMContext scratch;
    lift::StateLayout host_layout(scratch, file);
    lift::StateBuffer buffer(host_layout);
    std::uint32_t rax = reg(file, "rax"), rbx = reg(file, "rbx"), rcx = reg(file, "rcx"),
                  rdx = reg(file, "rdx"), zf = reg(file, "zf");
    buffer.set64(rax, ~0ull);
    buffer.set64(rbx, 0x1122334455667788ull);
    buffer.set64(rcx, ~0ull);
    buffer.set64(rdx, ~0ull);

    run(Arch::X86_64, buffer, [&](auto &b, llvm::Value *s, const lift::StateLayout &l) {
        // mov eax, ebx: 32-bit write zero-extends.
        l.write(b, s, {rax, 0, 32}, l.read(b, s, {rbx, 0, 32}), WritePolicy::Default);
        // mov ah, 0xab: merges.
        l.write(b, s, {rax, 8, 8}, b.getInt8(0xab), WritePolicy::Default);
        // mov cx, bx: 16-bit merges.
        l.write(b, s, {rcx, 0, 16}, l.read(b, s, {rbx, 0, 16}), WritePolicy::Default);
        // bh -> dl
        l.write(b, s, {rdx, 0, 8}, l.read(b, s, {rbx, 8, 8}), WritePolicy::Default);
        l.write(b, s, {zf, 0, 1}, b.getTrue(), WritePolicy::Default);
    });

    EXPECT_EQ(buffer.get64(rax), 0x5566ab88ull);
    EXPECT_EQ(buffer.get64(rcx), 0xffffffffffff7788ull);
    EXPECT_EQ(buffer.get64(rdx), 0xffffffffffffff77ull);
    EXPECT_EQ(buffer.get64(zf), 1u);
}

TEST(StateLayout, VectorWritePolicies) {
    const auto &file = x86();
    llvm::LLVMContext scratch;
    lift::StateLayout host_layout(scratch, file);
    lift::StateBuffer buffer(host_layout);
    std::uint32_t zmm0 = reg(file, "zmm0"), zmm1 = reg(file, "zmm1"), zmm2 = reg(file, "zmm2");
    std::vector<std::uint64_t> ones(8, ~0ull), pattern{1, 2, 3, 4, 5, 6, 7, 8};
    buffer.set(zmm0, ones);
    buffer.set(zmm1, ones);
    buffer.set(zmm2, pattern);

    run(Arch::X86_64, buffer, [&](auto &b, llvm::Value *s, const lift::StateLayout &l) {
        llvm::Value *xmm2 = l.read(b, s, {zmm2, 0, 128});
        l.write(b, s, {zmm0, 0, 128}, xmm2, WritePolicy::Default);   // SSE: merge
        l.write(b, s, {zmm1, 0, 128}, xmm2, WritePolicy::ZeroUpper); // VEX: zero upper
    });

    EXPECT_EQ(buffer.get(zmm0), (std::vector<std::uint64_t>{1, 2, ~0ull, ~0ull, ~0ull, ~0ull,
                                                            ~0ull, ~0ull}));
    EXPECT_EQ(buffer.get(zmm1), (std::vector<std::uint64_t>{1, 2, 0, 0, 0, 0, 0, 0}));
}

TEST(StateLayout, AArch64ScalarFpWriteZeroExtends) {
    const auto &file = a64();
    llvm::LLVMContext scratch;
    lift::StateLayout host_layout(scratch, file);
    lift::StateBuffer buffer(host_layout);
    std::uint32_t v0 = reg(file, "v0"), x1 = reg(file, "x1"), x2 = reg(file, "x2");
    const unsigned limbs = (file.at(v0).bits + 63) / 64;
    buffer.set(v0, std::vector<std::uint64_t>(limbs, ~0ull));
    buffer.set64(x1, ~0ull);
    buffer.set64(x2, 0xdeadbeefcafef00dull);

    run(Arch::AArch64, buffer, [&](auto &b, llvm::Value *s, const lift::StateLayout &l) {
        // fmov s0, w2 ; mov w1, w2
        llvm::Value *w2 = l.read(b, s, {x2, 0, 32});
        l.write(b, s, {v0, 0, 32}, w2, WritePolicy::Default);
        l.write(b, s, {x1, 0, 32}, w2, WritePolicy::Default);
    });

    std::vector<std::uint64_t> expected(limbs, 0);
    expected[0] = 0xcafef00dull;
    EXPECT_EQ(buffer.get(v0), expected);
    EXPECT_EQ(buffer.get64(x1), 0xcafef00dull);
}

// ─── calling-convention tables & runtime IR matchers ───────────────────────

TEST(Abi, CallingConventionTablesAreConsistent) {
    using arch::Abi;
    using arch::CallingConv;

    const Abi &win64 = Abi::get(CallingConv::Win64);
    EXPECT_EQ(win64.arch, Arch::X86_64);
    EXPECT_TRUE(win64.positional_args);
    EXPECT_EQ(arch::return_address_bytes(CallingConv::Win64), 8);
    EXPECT_EQ(arch::home_space_bytes(CallingConv::Win64), 32);
    EXPECT_EQ(arch::first_stack_param_offset(CallingConv::Win64), 40);
    EXPECT_EQ(win64.int_args.size(), 4u);
    EXPECT_EQ(win64.float_args.size(), 4u);
    EXPECT_EQ(win64.callee_saved_vectors.size(), 10u);
    EXPECT_EQ(win64.volatile_vectors.size(), 22u); // zmm0..5 + zmm16..31
    EXPECT_EQ(win64.volatile_flags.size(), 6u);    // excludes DF
    EXPECT_EQ(win64.frame_pointer, reg(x86(), "rbp"));

    const Abi &sysv = Abi::get(CallingConv::SysV64);
    EXPECT_EQ(sysv.arch, Arch::X86_64);
    EXPECT_FALSE(sysv.positional_args);
    EXPECT_EQ(arch::first_stack_param_offset(CallingConv::SysV64), 8);
    EXPECT_EQ(sysv.int_args.size(), 6u);
    EXPECT_EQ(sysv.float_args.size(), 8u);
    EXPECT_TRUE(sysv.callee_saved_vectors.empty());
    EXPECT_EQ(sysv.volatile_vectors.size(), 32u);

    const Abi &aapcs = Abi::get(CallingConv::Aapcs64);
    EXPECT_EQ(aapcs.arch, Arch::AArch64);
    EXPECT_EQ(arch::return_address_bytes(CallingConv::Aapcs64), 0);
    EXPECT_EQ(arch::first_stack_param_offset(CallingConv::Aapcs64), 0);
    EXPECT_EQ(aapcs.int_args.size(), 8u);
    EXPECT_EQ(aapcs.float_args.size(), 8u);
    EXPECT_EQ(aapcs.callee_saved_vectors.size(), 8u);
    EXPECT_EQ(aapcs.volatile_vectors.size(), 24u); // v0..7 + v16..31
    EXPECT_EQ(aapcs.frame_pointer, reg(a64(), "x29"));
    EXPECT_EQ(aapcs.link_register, reg(a64(), "x30"));
    EXPECT_EQ(aapcs.volatile_flags.size(), 4u);
}

TEST(RuntimeMatchers, ClassifyMemoryAndMarkers) {
    namespace rt = lift::runtime;
    llvm::LLVMContext ctx;
    llvm::Module mod("matcher_test", ctx);
    llvm::Type *ptr = llvm::PointerType::getUnqual(ctx);
    auto *fn = llvm::Function::Create(llvm::FunctionType::get(llvm::Type::getVoidTy(ctx), {ptr, ptr}, false),
                                      llvm::Function::ExternalLinkage, "sub_1000", mod);
    llvm::IRBuilder<> b(llvm::BasicBlock::Create(ctx, "entry", fn));
    llvm::Value *state = fn->getArg(0);
    llvm::Value *mem = fn->getArg(1);
    llvm::Value *addr = b.getInt64(0x2000);
    llvm::Value *buf = b.CreateAlloca(b.getInt64Ty());

    auto *r32 = b.CreateCall(rt::read(mod, 32), {mem, addr});
    auto *w16 = b.CreateCall(rt::write(mod, 16), {mem, addr, b.getInt16(0x1234)});
    auto *rb = b.CreateCall(rt::read_bytes(mod), {mem, addr, buf, b.getInt64(16)});
    auto *wb = b.CreateCall(rt::write_bytes(mod), {mem, addr, buf, b.getInt64(32)});
    auto *rs = b.CreateCall(rt::return_site(mod), {state, b.getInt64(0x1000), b.getInt64(0x1020)});
    b.CreateRetVoid();

    auto m_r32 = rt::match_scalar_access(*r32);
    ASSERT_TRUE(m_r32);
    EXPECT_TRUE(m_r32->is_read() && m_r32->is_scalar());
    EXPECT_EQ(m_r32->scalar_bits, 32u);
    EXPECT_EQ(m_r32->bytes, 4u);
    EXPECT_EQ(m_r32->address, addr);

    auto m_w16 = rt::match_scalar_access(*w16);
    ASSERT_TRUE(m_w16);
    EXPECT_TRUE(m_w16->is_write() && m_w16->is_scalar());
    EXPECT_EQ(m_w16->scalar_bits, 16u);
    EXPECT_EQ(m_w16->bytes, 2u);
    EXPECT_NE(m_w16->value, nullptr);

    EXPECT_FALSE(rt::match_scalar_access(*rb));
    auto m_rb = rt::match_memory_access(*rb);
    ASSERT_TRUE(m_rb);
    EXPECT_TRUE(m_rb->is_read() && m_rb->is_bytes());
    EXPECT_EQ(m_rb->bytes, 16u);
    EXPECT_EQ(m_rb->buffer, buf);

    auto m_wb = rt::match_memory_access(*wb);
    ASSERT_TRUE(m_wb);
    EXPECT_TRUE(m_wb->is_write() && m_wb->is_bytes());
    EXPECT_EQ(m_wb->bytes, 32u);

    EXPECT_TRUE(rt::is_return_site(*rs));
    EXPECT_EQ(rt::return_site_function(*rs), 0x1000ull);
    EXPECT_EQ(lift::parse_function_name("sub_1000"), 0x1000ull);
    EXPECT_FALSE(lift::parse_function_name("sub_xyz"));
}
