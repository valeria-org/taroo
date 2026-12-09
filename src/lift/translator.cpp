// Core fragment-to-LLVM IR driver (see taroo/lift/translator.hpp).
//
// Translates one archsem fragment's nodes in order into straight-line IR over
// StateLayout and the __taroo_* runtime memory/monitor/fault interface.
// Arithmetic, bit-vector, floating-point, SIMD element, and opaque-intrinsic
// lowering live out of line in translator_ops.cpp (via translator_internal.hpp).
//
// build_instruction_function at the end of the file wraps one fragment as a
// complete single-step function that also computes the next PC.

#include "translator_internal.hpp"

#include "taroo/lift/runtime.hpp"
#include "taroo/sem/choice.hpp"
#include "taroo/sem/registers.hpp"

#include <llvm/ADT/APInt.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>

#include <algorithm>
#include <bit>
#include <format>

namespace taroo::lift {

using archsem::FpOp;
using sem::Node;
using sem::NodeKind;

bool is_hint_intrinsic(std::string_view name) {
    return name == "PAUSE" || name == "x86.pause" || name.starts_with("x86.prefetch") ||
           name.starts_with("arm.prefetch") || name == "arm.yield";
}

bool is_aarch64_fp_effects(std::string_view name) {
    return name.starts_with("aarch64.") && name.ends_with(".effects");
}

bool is_inline_intrinsic(std::string_view name) {
    return is_hint_intrinsic(name) || name == "aarch64.memory.address" ||
           name == "aarch64.memory.unprivileged.address" || name == "aarch64.simd.structure.postindex_address" ||
           name == "aarch64.simd.write_extent" || name == "aarch64.fp.round.controls" ||
           is_aarch64_fp_effects(name);
}

Result<void> check_translatable(const sem::FragmentRef &fragment, bool in_function) {
    switch (fragment.control().kind()) {
    case archsem::ControlKind::Repeat:
    case archsem::ControlKind::LoopLatch:
        if (in_function) break;
        [[fallthrough]];
    case archsem::ControlKind::Other:
        return make_error(ErrorCode::Unsupported,
                          std::format("control {}", archsem::to_string(fragment.control().kind())));
    default: break;
    }
    for (Node node : fragment.nodes()) {
        switch (node.kind()) {
        case NodeKind::LoadTry:
            return make_error(ErrorCode::Unsupported, "fault-reporting load requires a fallible memory callback");
        case NodeKind::Load:
        case NodeKind::LoadCond:
        case NodeKind::Store:
        case NodeKind::StoreCond:
            if (node.memory().endian() == archsem::Endian::Big)
                return make_error(ErrorCode::Unsupported, "big-endian memory access");
            break;
        case NodeKind::AtomicRmw:
            if (node.inputs().size() != 2)
                return make_error(ErrorCode::Unsupported, "predicated atomic");
            break;
        case NodeKind::AtomicCmpxchg:
            if (node.inputs().size() != 3)
                return make_error(ErrorCode::Unsupported, "predicated cmpxchg");
            break;
        case NodeKind::LoadExclusive:
            if (node.inputs().size() != 1)
                return make_error(ErrorCode::Unsupported, "predicated exclusive load");
            break;
        case NodeKind::StoreExclusive:
            if (node.inputs().size() != 2)
                return make_error(ErrorCode::Unsupported, "predicated exclusive store");
            break;
        case NodeKind::FpBinOp:
            if (node.fpop() == FpOp::MulX || node.fpop() == FpOp::Unknown)
                return make_error(ErrorCode::Unsupported, "fp binop");
            break;
        default: break;
        }
    }
    for (std::size_t i = 0; i < fragment.nodes().size(); ++i)
        if (auto info = fragment.fp(i); info && is_round_to_odd(*info))
            return make_error(ErrorCode::Unsupported, "round-to-odd floating point");
    return {};
}

llvm::FunctionType *lifted_function_type(llvm::LLVMContext &context) {
    llvm::Type *ptr = llvm::PointerType::getUnqual(context);
    return llvm::FunctionType::get(ptr, {ptr, ptr}, false);
}

llvm::Value *as_bool(Builder &builder, llvm::Value *v) {
    if (v->getType()->isIntegerTy(1)) return v;
    return builder.CreateICmpNE(v, llvm::ConstantInt::get(v->getType(), 0));
}

// ─── emission ───────────────────────────────────────────────────────────────

Result<llvm::Value *> FragmentTranslator::Impl::in(const Node &node, std::size_t i) {
    if (i >= node.inputs().size())
        return make_error(ErrorCode::LiftFailed, "missing node input");
    sem::ValueId id = node.input(i);
    if (id >= values.size() || values[id] == nullptr)
        return make_error(ErrorCode::LiftFailed, std::format("value v{} used before def", id));
    return values[id];
}

llvm::Value *FragmentTranslator::Impl::fit(llvm::Value *v, unsigned bits) {
    unsigned have = v->getType()->getIntegerBitWidth();
    if (have == bits) return v;
    return have < bits ? b.CreateZExt(v, ity(bits)) : b.CreateTrunc(v, ity(bits));
}

void FragmentTranslator::Impl::define(sem::ValueId id, llvm::Value *v) {
    if (id >= values.size()) values.resize(id + 1, nullptr);
    unsigned bits = fragment.bits_of(id);
    if (bits != 0 && v->getType()->isIntegerTy()) v = fit(v, bits);
    values[id] = v;
}

void FragmentTranslator::Impl::define(const Node &node, llvm::Value *v) {
    if (auto out = node.output()) define(*out, v);
}

llvm::Value *FragmentTranslator::Impl::address(llvm::Value *v) { return fit(v, 64); }

// ── runtime memory ──

llvm::Value *FragmentTranslator::Impl::load(llvm::Value *addr, unsigned bits) {
    if (runtime::has_scalar_access(bits))
        return b.CreateCall(runtime::read(module, bits), {mem, addr});
    unsigned bytes = (bits + 7) / 8;
    llvm::Type *slot = ity(bytes * 8);
    llvm::Value *tmp = entry_alloca(slot);
    b.CreateCall(runtime::read_bytes(module), {mem, addr, tmp, b.getInt64(bytes)});
    return fit(b.CreateLoad(slot, tmp), bits);
}

void FragmentTranslator::Impl::store(llvm::Value *addr, llvm::Value *value, unsigned bits) {
    value = fit(value, bits);
    if (runtime::has_scalar_access(bits)) {
        b.CreateCall(runtime::write(module, bits), {mem, addr, value});
        return;
    }
    unsigned bytes = (bits + 7) / 8;
    llvm::Type *slot = ity(bytes * 8);
    llvm::Value *tmp = entry_alloca(slot);
    b.CreateStore(fit(value, bytes * 8), tmp);
    b.CreateCall(runtime::write_bytes(module), {mem, addr, tmp, b.getInt64(bytes)});
}

llvm::Value *FragmentTranslator::Impl::entry_alloca(llvm::Type *type) {
    llvm::Function *fn = b.GetInsertBlock()->getParent();
    llvm::IRBuilder<> entry(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    return entry.CreateAlloca(type);
}

// ── faults ──

// A block that leaves through the fault path: store the PC to the
// working state, then either hand over to the fault hook, or call
// __taroo_fault and end the path (leave hook, else `ret %mem`).
llvm::BasicBlock *FragmentTranslator::Impl::fault_block(std::string_view name) {
    llvm::Function *fn = b.GetInsertBlock()->getParent();
    auto *block = llvm::BasicBlock::Create(ctx(), "fault", fn);
    Builder fb(block);
    fb.getInserter().pc = b.getInserter().pc;
    fb.CreateStore(fb.getInt64(pc),
                   layout.pointer(fb, state, file.program_counter()));
    if (fault_hook) {
        fault_hook(fb, name);
        return block;
    }
    llvm::Value *real = exit_hook ? exit_hook(fb) : state;
    fb.CreateCall(runtime::fault(module),
                  {real, mem, fb.getInt64(pc), fb.CreateGlobalString(name)});
    if (leave_hook)
        leave_hook(fb);
    else
        fb.CreateRet(mem);
    return block;
}

void FragmentTranslator::Impl::continue_in_new_block(std::string_view name) {
    llvm::Function *fn = b.GetInsertBlock()->getParent();
    b.SetInsertPoint(llvm::BasicBlock::Create(ctx(), llvm::StringRef(name.data(), name.size()),
                                              fn));
}

// ── registers and node helpers ──

Result<llvm::Value *> FragmentTranslator::Impl::read_register(const sem::Register &reg) {
    if (file.is_zero_register(sem::key_of(reg))) return llvm::ConstantInt::get(ity(reg.bits()), 0);
    auto slice = sem::resolve(file, reg);
    if (!slice) return std::unexpected(slice.error());
    return layout.read(b, state, *slice);
}

Result<void> FragmentTranslator::Impl::write_register(const sem::Register &reg, llvm::Value *value,
                                                      archsem::WritePolicy policy) {
    if (file.is_zero_register(sem::key_of(reg))) return {};
    auto slice = sem::resolve(file, reg);
    if (!slice) return std::unexpected(slice.error());
    layout.write(b, state, *slice, fit(value, slice->bits),
                 static_cast<arch::WritePolicy>(policy));
    return {};
}

// Every input of `node`.
Result<std::vector<llvm::Value *>> FragmentTranslator::Impl::all_inputs(const Node &node) {
    std::vector<llvm::Value *> out;
    for (std::size_t i = 0; i < node.inputs().size(); ++i) {
        auto v = in(node, i);
        if (!v) return std::unexpected(v.error());
        out.push_back(*v);
    }
    return out;
}

// ── register nodes ──

Result<void> FragmentTranslator::Impl::write_register_if(const Node &n) {
    auto ops = inputs<2>(n); // value, condition
    if (!ops) return std::unexpected(ops.error());
    llvm::Value *value = (*ops)[0], *condition = (*ops)[1];
    auto done = when(as_bool(condition), "reg.write", "reg.done",
                     [&] { return write_register(n.reg(), value, n.write_policy()); });
    if (!done) return std::unexpected(done.error());
    return {};
}

// A register selected at run time from `lane` consecutive registers
// (base, base+1, ...): a read selects among all of them, a write
// rewrites each with either the new element or its current value.
Result<void> FragmentTranslator::Impl::indexed_register(const Node &n) {
    auto idx = in(n, 0);
    if (!idx) return std::unexpected(idx.error());
    sem::Register base = n.reg();
    arch::RegKey key = sem::key_of(base);
    llvm::Value *index_value = fit(*idx, 32);
    llvm::Value *result = nullptr;
    llvm::Value *element = nullptr;
    if (n.kind() == NodeKind::IndexedRegisterWrite) {
        auto v = in(n, 1);
        if (!v) return std::unexpected(v.error());
        element = fit(*v, base.bits());
    }
    for (std::uint32_t i = 0; i < n.lane(); ++i) {
        auto slice = file.resolve({key.bank, key.role, key.cid + i}, base.offset(), base.bits());
        if (!slice) return std::unexpected(slice.error());
        llvm::Value *hit = b.CreateICmpEQ(index_value, b.getInt32(i));
        llvm::Value *current = layout.read(b, state, *slice);
        if (element == nullptr) {
            result = result == nullptr ? current : b.CreateSelect(hit, current, result);
        } else {
            layout.write(b, state, *slice, b.CreateSelect(hit, element, current),
                         arch::WritePolicy::Default);
        }
    }
    if (result != nullptr) define(n, result);
    return {};
}

// ── choice nodes ──

Result<llvm::Value *> FragmentTranslator::Impl::choice(const Node &n, std::size_t index) {
    auto info = fragment.choice(index);
    if (!info) return b.CreateFreeze(llvm::PoisonValue::get(ity(n.bits())));
    std::vector<std::uint64_t> limbs = sem::canonical_choice(info->request());
    llvm::Value *canonical = llvm::ConstantInt::get(ctx(), llvm::APInt(n.bits(), limbs));
    // Values from the environment (rdtsc, rdrand, ...): ask the runtime,
    // which may answer with the canonical value.
    bool environment = info->kind() == archsem::ChoiceKind::Environment ||
                       info->kind() == archsem::ChoiceKind::Entropy;
    if (!environment || n.bits() > 64) return canonical;
    llvm::Value *value = b.CreateCall(runtime::environment(module),
                                      {mem, b.getInt32(static_cast<std::uint32_t>(info->kind())),
                                       b.getInt32(info->id()), fit(canonical, 64)});
    return fit(value, n.bits());
}

// ── memory nodes ──

// AArch64 ordered accesses (LDAR/STLR, LDAPR, LDLAR/STLLR, LDAP1/STL1)
// carry a guest-defined atomicity policy: whether a misaligned one faults
// depends on FEAT_LSE2 and the alignment controls. taroo lifts for the
// same baseline as archsem's reference machine, without LSE2, where every
// misaligned ordered access raises an alignment fault. Plain and pair
// accesses (unordered) never fault for alignment there.
void FragmentTranslator::Impl::check_ordered_alignment(const Node &n, std::size_t index, llvm::Value *addr) {
    if (file.arch() != Arch::AArch64) return;
    auto access = fragment.memory_access(index);
    if (!access || access->atomicity() != archsem::Atomicity::Other) return;
    switch (access->ordering()) {
    case archsem::MemoryOrder::NotApplicable:
    case archsem::MemoryOrder::Unordered:
    case archsem::MemoryOrder::Relaxed: return;
    default: break;
    }
    const unsigned bits = n.memory().data_bits();
    if (bits <= 8 || bits > 128 || !std::has_single_bit(bits)) return;
    llvm::Value *misaligned = b.CreateICmpNE(b.CreateAnd(addr, b.getInt64(bits / 8 - 1)), b.getInt64(0));
    llvm::Function *fn = b.GetInsertBlock()->getParent();
    auto *cont = llvm::BasicBlock::Create(ctx(), "aligned", fn);
    b.CreateCondBr(misaligned,
                   fault_block(bits == 128 ? "aarch64.ordered_simd.alignment" : "aarch64.ordered_gpr.alignment"),
                   cont);
    b.SetInsertPoint(cont);
}

// A load that only happens when its condition holds; 0 otherwise.
Result<llvm::Value *> FragmentTranslator::Impl::load_if(const Node &n) {
    auto ops = inputs<2>(n); // address, condition
    if (!ops) return std::unexpected(ops.error());
    llvm::Value *a = (*ops)[0], *c = (*ops)[1];
    unsigned bits = n.memory().data_bits();
    llvm::BasicBlock *from = b.GetInsertBlock();
    llvm::Value *loaded = nullptr;
    auto then_end = when(as_bool(c), "load.then", "load.join", [&]() -> Result<void> {
        loaded = load(address(a), bits);
        return {};
    });
    if (!then_end) return std::unexpected(then_end.error());
    llvm::PHINode *phi = b.CreatePHI(ity(bits), 2);
    phi->addIncoming(loaded, *then_end);
    phi->addIncoming(llvm::ConstantInt::get(ity(bits), 0), from);
    return phi;
}

Result<void> FragmentTranslator::Impl::store_node(const Node &n, std::size_t index) {
    auto ops = inputs<2>(n); // address, value
    if (!ops) return std::unexpected(ops.error());
    llvm::Value *a = (*ops)[0], *v = (*ops)[1];
    unsigned bits = n.memory().data_bits();
    if (n.kind() == NodeKind::Store) {
        llvm::Value *addr = address(a);
        check_ordered_alignment(n, index, addr);
        store(addr, v, bits);
        return {};
    }
    auto c = in(n, 2); // StoreCond: the condition
    if (!c) return std::unexpected(c.error());
    auto done = when(as_bool(*c), "store.then", "store.join", [&]() -> Result<void> {
        store(address(a), v, bits);
        return {};
    });
    if (!done) return std::unexpected(done.error());
    return {};
}

// Atomics are single-threaded here: a load, the operation, a store.
Result<llvm::Value *> FragmentTranslator::Impl::atomic_rmw(const Node &n) {
    auto ops = inputs<2>(n); // address, operand
    if (!ops) return std::unexpected(ops.error());
    auto [a, v] = *ops;
    unsigned bits = n.memory().data_bits();
    llvm::Value *addr = address(a);
    llvm::Value *old = load(addr, bits);
    llvm::Value *updated = atomic_op(n.atomic(), old, fit(v, bits));
    if (updated == nullptr) return make_error(ErrorCode::Unsupported, "atomic op");
    store(addr, updated, bits);
    return old;
}

// Outputs: the old value, and whether it matched (and was replaced).
// "writeback_on_failure" (x86 CMPXCHG*): a failed compare still writes the
// old value back, so the access is a write either way.
Result<void> FragmentTranslator::Impl::atomic_cmpxchg(const Node &n) {
    auto ops = inputs<3>(n); // address, expected, desired
    if (!ops) return std::unexpected(ops.error());
    llvm::Value *a = (*ops)[0], *expected = (*ops)[1], *desired = (*ops)[2];
    unsigned bits = n.memory().data_bits();
    llvm::Value *addr = address(a);
    llvm::Value *old = load(addr, bits);
    llvm::Value *ok = b.CreateICmpEQ(old, fit(expected, bits));
    if (n.op_name() == "writeback_on_failure") {
        store(addr, b.CreateSelect(ok, fit(desired, bits), old), bits);
    } else {
        auto done = when(ok, "cas.store", "cas.join", [&]() -> Result<void> {
            store(addr, desired, bits);
            return {};
        });
        if (!done) return std::unexpected(done.error());
    }
    auto outs = n.outputs();
    if (outs.size() > 0) define(outs[0], old);
    if (outs.size() > 1) define(outs[1], ok);
    return {};
}

// Load-exclusive: arm the runtime's monitor on the address, then load.
Result<llvm::Value *> FragmentTranslator::Impl::load_exclusive(const Node &n) {
    auto a = in(n, 0);
    if (!a) return std::unexpected(a.error());
    unsigned bits = n.memory().data_bits();
    llvm::Value *addr = address(*a);
    b.CreateCall(runtime::monitor_arm(module), {mem, addr, b.getInt64((bits + 7) / 8)});
    return load(addr, bits);
}

// Store-exclusive: store only while the monitor still holds.
Result<llvm::Value *> FragmentTranslator::Impl::store_exclusive(const Node &n) {
    auto ops = inputs<2>(n); // address, value
    if (!ops) return std::unexpected(ops.error());
    llvm::Value *a = (*ops)[0], *v = (*ops)[1];
    unsigned bits = n.memory().data_bits();
    llvm::Value *addr = address(a);
    llvm::Value *held = b.CreateCall(runtime::monitor_check(module), {mem, addr, b.getInt64((bits + 7) / 8)});
    auto done = when(held, "stx.store", "stx.join", [&]() -> Result<void> {
        store(addr, v, bits);
        return {};
    });
    if (!done) return std::unexpected(done.error());
    // Status: 0 on success, 1 on failure (AArch64 STXR convention).
    return b.CreateZExt(b.CreateNot(held), ity(32));
}

// ── fault nodes ──

// Leaves through the fault path when the i1 `fault` holds.
Result<void> FragmentTranslator::Impl::fault_if(const Node &n, std::string_view name, bool fault_when,
                                                const char *continue_name) {
    auto c = in(n, 0);
    if (!c) return std::unexpected(c.error());
    llvm::Function *fn = b.GetInsertBlock()->getParent();
    auto *cont = llvm::BasicBlock::Create(ctx(), continue_name, fn);
    llvm::BasicBlock *fault = fault_block(name);
    if (fault_when)
        b.CreateCondBr(as_bool(*c), fault, cont);
    else
        b.CreateCondBr(as_bool(*c), cont, fault);
    b.SetInsertPoint(cont);
    return {};
}

// ── one node ──

Result<void> FragmentTranslator::Impl::node(const Node &n, std::size_t index) {
    auto set = [&](Result<llvm::Value *> v) -> Result<void> {
        if (!v) return std::unexpected(v.error());
        define(n, *v);
        return {};
    };
    switch (n.kind()) {
    case NodeKind::Const:
        return set(llvm::ConstantInt::get(ity(std::max<unsigned>(1, n.bits())), n.constant()));
    case NodeKind::WideConst: {
        auto limbs = n.limbs();
        llvm::APInt value(n.bits(), llvm::ArrayRef<std::uint64_t>(limbs.begin(), limbs.size()));
        return set(llvm::ConstantInt::get(ctx(), value));
    }
    case NodeKind::OpaqueValue: return set(b.CreateFreeze(llvm::PoisonValue::get(ity(n.bits()))));
    case NodeKind::Choice: return set(choice(n, index));
    case NodeKind::ReadReg: return set(read_register(n.reg()));
    case NodeKind::WriteReg: {
        auto v = in(n, 0);
        if (!v) return std::unexpected(v.error());
        return write_register(n.reg(), *v, n.write_policy());
    }
    case NodeKind::WriteRegCond: return write_register_if(n);
    case NodeKind::IndexedRegisterRead:
    case NodeKind::IndexedRegisterWrite: return indexed_register(n);
    case NodeKind::BinOp: return set(binop(n));
    case NodeKind::UnOp: return set(unop(n));
    case NodeKind::Compare: return set(compare(n));
    case NodeKind::Convert: return set(convert(n));
    case NodeKind::Select: return set(select(n));
    case NodeKind::ExtractElement: return set(extract_element(n));
    case NodeKind::InsertElement: return set(insert_element(n));
    case NodeKind::Load: {
        auto a = in(n, 0);
        if (!a) return std::unexpected(a.error());
        llvm::Value *addr = address(*a);
        check_ordered_alignment(n, index, addr);
        return set(load(addr, n.memory().data_bits()));
    }
    case NodeKind::LoadCond: return set(load_if(n));
    case NodeKind::Store:
    case NodeKind::StoreCond: return store_node(n, index);
    case NodeKind::FpBinOp:
    case NodeKind::FpFma: return fp_node(n, index);
    case NodeKind::FpFmaStatus:
    case NodeKind::FpUnary:
    case NodeKind::FpCompare:
    case NodeKind::FpBinOpStatus:
    case NodeKind::Intrinsic: return typed_intrinsic(n, index);
    case NodeKind::AtomicRmw: return set(atomic_rmw(n));
    case NodeKind::AtomicCmpxchg: return atomic_cmpxchg(n);
    case NodeKind::LoadExclusive: return set(load_exclusive(n));
    case NodeKind::StoreExclusive: return set(store_exclusive(n));
    case NodeKind::ClearReservation:
        // The runtime consumes the reservation on every check, including a miss.
        b.CreateCall(runtime::monitor_check(module), {mem, b.getInt64(0), b.getInt64(0)});
        return {};
    case NodeKind::Fence:
    case NodeKind::Commit: return {};
    case NodeKind::Fault:
        b.CreateBr(fault_block(n.op_name()));
        continue_in_new_block("after.fault");
        return {};
    case NodeKind::TrapIf: return fault_if(n, n.op_name(), /*fault_when=*/true, "no.trap");
    // A modeled-domain assumption: execution continues only while its
    // one-bit input holds, otherwise it leaves through the fault path.
    case NodeKind::Require: return fault_if(n, "requirement", /*fault_when=*/false, "required");
    // A write-permission probe moves no data. Guest stores here carry no
    // modeled write faults either, so the probe adds no behavior.
    case NodeKind::ProbeWrite: return {};
    default: break;
    }
    return make_error(ErrorCode::Unsupported,
                      std::format("node kind {}", archsem::to_string(n.kind())));
}

FragmentTranslator::FragmentTranslator(llvm::Module &module, const StateLayout &layout)
    : module_(&module), layout_(&layout) {}

Result<void> FragmentTranslator::emit(Builder &builder, llvm::Value *state, llvm::Value *mem,
                                      const sem::FragmentRef &fragment) {
    values_.assign(fragment.value_bits().size(), nullptr);
    // Every instruction emitted for this fragment carries !taroo.pc.
    llvm::LLVMContext &ctx = module_->getContext();
    const std::uint64_t address = fragment.address().value_or(0);
    builder.getInserter().pc = llvm::MDNode::get(
        ctx, llvm::ConstantAsMetadata::get(llvm::ConstantInt::get(llvm::Type::getInt64Ty(ctx), address)));
    Impl impl{.module = *module_,
              .layout = *layout_,
              .file = layout_->registers(),
              .b = builder,
              .state = state,
              .mem = mem,
              .fragment = fragment,
              .values = values_,
              .pc = address,
              .exit_hook = exit_hook_,
              .leave_hook = leave_hook_,
              .fault_hook = fault_hook_};
    std::size_t index = 0;
    for (Node node : fragment.nodes()) {
        if (auto done = impl.node(node, index++); !done)
            return make_error(done.error().code,
                              std::format("{} ({}): {}", fragment.disassembly(),
                                          archsem::to_string(node.kind()), done.error().message));
    }
    return {};
}

void PcInserter::InsertHelper(llvm::Instruction *inst, const llvm::Twine &name,
                              llvm::BasicBlock::iterator where) const {
    llvm::IRBuilderDefaultInserter::InsertHelper(inst, name, where);
    if (pc != nullptr) inst->setMetadata(kPcMetadata, pc);
}

std::optional<std::uint64_t> guest_pc(const llvm::Instruction &inst) {
    llvm::MDNode *node = inst.getMetadata(kPcMetadata);
    if (node == nullptr || node->getNumOperands() == 0) return std::nullopt;
    auto *value = llvm::mdconst::dyn_extract<llvm::ConstantInt>(node->getOperand(0));
    if (value == nullptr) return std::nullopt;
    return value->getZExtValue();
}

llvm::Value *FragmentTranslator::value(sem::ValueId id) const {
    return id < values_.size() ? values_[id] : nullptr;
}

// ─── instruction functions ──────────────────────────────────────────────────

Result<llvm::Function *> build_instruction_function(llvm::Module &module,
                                                    const StateLayout &layout,
                                                    const sem::FragmentRef &fragment,
                                                    std::string_view name) {
    if (auto ok = check_translatable(fragment); !ok) return std::unexpected(ok.error());

    llvm::LLVMContext &ctx = module.getContext();
    auto *fn = llvm::Function::Create(lifted_function_type(ctx), llvm::Function::ExternalLinkage,
                                      llvm::StringRef(name.data(), name.size()), module);
    llvm::Value *state = fn->getArg(0);
    llvm::Value *mem = fn->getArg(1);
    state->setName("state");
    mem->setName("mem");

    Builder b(llvm::BasicBlock::Create(ctx, "entry", fn));
    if (needs_strict_fp(fragment)) make_strict_fp(*fn, b);
    FragmentTranslator translator(module, layout);
    if (auto ok = translator.emit(b, state, mem, fragment); !ok) {
        fn->eraseFromParent();
        return std::unexpected(ok.error());
    }

    const arch::RegisterFile &file = layout.registers();
    std::uint64_t address = fragment.address().value_or(0);
    std::uint64_t next = address + fragment.length();
    llvm::Value *pc_slot = layout.pointer(b, state, file.program_counter());

    auto fault_to = [&](std::string_view why) {
        auto *block = llvm::BasicBlock::Create(ctx, "trap", fn);
        Builder fb(block);
        fb.CreateStore(fb.getInt64(address), layout.pointer(fb, state, file.program_counter()));
        fb.CreateCall(runtime::fault(module),
                      {state, mem, fb.getInt64(address), fb.CreateGlobalString(why)});
        fb.CreateRet(mem);
        return block;
    };
    auto stop_to = [&](std::string_view why) {
        auto *block = llvm::BasicBlock::Create(ctx, "stop", fn);
        Builder sb(block);
        sb.CreateCall(runtime::stop(module),
                      {state, mem, sb.getInt64(address), sb.CreateGlobalString(why)});
        sb.CreateRet(mem);
        return block;
    };

    auto value_of = [&](sem::ValueId id) -> llvm::Value * { return translator.value(id); };

    // Default successor first, then guarded ones override it in order.
    llvm::Value *pc = b.getInt64(next);
    std::vector<archsem::Successor> guarded;
    for (archsem::Successor s : fragment.control().successors()) {
        // A call's return target is where control resumes afterwards (for
        // CFG building), not where this instruction transfers to.
        if (fragment.control().kind() == archsem::ControlKind::Call &&
            s.role() == archsem::SuccessorRole::ReturnTarget)
            continue;
        bool unguarded = s.guard() == archsem::Guard::Always ||
                         s.guard() == archsem::Guard::SelectorDefault;
        if (!unguarded) {
            guarded.push_back(s);
            continue;
        }
        switch (s.destination()) {
        case archsem::Destination::NextInstruction:
        case archsem::Destination::Direct: pc = b.getInt64(*s.address()); break;
        case archsem::Destination::Indirect: {
            llvm::Value *target = value_of(*s.target_value());
            if (target == nullptr) return make_error(ErrorCode::LiftFailed, "indirect target");
            pc = b.CreateZExtOrTrunc(target, b.getInt64Ty());
            break;
        }
        case archsem::Destination::Trap:
            b.CreateBr(fault_to(s.detail()));
            b.SetInsertPoint(llvm::BasicBlock::Create(ctx, "dead", fn));
            break;
        case archsem::Destination::Stop:
        case archsem::Destination::Incomplete:
            b.CreateBr(stop_to(s.detail()));
            b.SetInsertPoint(llvm::BasicBlock::Create(ctx, "dead", fn));
            break;
        default: return make_error(ErrorCode::Unsupported, "successor destination");
        }
    }
    for (archsem::Successor s : guarded) {
        llvm::Value *guard = s.guard_value() == archsem::kNoValue ? nullptr : value_of(s.guard_value());
        if (guard == nullptr) return make_error(ErrorCode::LiftFailed, "successor guard");
        llvm::Value *taken = nullptr;
        switch (s.guard()) {
        case archsem::Guard::When:
            taken = b.CreateICmpNE(guard, llvm::ConstantInt::get(guard->getType(), 0));
            break;
        case archsem::Guard::Unless:
            taken = b.CreateICmpEQ(guard, llvm::ConstantInt::get(guard->getType(), 0));
            break;
        case archsem::Guard::SelectorEquals:
            taken = b.CreateICmpEQ(guard, llvm::ConstantInt::get(guard->getType(), s.case_value()));
            break;
        default: return make_error(ErrorCode::Unsupported, "successor guard kind");
        }
        switch (s.destination()) {
        case archsem::Destination::NextInstruction:
        case archsem::Destination::Direct:
            pc = b.CreateSelect(taken, b.getInt64(*s.address()), pc);
            break;
        case archsem::Destination::Indirect: {
            llvm::Value *target = value_of(*s.target_value());
            if (target == nullptr) return make_error(ErrorCode::LiftFailed, "indirect target");
            pc = b.CreateSelect(taken, b.CreateZExtOrTrunc(target, b.getInt64Ty()), pc);
            break;
        }
        case archsem::Destination::Trap: {
            auto *cont = llvm::BasicBlock::Create(ctx, "no.trap", fn);
            b.CreateCondBr(taken, fault_to(s.detail()), cont);
            b.SetInsertPoint(cont);
            break;
        }
        case archsem::Destination::Stop:
        case archsem::Destination::Incomplete: {
            auto *cont = llvm::BasicBlock::Create(ctx, "no.stop", fn);
            b.CreateCondBr(taken, stop_to(s.detail()), cont);
            b.SetInsertPoint(cont);
            break;
        }
        default: return make_error(ErrorCode::Unsupported, "successor destination");
        }
    }
    b.CreateStore(pc, pc_slot);
    b.CreateRet(mem);
    return fn;
}

} // namespace taroo::lift
