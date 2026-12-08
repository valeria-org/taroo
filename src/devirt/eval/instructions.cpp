// Local-alloca storage checks, runtime/intrinsic call dispatch, and LLVM
// instruction visitors for taroo::devirt::Evaluator.

#include "eval_internal.hpp"
#include "../native_entry.hpp"

#include "taroo/arch/register_file.hpp"
#include "taroo/lift/runtime.hpp"

#include <llvm/ADT/MapVector.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <format>
#include <ranges>
#include <utility>
#include <vector>

namespace taroo::devirt {

// Only alloca/GEP provenance grants access to compiler-local storage;
// a guest integer with the same numerical address must not alias it.
const llvm::AllocaInst *Evaluator::local_base(const llvm::Value *pointer) const {
    pointer = pointer->stripPointerCasts();
    while (const auto *gep = llvm::dyn_cast<llvm::GEPOperator>(pointer))
        pointer = gep->getPointerOperand()->stripPointerCasts();
    return llvm::dyn_cast<llvm::AllocaInst>(pointer);
}

std::optional<std::uint64_t> Evaluator::local_address(const llvm::Value *pointer, unsigned bytes) {
    const auto *base = local_base(pointer);
    const auto allocation = allocations_.find(base);
    const auto address = get(pointer), start = base ? get(base) : Val{};
    if (allocation == allocations_.end() || !address || !start) return {};
    const auto at = address->getLimitedValue(), first = start->getLimitedValue();
    if (at < first || at - first > allocation->second || bytes > allocation->second - (at - first))
        return {};
    return at;
}

bool Evaluator::local_initialized(std::uint64_t at, unsigned bytes) const {
    for (unsigned i = 0; i < bytes; ++i)
        if (!locals_.written_.contains(at + i) && !locals_.unknown_.contains(at + i)) return false;
    return true;
}

// ── call dispatch ──

// Evaluates bounded non-volatile compiler memset/memcpy/memmove intrinsics
// targeting either compiler-local allocas or the CPU State buffer.
void Evaluator::visit_mem_intrinsic(const llvm::MemIntrinsic &intrinsic) {
    const auto length = get(intrinsic.getLength());
    if (!length || length->ugt(max_local_bytes) || intrinsic.isVolatile()) {
        unsupported(intrinsic, "unbounded or volatile compiler memory intrinsic");
        return;
    }
    const auto count = static_cast<unsigned>(length->getZExtValue());
    if (!count) return;
    auto storage = [&](const llvm::Value *pointer, bool reading)
        -> std::optional<std::pair<ByteStore *, std::uint64_t>> {
        const auto value = get(pointer);
        if (!value || value->getBitWidth() > 64) return {};
        const auto at = value->getZExtValue();
        if (at > UINT64_MAX - (count - 1)) return {};
        if (local_base(pointer)) {
            if (!local_address(pointer, count) || (reading && !local_initialized(at, count)))
                return {};
            return std::pair{&locals_, at};
        }
        if (!in_state(at) || count > layout_.size() - (at - options_.state_base)) return {};
        return std::pair{&memory_, at};
    };
    const auto destination = storage(intrinsic.getRawDest(), false);
    if (!destination) {
        unsupported(intrinsic, "compiler memory intrinsic without a bounded destination");
        return;
    }
    if (const auto *set_inst = llvm::dyn_cast<llvm::MemSetInst>(&intrinsic)) {
        const auto known = bits(set_inst->getValue());
#if TAROO_HAS_BITWRIGHT
        const auto value = expression(set_inst->getValue());
#endif
        for (unsigned i = 0; i < count; ++i) {
            const auto at = destination->second + i;
            destination->first->write_bits(at, known, "compiler memset");
#if TAROO_HAS_BITWRIGHT
            write_expression(*destination->first, at, 1, value);
            if (options_.capture_semantics && destination->first == &memory_)
                out_.semantic_writes.push_back({at, 1, snapshot(value)});
#endif
        }
        return;
    }
    const auto *transfer = llvm::dyn_cast<llvm::MemTransferInst>(&intrinsic);
    const auto source = transfer ? storage(transfer->getRawSource(), true) : std::nullopt;
    if (!source) {
        unsupported(intrinsic, "compiler memory transfer without a bounded initialized source");
        return;
    }
    // Snapshot before any destination write: memmove may overlap.
    // Byte-sized expressions also preserve symbolic wide transfers
    // without exceeding the expression backend's integer width.
    std::vector<llvm::KnownBits> known;
    known.reserve(count);
#if TAROO_HAS_BITWRIGHT
    std::vector<bw::Expr> values;
    values.reserve(count);
#endif
    for (unsigned i = 0; i < count; ++i) {
        known.push_back(source->first->read_bits(source->second + i, 1));
#if TAROO_HAS_BITWRIGHT
        values.push_back(arena().context.wrap(source->first->semantic_value(source->second + i, 1, false).id_));
#endif
    }
    for (unsigned i = 0; i < count; ++i) {
        const auto at = destination->second + i;
        destination->first->write_bits(at, known[i], "compiler memory transfer");
#if TAROO_HAS_BITWRIGHT
        write_expression(*destination->first, at, 1, values[i]);
        if (options_.capture_semantics && destination->first == &memory_)
            out_.semantic_writes.push_back({at, 1, snapshot(values[i])});
#endif
    }
}

// Evaluates scalar LLVM bit-manipulation, min/max, saturation, and no-op
// intrinsics; leaves unrecognized intrinsics unknown and notes side effects.
void Evaluator::visit_intrinsic_call(const llvm::IntrinsicInst &intrinsic) {
    switch (intrinsic.getIntrinsicID()) {
    case llvm::Intrinsic::ctpop: {
        Val v = get(intrinsic.getArgOperand(0));
        set(&intrinsic, v ? Val(llvm::APInt(v->getBitWidth(), v->popcount())) : std::nullopt);
        return;
    }
    case llvm::Intrinsic::bswap: {
        Val v = get(intrinsic.getArgOperand(0));
        set(&intrinsic, v ? Val(v->byteSwap()) : std::nullopt);
        return;
    }
    case llvm::Intrinsic::ctlz:
    case llvm::Intrinsic::cttz: {
        if (!count_zero_defined(&intrinsic)) {
            set(&intrinsic, std::nullopt);
            return;
        }
        Val v = get(intrinsic.getArgOperand(0));
        if (!v) {
            set(&intrinsic, std::nullopt);
            return;
        }
        const unsigned n = intrinsic.getIntrinsicID() == llvm::Intrinsic::ctlz
                               ? v->countLeadingZeros()
                               : v->countTrailingZeros();
        set(&intrinsic, llvm::APInt(v->getBitWidth(), n));
        return;
    }
    case llvm::Intrinsic::fshl:
    case llvm::Intrinsic::fshr: {
        // A rotate: a protector's favourite, so worth the arithmetic.
        Val a = get(intrinsic.getArgOperand(0)), b = get(intrinsic.getArgOperand(1)),
            c = get(intrinsic.getArgOperand(2));
        if (!a || !b || !c) {
            set(&intrinsic, std::nullopt);
            return;
        }
        const unsigned width = a->getBitWidth();
        unsigned by = static_cast<unsigned>(c->urem(llvm::APInt(width, width)).getLimitedValue());
        if (intrinsic.getIntrinsicID() == llvm::Intrinsic::fshr) by = (width - by) % width;
        if (by == 0) {
            set(&intrinsic, intrinsic.getIntrinsicID() == llvm::Intrinsic::fshl ? *a : *b);
            return;
        }
        set(&intrinsic, a->shl(by) | b->lshr(width - by));
        return;
    }
    case llvm::Intrinsic::bitreverse: {
        Val v = get(intrinsic.getArgOperand(0));
        set(&intrinsic, v ? Val(v->reverseBits()) : std::nullopt);
        return;
    }
    case llvm::Intrinsic::abs: {
        Val v = get(intrinsic.getArgOperand(0));
        set(&intrinsic, v ? Val(v->abs()) : std::nullopt);
        return;
    }
    case llvm::Intrinsic::umin:
    case llvm::Intrinsic::umax:
    case llvm::Intrinsic::smin:
    case llvm::Intrinsic::smax: {
        Val a = get(intrinsic.getArgOperand(0)), b = get(intrinsic.getArgOperand(1));
        if (!a || !b) {
            set(&intrinsic, std::nullopt);
            return;
        }
        switch (intrinsic.getIntrinsicID()) {
        case llvm::Intrinsic::umin: set(&intrinsic, a->ult(*b) ? *a : *b); break;
        case llvm::Intrinsic::umax: set(&intrinsic, a->ugt(*b) ? *a : *b); break;
        case llvm::Intrinsic::smin: set(&intrinsic, a->slt(*b) ? *a : *b); break;
        default: set(&intrinsic, a->sgt(*b) ? *a : *b); break;
        }
        return;
    }
    // Saturation is total even when ordinary addition/subtraction
    // would wrap. Preserve the exact expression for symbolic lanes.
    case llvm::Intrinsic::uadd_sat:
    case llvm::Intrinsic::usub_sat: {
        Val a = get(intrinsic.getArgOperand(0)), b = get(intrinsic.getArgOperand(1));
        set(&intrinsic, a && b ? Val(intrinsic.getIntrinsicID() == llvm::Intrinsic::uadd_sat
            ? a->uadd_sat(*b) : a->usub_sat(*b)) : std::nullopt);
        return;
    }
    case llvm::Intrinsic::assume:
    case llvm::Intrinsic::experimental_noalias_scope_decl:
    case llvm::Intrinsic::lifetime_start:
    case llvm::Intrinsic::lifetime_end:
    case llvm::Intrinsic::donothing:
        return;
    default: break;
    }
    // Any other intrinsic the lift emitted: its result is unknown.
    if (options_.capture_semantics && intrinsic.mayHaveSideEffects())
        out_.semantic_gaps.push_back("unmodeled intrinsic effects: " +
                                     intrinsic.getCalledFunction()->getName().str());
    set(&intrinsic, std::nullopt);
}

// Evaluates __taroo_read / __taroo_write wide byte-buffer transfers between
// guest memory and an evaluator-local alloca transport buffer.
void Evaluator::visit_wide_memory_call(const llvm::CallInst &call, const lift::runtime::MemoryAccess &access) {
    const auto count = get(access.length);
    const auto address = resolve_memory_address(access.address);
    if (!count || count->isZero() || count->ugt(64) || !address) {
        unsupported(call, "wide memory access with unresolved address or size");
        return;
    }
    const auto bytes = static_cast<unsigned>(count->getZExtValue());
    const auto buffer = local_address(access.buffer, bytes);
    if (!buffer || address->getLimitedValue() > UINT64_MAX - (bytes - 1)) {
        unsupported(call, "wide memory access without a bounded local buffer");
        return;
    }
    const bool writing = access.is_write();
    const auto at = address->getLimitedValue();
    if (writing && !local_initialized(*buffer, bytes)) {
        unsupported(call, "wide write from an uninitialized local buffer");
        return;
    }
    auto &source = writing ? locals_ : memory_;
    auto &destination = writing ? memory_ : locals_;
    const auto from = writing ? *buffer : at, to = writing ? at : *buffer;
    const auto known = source.read_bits(from, bytes);
#if TAROO_HAS_BITWRIGHT
    const auto value = specialize(arena().context.wrap(source.semantic_value(from, bytes, false).id_));
    if (options_.capture_semantics && writing)
        out_.semantic_writes.push_back({at, bytes, snapshot(value)});
    if (options_.capture_semantics && options_.capture_memory_effects) {
        auto captured = snapshot(value);
        out_.memory_trace_complete &= captured.exact();
        out_.memory_accesses.push_back({writing, at, bytes, captured, pc_of(call), out_.steps, 0, {}});
    }
#endif
    destination.write_bits(to, known, "wide runtime transfer");
#if TAROO_HAS_BITWRIGHT
    write_expression(destination, to, bytes, value);
#endif
    if (in_state(at)) return; // register traffic, as on the scalar path
    if (!writing) {
        out_.reads.emplace_back(at, bytes);
        return;
    }
    // EvalWrite::value holds at most 8 bytes: log a fully concrete
    // transfer as concrete 8-byte chunks, so known data is not taken
    // for the guest's. Anything partly unknown stays one entry.
    std::vector<EvalWrite> chunks;
    for (unsigned offset = 0; offset < bytes; offset += 8) {
        const unsigned chunk = std::min(8u, bytes - offset);
        const auto chunk_value = source.read(from + offset, chunk);
        if (!chunk_value) {
            chunks.clear();
            break;
        }
        chunks.push_back({at + offset, chunk, chunk_value, {}, out_.steps});
    }
    if (chunks.empty()) out_.writes.push_back({at, bytes, std::nullopt, "wide runtime transfer", out_.steps});
    else out_.writes.insert(out_.writes.end(), chunks.begin(), chunks.end());
}

// Evaluates __taroo_read_<N> / __taroo_write_<N> scalar guest-memory accesses,
// falling back to replayed addresses, bounded indexed accesses, and constant
// image table lookups before stopping with EvalStop::Unknown.
void Evaluator::visit_scalar_memory_call(const llvm::CallInst &call, const lift::runtime::MemoryAccess &access) {
    const bool writing = access.is_write();
    const unsigned width = access.scalar_bits;
    const unsigned bytes = width / 8;
    Val address = resolve_memory_address(access.address);
#if TAROO_HAS_BITWRIGHT
    if (!address && replay_memory_address(call, address) && !address) return;
#endif
    if (!address) {
        // A replayed indexed store selects exactly one address before
        // entering the ordinary write path. Reads may also join values;
        // writes must never apply their effect to every alternative.
        const bool handled = access_indexed(call, bytes, writing, address);
        if (handled && (!writing || !address)) return;
#if TAROO_HAS_BITWRIGHT
        if (!handled && !writing && immutable_table_read(call, bytes)) return;
#endif
        if (!handled) {
            out_.stop = EvalStop::Unknown;
            out_.detail = std::format("a guest address the path does not determine, at {}", address_of(call));
            const auto known = bits(access.address);
            if (known.getBitWidth() <= 64)
                out_.detail += std::format(" (known zero {:#x}, one {:#x})",
                                           known.Zero.getZExtValue(), known.One.getZExtValue());
            out_.detail += ": " + explain(access.address);
#if TAROO_HAS_BITWRIGHT
            if (options_.trace_dispatch_dependencies)
                out_.unresolved_address = snapshot(expression(access.address));
#endif
            return;
        }
    }
    const std::uint64_t at = address->getLimitedValue();
    if (writing) {
        if (at > UINT64_MAX - (bytes - 1)) {
            unsupported(call, "guest write range wraps the address space");
            return;
        }
#if TAROO_HAS_BITWRIGHT
        if (options_.capture_semantics)
            out_.semantic_writes.push_back({at, bytes, snapshot(expression(access.value))});
        if (options_.capture_semantics && options_.capture_memory_effects) {
            auto value = snapshot(expression(access.value));
            out_.memory_trace_complete &= value.exact();
            out_.memory_accesses.push_back({true, at, bytes, value, pc_of(call), out_.steps, 0, {}});
        }
#endif
        Val value = get(access.value);
        std::string why;
        if (value) {
            memory_.write(at, bytes, value->getLimitedValue());
        } else {
            why = explain(access.value);
            memory_.write_bits(at, bits(access.value), why);
#if TAROO_HAS_BITWRIGHT
            write_expression(at, bytes, expression(access.value));
#endif
            note_unknown(why);
        }
        if (!in_state(at)) {
            EvalWrite write;
            write.address = at;
            write.bytes = bytes;
            write.order = out_.steps;
            if (value) write.value = value->getLimitedValue();
            else write.symbolic = why;
            out_.writes.push_back(write);
        }
        return;
    }
    if (!in_state(at)) out_.reads.emplace_back(at, bytes);
#if TAROO_HAS_BITWRIGHT
    if (options_.capture_semantics && options_.capture_memory_effects) {
        auto value = snapshot(read_expression(at, bytes));
        out_.memory_trace_complete &= value.exact();
        out_.memory_accesses.push_back({false, at, bytes, value, pc_of(call), out_.steps, 0, {}});
    }
#endif
    auto value = memory_.read(at, bytes);
    set(&call, value ? Val(llvm::APInt(width, *value)) : std::nullopt);
}

// Evaluates non-memory __taroo_* runtime helpers: architectural faults (with
// #DE cause extraction), modelled environment reads (cpuid/xgetbv/rdtsc),
// unmodelled environment reads, and unsupported opaque/runtime helpers.
void Evaluator::visit_runtime_helper_call(const llvm::CallInst &call, const llvm::Function &callee) {
    namespace rt = lift::runtime;
    const llvm::StringRef name = callee.getName();
    const auto op = rt::opaque_op_name(&callee);
    if (rt::is_call_to(&callee, rt::kFault)) {
        out_.stop = EvalStop::Fault;
        out_.detail = name.str();
        if (call.arg_size() == 4)
            if (const auto *name_global = llvm::dyn_cast<llvm::GlobalVariable>(call.getArgOperand(3)->stripPointerCasts());
                name_global && name_global->hasInitializer())
                if (const auto *text = llvm::dyn_cast<llvm::ConstantDataSequential>(name_global->getInitializer());
                    text && text->isCString())
                    out_.fault = text->getAsCString().str();
#if TAROO_HAS_BITWRIGHT
        // The lifted divide tests (divisor == 0) | overflow before its
        // fault block: keep which one held, as an exact predicate.
        if (out_.fault == "#DE" && options_.capture_semantics)
            if (const auto *either = llvm::dyn_cast_or_null<llvm::BinaryOperator>(last_condition_);
                either && either->getOpcode() == llvm::Instruction::Or)
                for (const auto *operand : {either->getOperand(0), either->getOperand(1)})
                    if (const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(operand);
                        cmp && cmp->getPredicate() == llvm::CmpInst::ICMP_EQ)
                        if (const auto *zero = llvm::dyn_cast<llvm::ConstantInt>(cmp->getOperand(1)); zero && zero->isZero()) {
                            out_.fault_divisor_zero = snapshot(expression(cmp));
                            break;
                        }
#endif
#if TAROO_HAS_BITWRIGHT
    } else if (op && op->starts_with("x86.cpuid") && call.arg_size() == 3 &&
               call.getType()->isStructTy() && call.getType()->getStructNumElements() == 4) {
        cpuid(call);
    } else if (op && op->starts_with("x86.xgetbv") && call.arg_size() == 2 &&
               call.getType()->isIntegerTy(64)) {
        xgetbv(call);
    } else if (rt::is_call_to(&callee, rt::kEnvironment) && call.arg_size() == 4 && call.getType()->isIntegerTy(64) &&
               get(call.getArgOperand(1)) == llvm::APInt(32, 3) && get(call.getArgOperand(2)) &&
               get(call.getArgOperand(2))->ult(2)) {
        timestamp(call, get(call.getArgOperand(2))->getZExtValue());
#endif
    } else if (rt::is_call_to(&callee, rt::kEnvironment) ||
               (op && (op->starts_with("x86.cpuid") || op->starts_with("x86.xgetbv")))) {
        // Reads of the machine environment (time stamp, CPU identity,
        // enabled state) without memory effects. Their result is no
        // value recovery may assume: an unknown, so any use stays
        // inexact, while protector junk that discards it is exact.
        if (!call.getType()->isVoidTy()) set(&call, std::nullopt);
        if (options_.capture_semantics) out_.environment_reads.push_back(address_of(call));
    } else if (rt::is_call_to(&callee, rt::kOpaque) || op) {
        unsupported(call, "intrinsic model required: " + name.str());
    } else {
        unsupported(call, "runtime helper model required: " + name.str());
    }
}

Result<void> Evaluator::visit_call(const llvm::CallInst &call) {
    if (const auto *intrinsic = llvm::dyn_cast<llvm::MemIntrinsic>(&call)) {
        visit_mem_intrinsic(*intrinsic);
        return {};
    }
#if TAROO_HAS_BITWRIGHT
    if (llvm::isa<llvm::IntrinsicInst>(call) && floating(call)) return {};
#endif
    const llvm::Function *callee = call.getCalledFunction();
    if (callee == nullptr) {
        unsupported(call, "an indirect call");
        return {};
    }
    if (const auto *intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(&call)) {
        visit_intrinsic_call(*intrinsic);
        return {};
    }
    namespace rt = lift::runtime;
    // Wide runtime accesses use an LLVM alloca as a transport buffer.
    // Its bytes belong to this evaluation, never to the guest snapshot.
    if (auto access = rt::match_memory_access(call); access && access->is_bytes()) {
        visit_wide_memory_call(call, *access);
        return {};
    }
    // The runtime memory interface: the whole reason for a byte store.
    if (auto access = rt::match_scalar_access(call)) {
        visit_scalar_memory_call(call, *access);
        return {};
    }
    // An architectural fault and a missing runtime model are different
    // blockers. Neither permits execution past the call or a fallback
    // environment value to be substituted for the real observation.
    if (rt::is_runtime_call(callee)) {
        visit_runtime_helper_call(call, *callee);
        return {};
    }
    if (options_.capture_semantics) out_.semantic_gaps.push_back("unmodeled call: " + callee->getName().str());
    set(&call, std::nullopt);
    return {};
}

bool Evaluator::access_indexed(const llvm::CallInst &call, unsigned bytes, bool writing, Val &resolved) {
    const auto address = bits(call.getArgOperand(1));
    if (address.getBitWidth() != 64) return false;
    const llvm::APInt unknown = ~(address.Zero | address.One);
    const unsigned count = unknown.popcount();
    std::vector<std::uint64_t> addresses;
#if TAROO_HAS_BITWRIGHT
    const auto raw_index = expression(call.getArgOperand(1));
    // Block semantics needs one predicate for equivalent address formulas,
    // even when MBA noise gives repeated accesses different expression trees.
    auto index = options_.capture_semantics
        ? specialize(arena().simplify(raw_index)) : raw_index;
    if (auto candidates = arena().finite(index, options_.max_read_addresses))
        addresses = std::move(*candidates);
    if (addresses.empty() && options_.normalize_expressions) {
        if (defined_machine_value(call.getArgOperand(1))) {
            index = specialize(normalize(index));
            if (auto candidates = arena().finite(index, options_.max_read_addresses))
                addresses = std::move(*candidates);
        }
    }
    // Normalization can expose equivalent addresses but lose structural
    // finite-set precision (e.g. a zext(i1) rewritten into flag arithmetic).
    // Both sets over-approximate the same value, so retain their intersection.
    if (options_.capture_semantics && index != raw_index)
        if (auto original = arena().finite(raw_index, options_.max_read_addresses)) {
            if (addresses.empty()) addresses = std::move(*original);
            else std::erase_if(addresses, [&](auto value) {
                return !std::ranges::binary_search(*original, value);
            });
        }
#endif
    std::erase_if(addresses, [&](auto value) {
        return (value & address.Zero.getZExtValue()) ||
            (value & address.One.getZExtValue()) != address.One.getZExtValue();
    });
    if (addresses.empty()) {
        if (count >= 32 || (std::uint64_t{1} << count) > options_.max_read_addresses)
            return false;
        addresses.push_back(address.One.getZExtValue());
        for (unsigned bit = 0; bit < 64; ++bit) {
            if (!unknown[bit]) continue;
            const auto size = addresses.size();
            for (std::size_t i = 0; i < size; ++i)
                addresses.push_back(addresses[i] | (std::uint64_t{1} << bit));
        }
    }
#if TAROO_HAS_BITWRIGHT
    filter_branch_candidates(call.getArgOperand(1), raw_index, addresses);
    if (addresses.empty()) {
        out_.stop = EvalStop::Unknown;
        out_.detail = "no indexed address satisfies the recorded path equalities";
        return true;
    }
#endif
    // The joined-read representation describes a value, not simultaneous
    // accesses. There is no corresponding sound unconditional joined store.
    if (writing && addresses.size() > 1 && !options_.fork_indexed_reads) return false;
    if (options_.fork_indexed_reads && addresses.size() > 1) {
        if (out_.indexed_choices_taken >= options_.indexed_choices.size()) {
            out_.stop = EvalStop::DataBranch;
            out_.branch_address = pc_of(call);
            out_.read_choices = addresses;
#if TAROO_HAS_BITWRIGHT
            if (options_.capture_semantics) out_.fork_expression = snapshot(index);
#endif
            out_.detail = std::format("indexed {} at {} has {} candidate addresses",
                                      writing ? "write" : "read", address_of(call), addresses.size());
            return true;
        }
        const unsigned selected = options_.indexed_choices[out_.indexed_choices_taken];
        if (selected >= addresses.size()) {
            out_.stop = EvalStop::Unsupported;
            out_.detail = std::format("indexed-{} choice {} is outside {} candidates",
                                      writing ? "write" : "read", selected, addresses.size());
            return true;
        }
#if TAROO_HAS_BITWRIGHT
        if (options_.capture_semantics)
            out_.guards.push_back(snapshot(index.eq(index.constant(addresses[selected]))));
        record_checked_predicate(call.getArgOperand(1), raw_index, addresses[selected]);
        if (index != raw_index) {
            memory_.symbolic_bindings_.emplace_back(raw_index.raw(), addresses[selected]);
            constrain(raw_index, addresses[selected]);
        }
        memory_.symbolic_bindings_.emplace_back(index.raw(), addresses[selected]);
        constrain(index, addresses[selected]);
#endif
        ++out_.indexed_choices_taken;
        const auto at = addresses[selected];
        if (writing) {
            out_.indexed_writes.push_back({bytes, addresses, selected});
            resolved = llvm::APInt(64, at);
            return true;
        }
        out_.indexed_reads.push_back({bytes, addresses, selected});
        out_.reads.emplace_back(at, bytes);
        set_bits(&call, memory_.read_bits(at, bytes));
#if TAROO_HAS_BITWRIGHT
        expressions_[&call] = read_expression(at, bytes);
        if (options_.capture_semantics && options_.capture_memory_effects) {
            auto value = snapshot(expressions_[&call]);
            out_.memory_trace_complete &= value.exact();
            out_.memory_accesses.push_back({false, at, bytes, value, pc_of(call), out_.steps, 0, {}});
        }
#endif
        return true;
    }
    if (writing) {
        // A proved singleton needs no path choice, just like a concrete
        // address. Finite-set inference is a conservative over-approximation.
        out_.indexed_writes.push_back({bytes, addresses, 0u});
        resolved = llvm::APInt(64, addresses.front());
        return true;
    }
    llvm::KnownBits joined(bytes * 8);
    bool first = true;
#if TAROO_HAS_BITWRIGHT
    bw::Expr selected;
    memory_.symbolic_indices_[index.raw()] = addresses;
#endif
    for (auto at : addresses) {
        const auto candidate = memory_.read_bits(at, bytes);
        joined = first ? candidate : joined.intersectWith(candidate);
#if TAROO_HAS_BITWRIGHT
        auto value = read_expression(at, bytes);
        selected = first ? value : index.eq(index.constant(at)).select(value, selected);
#endif
        first = false;
    }
    out_.indexed_reads.push_back({bytes, std::move(addresses), std::nullopt});
    set_bits(&call, std::move(joined));
#if TAROO_HAS_BITWRIGHT
    expressions_[&call] = selected;
    if (options_.capture_semantics && options_.capture_memory_effects) {
        const auto &actual_addresses = out_.indexed_reads.back().addresses;
        if (actual_addresses.size() == 1) {
            auto value = snapshot(selected);
            out_.memory_trace_complete &= value.exact();
            out_.memory_accesses.push_back({false, actual_addresses.front(), bytes, value, pc_of(call), out_.steps, 0, {}});
        } else {
            // A joined value is sufficient for value recovery but does not
            // identify the one memory operation that actually occurred.
            out_.memory_trace_complete = false;
        }
    }
#endif
    return true;
}

// ── instruction evaluation ──

// Evaluates GEP, alloca, load, and store instructions against the CPU State
// (`memory_`) or compiler-local alloca space (`locals_`). Returns false if
// `inst` is not one of these memory/address instructions.
bool Evaluator::visit_memory_inst(const llvm::Instruction &inst) {
    if (const auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&inst)) {
        Val base = get(gep->getPointerOperand());
        llvm::APInt offset(64, 0);
        llvm::SmallMapVector<llvm::Value *, llvm::APInt, 4> variable;
        if (!base || !llvm::cast<llvm::GEPOperator>(gep)->collectOffset(
                         fn_.getDataLayout(), 64, variable, offset) ||
            !variable.empty()) {
            set(gep, std::nullopt);
            return true;
        }
        set(gep, *base + offset);
        return true;
    }
    if (const auto *alloca = llvm::dyn_cast<llvm::AllocaInst>(&inst)) {
        // Somewhere of its own, below the State, sized by the allocation.
        const auto allocation = alloca->getAllocationSize(fn_.getDataLayout());
        if (!allocation || allocation->isScalable() || allocation->getFixedValue() > max_local_bytes) {
            unsupported(inst, "unbounded compiler-local allocation");
            return true;
        }
        const std::uint64_t size = allocation->getFixedValue();
        next_alloca_ -= size + alloca_gap;
        allocations_[alloca] = size;
        set(alloca, llvm::APInt(64, next_alloca_));
        return true;
    }
    if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
        Val address = get(load->getPointerOperand());
        llvm::Type *type = load->getType();
        if (!address || !type->isIntegerTy() || type->getIntegerBitWidth() > 512) {
            out_.memory_trace_complete = false;
            set(load, std::nullopt);
            return true;
        }
        const unsigned width = type->getIntegerBitWidth();
        const auto bytes = (width + 7) / 8;
        const bool local = local_base(load->getPointerOperand()) != nullptr;
        if (local && (!local_address(load->getPointerOperand(), bytes) ||
                      !local_initialized(address->getLimitedValue(), bytes))) {
            unsupported(inst, "out-of-bounds or uninitialized compiler-local load");
            return true;
        }
        if ((!local && (!in_state(address->getLimitedValue()) ||
            bytes > layout_.size() - (address->getLimitedValue() - options_.state_base))) ||
            load->isAtomic() || load->isVolatile())
            out_.memory_trace_complete = false;
        auto &storage = local ? locals_ : memory_;
        set_bits(load, storage.read_bits(address->getLimitedValue(), bytes).trunc(width));
#if TAROO_HAS_BITWRIGHT
        if (!get(load)) expressions_[load] = specialize(arena().context.wrap(
            storage.semantic_value(address->getLimitedValue(), bytes, false).id_)).trunc(width);
#endif
        return true;
    }
    if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
        Val address = get(store->getPointerOperand());
        if (!address) {
            out_.memory_trace_complete = false;
            if (options_.capture_semantics) out_.semantic_gaps.push_back("store with unknown address");
            return true;
        }
        llvm::Type *type = store->getValueOperand()->getType();
        // The bytes the store overwrites: (N+7)/8 for iN, and the full
        // width of a float, x86_fp80 (10) or vector (e.g. 16 for <2 x i64>),
        // so no byte of a wide non-integer store keeps a stale value.
        const llvm::TypeSize store_size = fn_.getDataLayout().getTypeStoreSize(type);
        if (store_size.isScalable()) {
            unsupported(inst, "scalable store");
            return true;
        }
        const auto bytes = static_cast<unsigned>(store_size.getFixedValue());
        const bool local = local_base(store->getPointerOperand()) != nullptr;
        if (local && (!local_address(store->getPointerOperand(), bytes) ||
                      !type->isIntegerTy() || type->getIntegerBitWidth() > 512)) {
            unsupported(inst, "unsupported compiler-local store");
            return true;
        }
        auto &storage = local ? locals_ : memory_;
        if ((!local && (!in_state(address->getLimitedValue()) ||
            bytes > layout_.size() - (address->getLimitedValue() - options_.state_base))) ||
            store->isAtomic() || store->isVolatile())
            out_.memory_trace_complete = false;
#if TAROO_HAS_BITWRIGHT
        if (options_.capture_semantics && !local)
            out_.semantic_writes.push_back({address->getLimitedValue(), bytes,
                type->isIntegerTy() ? snapshot(expression(store->getValueOperand())) : SemanticExpression{}});
#endif
        Val value = type->isIntegerTy() && type->getIntegerBitWidth() <= 64
                        ? get(store->getValueOperand())
                        : std::nullopt;
        if (value) {
            storage.write(address->getLimitedValue(), bytes, value->getLimitedValue());
        } else {
            std::string why = explain(store->getValueOperand());
            if (type->isIntegerTy())
                storage.write_bits(address->getLimitedValue(), bits(store->getValueOperand()), why);
            else storage.forget(address->getLimitedValue(), bytes, why);
#if TAROO_HAS_BITWRIGHT
            if (type->isIntegerTy())
                write_expression(storage, address->getLimitedValue(), bytes, expression(store->getValueOperand()));
#endif
            note_unknown(why);
        }
        return true;
    }
    return false;
}

// Evaluates SelectInst (keeping unknown conditions symbolic without consuming
// branch replay choices) and ICmpInst. Returns false for other instructions.
bool Evaluator::visit_compare_or_select(const llvm::Instruction &inst) {
    if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(&inst)) {
        Val cond = get(select->getCondition());
        // Keep selects symbolic. A replay choice belongs to a branch
        // that stopped evaluation; an earlier select must not consume it.
        if (!cond) {
            set(select, std::nullopt);
            return true;
        }
        const auto *chosen = cond->isZero() ? select->getFalseValue() : select->getTrueValue();
#if TAROO_HAS_BITWRIGHT
        auto e = expression(chosen);
#endif
        if (select->getType()->isIntegerTy()) set_bits(select, bits(chosen));
        else set(select, get(chosen));
#if TAROO_HAS_BITWRIGHT
        if (e) expressions_[select] = e;
#endif
        return true;
    }
    if (const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(&inst)) {
        Val a = get(cmp->getOperand(0)), b = get(cmp->getOperand(1));
        if (!a || !b) {
            set(cmp, std::nullopt);
            return true;
        }
        bool result = false;
        switch (cmp->getPredicate()) {
        case llvm::CmpInst::ICMP_EQ: result = a->eq(*b); break;
        case llvm::CmpInst::ICMP_NE: result = a->ne(*b); break;
        case llvm::CmpInst::ICMP_UGT: result = a->ugt(*b); break;
        case llvm::CmpInst::ICMP_UGE: result = a->uge(*b); break;
        case llvm::CmpInst::ICMP_ULT: result = a->ult(*b); break;
        case llvm::CmpInst::ICMP_ULE: result = a->ule(*b); break;
        case llvm::CmpInst::ICMP_SGT: result = a->sgt(*b); break;
        case llvm::CmpInst::ICMP_SGE: result = a->sge(*b); break;
        case llvm::CmpInst::ICMP_SLT: result = a->slt(*b); break;
        case llvm::CmpInst::ICMP_SLE: result = a->sle(*b); break;
        default: unsupported(inst, "an icmp predicate"); return true;
        }
        set(cmp, llvm::APInt(1, result));
        return true;
    }
    return false;
}

// Evaluates integer and pointer-to-integer casts (trunc, zext, sext, bitcast).
void Evaluator::visit_cast_op(const llvm::CastInst &cast) {
    Val v = get(cast.getOperand(0));
    llvm::Type *to = cast.getType();
    if (!v || !to->isIntegerTy()) {
        set(&cast, std::nullopt);
        return;
    }
    const unsigned width = to->getIntegerBitWidth();
    switch (cast.getOpcode()) {
    case llvm::Instruction::Trunc: set(&cast, v->trunc(width)); return;
    case llvm::Instruction::ZExt: set(&cast, v->zext(width)); return;
    case llvm::Instruction::SExt: set(&cast, v->sext(width)); return;
    case llvm::Instruction::PtrToInt:
    case llvm::Instruction::IntToPtr:
    case llvm::Instruction::BitCast: set(&cast, v->zextOrTrunc(width)); return;
    default: set(&cast, std::nullopt); return;
    }
}

// Evaluates concrete integer binary operators, totalizing oversized shifts and
// turning machine division-by-zero / signed-overflow / inexact-sdiv into faults.
void Evaluator::visit_binary_op(const llvm::BinaryOperator &binary) {
    Val a = get(binary.getOperand(0)), b = get(binary.getOperand(1));
    if (!a || !b) {
        set(&binary, std::nullopt);
        return;
    }
    const unsigned width = a->getBitWidth();
    switch (binary.getOpcode()) {
    case llvm::Instruction::Add: set(&binary, *a + *b); return;
    case llvm::Instruction::Sub: set(&binary, *a - *b); return;
    case llvm::Instruction::Mul: set(&binary, *a * *b); return;
    case llvm::Instruction::And: set(&binary, *a & *b); return;
    case llvm::Instruction::Or: set(&binary, *a | *b); return;
    case llvm::Instruction::Xor: set(&binary, *a ^ *b); return;
    case llvm::Instruction::Shl:
        set(&binary, b->uge(width) ? llvm::APInt(width, 0) : a->shl(*b));
        return;
    case llvm::Instruction::LShr:
        set(&binary, b->uge(width) ? llvm::APInt(width, 0) : a->lshr(*b));
        return;
    case llvm::Instruction::AShr:
        set(&binary, a->ashr(b->uge(width) ? width - 1 : b->getLimitedValue()));
        return;
    case llvm::Instruction::UDiv:
    case llvm::Instruction::URem:
    case llvm::Instruction::SDiv:
    case llvm::Instruction::SRem: {
        const bool signed_op = binary.getOpcode() == llvm::Instruction::SDiv ||
                               binary.getOpcode() == llvm::Instruction::SRem;
        if (signed_op && !signed_division_operands_defined(&binary)) {
            // Apparent constants from poison-generating instructions
            // are not concrete facts. Keep this result opaque too.
            set(&binary, std::nullopt);
            return;
        }
        if (b->isZero()) {
            // The guest divides by zero: a fault, as on the machine.
            out_.stop = EvalStop::Fault;
            out_.detail = std::format("a division by zero at {}", address_of(binary));
            return;
        }
        if (signed_op && a->isMinSignedValue() && b->isAllOnes()) {
            out_.stop = EvalStop::Fault;
            out_.detail = std::format("a signed division overflow at {}", address_of(binary));
            return;
        }
        if (binary.getOpcode() == llvm::Instruction::SDiv && binary.isExact() &&
            !a->srem(*b).isZero()) {
            out_.stop = EvalStop::Fault;
            out_.detail = std::format("an undefined exact signed division at {}", address_of(binary));
            return;
        }
        switch (binary.getOpcode()) {
        case llvm::Instruction::UDiv: set(&binary, a->udiv(*b)); break;
        case llvm::Instruction::URem: set(&binary, a->urem(*b)); break;
        case llvm::Instruction::SDiv: set(&binary, a->sdiv(*b)); break;
        default: set(&binary, a->srem(*b)); break;
        }
        return;
    }
    default: set(&binary, std::nullopt); return;
    }
}

Result<void> Evaluator::visit(const llvm::Instruction &inst) {
#if TAROO_HAS_BITWRIGHT
    if (const auto *extract = llvm::dyn_cast<llvm::ExtractValueInst>(&inst);
        extract && extract->getNumIndices() == 1 && inst.getType()->isIntegerTy())
        if (auto found = aggregates_.find(extract->getAggregateOperand());
            found != aggregates_.end() && extract->getIndices()[0] < found->second.size()) {
            const auto e = found->second[extract->getIndices()[0]];
            set_bits(&inst, arena().known(e));
            expressions_[&inst] = e;
            return {};
        }
    if (floating(inst)) return {};
#endif
    if (visit_memory_inst(inst)) return {};
    if (const auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(&inst)) {
        // Defined machine values are unchanged by LLVM's freeze. Opaque
        // inputs stay opaque; in particular this does not define poison.
        set(freeze, get(freeze->getOperand(0)));
        return {};
    }
    if (visit_compare_or_select(inst)) return {};
    if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(&inst)) {
        visit_cast_op(*cast);
        return {};
    }
    if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(&inst)) {
        visit_binary_op(*binary);
        return {};
    }
    if (llvm::isa<llvm::UnreachableInst>(&inst)) {
        out_.stop = EvalStop::Fault;
        out_.detail = "unreachable";
        return {};
    }
    // Anything else leaves its result unknown rather than stopping: it
    // may well be dead, and an unknown is a fact the caller can use.
    // Side effects cannot be discarded merely because the result is dead
    // (notably fences and atomic read/modify/write instructions).
    if (inst.mayHaveSideEffects()) {
        out_.memory_trace_complete = false;
        if (options_.capture_semantics)
            out_.semantic_gaps.push_back("unmodeled instruction effects: " + std::string(inst.getOpcodeName()));
    }
    if (!inst.getType()->isVoidTy()) set(&inst, std::nullopt);
    return {};
}


} // namespace taroo::devirt
