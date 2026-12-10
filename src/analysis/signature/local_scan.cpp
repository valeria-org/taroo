// Per-function register dataflow (Scanner) and Phase 1 driver
// (scan_local_facts): detects saved stack slots, tracks register state across
// blocks/calls, and emits LocalFacts for interprocedural resolution.

#include "scanner_internal.hpp"

#include "taroo/lift/function.hpp"
#include "taroo/lift/runtime.hpp"

#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>

#include <algorithm>
#include <cstdio>

namespace taroo::analysis::detail {

namespace rt = lift::runtime;

Scanner::Scanner(const llvm::Function &fn, std::uint64_t entry, const lift::StateLayout &layout,
        std::vector<std::uint32_t> tracked, std::set<std::uint32_t> vector_args,
        std::vector<std::uint32_t> rets, std::uint32_t sp, CallingConv cc,
        std::vector<std::uint64_t> frame_fields, std::function<bool(std::uint64_t)> mapped,
        std::vector<std::uint32_t> callee_saved, std::vector<std::uint32_t> scratch,
        std::vector<std::pair<std::uint32_t, unsigned>> vector_saved)
    : fn_(fn), entry_(entry), layout_(layout), data_layout_(fn.getParent()->getDataLayout()),
      tracked_(std::move(tracked)), vectors_(std::move(vector_args)), rets_(std::move(rets)), sp_(sp),
      cc_(cc), mapped_(std::move(mapped)), frame_fields_(frame_fields.begin(), frame_fields.end()),
      stack_(fn, entry, layout.offset_of(sp), return_address_bytes(cc), std::move(frame_fields)) {
    args_.insert(tracked_.begin(), tracked_.end());
    for (std::uint32_t ret : rets_)
        if (std::ranges::find(tracked_, ret) == tracked_.end()) tracked_.push_back(ret);
    // Also followed, not parameters: callee-saved registers (kept across
    // calls, per the ABI) and scratch registers (for entry reads).
    preserved_.insert(callee_saved.begin(), callee_saved.end());
    for (std::uint32_t reg : callee_saved) tracked_.push_back(reg);
    for (std::uint32_t reg : scratch) tracked_.push_back(reg);
    // Vector callee-saved registers: only their low bits are preserved.
    for (const auto &[reg, bits] : vector_saved) {
        preserved_.insert(reg);
        preserved_bits_[reg] = bits;
        tracked_.push_back(reg);
    }
    // Assign a deterministic RPO sequence number to every instruction so
    // tie-breaking between concurrent integer and FP return writes compares
    // the defining computations (not struct-field flush order).
    std::uint64_t seq = 1;
    llvm::ReversePostOrderTraversal<const llvm::Function *> order(&fn_);
    for (const llvm::BasicBlock *block : order)
        for (const llvm::Instruction &inst : *block) inst_order_[&inst] = seq++;
}

LocalFacts Scanner::run() {
    dataflow();
    LocalFacts out = facts_;
    for (const auto &[reg, loads] : entry_loads_) {
        if (!args_.contains(reg)) continue;
        if (vectors_.contains(reg)) {
            VectorUse use;
            for (const llvm::LoadInst *load : loads) {
                std::set<const llvm::Value *> seen;
                vector_use(load, reg, seen, use);
            }
            for (const auto &[load, copy] : vector_copy_loads_) {
                if (copy.first != reg) continue;
                std::set<const llvm::Value *> seen;
                vector_use(load, copy.second, seen, use);
            }
            if (use.vector) {
                out.direct_inputs.insert(reg);
                out.input_kind[reg] = ParamKind::Vector;
                out.input_bits[reg] = 128;
            } else if (use.scalar_bits != 0) {
                out.direct_inputs.insert(reg);
                out.input_kind[reg] = ParamKind::Float;
                out.input_bits[reg] = use.scalar_bits <= 32 ? 32 : 64;
            }
            continue;
        }
        bool used = false;
        bool narrow = true;
        for (const llvm::LoadInst *load : loads) {
            std::set<const llvm::Value *> seen;
            if (meaningful(load, reg, seen, narrow)) used = true;
        }
        if (used) {
            out.direct_inputs.insert(reg);
            out.input_bits[reg] = narrow ? 32 : 64;
            std::vector<FieldAccess> fields;
            bool pointer = false;
            for (const llvm::LoadInst *load : loads) {
                std::set<const llvm::Value *> seen;
                address_uses(load, 0, seen, fields, pointer);
            }
            if (pointer) out.pointers[reg] = normalize_fields(std::move(fields));
        }
    }
    scan_stack(out);
    // Entry values used: not stored back, saved to the stack, or merged
    // into a partial write (`mov al, 1` keeps the upper bytes).
    for (const auto &[reg, loads] : entry_loads_)
        for (const llvm::LoadInst *load : loads) {
            std::set<const llvm::Value *> seen;
            if (used_beyond_merges(load, reg, seen)) out.entry_reads.insert(reg);
        }
    // Accesses through a copy of a pointer argument are accesses through it.
    for (const auto &[load, copy] : copy_loads_) {
        const auto [source, offset] = copy;
        if (!out.direct_inputs.contains(source)) continue;
        std::vector<FieldAccess> fields;
        bool pointer = false;
        std::set<const llvm::Value *> seen;
        address_uses(load, offset, seen, fields, pointer);
        if (!pointer) continue;
        std::vector<FieldAccess> &mine = out.pointers[source];
        mine.insert(mine.end(), fields.begin(), fields.end());
        mine = normalize_fields(std::move(mine));
        out.input_bits[source] = 64;
    }
    for (const auto &[load, callee] : result_loads_) {
        bool narrow = true;
        std::set<const llvm::Value *> seen;
        if (!meaningful(load, rets_[0], seen, narrow)) continue;
        out.result_used.insert(callee);
        if (auto prior = prior_result_loads_.find(load); prior != prior_result_loads_.end())
            out.result_used_through[callee].insert(prior->second);
        std::vector<FieldAccess> fields;
        bool pointer = false;
        std::set<const llvm::Value *> seen2;
        address_uses(load, 0, seen2, fields, pointer);
        if (pointer) out.result_pointer.insert(callee);
    }
    if (rets_.size() > 1) {
        for (const auto &[load, callee] : fp_result_loads_) {
            VectorUse use;
            std::set<const llvm::Value *> seen;
            vector_use(load, rets_[1], seen, use);
            if (!use.vector && use.scalar_bits == 0) continue;
            out.fp_result_used.insert(callee);
            if (auto prior = prior_result_loads_.find(load); prior != prior_result_loads_.end())
                out.fp_result_used_through[callee].insert(prior->second);
        }
    }
    return out;
}


// Stack slots holding:
//  - a callee-saved register's entry value (`push rbx`, `mov [rsp+8], rbx`),
//  - the integer return register's entry value saved solely for stack
//    alignment (`push rax; ...; pop rax`, never overwritten or address-taken),
//  - an integer argument register spilled once at -O0 and never overwritten.
void Scanner::find_saved_slots() {
    saved_.clear();
    saved_ret_slots_.clear();
    spilled_arg_slots_.clear();
    struct ConstWrite {
        std::int64_t offset = 0;
        std::int64_t bytes = 0;
        const llvm::Value *value = nullptr;
    };
    std::vector<ConstWrite> const_writes;
    std::set<std::int64_t> escaped_sp;
    bool has_unknown_write = false;
    const std::uint64_t sp_offset = layout_.offset_of(sp_);

    for (const llvm::BasicBlock &block : fn_)
        for (const llvm::Instruction &inst : block) {
            if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
                std::int64_t off = 0;
                const llvm::Value *base =
                    llvm::GetPointerBaseWithConstantOffset(store->getPointerOperand(), off, data_layout_);
                if (base == fn_.getArg(0) && off >= 0 && static_cast<std::uint64_t>(off) != sp_offset &&
                    !frame_fields_.contains(static_cast<std::uint64_t>(off))) {
                    if (SpValue v = stack_.offset(store->getValueOperand()); v.is_const()) escaped_sp.insert(v.value);
                }
                continue;
            }
            auto access = guest_access(inst);
            if (!access) access = buffer_access(inst);
            if (!access || !access->write) continue;
            if (access->value != nullptr) {
                if (SpValue v = stack_.offset(access->value); v.is_const()) escaped_sp.insert(v.value);
            }
            SpValue at = stack_.offset(access->address);
            if (!at.is_const()) {
                has_unknown_write = true;
                continue;
            }
            const_writes.push_back({at.value, static_cast<std::int64_t>((access->bits + 7) / 8), access->value});
            if (access->value == nullptr) continue;
            auto record_preserved = [&](std::int64_t slot_off, const llvm::Value *val, unsigned val_bits) {
                if (val == nullptr) return;
                for (std::uint32_t reg : preserved_) {
                    auto bits = preserved_bits_.find(reg);
                    bool saved = bits == preserved_bits_.end()
                                     ? is_entry_value(val, reg)
                                     : val_bits >= bits->second && low_is_entry(val, reg, bits->second);
                    if (saved) saved_[slot_off] = reg;
                }
            };
            record_preserved(at.value, access->value, access->bits);
            // AArch64 `stp r1, r2, [sp, #off]` lifts as a 128-bit byte write
            // of `or(zext(r1), shl(zext(r2), 64))`: track both 64-bit halves.
            if (access->bits == 128) {
                if (auto halves = pair_halves(access->value)) {
                    record_preserved(at.value, halves->first, 64);
                    record_preserved(wrapping_add(at.value, 8), halves->second, 64);
                }
            }
        }

    auto overlaps = [](std::int64_t a_off, std::int64_t a_len, std::int64_t b_off, std::int64_t b_len) {
        return a_off < b_off + b_len && b_off < a_off + a_len;
    };

    // Sound alignment-save recognition for non-argument integer return reg
    // (x86-64 `push rax; ...; pop rax`): the slot must receive entry rax,
    // have no non-entry overlapping writes, no unknown-offset writes, and
    // no escaped stack pointer that could alias it.
    if (!args_.contains(rets_[0]) && !has_unknown_write) {
        std::set<std::int64_t> candidates;
        for (const ConstWrite &w : const_writes)
            if (w.bytes == 8 && w.value != nullptr && is_entry_value(w.value, rets_[0]))
                candidates.insert(w.offset);
        for (std::int64_t off : candidates) {
            bool tainted = false;
            for (const ConstWrite &w : const_writes) {
                if (!overlaps(off, 8, w.offset, w.bytes)) continue;
                if (w.offset != off || w.bytes != 8 || w.value == nullptr || !is_entry_value(w.value, rets_[0])) {
                    tainted = true;
                    break;
                }
            }
            if (tainted) continue;
            for (std::int64_t esc : escaped_sp)
                if (esc <= off + 7) {
                    tainted = true;
                    break;
                }
            if (!tainted) saved_ret_slots_.insert(off);
        }
    }

    // Pure -O0 spill slots for integer argument registers: every overlapping
    // constant write stores the same argument's entry value, and the slot's
    // own address does not escape.
    std::map<std::int64_t, std::uint32_t> arg_candidates;
    for (const ConstWrite &w : const_writes) {
        if (w.bytes != 8 || w.value == nullptr) continue;
        for (std::uint32_t reg : args_)
            if (!vectors_.contains(reg) && is_entry_value(w.value, reg)) {
                arg_candidates.try_emplace(w.offset, reg);
                break;
            }
    }
    for (const auto &[off, reg] : arg_candidates) {
        if (escaped_sp.contains(off)) continue;
        bool pure = true;
        for (const ConstWrite &w : const_writes) {
            if (!overlaps(off, 8, w.offset, w.bytes)) continue;
            if (w.offset != off || w.bytes != 8 || w.value == nullptr || !is_entry_value(w.value, reg)) {
                pure = false;
                break;
            }
        }
        if (pure) spilled_arg_slots_[off] = reg;
    }
}

// A byte-buffer guest access (`__taroo_read` / `__taroo_write` of n bytes
// through a local buffer, as 16-byte vector spills are lifted), with the
// value written: what was stored to the buffer before the call.
std::optional<Scanner::GuestAccess> Scanner::buffer_access(const llvm::Instruction &inst) const {
    auto access = rt::match_memory_access(inst);
    if (!access || !access->is_bytes() || !access->bytes) return std::nullopt;
    GuestAccess a;
    a.write = access->is_write();
    a.bits = static_cast<unsigned>(*access->bytes * 8);
    a.address = access->address;
    if (a.write) {
        for (const llvm::Instruction *i = inst.getPrevNode(); i != nullptr; i = i->getPrevNode())
            if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(i);
                store != nullptr && store->getPointerOperand() == access->buffer) {
                a.value = store->getValueOperand();
                break;
            }
    }
    return a;
}

// Decomposes a 128-bit pair value (`or(zext(lo), shl(zext(hi), 64))` or
// InstCombined `or(and(trunc(v0), u64_max), shl(trunc(v1), 64))`, emitted
// by AArch64 `stp`) into its low and high 64-bit halves.
std::optional<std::pair<const llvm::Value *, const llvm::Value *>> Scanner::pair_halves(const llvm::Value *v) {
    if (v == nullptr || !v->getType()->isIntegerTy(128)) return std::nullopt;
    auto match_lo = [](const llvm::Value *x) -> const llvm::Value * {
        if (const auto *z = llvm::dyn_cast<llvm::ZExtInst>(x); z && z->getSrcTy()->isIntegerTy(64))
            return z->getOperand(0);
        if (const auto *a = llvm::dyn_cast<llvm::BinaryOperator>(x);
            a && a->getOpcode() == llvm::Instruction::And) {
            if (const auto *mask = llvm::dyn_cast<llvm::ConstantInt>(a->getOperand(1));
                mask && mask->getValue() == llvm::APInt(128, ~std::uint64_t{0}))
                return a->getOperand(0);
        }
        return nullptr;
    };
    auto match_hi = [](const llvm::Value *x) -> const llvm::Value * {
        const auto *shl = llvm::dyn_cast<llvm::BinaryOperator>(x);
        if (shl == nullptr || shl->getOpcode() != llvm::Instruction::Shl) return nullptr;
        const auto *amt = llvm::dyn_cast<llvm::ConstantInt>(shl->getOperand(1));
        if (amt == nullptr || !amt->equalsInt(64)) return nullptr;
        const llvm::Value *src = shl->getOperand(0);
        if (const auto *z = llvm::dyn_cast<llvm::ZExtInst>(src); z && z->getSrcTy()->isIntegerTy(64))
            return z->getOperand(0);
        return src;
    };
    if (const auto *or_op = llvm::dyn_cast<llvm::BinaryOperator>(v);
        or_op && or_op->getOpcode() == llvm::Instruction::Or) {
        const llvm::Value *a = or_op->getOperand(0), *b = or_op->getOperand(1);
        const llvm::Value *lo = match_lo(a), *hi = match_hi(b);
        if (lo || hi) return std::pair{lo, hi};
        lo = match_lo(b);
        hi = match_hi(a);
        if (lo || hi) return std::pair{lo, hi};
    }
    if (const llvm::Value *lo = match_lo(v)) return std::pair{lo, static_cast<const llvm::Value *>(nullptr)};
    if (const llvm::Value *hi = match_hi(v)) return std::pair{static_cast<const llvm::Value *>(nullptr), hi};
    return std::nullopt;
}

// If `v` reads a stack slot via a byte-buffer `__taroo_read` (either the
// whole load, or a 64-bit half extracted by AArch64 `ldp` via `trunc`,
// `and(_, u64_max)`, `lshr(_, 64)`, or `trunc(lshr(_, 64))`), returns
// `{entry_sp_offset, read_bits}`.
std::optional<std::pair<std::int64_t, unsigned>> Scanner::buffer_read_slot(const llvm::Value *v) const {
    std::int64_t delta = 0;
    unsigned slice_bits = 0;
    const llvm::Value *cur = v;
    if (const auto *trunc = llvm::dyn_cast<llvm::TruncInst>(cur); trunc && trunc->getType()->isIntegerTy(64)) {
        slice_bits = 64;
        cur = trunc->getOperand(0);
    }
    if (const auto *lshr = llvm::dyn_cast<llvm::BinaryOperator>(cur);
        lshr && lshr->getOpcode() == llvm::Instruction::LShr) {
        const auto *amt = llvm::dyn_cast<llvm::ConstantInt>(lshr->getOperand(1));
        if (amt == nullptr || !amt->equalsInt(64)) return std::nullopt;
        delta = 8;
        slice_bits = 64;
        cur = lshr->getOperand(0);
    } else if (const auto *and_op = llvm::dyn_cast<llvm::BinaryOperator>(cur);
               and_op && and_op->getOpcode() == llvm::Instruction::And) {
        const auto *mask = llvm::dyn_cast<llvm::ConstantInt>(and_op->getOperand(1));
        if (mask == nullptr || mask->getValue() != llvm::APInt(128, ~std::uint64_t{0})) return std::nullopt;
        slice_bits = 64;
        cur = and_op->getOperand(0);
    }
    const auto *load = llvm::dyn_cast<llvm::LoadInst>(cur);
    if (load == nullptr) return std::nullopt;
    if (delta != 0 && !load->getType()->isIntegerTy(128)) return std::nullopt;
    const llvm::Value *buffer = load->getPointerOperand();
    for (const llvm::Instruction *i = load->getPrevNode(); i != nullptr; i = i->getPrevNode()) {
        auto access = buffer_access(*i);
        if (!access || llvm::cast<llvm::CallInst>(i)->getArgOperand(2) != buffer) continue;
        if (access->write) return std::nullopt;
        unsigned bits = slice_bits != 0 ? slice_bits : access->bits;
        if (delta != 0 && access->bits < 128) return std::nullopt;
        SpValue at = stack_.offset(access->address);
        if (!at.is_const()) return std::nullopt;
        return std::pair{wrapping_add(at.value, delta), bits};
    }
    return std::nullopt;
}

// Whether the low `bits` of `v` hold vector register `reg`'s entry value:
// the entry value, a merge that replaces only higher bits
// (`(x & HIGH) | zext(lo)`), a truncation or extension of such a value, a
// reload from the slot the low part was saved to, or a phi / select of
// those.
bool Scanner::low_is_entry(const llvm::Value *v, std::uint32_t reg, unsigned bits, int depth) const {
    if (depth > kMaxLowBitsDepth) return false;
    if (is_entry_value(v, reg) || is_restore(v, reg)) return true;
    if (auto slot = buffer_read_slot(v); slot && slot->second >= bits) {
        auto found = saved_.find(slot->first);
        if (found != saved_.end() && found->second == reg) return true;
    }
    const auto *type = llvm::dyn_cast<llvm::IntegerType>(v->getType());
    if (type == nullptr || type->getBitWidth() < bits) return false;
    auto low = [&](const llvm::Value *in) { return low_is_entry(in, reg, bits, depth + 1); };
    if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        for (const llvm::Value *in : phi->incoming_values())
            if (in != phi && !low(in)) return false;
        return true;
    }
    if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(v))
        return low(select->getTrueValue()) && low(select->getFalseValue());
    if (llvm::isa<llvm::TruncInst>(v) || llvm::isa<llvm::ZExtInst>(v) || llvm::isa<llvm::SExtInst>(v) ||
        llvm::isa<llvm::BitCastInst>(v))
        return low(llvm::cast<llvm::Instruction>(v)->getOperand(0));
    if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
        auto low_zero = [&](const llvm::Value *in) {
            return llvm::computeKnownBits(in, data_layout_).Zero.countr_one() >= bits;
        };
        auto low_ones = [&](const llvm::Value *in) {
            return llvm::computeKnownBits(in, data_layout_).One.countr_one() >= bits;
        };
        const llvm::Value *a = binary->getOperand(0), *b = binary->getOperand(1);
        switch (binary->getOpcode()) {
        case llvm::Instruction::Or:
        case llvm::Instruction::Xor:
            if (low_zero(a)) return low(b);
            if (low_zero(b)) return low(a);
            return false;
        case llvm::Instruction::And:
            if (low_ones(a)) return low(b);
            if (low_ones(b)) return low(a);
            return false;
        default: return false;
        }
    }
    return false;
}

// A reload of `reg` from the slot its entry value was saved to, or a
// merge (phi / select, as merged return paths leave) of such reloads
// and the entry value itself.
bool Scanner::is_restore(const llvm::Value *v, std::uint32_t reg, int depth) const {
    if (!preserved_.contains(reg) || depth > kMaxValueDepth) return false;
    auto preserved = [&](const llvm::Value *in) {
        return is_entry_value(in, reg) || is_restore(in, reg, depth + 1);
    };
    if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        for (const llvm::Value *in : phi->incoming_values())
            if (in != phi && !preserved(in)) return false;
        return true;
    }
    if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(v))
        return preserved(select->getTrueValue()) && preserved(select->getFalseValue());
    if (auto slot = buffer_read_slot(v)) {
        auto found = saved_.find(slot->first);
        if (found != saved_.end() && found->second == reg) return true;
    }
    const auto *inst = llvm::dyn_cast<llvm::Instruction>(v);
    auto access = inst ? guest_access(*inst) : std::nullopt;
    if (!access || access->write) return false;
    SpValue at = stack_.offset(access->address);
    auto slot = at.is_const() ? saved_.find(at.value) : saved_.end();
    return slot != saved_.end() && slot->second == reg;
}

// A reload of the integer return register from a slot proven to hold its
// untouched entry value (`push rax; ...; pop rax` stack alignment).
bool Scanner::is_ret_restore(const llvm::Value *v, int depth) const {
    if (saved_ret_slots_.empty() || depth > kMaxValueDepth) return false;
    auto restored = [&](const llvm::Value *in) {
        return is_entry_value(in, rets_[0]) || is_ret_restore(in, depth + 1);
    };
    if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        for (const llvm::Value *in : phi->incoming_values())
            if (in != phi && !restored(in)) return false;
        return true;
    }
    if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(v))
        return restored(select->getTrueValue()) && restored(select->getFalseValue());
    const auto *inst = llvm::dyn_cast<llvm::Instruction>(v);
    auto access = inst ? guest_access(*inst) : std::nullopt;
    if (!access || access->write || access->bits != 64) return false;
    SpValue at = stack_.offset(access->address);
    return at.is_const() && saved_ret_slots_.contains(at.value);
}

// Whether `store` writes only to an untracked State field (CPU flags such
// as ZF/SF/OF/CF/PF/NZCV), never a tracked GPR/vector register or SP.
bool Scanner::is_state_flag_store(const llvm::StoreInst &store) const {
    std::int64_t offset = 0;
    const llvm::Value *base =
        llvm::GetPointerBaseWithConstantOffset(store.getPointerOperand(), offset, data_layout_);
    if (base != fn_.getArg(0) || offset < 0) return false;
    if (static_cast<std::uint64_t>(offset) == layout_.offset_of(sp_)) return false;
    return !field_of(store.getPointerOperand()).has_value();
}

// Whether every user of `v` leads only to stores into `ret_reg` (including
// flushes on other exit/fault blocks) or untracked CPU flag stores (no
// internal arithmetic, branch, call, memory, or other-reg consumer).
bool Scanner::only_feeds_return_or_flags(const llvm::Value *v, std::uint32_t ret_reg,
                                        std::set<const llvm::Value *> &seen, int depth) const {
    constexpr int kMaxReturnUseDepth = 24;
    if (depth > kMaxReturnUseDepth || seen.size() > kMaxMergeValues) return false;
    if (!seen.insert(v).second) return true;
    for (const llvm::User *user : v->users()) {
        if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(user)) {
            if (store->getValueOperand() == v &&
                (field_of(store->getPointerOperand()) == ret_reg || is_state_flag_store(*store)))
                continue;
            return false;
        }
        if (llvm::isa<llvm::CastInst>(user) || llvm::isa<llvm::BinaryOperator>(user) ||
            llvm::isa<llvm::CmpInst>(user) || llvm::isa<llvm::SelectInst>(user) ||
            llvm::isa<llvm::PHINode>(user) || llvm::isa<llvm::FreezeInst>(user) ||
            llvm::isa<llvm::ExtractValueInst>(user)) {
            if (!only_feeds_return_or_flags(user, ret_reg, seen, depth + 1)) return false;
            continue;
        }
        if (const auto *intr = llvm::dyn_cast<llvm::IntrinsicInst>(user); intr && intr->doesNotAccessMemory()) {
            if (!only_feeds_return_or_flags(user, ret_reg, seen, depth + 1)) return false;
            continue;
        }
        return false;
    }
    return true;
}

// Unwraps return-value packaging (`zext`/`sext`/`trunc`/`bitcast` and
// partial-register / vector-lane merges `(old & HIGH) | lo`) to find the
// underlying value computed for a return register.
const llvm::Value *Scanner::unwrap_return_packaging(const llvm::Value *v) {
    if (llvm::isa<llvm::ZExtInst>(v) || llvm::isa<llvm::SExtInst>(v) || llvm::isa<llvm::TruncInst>(v) ||
        llvm::isa<llvm::BitCastInst>(v))
        return llvm::cast<llvm::CastInst>(v)->getOperand(0);
    if (const auto *or_op = llvm::dyn_cast<llvm::BinaryOperator>(v);
        or_op && or_op->getOpcode() == llvm::Instruction::Or) {
        auto is_high_keep = [](const llvm::Value *x) {
            const auto *and_op = llvm::dyn_cast<llvm::BinaryOperator>(x);
            if (and_op == nullptr || and_op->getOpcode() != llvm::Instruction::And) return false;
            const auto *mask = llvm::dyn_cast<llvm::ConstantInt>(and_op->getOperand(1));
            return mask != nullptr && clears_low_byte(*mask);
        };
        if (is_high_keep(or_op->getOperand(0))) return or_op->getOperand(1);
        if (is_high_keep(or_op->getOperand(1))) return or_op->getOperand(0);
    }
    return nullptr;
}

// Classifies a store to return register `ret_reg`:
//  - `return_only`: true when the value (and every packaging layer down to
//    its core computation) is never consumed internally.
//  - `order`: RPO instruction sequence number of the core defining
//    instruction (0 for constants/arguments), avoiding State flush order.
std::pair<bool, std::uint64_t> Scanner::classify_return_store(const llvm::StoreInst &store, std::uint32_t ret_reg) const {
    const llvm::Value *v = store.getValueOperand();
    bool return_only = true;
    for (int depth = 0; depth < kMaxValueDepth; ++depth) {
        if (llvm::isa<llvm::Constant>(v) || llvm::isa<llvm::Argument>(v)) return {return_only, 0};
        if (return_only) {
            std::set<const llvm::Value *> seen;
            if (!only_feeds_return_or_flags(v, ret_reg, seen, 0)) return_only = false;
        }
        const llvm::Value *next = unwrap_return_packaging(v);
        if (next == nullptr) break;
        v = next;
    }
    std::uint64_t order = 0;
    if (const auto *inst = llvm::dyn_cast<llvm::Instruction>(v))
        if (auto it = inst_order_.find(inst); it != inst_order_.end()) order = it->second;
    return {return_only, order};
}

// A call to guest code (see StackPointerAnalysis::is_guest_call), with
// the callee's name in `callee`: empty for an indirect call.
bool Scanner::is_guest_call(const llvm::CallInst &call, std::string &callee) {
    if (!StackPointerAnalysis::is_guest_call(call)) return false;
    if (rt::is_call_to(call.getCalledFunction(), rt::kCallIndirect))
        callee.clear();
    else
        callee = call.getCalledFunction()->getName().str();
    return true;
}

std::uint16_t Scanner::value_bits(const llvm::Value *v, int depth) const {
    if (depth > kMaxValueDepth) return 64;
    if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        std::uint16_t bits = 0;
        for (const llvm::Value *in : phi->incoming_values())
            if (in != phi) bits = std::max(bits, value_bits(in, depth + 1));
        return bits == 0 ? 64 : bits;
    }
    if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(v))
        return std::max(value_bits(select->getTrueValue(), depth + 1),
                        value_bits(select->getFalseValue(), depth + 1));
    if (const auto *zext = llvm::dyn_cast<llvm::ZExtInst>(v))
        return zext->getSrcTy()->getIntegerBitWidth() <= 32 ? 32 : 64;
    if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(v);
        binary && binary->getOpcode() == llvm::Instruction::And)
        if (const auto *mask = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1)))
            return mask->getValue().getActiveBits() <= 32 ? 32 : 64;
    if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(v)) return c->getValue().getActiveBits() <= 32 ? 32 : 64;
    return 64;
}

void Scanner::return_point(const Regs &regs) {
    for (std::uint32_t reg : preserved_)
        if (regs.at(reg).kind != RegState::Clean) {
            facts_.clobbered.insert(reg);
            if (debug_abi())
                std::fprintf(stderr, "%s: reg %u kind %d at return\n", fn_.getName().str().c_str(), reg,
                             static_cast<int>(regs.at(reg).kind));
        }
    for (std::uint32_t ret : rets_) {
        const RegState &state = regs.at(ret);
        if (state.kind == RegState::CallResult) {
            facts_.returns_from[ret].insert(state.callee);
            PriorState prior{state.prior, state.prior_callee, state.prior_bits};
            auto [it, inserted] = facts_.returned_prior[ret].try_emplace(state.callee, prior);
            if (!inserted && it->second != prior) it->second = {RegState::Dirty, {}, 0};
        }
        if (state.kind == RegState::Dirty || state.kind == RegState::Set) facts_.writes_return[ret] = true;
        if (state.kind == RegState::Set) {
            facts_.sets_return[ret] = true;
            auto [it, inserted] = facts_.return_only.try_emplace(ret, state.return_only);
            if (!inserted) it->second = it->second && state.return_only;
            auto [pit, pinserted] = facts_.return_epilogue_pop.try_emplace(ret, state.epilogue_pop);
            if (!pinserted) pit->second = pit->second && state.epilogue_pop;
            std::uint64_t &ord = facts_.return_order[ret];
            ord = std::max(ord, state.store_order);
            if (state.bits != 0) {
                std::uint16_t &widest = facts_.return_bits.try_emplace(ret, 0).first->second;
                widest = std::max(widest, state.bits);
            }
        }
        if (state.may_hold_entry()) facts_.returns_entry.insert(ret);
        facts_.maybe_returns_from[ret].merge(state.may_results());
    }
}

void Scanner::dataflow() {
    llvm::ReversePostOrderTraversal<const llvm::Function *> order(&fn_);
    // Twice from scratch: the first pass collects the entry loads (and
    // so the slots callee-saved registers are saved to); the second
    // classifies every store with them known, before any state went
    // Dirty on a restore not yet recognised (the lattice only descends).
    for (int pass = 0; pass < 2; ++pass)
        fixpoint(order);
    // A callee-saved register "unchanged since entry" is a greatest
    // fixpoint: in a loop that flushes it around a call and reloads it,
    // the reload holds the entry value only if the store before the call
    // did — which the reload itself feeds (a phi). So, as SCCP does, each
    // other load of such a field starts out assumed to see the entry
    // value and flips (once, for good) when the dataflow reaches it with
    // the register changed; a straight chain of flush / call / reload
    // settles in one round. The save slots stay as proven (a slot is not
    // a save slot because an assumed load was written to it: a callee may
    // write it through a pointer the scanner does not see). Not settled
    // within the bound: the proven result stands.
    const auto proven = entry_loads_;
    for (const llvm::BasicBlock &block : fn_)
        for (const llvm::Instruction &inst : block)
            if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst))
                if (auto reg = field_of(load->getPointerOperand());
                    reg && preserved_.contains(*reg) &&
                    !(proven.contains(*reg) && proven.at(*reg).contains(load)))
                    assumed_.emplace(load, true);
    if (assumed_.empty()) return;
    freeze_slots_ = true;
    bool settled = fixpoint(order);
    freeze_slots_ = false;
    if (settled) {
        for (const auto &[load, holds] : assumed_)
            if (holds) entry_loads_[*field_of(load->getPointerOperand())].insert(load);
        assumed_.clear();
        return;
    }
    assumed_.clear();
    entry_loads_ = proven;
    fixpoint(order);
}

// Whether the dataflow settled within the bound.
bool Scanner::fixpoint(llvm::ReversePostOrderTraversal<const llvm::Function *> &order) {
    std::map<const llvm::BasicBlock *, Regs> in;
    Regs start;
    for (std::uint32_t reg : tracked_) start[reg] = {};
    in[&fn_.getEntryBlock()] = start;
    // Loops converge within the bound.
    for (int round = 0; round < kMaxDataflowRounds; ++round) {
        bool changed = false;
        facts_ = {};
        copy_loads_.clear();
        vector_copy_loads_.clear();
        if (!freeze_slots_) find_saved_slots();
        for (const llvm::BasicBlock *block : order) {
            auto found = in.find(block);
            if (found == in.end()) continue;
            Regs cur = found->second;
            for (const llvm::Instruction &inst : *block) {
                if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
                    changed |= transfer_load(*load, cur);
                } else if (const auto *set = llvm::dyn_cast<llvm::MemSetInst>(&inst)) {
                    transfer_memset(*set, cur);
                } else if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
                    transfer_store(*store, cur);
                } else if (const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
                    std::string callee;
                    if (is_guest_call(*call, callee)) {
                        transfer_guest_call(*call, callee, cur);
                    } else if (auto owner = rt::return_site_function(*call); owner && *owner == entry_) {
                        return_point(cur);
                    }
                } else if (const auto *ret = llvm::dyn_cast<llvm::ReturnInst>(&inst)) {
                    // A guest call right before `ret` is a tail call: the
                    // function returns whatever the callee returns.
                    std::string callee;
                    const auto *prev = llvm::dyn_cast_or_null<llvm::CallInst>(ret->getPrevNode());
                    // A named tail call (a real return of whatever the
                    // callee returns). A bare call_indirect before a ret
                    // with no return-site marker is a resolved table's
                    // safety-net dispatch, not a return of this function.
                    if (prev != nullptr && is_guest_call(*prev, callee) && !callee.empty()) return_point(cur);
                }
            }
            for (const llvm::BasicBlock *succ : llvm::successors(block)) {
                auto [it, inserted] = in.try_emplace(succ, cur);
                if (inserted) {
                    changed = true;
                    continue;
                }
                for (auto &[reg, state] : it->second) {
                    RegState next = state.meet(cur[reg]);
                    if (!(next == state)) {
                        state = next;
                        changed = true;
                    }
                }
            }
        }
        if (!changed && round > 0) return true;
    }
    return false;
}

// A load of a tracked register: an entry load while the register is
// Clean, a call's result, or a copy of an argument. Whether the
// classification changed (an entry load found, an assumed load flipped).
bool Scanner::transfer_load(const llvm::LoadInst &load, Regs &cur) {
    bool changed = false;
    auto reg = field_of(load.getPointerOperand());
    if (auto it = assumed_.find(&load); it != assumed_.end()) {
        // An assumed load (see dataflow): flips once.
        if (it->second && cur[*reg].kind != RegState::Clean) {
            it->second = false;
            changed = true;
        }
    } else if (reg && cur[*reg].kind == RegState::Clean) {
        changed |= entry_loads_[*reg].insert(&load).second;
    }
    if (reg && cur[*reg].kind == RegState::CallResult) {
        if (*reg == rets_[0])
            result_loads_[&load] = cur[*reg].callee;
        else if (rets_.size() > 1 && *reg == rets_[1])
            fp_result_loads_[&load] = cur[*reg].callee;
        if (cur[*reg].prior == RegState::CallResult && !cur[*reg].prior_callee.empty())
            prior_result_loads_[&load] = cur[*reg].prior_callee;
        else
            prior_result_loads_.erase(&load);
    }
    if (reg && cur[*reg].kind == RegState::Set && cur[*reg].result_copy) {
        const llvm::LoadInst *source = cur[*reg].result_copy;
        if (auto it = fp_result_loads_.find(source); it != fp_result_loads_.end()) {
            fp_result_loads_[&load] = it->second;
            if (auto prior = prior_result_loads_.find(source); prior != prior_result_loads_.end())
                prior_result_loads_[&load] = prior->second;
        }
    }
    if (reg && cur[*reg].kind == RegState::Set && cur[*reg].copy_of) copy_loads_[&load] = *cur[*reg].copy_of;
    if (reg && cur[*reg].kind == RegState::Set && cur[*reg].vector_copy_of)
        vector_copy_loads_[&load] = {*cur[*reg].vector_copy_of, *reg};
    return changed;
}

// Merged register writes (`xor r13d, r13d; xor r14d, r14d`): a register
// the fill covers whole holds the fill value (an argument set before a
// call), any other is clobbered.
void Scanner::transfer_memset(const llvm::MemSetInst &set, Regs &cur) const {
    const auto *length = llvm::dyn_cast<llvm::ConstantInt>(set.getLength());
    if (length == nullptr) return;
    std::int64_t offset = 0;
    llvm::GetPointerBaseWithConstantOffset(set.getDest(), offset, data_layout_);
    const std::uint64_t end = static_cast<std::uint64_t>(offset) + length->getZExtValue();
    const auto *fill = llvm::dyn_cast<llvm::ConstantInt>(set.getValue());
    for (std::uint32_t reg : fields_covered(set.getDest(), length->getZExtValue(), false)) {
        const std::uint64_t bytes = data_layout_.getTypeStoreSize(layout_.field_type(reg));
        if (fill == nullptr || !fill->isZero() || layout_.offset_of(reg) + bytes > end || vectors_.contains(reg)) {
            cur[reg] = RegState::of(RegState::Dirty);
            continue;
        }
        RegState zero = RegState::of(RegState::Set);
        zero.bits = 64;
        zero.constant = 0;
        cur[reg] = zero;
    }
}

// A store to a tracked register: unchanged (its entry value written
// back or restored), or Set to what the value looks like. Return
// registers also record the result's width and where it may come from.
void Scanner::transfer_store(const llvm::StoreInst &store, Regs &cur) {
    const llvm::Value *value = store.getValueOperand();
    // A store wider than its field writes the following ones too.
    for (std::uint32_t reg :
         fields_covered(store.getPointerOperand(), data_layout_.getTypeStoreSize(value->getType()), true))
        cur[reg] = RegState::of(RegState::Dirty);
    auto reg = field_of(store.getPointerOperand());
    if (!reg) return;
    auto vector_bits = preserved_bits_.find(*reg);
    if (vector_bits != preserved_bits_.end() && low_is_entry(value, *reg, vector_bits->second)) {
        cur[*reg] = {}; // the preserved low part unchanged
        return;
    }
    if (is_entry_value(value, *reg) || is_restore(value, *reg) ||
        (*reg == rets_[0] && is_ret_restore(value))) {
        // Unchanged, or the integer return register restored from a proven
        // alignment-save slot: no result there.
        cur[*reg] = {};
        return;
    }
    cur[*reg] = set_state(*reg, value);
    if (std::ranges::contains(rets_, *reg)) {
        auto [ro, ord] = classify_return_store(store, *reg);
        cur[*reg].return_only = ro;
        cur[*reg].store_order = ord;
        if (*reg == rets_[0] && !args_.contains(*reg)) {
            const auto *inst = llvm::dyn_cast<llvm::Instruction>(value);
            auto access = inst ? guest_access(*inst) : std::nullopt;
            if (access && !access->write && access->bits == 64) {
                SpValue at = stack_.offset(access->address);
                if (at.is_const() && at.value == -8) cur[*reg].epilogue_pop = true;
            }
        }
    }
    std::set<const llvm::Value *> seen;
    cur[*reg].maybe_entry = may_be_entry(value, *reg, seen);
    if (!vectors_.contains(*reg) && !preserved_bits_.contains(*reg))
        cur[*reg].copy_of = entry_copy(value);
    else {
        cur[*reg].vector_copy_of = vector_entry_copy(value);
        if (*reg != rets_.back()) cur[*reg].result_copy = vector_result_copy(value);
    }
    seen.clear();
    may_be_results(value, seen, cur[*reg].maybe_results);
    if (*reg == rets_[0]) sources(value, facts_.returned_args);
}

// Whether only return-site markers lie between `call` and its block's
// `ret`: the function returns right after it.
bool Scanner::is_tail_call(const llvm::CallInst &call) {
    for (const llvm::Instruction *next = call.getNextNode(); next != nullptr; next = next->getNextNode()) {
        if (llvm::isa<llvm::ReturnInst>(next)) return true;
        if (!rt::is_return_site(*next)) return false;
    }
    return false;
}

// A guest call (`callee` empty for an indirect one): records the call
// site, then clobbers the registers the callee may change and gives the
// return registers its result.
void Scanner::transfer_guest_call(const llvm::CallInst &call, const std::string &callee, Regs &cur) {
    LocalFacts::Call record{callee, {}, {}, stack_arguments(call), std::nullopt, is_tail_call(call)};
    if (auto at = stack_.at_calls().find(&call); at != stack_.at_calls().end() && at->second.is_const())
        record.sp = at->second.value;
    for (const auto &[reg, state] : cur) {
        if (state.kind == RegState::Clean) record.clean.insert(reg);
        if (state.kind == RegState::Set) record.set.emplace(reg, state);
    }
    facts_.calls.push_back(std::move(record));
    const Regs before = cur;
    // A register the callee never writes (a stack probe keeps them all)
    // holds what it held.
    const llvm::Function *target = callee.empty() ? nullptr : call.getCalledFunction();
    auto kept = [&](std::uint32_t reg) {
        return target != nullptr && stack_.preserves(target, layout_.offset_of(reg));
    };
    for (auto &[reg, state] : cur)
        if (!preserved_.contains(reg) && !kept(reg)) state = RegState::of(RegState::Dirty);
    for (std::uint32_t ret : rets_) {
        // Keep Clean return registers across calls that preserve them (e.g.
        // an AArch64 entry argument across a stack probe), but still record
        // CallResult when `ret` was Set/Dirty beforehand (e.g. an argument
        // prepared in x0 before calling a double-returning callee that
        // preserves x0): `writes()` then checks `!returns_value(callee)`.
        if (kept(ret) && before.at(ret).kind == RegState::Clean) continue;
        RegState result =
            callee.empty() ? RegState::of(RegState::Dirty) : RegState::of(RegState::CallResult, callee);
        result.prior = before.at(ret).kind;
        if (result.prior == RegState::CallResult) result.prior_callee = before.at(ret).callee;
        if (result.prior == RegState::Set) result.prior_bits = before.at(ret).bits;
        cur[ret] = result;
    }
}

InterproceduralState scan_local_facts(const discover::Program &program, const llvm::Module &module) {
    const image::BinaryImage &image = program.image();
    const arch::RegisterFile &file = arch::RegisterFile::get(image.arch());
    lift::StateLayout layout(const_cast<llvm::LLVMContext &>(module.getContext()), file);

    InterproceduralState state;
    state.cc = default_calling_convention(image);
    state.args = argument_registers(state.cc, file);
    state.fargs = float_argument_registers(state.cc, file);
    state.ret = return_register(state.cc, file);
    state.fret = float_return_register(state.cc, file);
    state.first_stack = first_stack_param_offset(state.cc);
    state.vectors.insert(state.fargs.begin(), state.fargs.end());

    std::vector<std::uint32_t> tracked = state.args;
    tracked.insert(tracked.end(), state.fargs.begin(), state.fargs.end());

    for (const auto &[entry, info] : program.functions()) {
        const llvm::Function *fn = module.getFunction(lift::function_name(entry));
        if (fn == nullptr || fn->isDeclaration()) continue;
        state.by_name[lift::function_name(entry)] = entry;
        std::vector<std::uint64_t> frame_fields;
        if (auto fp = file.frame_pointer()) frame_fields.push_back(layout.offset_of(*fp));
        state.local[entry] = Scanner(*fn, entry, layout, tracked, state.vectors, {state.ret, state.fret},
                                     file.stack_pointer(), state.cc, frame_fields,
                                     [&image](std::uint64_t a) { return image.is_mapped(a); },
                                     callee_saved_registers(state.cc, file), scratch_registers(state.cc, file),
                                     vector_callee_saved_registers(state.cc, file))
                                 .run();
    }
    return state;
}

} // namespace taroo::analysis::detail
