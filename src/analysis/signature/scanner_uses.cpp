// Value-use walks, pointer provenance, float width inference, and stack
// argument scanning helpers for taroo::analysis::detail::Scanner.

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

// Tracked registers whose fields lie in [pointer, pointer + bytes) of
// the State, other than the one starting exactly at `pointer` when
// `except_exact` (a memset, or a wide store, writes them all).
std::vector<std::uint32_t> Scanner::fields_covered(const llvm::Value *pointer, std::uint64_t bytes, bool except_exact) const {
    std::vector<std::uint32_t> out;
    std::int64_t offset = 0;
    const llvm::Value *base = llvm::GetPointerBaseWithConstantOffset(pointer, offset, data_layout_);
    if (base != fn_.getArg(0) || offset < 0) return out;
    for (std::uint32_t reg : tracked_) {
        std::uint64_t at = layout_.offset_of(reg);
        if (at < static_cast<std::uint64_t>(offset) || at >= static_cast<std::uint64_t>(offset) + bytes) continue;
        if (except_exact && at == static_cast<std::uint64_t>(offset)) continue;
        out.push_back(reg);
    }
    return out;
}

std::optional<std::uint32_t> Scanner::field_of(const llvm::Value *pointer) const {
    std::int64_t offset = 0;
    const llvm::Value *base = llvm::GetPointerBaseWithConstantOffset(pointer, offset, data_layout_);
    if (base != fn_.getArg(0)) return std::nullopt;
    for (std::uint32_t reg : tracked_)
        if (layout_.offset_of(reg) == static_cast<std::uint64_t>(offset)) return reg;
    return std::nullopt;
}

bool Scanner::is_entry_value(const llvm::Value *v, std::uint32_t reg, int depth) const {
    if (depth > kMaxValueDepth) return false;
    if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(v)) {
        if (auto assumed = assumed_.find(load); assumed != assumed_.end())
            return assumed->second && field_of(load->getPointerOperand()) == reg;
        auto it = entry_loads_.find(reg);
        return it != entry_loads_.end() && it->second.contains(load);
    }
    if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        for (const llvm::Value *in : phi->incoming_values())
            if (in != phi && !is_entry_value(in, reg, depth + 1)) return false;
        return true;
    }
    return false;
}

// A use of the entry value other than writing it back to its register.
bool Scanner::meaningful(const llvm::Value *v, std::uint32_t reg, std::set<const llvm::Value *> &seen,
                bool &narrow) const {
    if (!seen.insert(v).second) return false;
    bool any = false;
    for (const llvm::User *user : v->users()) {
        if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(user)) {
            if (store->getValueOperand() == v && field_of(store->getPointerOperand()) == reg) continue;
        }
        if (llvm::isa<llvm::PHINode>(user)) {
            any |= meaningful(user, reg, seen, narrow);
            continue;
        }
        any = true;
        if (const auto *trunc = llvm::dyn_cast<llvm::TruncInst>(user)) {
            if (trunc->getType()->getIntegerBitWidth() > 32) narrow = false;
        } else if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(user);
                   binary && binary->getOpcode() == llvm::Instruction::And) {
            const auto *mask = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1));
            if (mask == nullptr || mask->getValue().getActiveBits() > 32) narrow = false;
        } else {
            narrow = false;
        }
    }
    return any;
}

// LLVM can sink the upper lanes of UNPCKLPS into a later FP fault exit.
// Those shifts reconstruct the saved register image. Count them as vector
// inputs only if their result also escapes that state flush.
bool Scanner::packs_fault_state(const llvm::Instruction &shift) const {
    const auto *block = shift.getParent();
    const auto *last = block->getTerminator()->getPrevNonDebugInstruction();
    if (!last || !rt::is_call_to(*last, rt::kFault)) return false;
    const auto *part = &shift;
    while (part->hasOneUse()) {
        const auto *next = llvm::dyn_cast<llvm::Instruction>(*part->user_begin());
        if (!next || next->getParent() != block) return false;
        if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(next)) {
            const auto dest = field_of(store->getPointerOperand());
            return store->isSimple() && dest && layout_.registers().at(*dest).cls == arch::RegClass::Vector;
        }
        if (next->getOpcode() != llvm::Instruction::And && next->getOpcode() != llvm::Instruction::Or &&
            next->getOpcode() != llvm::Instruction::ZExt)
            return false;
        part = next;
    }
    return false;
}

// How a vector register's entry value is used: the widest scalar lane
// read (trunc to <= 64 bits), or as a whole vector. Uses that only carry
// the untouched upper lanes into the new value (`and` with a mask whose
// low 32 bits are clear, a store back) are not reads.

void Scanner::vector_use(const llvm::Value *v, std::uint32_t reg, std::set<const llvm::Value *> &seen,
                VectorUse &use) const {
    if (!seen.insert(v).second) return;
    for (const llvm::User *user : v->users()) {
        if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(user)) {
            if (store->getValueOperand() == v && field_of(store->getPointerOperand()) == reg) continue;
            // A copy into another vector register (`movdqa xmm1, xmm0` or
            // `movapd xmm6, xmm3` across a call): how that register is used
            // decides, not the copy.
            if (auto other = field_of(store->getPointerOperand());
                other && (vectors_.contains(*other) || preserved_bits_.contains(*other)))
                continue;
            use.vector = true;
            continue;
        }
        if (llvm::isa<llvm::PHINode>(user)) {
            vector_use(user, reg, seen, use);
            continue;
        }
        // The 128-bit part moved into another register's value (the merge
        // `(other & HIGH) | zext(lo)`): followed to where it goes.
        if (llvm::isa<llvm::ZExtInst>(user) ||
            (llvm::isa<llvm::BinaryOperator>(user) &&
             llvm::cast<llvm::BinaryOperator>(user)->getOpcode() == llvm::Instruction::Or)) {
            vector_use(user, reg, seen, use);
            continue;
        }
        if (const auto *trunc = llvm::dyn_cast<llvm::TruncInst>(user)) {
            unsigned bits = trunc->getType()->getIntegerBitWidth();
            if (bits <= 64)
                use.scalar_bits = std::max(use.scalar_bits, bits);
            else
                vector_use(user, reg, seen, use);
            continue;
        }
        if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(user);
            binary && binary->getOpcode() == llvm::Instruction::And)
            if (const auto *mask = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1))) {
                if (mask->getValue().extractBitsAsZExtValue(32, 0) == 0) continue;
                // Some low lanes selected (the 128-bit part a register
                // copy moves): followed to where they go.
                vector_use(user, reg, seen, use);
                continue;
            }
        if (const auto *shift = llvm::dyn_cast<llvm::BinaryOperator>(user);
            shift && shift->getOpcode() == llvm::Instruction::Shl && packs_fault_state(*shift))
            continue;
        use.vector = true;
    }
}

// The FP width of a value written to a vector register: the float or
// double its low lane is built from (through or / zext / select / phi),
// else 64.
std::uint16_t Scanner::float_bits(const llvm::Value *v, int depth) const {
    if (depth > kMaxValueDepth) return 64;
    if (const auto *cast = llvm::dyn_cast<llvm::BitCastInst>(v)) {
        llvm::Type *from = cast->getSrcTy();
        if (from->isFloatTy()) return 32;
        if (from->isDoubleTy()) return 64;
    }
    if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(v)) {
        // Every non-zero normal IEEE-754 double has active bits > 32, while
        // every non-zero float (e.g. AArch64 `fmov s0, #1.25`) fits in 32 bits.
        if (!c->isZero() && c->getValue().getActiveBits() <= 32) return 32;
        return 64;
    }
    if (const auto *zext = llvm::dyn_cast<llvm::ZExtInst>(v)) {
        // A lane built from 32 bits is a float even when the bits do not
        // come straight from one: archsem models x86 NaN propagation, so
        // `addss` writes select(NaN input ? quieted input : sum).
        if (zext->getSrcTy()->getIntegerBitWidth() == 32) return 32;
        return float_bits(zext->getOperand(0), depth + 1);
    }
    if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(v);
        binary && binary->getOpcode() == llvm::Instruction::Or) {
        std::uint16_t a = float_bits(binary->getOperand(0), depth + 1);
        std::uint16_t b = float_bits(binary->getOperand(1), depth + 1);
        return std::min(a, b);
    }
    if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(v)) {
        if (select->getType()->isIntegerTy(32) || select->getType()->isFloatTy()) return 32;
        auto is_zero_const = [](const llvm::Value *x) {
            const auto *ci = llvm::dyn_cast<llvm::ConstantInt>(x);
            return ci != nullptr && ci->isZero();
        };
        if (is_zero_const(select->getTrueValue()) && !is_zero_const(select->getFalseValue()))
            return float_bits(select->getFalseValue(), depth + 1);
        if (is_zero_const(select->getFalseValue()) && !is_zero_const(select->getTrueValue()))
            return float_bits(select->getTrueValue(), depth + 1);
        return std::max(float_bits(select->getTrueValue(), depth + 1),
                        float_bits(select->getFalseValue(), depth + 1));
    }
    if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        std::uint16_t bits = 0;
        for (const llvm::Value *in : phi->incoming_values()) {
            if (in == phi) continue;
            if (const auto *ci = llvm::dyn_cast<llvm::ConstantInt>(in); ci && ci->isZero()) continue;
            bits = std::max(bits, float_bits(in, depth + 1));
        }
        return bits == 0 ? 64 : bits;
    }
    return 64;
}

// The values `v` is built from by adding constants, through phis (a
// pointer advanced in a loop): its roots.
void Scanner::roots(const llvm::Value *v, std::set<const llvm::Value *> &seen, std::set<const llvm::Value *> &out,
                  int depth) {
    if (depth > kMaxAddressDepth || !seen.insert(v).second) return;
    if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(v);
        binary && (binary->getOpcode() == llvm::Instruction::Add || binary->getOpcode() == llvm::Instruction::Sub) &&
        llvm::isa<llvm::ConstantInt>(binary->getOperand(1))) {
        roots(binary->getOperand(0), seen, out, depth + 1);
    } else if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        for (const llvm::Value *in : phi->incoming_values()) roots(in, seen, out, depth + 1);
    } else {
        out.insert(v);
    }
}
bool Scanner::same_root(const llvm::Value *a, const llvm::Value *b) {
    std::set<const llvm::Value *> seen_a, seen_b, ra, rb;
    roots(a, seen_a, ra);
    roots(b, seen_b, rb);
    return std::ranges::any_of(ra, [&](const llvm::Value *r) { return rb.contains(r); });
}

// Where a value reaches the address operand of a guest memory access,
// directly or plus / minus a constant: it is a pointer, and each access
// is a field at that offset. `exact`: `offset` is known (else the
// accesses only show a pointer).
void Scanner::address_uses(const llvm::Value *v, std::int64_t offset, std::set<const llvm::Value *> &seen,
                  std::vector<FieldAccess> &fields, bool &pointer, int depth, bool exact) const {
    if (depth > kMaxAddressDepth || !seen.insert(v).second) return;
    for (const llvm::User *user : v->users()) {
        if (const auto *call = llvm::dyn_cast<llvm::CallInst>(user)) {
            auto access = rt::match_memory_access(*call);
            if (!access || access->address != v) continue;
            pointer = true;
            if (exact && access->is_scalar())
                fields.push_back({offset, static_cast<std::uint16_t>(access->scalar_bits),
                                  access->is_read(), access->is_write()});
            continue;
        }
        if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(user)) {
            const auto *c = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1));
            if (c == nullptr && binary->getOpcode() == llvm::Instruction::Sub && binary->getOperand(0) == v) {
                // The distance to a second pointer (MSVC's copy loops:
                // `sub rdi, r8` then `[rdi + r8]` with r8 advanced): an
                // address again where that pointer, moved, is added back.
                const llvm::Value *other = binary->getOperand(1);
                for (const llvm::User *again : binary->users())
                    if (const auto *add = llvm::dyn_cast<llvm::BinaryOperator>(again);
                        add && add->getOpcode() == llvm::Instruction::Add) {
                        const llvm::Value *moved = add->getOperand(0) == binary ? add->getOperand(1) : add->getOperand(0);
                        if (same_root(moved, other)) address_uses(add, offset, seen, fields, pointer, depth + 1, false);
                    }
                continue;
            }
            if (c == nullptr || binary->getOperand(0) != v || c->getBitWidth() > 64) continue;
            // Offsets wrap as guest addresses do (no signed overflow).
            const std::int64_t step = c->getSExtValue();
            if (binary->getOpcode() == llvm::Instruction::Add)
                address_uses(user, wrapping_add(offset, step), seen, fields, pointer, depth + 1, exact);
            else if (binary->getOpcode() == llvm::Instruction::Sub)
                address_uses(user, wrapping_add(offset, wrapping_neg(step)), seen, fields, pointer, depth + 1, exact);
            continue;
        }
        if (llvm::isa<llvm::PHINode>(user) || llvm::isa<llvm::SelectInst>(user))
            address_uses(user, offset, seen, fields, pointer, depth + 1, exact);
    }
}

// Argument registers whose entry value `v` may be, through phi / select.
void Scanner::sources(const llvm::Value *v, std::set<std::uint32_t> &out, int depth) const {
    if (depth > kMaxValueDepth) return;
    if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(v)) {
        for (const auto &[reg, loads] : entry_loads_)
            if (args_.contains(reg) && !vectors_.contains(reg) && loads.contains(load)) out.insert(reg);
        return;
    }
    if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        for (const llvm::Value *in : phi->incoming_values())
            if (in != phi) sources(in, out, depth + 1);
        return;
    }
    if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(v)) {
        sources(select->getTrueValue(), out, depth + 1);
        sources(select->getFalseValue(), out, depth + 1);
    }
}

// Guest memory access calls: (kind, bits, address, value).

std::optional<Scanner::GuestAccess> Scanner::guest_access(const llvm::Instruction &inst) {
    auto access = rt::match_scalar_access(inst);
    if (!access) return std::nullopt;
    return GuestAccess{access->is_write(), access->scalar_bits, access->address, access->value};
}

// Stack parameters, variadic prologues, save-area-only arguments, and -O0
// spilled pointer parameters reloaded from stack slots.
void Scanner::scan_stack(LocalFacts &out) const {
    const std::int64_t first = first_stack_param_offset(cc_);
    std::map<std::uint32_t, std::int64_t> home; // entry value of reg stored at entry SP + offset
    std::set<std::int64_t> const_reads;
    for (const llvm::BasicBlock &block : fn_)
        for (const llvm::Instruction &inst : block) {
            auto access = guest_access(inst);
            if (!access) continue;
            SpValue at = stack_.offset(access->address);
            if (!at.is_const()) continue;
            if (!access->write) {
                const_reads.insert(at.value);
                if (at.value >= first && at.value < first + kMaxStackParamBytes) {
                    std::uint16_t &bits = out.stack_params[at.value];
                    bits = std::max<std::uint16_t>(bits, static_cast<std::uint16_t>(access->bits));
                }
                // A 64-bit reload from a pure -O0 spill slot of an integer
                // argument register carries its address uses back to it.
                if (access->bits == 64) {
                    if (auto spilled = spilled_arg_slots_.find(at.value);
                        spilled != spilled_arg_slots_.end() && out.direct_inputs.contains(spilled->second)) {
                        std::vector<FieldAccess> fields;
                        bool pointer = false;
                        std::set<const llvm::Value *> seen;
                        address_uses(&inst, 0, seen, fields, pointer);
                        if (pointer) {
                            std::vector<FieldAccess> &mine = out.pointers[spilled->second];
                            mine.insert(mine.end(), fields.begin(), fields.end());
                            mine = normalize_fields(std::move(mine));
                            out.input_bits[spilled->second] = 64;
                        }
                    }
                }
            }
            if (access->write)
                for (std::uint32_t reg : tracked_)
                    if (is_entry_value(access->value, reg)) home[reg] = at.value;
        }
    if (cc_ == CallingConv::SysV64) {
        if (auto loads = entry_loads_.find(rets_[0]); loads != entry_loads_.end())
            for (const llvm::LoadInst *load : loads->second) {
                std::set<const llvm::Value *> seen;
                if (reads_low_byte(load, seen)) out.reads_al = true;
            }
    } else if (cc_ == CallingConv::Win64) {
        // r8 and r9 (the third and fourth argument registers) spilled
        // to their own home slots for va_start (not read back at those
        // fixed offsets, which -O0 non-variadic code does).
        const std::uint32_t r8 = tracked_[2], r9 = tracked_[3];
        const std::int64_t r8_home = return_address_bytes(cc_) + 2 * 8, r9_home = r8_home + 8;
        out.spills_home = home.contains(r8) && home.at(r8) == r8_home && home.contains(r9) &&
                          home.at(r9) == r9_home && !const_reads.contains(r8_home) &&
                          !const_reads.contains(r9_home);
    }
    for (const auto &[reg, loads] : entry_loads_) {
        if (!args_.contains(reg)) continue;
        bool only = !loads.empty();
        for (const llvm::LoadInst *load : loads)
            if (!only_stack_stores(load, reg, 0)) only = false;
        if (only) out.only_stack_stored.insert(reg);
    }
}

bool Scanner::used_beyond_merges(const llvm::Value *v, std::uint32_t reg, std::set<const llvm::Value *> &seen) const {
    if (!seen.insert(v).second) return false;
    if (only_stack_stores(v, reg, 0)) return false;
    for (const llvm::User *user : v->users()) {
        if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(user);
            store && store->getValueOperand() == v && field_of(store->getPointerOperand()) == reg)
            continue;
        if (llvm::isa<llvm::PHINode>(user) || llvm::isa<llvm::SelectInst>(user)) {
            if (used_beyond_merges(user, reg, seen)) return true;
            continue;
        }
        if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(user);
            binary && binary->getOpcode() == llvm::Instruction::And)
            if (const auto *mask = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1));
                mask && clears_low_byte(*mask))
                continue;
        if (const auto *inst = llvm::dyn_cast<llvm::Instruction>(user)) {
            auto access = guest_access(*inst);
            if (access && access->write && access->value == v && stack_.offset(access->address).is_const()) continue;
            if (const auto *write = llvm::dyn_cast<llvm::StoreInst>(inst); write && write->getValueOperand() == v &&
                                                                          llvm::isa<llvm::AllocaInst>(write->getPointerOperand()))
                if (only_stack_stores(v, reg, 0)) continue;
        }
        return true;
    }
    return false;
}

// Whether the low byte (al) of the integer result register's entry value
// is read: not merged away by a partial write (`and` keeping the upper
// bytes), stored back, or saved to the stack.
bool Scanner::reads_low_byte(const llvm::Value *v, std::set<const llvm::Value *> &seen) const {
    if (!seen.insert(v).second) return false;
    for (const llvm::User *user : v->users()) {
        if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(user);
            store && store->getValueOperand() == v && field_of(store->getPointerOperand()) == rets_[0])
            continue;
        if (llvm::isa<llvm::PHINode>(user)) {
            if (reads_low_byte(user, seen)) return true;
            continue;
        }
        if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(user);
            binary && binary->getOpcode() == llvm::Instruction::And)
            if (const auto *mask = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1));
                mask && clears_low_byte(*mask))
                continue;
        if (const auto *inst = llvm::dyn_cast<llvm::Instruction>(user)) {
            auto access = guest_access(*inst);
            if (access && access->write && access->value == v && stack_.offset(access->address).is_const()) continue;
        }
        return true;
    }
    return false;
}

// The constant a store sets the low byte to (`mov al, N`: or of the
// upper bytes kept with N), or the whole constant.
std::optional<std::uint64_t> Scanner::stored_constant(const llvm::Value *value) {
    if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(value); c && c->getBitWidth() <= 64) return c->getZExtValue();
    if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(value);
        binary && binary->getOpcode() == llvm::Instruction::Or)
        if (const auto *low = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1)); low && low->getValue().ule(0xff))
            if (const auto *keep = llvm::dyn_cast<llvm::BinaryOperator>(binary->getOperand(0));
                keep && keep->getOpcode() == llvm::Instruction::And)
                if (const auto *mask = llvm::dyn_cast<llvm::ConstantInt>(keep->getOperand(1));
                    mask && clears_low_byte(*mask))
                    return low->getZExtValue();
    return std::nullopt;
}

// Every use of `v` stores it (or a truncation) to the stack, or back
// to its own register.
bool Scanner::only_stack_stores(const llvm::Value *v, std::uint32_t reg, int depth) const {
    if (depth > kMaxStackStoreDepth) return false;
    for (const llvm::User *user : v->users()) {
        if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(user)) {
            if (store->getValueOperand() != v) return false;
            if (field_of(store->getPointerOperand()) == reg) continue;
            // Wide values go to guest memory through a buffer and the
            // byte-copy runtime call.
            const auto *buffer = llvm::dyn_cast<llvm::AllocaInst>(store->getPointerOperand());
            if (buffer == nullptr) return false;
            for (const llvm::User *buffer_user : buffer->users()) {
                if (buffer_user == store) continue;
                const auto *copy = llvm::dyn_cast<llvm::CallInst>(buffer_user);
                if (copy == nullptr || !rt::is_call_to(copy->getCalledFunction(), rt::kWriteBytes) ||
                    !stack_.offset(copy->getArgOperand(rt::kAddressArg)).is_const())
                    return false;
            }
            continue;
        }
        if (llvm::isa<llvm::TruncInst>(user) || llvm::isa<llvm::ZExtInst>(user) || llvm::isa<llvm::PHINode>(user)) {
            if (!only_stack_stores(user, reg, depth + 1)) return false;
            continue;
        }
        // Pair-save bit packing (`stp x29, x30`, `stp d9, d8`): shl/and/or
        // feeding a 16-byte stack buffer write.
        if (const auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(user)) {
            const auto op = bin->getOpcode();
            if ((op == llvm::Instruction::Or) ||
                ((op == llvm::Instruction::Shl || op == llvm::Instruction::And) &&
                 llvm::isa<llvm::ConstantInt>(bin->getOperand(1)))) {
                if (!only_stack_stores(user, reg, depth + 1)) return false;
                continue;
            }
        }
        const auto *inst = llvm::dyn_cast<llvm::Instruction>(user);
        auto access = inst ? guest_access(*inst) : std::nullopt;
        if (!access || !access->write || access->value != v || !stack_.offset(access->address).is_const())
            return false;
    }
    return true;
}

// A merge (phi, select) one of whose inputs is `reg`'s entry value: the
// paths merged before the store, one of them leaving it unchanged.
bool Scanner::may_be_entry(const llvm::Value *v, std::uint32_t reg, std::set<const llvm::Value *> &seen) const {
    if (!seen.insert(v).second || seen.size() > kMaxMergeValues) return false;
    if (is_entry_value(v, reg)) return true;
    if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v))
        return std::ranges::any_of(phi->incoming_values(),
                                   [&](const llvm::Value *in) { return may_be_entry(in, reg, seen); });
    if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(v))
        return may_be_entry(select->getTrueValue(), reg, seen) || may_be_entry(select->getFalseValue(), reg, seen);
    return false;
}

// Callees whose result (a result register load after the call) a merge
// stored to a register may be.
void Scanner::may_be_results(const llvm::Value *v, std::set<const llvm::Value *> &seen, std::set<std::string> &out) const {
    if (!seen.insert(v).second || seen.size() > kMaxMergeValues) return;
    if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(v)) {
        if (auto it = result_loads_.find(load); it != result_loads_.end()) out.insert(it->second);
    } else if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
        for (const llvm::Value *in : phi->incoming_values()) may_be_results(in, seen, out);
    } else if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(v)) {
        may_be_results(select->getTrueValue(), seen, out);
        may_be_results(select->getFalseValue(), seen, out);
    }
}

// If `v` is a 64-bit guest read from a pure spill slot of an integer
// argument register (`-O0` stack spills), return that register.
std::optional<std::uint32_t> Scanner::spilled_arg_of(const llvm::Value *v) const {
    const auto *inst = llvm::dyn_cast<llvm::Instruction>(v);
    auto access = inst ? guest_access(*inst) : std::nullopt;
    if (!access || access->write || access->bits != 64) return std::nullopt;
    SpValue at = stack_.offset(access->address);
    if (!at.is_const()) return std::nullopt;
    auto it = spilled_arg_slots_.find(at.value);
    if (it == spilled_arg_slots_.end()) return std::nullopt;
    return it->second;
}

// `value` as an argument register's entry value (directly or reloaded from
// its pure -O0 spill slot) plus a constant.
std::optional<std::pair<std::uint32_t, std::int64_t>> Scanner::entry_copy(const llvm::Value *v) const {
    std::int64_t offset = 0;
    if (const auto *add = llvm::dyn_cast<llvm::BinaryOperator>(v); add && add->getOpcode() == llvm::Instruction::Add)
        if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(add->getOperand(1)); c && c->getBitWidth() <= 64) {
            offset = c->getSExtValue();
            v = add->getOperand(0);
        }
    for (std::uint32_t reg : args_)
        if (!vectors_.contains(reg) && is_entry_value(v, reg)) return std::pair{reg, offset};
    if (auto reg = spilled_arg_of(v)) return std::pair{*reg, offset};
    return std::nullopt;
}

// `value` as a vector argument register's low 128 bits copied into another
// vector register (`movapd xmm6, xmm3` -> `(old & HIGH) | zext(trunc(v))`).
std::optional<std::uint32_t> Scanner::vector_entry_copy(const llvm::Value *v) const {
    for (int depth = 0; depth < kMaxValueDepth; ++depth) {
        for (std::uint32_t reg : vectors_)
            if (is_entry_value(v, reg)) return reg;
        if (const llvm::Value *next = unwrap_return_packaging(v)) {
            v = next;
            continue;
        }
        if (const auto *and_op = llvm::dyn_cast<llvm::BinaryOperator>(v);
            and_op && and_op->getOpcode() == llvm::Instruction::And) {
            if (const auto *mask = llvm::dyn_cast<llvm::ConstantInt>(and_op->getOperand(1));
                mask && mask->getValue().countr_one() >= 64) {
                v = and_op->getOperand(0);
                continue;
            }
        }
        break;
    }
    return std::nullopt;
}

// The FP result load (fp_result_loads_) `v` copies whole or in its low
// lanes, through the same packaging vector_entry_copy looks through.
const llvm::LoadInst *Scanner::vector_result_copy(const llvm::Value *v) const {
    for (int depth = 0; depth < kMaxValueDepth; ++depth) {
        if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(v); load && fp_result_loads_.contains(load)) return load;
        // The merge `(dst & HIGH) | (src & LOW)` a register copy makes: the
        // copied part is in either operand.
        if (const auto *or_op = llvm::dyn_cast<llvm::BinaryOperator>(v);
            or_op && or_op->getOpcode() == llvm::Instruction::Or) {
            for (const llvm::Value *operand : or_op->operands())
                if (const llvm::LoadInst *found = vector_result_copy(operand)) return found;
            return nullptr;
        }
        if (const llvm::Value *next = unwrap_return_packaging(v)) {
            v = next;
            continue;
        }
        if (const auto *and_op = llvm::dyn_cast<llvm::BinaryOperator>(v);
            and_op && and_op->getOpcode() == llvm::Instruction::And) {
            if (const auto *mask = llvm::dyn_cast<llvm::ConstantInt>(and_op->getOperand(1));
                mask && mask->getValue().countr_one() >= 64) {
                v = and_op->getOperand(0);
                continue;
            }
        }
        break;
    }
    return nullptr;
}

// What a store of `value` to argument register `reg` looks like.
RegState Scanner::set_state(std::uint32_t reg, const llvm::Value *value) const {
    RegState s;
    s.kind = RegState::Set;
    if (vectors_.contains(reg)) {
        s.fp = true;
        s.bits = float_bits(value);
        return s;
    }
    s.bits = value_bits(value);
    s.constant = stored_constant(value);
    if (llvm::isa<llvm::ConstantInt>(value)) {
        s.pointer = *s.constant >= kMinPointerConstant && mapped_ && mapped_(*s.constant);
    } else if (stack_.offset(value).is_const()) {
        s.pointer = true;
    }
    if (s.pointer) s.bits = 64;
    return s;
}

// A register's value at entry being saved (`push rbx`): a State field
// load in the entry block before any guest call.
bool Scanner::saves_entry_register(const llvm::Value *v) const {
    const auto *load = llvm::dyn_cast<llvm::LoadInst>(v);
    if (load == nullptr || load->getParent() != &fn_.getEntryBlock()) return false;
    std::int64_t offset = 0;
    if (llvm::GetPointerBaseWithConstantOffset(load->getPointerOperand(), offset, data_layout_) != fn_.getArg(0))
        return false;
    for (const llvm::Instruction *inst = load->getPrevNode(); inst != nullptr; inst = inst->getPrevNode())
        if (StackPointerAnalysis::is_guest_call(*inst)) return false;
    return true;
}

// Stack arguments written before `call` since the previous guest call in
// its block, by offset from the stack pointer at the call.
std::map<std::int64_t, std::uint16_t> Scanner::stack_arguments(const llvm::CallInst &call) const {
    std::map<std::int64_t, std::uint16_t> out;
    auto at_call = stack_.at_calls().find(&call);
    if (at_call == stack_.at_calls().end() || !at_call->second.is_const()) return out;
    for (const llvm::Instruction *inst = call.getPrevNode(); inst != nullptr; inst = inst->getPrevNode()) {
        if (StackPointerAnalysis::is_guest_call(*inst)) break;
        auto access = guest_access(*inst);
        if (!access || !access->write || saves_entry_register(access->value)) continue;
        SpValue at = stack_.offset(access->address);
        if (!at.is_const()) continue;
        std::int64_t offset = wrapping_add(at.value, wrapping_neg(at_call->second.value));
        if (offset >= 0 && offset < kMaxStackParamBytes)
            out.try_emplace(offset, static_cast<std::uint16_t>(access->bits));
    }
    return out;
}


} // namespace taroo::analysis::detail
