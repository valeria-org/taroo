// The stack-pointer dataflow (see stack_pointer.hpp): the base layer the ABI
// analyses build on. compute() runs once per function: a forward pass over
// the blocks in reverse post-order until the SP (and frame-pointer) values
// at every block entry settle, recording the value each tracked State load
// sees, the SP at each guest call and at each of the function's returns.
// offset() then answers for any IR value by following its arithmetic back
// to such loads. preserves() looks into callees for registers they keep.

#include "taroo/analysis/stack_pointer.hpp"

#include "taroo/analysis/program_module.hpp"
#include "taroo/lift/function.hpp"
#include "taroo/lift/runtime.hpp"

#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <limits>

namespace taroo::analysis {

SpValue SpValue::meet(const SpValue &o) const {
    if (kind == Top) return o;
    if (o.kind == Top) return *this;
    if (kind == Bottom || o.kind == Bottom || kind != o.kind) return bottom();
    if (kind == Const && value != o.value) return bottom();
    return *this;
}

namespace {

// Bounds. offset() answers Bottom (unknown) past kMaxOffsetDepth operands;
// preserves() answers "not preserved" past kMaxPreservesDepth nested
// callees; compute() stops after kMaxRounds passes over the blocks (loops
// settle well within them; unsettled values stay as the last pass left them).
constexpr int kMaxOffsetDepth = 32;
constexpr int kMaxPreservesDepth = 8;
constexpr int kMaxRounds = 64;

// Bytes [begin, end) of the State, as offsets from the State pointer; the
// default is the whole State (a write at an unknown offset).
struct StateBytes {
    std::int64_t begin = std::numeric_limits<std::int64_t>::min();
    std::int64_t end = std::numeric_limits<std::int64_t>::max();
    bool overlaps(std::int64_t b, std::int64_t e) const { return begin < e && b < end; }
};

// The State bytes that `size` bytes at `pointer` cover, when `pointer`
// points into `state`. An unknown `size` reaches to the end of the State.
std::optional<StateBytes> state_bytes(const llvm::Value *pointer, std::optional<std::uint64_t> size,
                                      const llvm::Value *state, const llvm::DataLayout &layout) {
    std::int64_t at = 0;
    const llvm::Value *base = llvm::GetPointerBaseWithConstantOffset(pointer, at, layout);
    if (base != state) {
        // Derived from the State at a variable offset: may be any field.
        if (llvm::getUnderlyingObject(pointer) == state) return StateBytes{};
        return std::nullopt;
    }
    StateBytes bytes{at, std::numeric_limits<std::int64_t>::max()};
    if (size && *size <= static_cast<std::uint64_t>(bytes.end - std::max<std::int64_t>(at, 0)))
        bytes.end = at + static_cast<std::int64_t>(*size);
    return bytes;
}

// The State bytes `inst` may write, other than through a guest call (which
// preserves() follows into): a store, a memory intrinsic (merged register
// writes become a memset over their fields), or a runtime call that may
// write memory through a State-derived argument.
std::optional<StateBytes> state_write(const llvm::Instruction &inst, const llvm::Value *state,
                                      const llvm::DataLayout &layout) {
    if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
        llvm::TypeSize size = layout.getTypeStoreSize(store->getValueOperand()->getType());
        std::optional<std::uint64_t> bytes;
        if (!size.isScalable()) bytes = size.getFixedValue();
        return state_bytes(store->getPointerOperand(), bytes, state, layout);
    }
    if (const auto *mem = llvm::dyn_cast<llvm::AnyMemIntrinsic>(&inst)) {
        std::optional<std::uint64_t> length;
        if (const auto *n = llvm::dyn_cast<llvm::ConstantInt>(mem->getLength()); n && n->getBitWidth() <= 64)
            length = n->getZExtValue();
        return state_bytes(mem->getRawDest(), length, state, layout);
    }
    const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
    if (call == nullptr || StackPointerAnalysis::is_guest_call(inst)) return std::nullopt;
    // Calls that only read their arguments (the return-site marker reads the
    // State so the flush cannot sink past it) write nothing.
    if (!llvm::isModSet(call->getMemoryEffects().getModRef(llvm::IRMemLocation::ArgMem))) return std::nullopt;
    for (const llvm::Value *arg : call->args())
        if (arg->getType()->isPointerTy() && llvm::getUnderlyingObject(arg) == state) return StateBytes{};
    return std::nullopt;
}

// The width in bytes of the State field at byte `field`, as `fn` accesses
// it: its widest load or store there (the lifter reads and writes fields
// whole), at least one byte.
std::int64_t field_bytes(const llvm::Function &fn, std::uint64_t field, const llvm::DataLayout &layout) {
    std::int64_t widest = 1;
    auto at_field = [&](const llvm::Value *pointer) {
        std::int64_t at = 0;
        return llvm::GetPointerBaseWithConstantOffset(pointer, at, layout) == fn.getArg(0) &&
               static_cast<std::uint64_t>(at) == field;
    };
    for (const llvm::BasicBlock &block : fn)
        for (const llvm::Instruction &inst : block) {
            llvm::Type *type = nullptr;
            if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst); load && at_field(load->getPointerOperand()))
                type = load->getType();
            else if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst);
                     store && at_field(store->getPointerOperand()))
                type = store->getValueOperand()->getType();
            if (type == nullptr) continue;
            llvm::TypeSize size = layout.getTypeStoreSize(type);
            if (!size.isScalable()) widest = std::max(widest, static_cast<std::int64_t>(size.getFixedValue()));
        }
    return widest;
}

} // namespace

bool StackPointerAnalysis::is_guest_call(const llvm::Instruction &inst) {
    const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
    if (call == nullptr || call->getCalledFunction() == nullptr) return false;
    llvm::StringRef raw = call->getCalledFunction()->getName();
    std::string_view name(raw.data(), raw.size());
    return name.starts_with(lift::kFunctionPrefix) || parse_import_name(name).has_value() ||
           lift::runtime::is_call_to(call->getCalledFunction(), lift::runtime::kCallIndirect);
}

StackPointerAnalysis::StackPointerAnalysis(const llvm::Function &fn, std::uint64_t entry,
                                           std::uint64_t sp_field, std::int64_t callee_return_adjust,
                                           std::vector<std::uint64_t> frame_fields)
    : fn_(fn), layout_(fn.getParent()->getDataLayout()), entry_(entry), sp_field_(sp_field),
      callee_adjust_(callee_return_adjust), frame_fields_(std::move(frame_fields)) {
    compute();
}

bool StackPointerAnalysis::is_state_field(const llvm::Value *pointer, std::uint64_t field) const {
    std::int64_t found = 0;
    const llvm::Value *base = llvm::GetPointerBaseWithConstantOffset(pointer, found, layout_);
    return base == fn_.getArg(0) && static_cast<std::uint64_t>(found) == field;
}

std::optional<std::size_t> StackPointerAnalysis::tracked_field(const llvm::Value *pointer) const {
    if (is_sp_field(pointer)) return 0;
    for (std::size_t i = 0; i < frame_fields_.size(); ++i)
        if (is_state_field(pointer, frame_fields_[i])) return i + 1;
    return std::nullopt;
}

SpValue StackPointerAnalysis::offset(const llvm::Value *value) const { return offset(value, 0); }

SpValue StackPointerAnalysis::offset(const llvm::Value *value, int depth) const {
    if (depth > kMaxOffsetDepth) return SpValue::bottom();
    if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(value)) {
        // Other registers never hold stack addresses here: storing one there
        // is an escape the promotion checks separately.
        if (!tracked_field(load->getPointerOperand())) return SpValue::not_sp();
        auto it = loads_.find(load);
        return it == loads_.end() ? SpValue{} : it->second;
    }
    if (llvm::isa<llvm::Constant>(value) || llvm::isa<llvm::Argument>(value)) return SpValue::not_sp();
    if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(value)) {
        if (std::optional<std::int64_t> c = known_constant(binary->getOperand(1))) {
            SpValue base = offset(binary->getOperand(0), depth + 1);
            if (base.kind != SpValue::Const) return base;
            switch (binary->getOpcode()) {
            case llvm::Instruction::Add: return base.plus(*c);
            case llvm::Instruction::Sub: return base.plus(wrapping_neg(*c));
            case llvm::Instruction::Or:
                if (llvm::cast<llvm::PossiblyDisjointInst>(binary)->isDisjoint()) return base.plus(*c);
                return SpValue::bottom();
            default: return SpValue::bottom();
            }
        }
    }
    if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(value)) {
        // Phis do not count against the depth (a run of `if (x) f();` makes
        // a phi chain as long as the run; cycles end at phis_in_progress_),
        // and are remembered within a round (phis feeding phis). A phi
        // resting on an optimistic cycle through an outer phi is remembered
        // only while that phi is in progress: without that, every member of
        // a loop's phi cycle is walked again along every path through it.
        if (auto memo = phi_memo_.find(phi); memo != phi_memo_.end()) return memo->second;
        if (auto t = tentative_.find(phi); t != tentative_.end()) {
            low_ = std::min(low_, t->second.low);
            return t->second.value;
        }
        if (auto cycle = phis_in_progress_.find(phi); cycle != phis_in_progress_.end()) {
            low_ = std::min(low_, cycle->second);
            return SpValue{}; // cycle: optimistic
        }
        const std::size_t position = phi_stack_.size();
        phi_stack_.push_back(phi);
        phis_in_progress_.emplace(phi, position);
        if (tentative_by_low_.size() <= position) tentative_by_low_.resize(position + 1);
        const std::size_t outer_low = low_;
        low_ = static_cast<std::size_t>(-1);
        SpValue result;
        for (const llvm::Value *in : phi->incoming_values()) result = result.meet(offset(in, 0));
        const std::size_t rests_on = low_;
        phis_in_progress_.erase(phi);
        phi_stack_.pop_back();
        for (const llvm::PHINode *member : tentative_by_low_[position]) tentative_.erase(member);
        tentative_by_low_[position].clear();
        if (rests_on == static_cast<std::size_t>(-1) || rests_on >= position) {
            phi_memo_[phi] = result; // rests on no outer phi
            low_ = outer_low;
        } else {
            tentative_.insert_or_assign(phi, Tentative{result, rests_on});
            tentative_by_low_[rests_on].push_back(phi);
            low_ = std::min(outer_low, rests_on);
        }
        return result;
    }
    // Anything else: not SP-derived when no operand is; otherwise unknown.
    // (Calls return values the callee computed: not the caller's SP.)
    if (llvm::isa<llvm::CallInst>(value)) return SpValue::not_sp();
    if (const auto *inst = llvm::dyn_cast<llvm::Instruction>(value)) {
        for (const llvm::Value *op : inst->operands()) {
            SpValue o = offset(op, depth + 1);
            if (o.kind == SpValue::Const || o.kind == SpValue::Bottom) return SpValue::bottom();
        }
        return SpValue::not_sp();
    }
    return SpValue::bottom();
}

std::optional<std::int64_t> StackPointerAnalysis::known_constant(const llvm::Value *value) const {
    if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(value); c && c->getBitWidth() <= 64)
        return c->getSExtValue();
    if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(value))
        if (auto it = constant_loads_.find(load); it != constant_loads_.end()) return it->second;
    return std::nullopt;
}

bool StackPointerAnalysis::preserves(const llvm::Function *callee, std::uint64_t field, int depth) const {
    if (callee == nullptr || callee->isDeclaration() || depth > kMaxPreservesDepth) return false;
    auto [it, inserted] = preserves_.try_emplace({callee, field}, false);
    if (!inserted) return it->second; // known, or in progress (assumed not)
    const llvm::Value *state = callee->getArg(0);
    const auto begin = static_cast<std::int64_t>(field);
    const std::int64_t end = begin + field_bytes(*callee, field, layout_);
    auto at_field = [&](const llvm::Value *pointer) {
        std::int64_t found = 0;
        const llvm::Value *base = llvm::GetPointerBaseWithConstantOffset(pointer, found, layout_);
        return base == state && static_cast<std::uint64_t>(found) == field;
    };
    // A fault exit (stores, then the runtime's fault call, then ret) never
    // returns to the caller: what it writes is no change the caller sees.
    auto fault_exit = [](const llvm::BasicBlock &block) {
        return llvm::any_of(block, [](const llvm::Instruction &inst) {
            const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
            return call != nullptr && lift::runtime::is_call_to(call->getCalledFunction(), lift::runtime::kFault);
        });
    };
    for (const llvm::BasicBlock &block : *callee) {
        if (fault_exit(block)) continue;
        for (const llvm::Instruction &inst : block) {
            if (is_guest_call(inst)) {
                if (!preserves(llvm::cast<llvm::CallInst>(inst).getCalledFunction(), field, depth + 1)) return false;
                continue;
            }
            // Any write overlapping the field: a store (a wide one from a
            // lower field too), a memset over merged register writes, a
            // runtime call given the State.
            std::optional<StateBytes> written = state_write(inst, state, layout_);
            if (!written || !written->overlaps(begin, end)) continue;
            // Only storing back what the field held (a register flush)
            // leaves it unchanged.
            const auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst);
            const auto *load = store != nullptr ? llvm::dyn_cast<llvm::LoadInst>(store->getValueOperand()) : nullptr;
            if (load == nullptr || !at_field(store->getPointerOperand()) || !at_field(load->getPointerOperand()))
                return false;
        }
    }
    preserves_[{callee, field}] = true;
    return true;
}

void StackPointerAnalysis::compute() {
    using Fields = std::vector<SpValue>; // [0] = SP, then frame registers
    llvm::ReversePostOrderTraversal<const llvm::Function *> order(&fn_);
    std::map<const llvm::BasicBlock *, Fields> in;
    Fields start(1 + frame_fields_.size(), SpValue::not_sp());
    start[0] = SpValue::constant(0); // frame registers hold the caller's values at entry
    in[&fn_.getEntryBlock()] = start;
    for (int round = 0; round < kMaxRounds; ++round) {
        // A round that changes nothing leaves the memo consistent with it.
        phi_memo_.clear();
        bool changed = false;
        for (const llvm::BasicBlock *block : order) {
            auto found = in.find(block);
            if (found == in.end()) continue; // not reached yet
            Fields cur = found->second;
            // Constants stored to State fields in this block, by field.
            struct StoredConstant {
                std::int64_t value;
                std::int64_t bytes; // width of the store
            };
            std::map<std::uint64_t, StoredConstant> constants;
            auto state_field = [&](const llvm::Value *pointer) -> std::optional<std::uint64_t> {
                std::int64_t at = 0;
                const llvm::Value *base = llvm::GetPointerBaseWithConstantOffset(pointer, at, layout_);
                if (base != fn_.getArg(0) || at < 0) return std::nullopt;
                return static_cast<std::uint64_t>(at);
            };
            for (const llvm::Instruction &inst : *block) {
                if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
                    if (auto field = state_field(load->getPointerOperand()))
                        if (auto c = constants.find(*field); c != constants.end())
                            constant_loads_[load] = c->second.value;
                }
                // Any write into the State (a store, a memset over merged
                // register writes, a runtime call given the State) ends the
                // constants it overlaps; a store of a constant starts one.
                if (std::optional<StateBytes> written = state_write(inst, fn_.getArg(0), layout_))
                    std::erase_if(constants, [&](const auto &entry) {
                        const auto at = static_cast<std::int64_t>(entry.first);
                        return written->overlaps(at, at + entry.second.bytes);
                    });
                if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
                    if (auto field = state_field(store->getPointerOperand()))
                        if (auto c = known_constant(store->getValueOperand())) {
                            llvm::TypeSize size = layout_.getTypeStoreSize(store->getValueOperand()->getType());
                            constants[*field] = {*c, static_cast<std::int64_t>(size.getKnownMinValue())};
                        }
                }
                if (is_guest_call(inst)) {
                    const llvm::Function *callee = llvm::cast<llvm::CallInst>(inst).getCalledFunction();
                    std::erase_if(constants, [&](const auto &entry) { return !preserves(callee, entry.first); });
                }
                if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
                    if (auto field = tracked_field(load->getPointerOperand())) {
                        SpValue &slot = loads_[load];
                        SpValue next = slot.meet(cur[*field]);
                        if (!(next == slot)) {
                            slot = next;
                            changed = true;
                        }
                    }
                } else if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
                    if (auto field = tracked_field(store->getPointerOperand()))
                        cur[*field] = offset(store->getValueOperand());
                } else if (is_guest_call(inst)) {
                    calls_[llvm::cast<llvm::CallInst>(&inst)] = cur[0];
                    // Callees pop the return address; frame registers are
                    // callee-saved.
                    cur[0] = cur[0].plus(callee_adjust_);
                } else if (auto owner = lift::runtime::return_site_function(inst)) {
                    // Only this function's own returns (not inlined callees').
                    if (*owner == entry_) returns_[llvm::cast<llvm::CallInst>(&inst)] = cur[0];
                }
            }
            for (const llvm::BasicBlock *succ : llvm::successors(block)) {
                auto [it, inserted] = in.try_emplace(succ, cur);
                if (inserted) {
                    changed = true;
                    continue;
                }
                for (std::size_t i = 0; i < cur.size(); ++i) {
                    SpValue next = it->second[i].meet(cur[i]);
                    if (!(next == it->second[i])) {
                        it->second[i] = next;
                        changed = true;
                    }
                }
            }
        }
        if (!changed) break;
    }
    phi_memo_.clear(); // out of rounds unsettled: later queries start afresh
}

SpValue StackPointerAnalysis::at_returns() const {
    SpValue result;
    for (const auto &[call, value] : returns_) result = result.meet(value);
    return result;
}

} // namespace taroo::analysis
