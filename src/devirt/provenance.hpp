#pragma once

// Which input reads fed a handler's dispatch target (EvalOptions::
// trace_dispatch_dependencies). The evaluator reports each instruction it
// runs to DispatchProvenance, which keeps, per value and per memory byte, the
// set of initial reads it depends on. identify_bytecode_dispatch
// (guest_cfg.cpp) uses the result (EvalResult::dispatch_sources) to tell the
// bytecode byte from the dispatch table.

#include "taroo/devirt/eval.hpp"
#include <llvm/ADT/SmallBitVector.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <functional>

namespace taroo::devirt {

// Dynamic dependency slice, independent of concrete folding and symbolic
// simplification. Each byte store kills the preceding dependency at that byte.
// Initial reads become roots; later loads see the roots of the latest store.
class DispatchProvenance {
    using Bits = llvm::SmallBitVector;
    llvm::DenseMap<const llvm::Value *, Bits> values_;
    // Compiler-local buffers and guest addresses occupy distinct spaces.
    // Use an unsigned namespace tag so DenseMap's sentinel pairs cannot collide
    // with valid guest/local bytes, including UINT64_MAX and UINT64_MAX - 1.
    llvm::DenseMap<std::pair<unsigned, std::uint64_t>, Bits> memory_;
    std::vector<EvalReadOrigin> roots_;
    Bits control_;

    static void join(Bits &into, const Bits &from) {
        // Dependencies are usually sparse, including when the destination has
        // spilled to a large vector. Do not scan every small-vector bit.
        if (into.size() < from.size()) into.resize(from.size());
        for (auto bit : from.set_bits()) into.set(bit);
    }
    const Bits &value(const llvm::Value *v) const {
        static const Bits empty;
        auto it = values_.find(v);
        return it == values_.end() ? empty : it->second;
    }
    static std::optional<std::uint64_t> pc(const llvm::Instruction &inst) {
        if (auto *md = inst.getMetadata("taroo.pc"); md && md->getNumOperands())
            if (auto *value = llvm::dyn_cast<llvm::ConstantAsMetadata>(md->getOperand(0)))
                if (auto *integer = llvm::dyn_cast<llvm::ConstantInt>(value->getValue()))
                    return integer->getZExtValue();
        return std::nullopt;
    }
public:
    using Resolve = std::function<std::optional<std::uint64_t>(const llvm::Value *)>;
    using IsLocal = std::function<bool(const llvm::Value *)>;

    void branch(const llvm::Value *condition) { join(control_, value(condition)); }

    void observe(const llvm::Instruction &inst, const llvm::BasicBlock *from,
                 const Resolve &resolve, const IsLocal &is_local, const ByteStore &memory, const EvalOptions &options,
                 const EvalResult &result, std::uint64_t state_size) {
        Bits deps = control_;
        if (auto *phi = llvm::dyn_cast<llvm::PHINode>(&inst)) {
            if (from) join(deps, value(phi->getIncomingValueForBlock(from)));
            values_[phi] = std::move(deps);
            return;
        }
        for (const auto &operand : inst.operands()) join(deps, value(operand.get()));
        auto read = [&](std::uint64_t at, unsigned bytes, bool local = false) {
            bool initial = false;
            for (unsigned i = 0; i < bytes; ++i) initial |= !memory_.contains({local, at + i});
            if (initial && !local) {
                const auto id = roots_.size();
                const bool state = at >= options.state_base && at - options.state_base < state_size;
                roots_.push_back({at, bytes, memory.read(at, bytes), pc(inst), state,
                    !state && memory.image() && memory.image()->is_mapped(at), {}});
                for (auto bit : deps.set_bits())
                    if (roots_[bit].image)
                        roots_.back().address_image_reads.emplace_back(roots_[bit].address, roots_[bit].bytes);
                Bits root(id + 1);
                root.set(id);
                for (unsigned i = 0; i < bytes; ++i)
                    memory_.try_emplace(std::make_pair(local, at + i), root);
            }
            for (unsigned i = 0; i < bytes; ++i)
                if (auto found = memory_.find({local, at + i}); found != memory_.end()) join(deps, found->second);
        };
        auto write = [&](std::uint64_t at, unsigned bytes, bool local = false) {
            for (unsigned i = 0; i < bytes; ++i) memory_[{local, at + i}] = deps;
        };
        if (auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
            if (auto at = resolve(load->getPointerOperand()); at && load->getType()->isIntegerTy())
                read(*at, (load->getType()->getIntegerBitWidth() + 7) / 8, is_local(load->getPointerOperand()));
        } else if (auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
            if (auto at = resolve(store->getPointerOperand()); at && store->getValueOperand()->getType()->isIntegerTy())
                write(*at, (store->getValueOperand()->getType()->getIntegerBitWidth() + 7) / 8, is_local(store->getPointerOperand()));
        } else if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
            if (auto *fn = call->getCalledFunction()) {
                if (fn->getName() == "__taroo_read" || fn->getName() == "__taroo_write") {
                    const auto at = resolve(call->getArgOperand(1)), buffer = resolve(call->getArgOperand(2)),
                               count = resolve(call->getArgOperand(3));
                    if (at && buffer && count && *count <= 64 && is_local(call->getArgOperand(2))) {
                        const auto bytes = static_cast<unsigned>(*count);
                        if (fn->getName() == "__taroo_read") {
                            read(*at, bytes);
                            write(*buffer, bytes, true);
                        } else {
                            read(*buffer, bytes, true);
                            write(*at, bytes);
                        }
                    }
                }
                const bool reading = fn->getName().starts_with("__taroo_read_");
                const bool writing = fn->getName().starts_with("__taroo_write_");
                if (reading || writing) {
                    const auto type = reading ? call->getType() : call->getArgOperand(2)->getType();
                    const auto bytes = (type->getIntegerBitWidth() + 7) / 8;
                    if (auto at = resolve(call->getArgOperand(1))) {
                        if (reading) read(*at, bytes); else write(*at, bytes);
                    } else if (reading && !result.indexed_reads.empty()) {
                        const auto &indexed = result.indexed_reads.back();
                        if (indexed.selected) read(indexed.addresses[*indexed.selected], bytes);
                        else for (auto at : indexed.addresses) read(at, bytes);
                    }
                }
            }
        }
        if (!inst.getType()->isVoidTy()) values_[&inst] = std::move(deps);
    }

    std::vector<EvalReadOrigin> sources(const llvm::Value *target) const {
        auto deps = value(target);
        join(deps, control_);
        std::vector<EvalReadOrigin> out;
        for (auto bit : deps.set_bits()) out.push_back(roots_[bit]);
        return out;
    }
};

} // namespace taroo::devirt
