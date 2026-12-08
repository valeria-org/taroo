// Core partial evaluator loop (Evaluator::run, finish, phi_incoming,
// assign_phi, step), diagnostics, and public entry points (evaluate,
// detail::evaluate_native_entry).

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

// ── entry points & block execution ──

Result<EvalResult> Evaluator::run() {
#if TAROO_HAS_BITWRIGHT
    if (!memory_.symbolic_arena_) memory_.symbolic_arena_ = std::make_shared<SymbolicArena>();
    locals_.symbolic_arena_ = memory_.symbolic_arena_;
    out_.memory_trace_complete = options_.capture_semantics && options_.capture_memory_effects;
#endif
    // The State lives at a fixed place in the evaluator's address space,
    // so a getelementptr on it is just arithmetic.
    for (const auto &[reg, value] : options_.registers) {
        const std::uint64_t bytes = layout_.store_size_of(reg);
        memory_.write(options_.state_base + layout_.offset_of(reg),
                      static_cast<unsigned>(std::min<std::uint64_t>(bytes, 8)), value);
    }
    if (options_.return_address && options_.seed_return_address) {
        const std::uint32_t sp = layout_.registers().stack_pointer();
        if (auto at = memory_.read(options_.state_base + layout_.offset_of(sp), 8))
            memory_.write(*at, 8, *options_.return_address);
    }
    set(fn_.getArg(0), llvm::APInt(64, options_.state_base));
    // The memory token is not an address; nothing may dereference it.
    set(fn_.getArg(1), llvm::APInt(64, 0));

    const llvm::BasicBlock *block = &fn_.getEntryBlock();
    const llvm::BasicBlock *from = nullptr;
    while (block != nullptr) {
        if (out_.steps >= options_.max_steps) {
            out_.stop = EvalStop::Budget;
            return finish();
        }
        auto next = step(*block, from);
        if (!next) return std::unexpected(next.error());
        const auto *successor = *next && !from && block == &fn_.getEntryBlock() && native_entry_
            ? native_entry_ : *next;
        from = block;
        block = successor;
    }
    return finish();
}

Result<EvalResult> Evaluator::finish() {
    out_.memory_trace_complete &= out_.semantic_gaps.empty() &&
        (out_.stop == EvalStop::Dispatch || out_.stop == EvalStop::Returned);
    const std::size_t count = layout_.registers().registers().size();
#if TAROO_HAS_BITWRIGHT
    if (options_.normalize_state_at_boundaries &&
        (out_.stop == EvalStop::Dispatch || out_.stop == EvalStop::Returned)) {
        for (std::uint32_t reg = 0; reg < count; ++reg) {
            const auto bytes = layout_.store_size_of(reg);
            if (!bytes || bytes > 64) continue;
            const auto at = options_.state_base + layout_.offset_of(reg);
            const auto first = memory_.symbolic_bytes_.lower_bound(at);
            // Avoid materializing untouched registers as fresh inputs.
            if (first == memory_.symbolic_bytes_.end() || first->first >= at + bytes) continue;
            const auto original = read_expression(at, static_cast<unsigned>(bytes));
            // The purpose is to compact carried expressions, not to spend
            // the solver budget proving every volatile register constant.
            // Address/branch resolution still uses the configured prover.
            const auto normalized = normalize(original, false);
            if (!normalized || normalized == original) continue;
            memory_.write_bits(at, arena().known(normalized), "normalized register state");
            write_expression(at, static_cast<unsigned>(bytes), normalized);
            // The representation changed, but every expression still denotes
            // the same bits under the already recorded path constraints.
            specialized_.clear();
            facts_.reset();
        }
    }
#endif
    for (std::uint32_t reg = 0; reg < count; ++reg) {
        const std::uint64_t bytes = layout_.store_size_of(reg);
        if (bytes == 0 || bytes > 8) continue; // a vector: not a number here
        const std::uint64_t at = options_.state_base + layout_.offset_of(reg);
#if TAROO_HAS_BITWRIGHT
        if (options_.capture_semantics && options_.capture_register_expressions)
            out_.register_expressions.emplace(reg, snapshot(read_expression(at, static_cast<unsigned>(bytes))));
        // Ordinary data stores keep expressions lazy. At the function
        // return, expose constants proved by those expressions as outputs,
        // just as address/branch resolution does during the walk.
        if (out_.stop == EvalStop::Returned && !memory_.read(at, static_cast<unsigned>(bytes)) &&
            memory_.symbolic_bytes_.contains(at)) {
            const auto expression = read_expression(at, static_cast<unsigned>(bytes));
            const auto known = arena().known_with_indices(expression, memory_.symbolic_indices_);
            if (known.isConstant()) memory_.write(at, static_cast<unsigned>(bytes), known.getConstant().getZExtValue());
        }
#endif
        if (auto value = memory_.read(at, static_cast<unsigned>(bytes)))
            out_.registers[reg] = *value;
        else if (std::string_view source = memory_.source(at); !source.empty())
            out_.symbolic_registers[reg] = std::string(source);
    }
    return out_;
}


Evaluator::PhiIncoming Evaluator::phi_incoming(const llvm::PHINode &phi, const llvm::BasicBlock *from) {
    PhiIncoming incoming;
    if (!from) return incoming;
    const llvm::Value *value = phi.getIncomingValueForBlock(from);
    if (phi.getType()->isIntegerTy()) {
#if TAROO_HAS_BITWRIGHT
        incoming.expression = expression(value);
#endif
        incoming.known = bits(value);
    }
#if TAROO_HAS_BITWRIGHT
    else if (fp_format(phi.getType())) incoming.expression = expression(value);
#endif
    else incoming.value = get(value);
    return incoming;
}

void Evaluator::assign_phi(const llvm::PHINode &phi, const llvm::BasicBlock *from, const PhiIncoming &incoming) {
    if (from && phi.getType()->isIntegerTy()) {
        set_bits(&phi, incoming.known);
#if TAROO_HAS_BITWRIGHT
        expressions_[&phi] = incoming.expression;
#endif
    }
#if TAROO_HAS_BITWRIGHT
    else if (from && fp_format(phi.getType())) set_floating(phi, incoming.expression);
#endif
    else set(&phi, incoming.value);
}

// One block, to its successor. nullptr ends the run.
Result<const llvm::BasicBlock *> Evaluator::step(const llvm::BasicBlock &block,
                                                 const llvm::BasicBlock *from) {
    auto trace = [&](const llvm::Instruction &inst) {
        if (!options_.trace_dispatch_dependencies) return;
        provenance_.observe(inst, from, [&](const llvm::Value *v) -> std::optional<std::uint64_t> {
            auto n = get(v);
            return n && n->getBitWidth() <= 64 ? std::optional(n->getZExtValue()) : std::nullopt;
        }, [&](const llvm::Value *v) { return local_base(v) != nullptr; },
           memory_, options_, out_, layout_.size());
    };
    // A block's phis take their incoming values in parallel, as they
    // were on leaving `from`. A phi reading another phi of this block (a
    // loop header that swaps or rotates values) must not see that phi's
    // new value, so capture those incoming values before assigning any.
    using ParallelPhi = std::pair<const llvm::PHINode *, PhiIncoming>;
    std::vector<ParallelPhi> parallel_phis;
    if (from)
        for (const llvm::PHINode &phi : block.phis())
            if (const auto *source = llvm::dyn_cast<llvm::PHINode>(phi.getIncomingValueForBlock(from));
                source && source->getParent() == &block)
                parallel_phis.emplace_back(&phi, phi_incoming(phi, from));
    for (const llvm::Instruction &inst : block) {
        ++out_.steps;
        if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(&inst)) {
            const auto parallel = std::ranges::find(parallel_phis, phi, &ParallelPhi::first);
            assign_phi(*phi, from, parallel != parallel_phis.end() ? parallel->second : phi_incoming(*phi, from));
            trace(inst);
            continue;
        }
        if (const auto *ret = llvm::dyn_cast<llvm::ReturnInst>(&inst)) {
            Val value = ret->getReturnValue() == nullptr ? std::nullopt
                                                         : resolve(ret->getReturnValue());
            if (!value) {
#if TAROO_HAS_BITWRIGHT
                if (ret->getReturnValue() && memory_.image()) {
                    const auto target = arena().simplify(expression(ret->getReturnValue()));
                    const auto binding = arena().import_slots.find(target.raw());
                    if (binding != arena().import_slots.end()) {
                        const auto *import = memory_.image()->import_at_slot(binding->second);
                        if (options_.model_external_calls && import &&
                            external_call(*import, binding->second, inst))
                            return nullptr;
                        out_.stop = EvalStop::Import;
                        out_.import_slot = binding->second;
                        out_.detail = std::format("{}!{} via slot {:#x} at {}",
                            import->module, import->name, binding->second, address_of(inst));
                        if (options_.trace_dispatch_dependencies)
                            out_.dispatch_sources = provenance_.sources(ret->getReturnValue());
                        return nullptr;
                    }
                }
                if (choose_dispatch(*ret, value)) return nullptr;
#endif
                if (!value) {
                    out_.stop = EvalStop::Unknown;
                    out_.detail =
                        std::format("the dispatch target is not determined, at {}: from {}",
                                    address_of(inst), explain(ret->getReturnValue()));
                    if (ret->getReturnValue()) {
                        const auto known = bits(ret->getReturnValue());
                        if (known.getBitWidth() <= 64)
                            out_.detail += std::format(" (known zero {:#x}, one {:#x})",
                                                       known.Zero.getZExtValue(), known.One.getZExtValue());
                    }
                    return nullptr;
                }
            }
            const std::uint64_t target = value->getLimitedValue();
            if (target == ~0ull) {
                out_.stop = EvalStop::Fault;
                return nullptr;
            }
            out_.stop = options_.return_address && target == *options_.return_address
                            ? EvalStop::Returned
                            : EvalStop::Dispatch;
            out_.next = target;
            if (options_.trace_dispatch_dependencies)
                out_.dispatch_sources = provenance_.sources(ret->getReturnValue());
            return nullptr;
        }
        if (const auto *branch = llvm::dyn_cast<llvm::BranchInst>(&inst)) {
            if (branch->isUnconditional()) return branch->getSuccessor(0);
            const auto branch_pc = pc_of(inst);
            const auto branch_visit = branch_pc ? ++out_.conditional_branch_visits[*branch_pc] : 0;
#if TAROO_HAS_BITWRIGHT
            last_condition_ = branch->getCondition();
#endif
            if (options_.trace_dispatch_dependencies) provenance_.branch(branch->getCondition());
            Val cond = resolve(branch->getCondition());
            const bool positional_choice = out_.branches_taken < options_.branch_choices.size();
            std::optional<bool> supplied_choice;
            if (positional_choice) supplied_choice = options_.branch_choices[out_.branches_taken];
            else if (auto pc = pc_of(inst)) {
                if (auto found = options_.branch_choices_at_visit.find({*pc, branch_visit});
                    found != options_.branch_choices_at_visit.end()) supplied_choice = found->second;
                else if (auto found = options_.branch_choices_at.find(*pc);
                    found != options_.branch_choices_at.end()) supplied_choice = found->second;
            }
#if TAROO_HAS_BITWRIGHT
            bw::Expr normalized_condition;
            if (!cond && options_.normalize_expressions) {
                if (defined_machine_value(branch->getCondition())) {
                    normalized_condition = normalize(
                        specialize(arena().simplify(expression(branch->getCondition()))),
                        // Supplied choices are explicitly guarded replay
                        // assumptions. Spend solver work on the new fork;
                        // do not re-prove the entire replay prefix.
                        !supplied_choice.has_value());
                    // An earlier replay guard can have a different raw
                    // DAG but the same normalized predicate. These facts
                    // belong to this ByteStore path, never to the arena.
                    // Rebuilding an expression from specialized operands
                    // does not rule out matching a compound guard root.
                    // Bypass the "already fixed" cache for this fresh
                    // canonical form and apply equalities in path order.
                    auto under_guards = normalized_condition;
                    for (const auto &[id, chosen] : memory_.symbolic_bindings_) {
                        auto predicate = arena().context.wrap(id);
                        under_guards = arena().context.substitute(under_guards,
                            {{predicate, predicate.constant(chosen)}});
                    }
                    if (auto constant = under_guards.value())
                        cond = SymbolicArena::integer(*constant);
                }
            }
#endif
            const bool trace_branch = branch_pc && options_.trace_branch_addresses.contains(*branch_pc);
            if (trace_branch && out_.conditional_branch_trace.size() >= 256)
                out_.conditional_branch_trace_truncated = true;
            if (trace_branch && out_.conditional_branch_trace.size() < 256) {
                ConditionalBranchTrace event;
                event.instruction = *branch_pc;
                event.visit = branch_visit;
                event.step = out_.steps;
                if (cond) event.resolved = !cond->isZero();
                event.supplied = supplied_choice;
                event.taken = event.resolved ? event.resolved : supplied_choice;
#if TAROO_HAS_BITWRIGHT
                if (options_.capture_semantics) {
                    event.condition = snapshot(expression(branch->getCondition()));
                    if (!cond && supplied_choice) event.guard_index = out_.guards.size();
                }
#endif
                out_.conditional_branch_trace.push_back(std::move(event));
            }
            if (!cond) {
                // Not the protector's doing: a branch the evaluator
                // cannot decide is one the guest's own data decides. Both
                // arms are ordinary addresses, so a caller can ask for
                // either without the condition ever being solved.
                if (supplied_choice) {
                    const bool take = *supplied_choice;
#if TAROO_HAS_BITWRIGHT
                    const auto condition = expression(branch->getCondition());
                    if (options_.capture_semantics) {
                        out_.guards.push_back(snapshot(take ? condition : ~condition));
                    }
                    if (condition && snapshot(condition).exact() &&
                        defined_machine_value(branch->getCondition())) {
                        record_checked_predicate(branch->getCondition(), condition, take ? 1 : 0);
                        memory_.symbolic_bindings_.emplace_back(condition.raw(), take ? 1 : 0);
                        if (normalized_condition)
                            memory_.symbolic_bindings_.emplace_back(normalized_condition.raw(), take ? 1 : 0);
                        constrain(condition, take ? 1 : 0);
                        constrain_branch_equality(branch->getCondition(), condition, take);
                    }
#endif
                    if (positional_choice) ++out_.branches_taken;
                    else out_.address_choices_taken.emplace_back(*pc_of(inst), take);
                    return branch->getSuccessor(take ? 0 : 1);
                }
                out_.stop = EvalStop::DataBranch;
#if TAROO_HAS_BITWRIGHT
                if (options_.capture_semantics) out_.fork_expression = snapshot(expression(branch->getCondition()));
#endif
                out_.branch_address = pc_of(inst);
                out_.branch_visit = branch_visit;
                out_.detail = std::format("at {}: from {}", address_of(inst),
                                          explain(branch->getCondition()));
                return nullptr;
            }
            return branch->getSuccessor(cond->isZero() ? 1 : 0);
        }
        if (const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
            if (auto ok = visit_call(*call); !ok) return std::unexpected(ok.error());
            trace(inst);
            if (out_.stop != EvalStop::Budget) return nullptr;
            continue;
        }
        if (auto ok = visit(inst); !ok) return std::unexpected(ok.error());
        trace(inst);
        if (out_.stop != EvalStop::Budget) return nullptr;
    }
    out_.stop = EvalStop::Unsupported;
    out_.detail = "a block with no terminator";
    return nullptr;
}

// ── address space, locals & diagnostics ──

std::optional<std::uint64_t> Evaluator::pc_of(const llvm::Instruction &inst) const {
    if (const llvm::MDNode *md = inst.getMetadata("taroo.pc"))
        if (md->getNumOperands() > 0)
            if (const auto *value = llvm::dyn_cast<llvm::ValueAsMetadata>(md->getOperand(0)))
                if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(value->getValue()))
                    return c->getZExtValue();
    return std::nullopt;
}

std::string Evaluator::address_of(const llvm::Instruction &inst) const {
    auto pc = pc_of(inst);
    return pc ? std::format("{:#x}", *pc) : "?";
}

// Why a value came out unknown: the first thing on the way to it that
// produced an unknown from nothing unknown -- a load of memory nothing
// determined, or a call the evaluator does not model.
std::string Evaluator::explain(const llvm::Value *value, int depth) {
    if (depth > 64 || value == nullptr) return "?";
    const auto *inst = llvm::dyn_cast<llvm::Instruction>(value);
    if (inst == nullptr) return "a value with no definition";
    for (const llvm::Use &use : inst->operands()) {
        const llvm::Value *operand = use.get();
        if (!llvm::isa<llvm::Instruction>(operand)) continue;
        if (auto it = values_.find(operand); it != values_.end() && !it->second)
            return explain(operand, depth + 1);
    }
    // A load or a runtime read of memory the guest's data reached: keep
    // going, through what wrote that memory.
    std::optional<std::uint64_t> from;
    if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(inst)) {
        if (Val address = get(load->getPointerOperand())) from = address->getLimitedValue();
    } else if (const auto *call = llvm::dyn_cast<llvm::CallInst>(inst)) {
        if (auto access = lift::runtime::match_scalar_access(*call); access && access->is_read())
            if (Val address = get(access->address)) from = address->getLimitedValue();
    }
    if (from)
        if (std::string_view source = memory_.source(*from); !source.empty())
            return std::string(source);

    std::string what = inst->getOpcodeName();
    if (const auto *call = llvm::dyn_cast<llvm::CallInst>(inst))
        if (const llvm::Function *callee = call->getCalledFunction())
            what = callee->getName().str();
    return std::format("{} at {}", what, address_of(*inst));
}

// Records where an unknown came from, the first time each place does it.
void Evaluator::note_unknown(const std::string &why) {
    if (out_.unknown_roots.size() >= 16) return;
    for (const std::string &seen : out_.unknown_roots)
        if (seen == why) return;
    out_.unknown_roots.push_back(why);
}

void Evaluator::unsupported(const llvm::Instruction &inst, std::string_view what) {
    out_.stop = EvalStop::Unsupported;
    out_.detail = std::format("{} at {}", what, address_of(inst));
}


// ── public entry points ──

Result<EvalResult> evaluate(const llvm::Function &fn, const lift::StateLayout &layout,
                            ByteStore &memory, const EvalOptions &options) {
    return detail::evaluate_native_entry(fn, layout, memory, options, nullptr);
}

Result<EvalResult> detail::evaluate_native_entry(const llvm::Function &fn, const lift::StateLayout &layout,
                                                 ByteStore &memory, const EvalOptions &options,
                                                 const llvm::BasicBlock *entry) {
    if (fn.isDeclaration())
        return make_error(ErrorCode::InvalidArgument, "the region function has no body");
    if (fn.arg_size() != 2)
        return make_error(ErrorCode::InvalidArgument, "not a region function");
    if (options.fork_indexed_reads && !symbolic_evaluation_available())
        return make_error(ErrorCode::Unsupported, "indexed-read forks require bitwright");
    if (entry) {
        const auto &start = fn.getEntryBlock();
        const auto *branch = llvm::dyn_cast<llvm::BranchInst>(start.getTerminator());
        if (entry->getParent() != &fn || entry == &start || !entry->phis().empty() ||
            start.size() != 1 || !branch || !branch->isUnconditional())
            return make_error(ErrorCode::InvalidArgument, "invalid shared native entry");
    }
    Evaluator evaluator(fn, layout, memory, options, entry);
#if TAROO_HAS_BITWRIGHT
    try {
        return evaluator.run();
    } catch (const bw::Error &error) {
        return make_error(ErrorCode::Unsupported, std::format("symbolic evaluation: {}", error.what()));
    }
#else
    return evaluator.run();
#endif
}

} // namespace taroo::devirt
