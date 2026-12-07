// Symbolic transfer functions for one recovered guest block (stage 5).
//
// recover_block_semantics turns the entry state into symbolic inputs
// (ByteStore::begin_semantic_block), then replays the block's handlers one
// after another, forking at each data branch or finite indexed read the way
// explore_paths does. Every finished path becomes a BlockOutcome: its guards,
// the final expression of every byte it wrote, its ordered memory accesses
// and how it left the block. Anything the evaluator could not express is
// recorded as a gap, and such an outcome is not `exact`.

#include "taroo/devirt/block_semantics.hpp"
#include "replay_inputs.hpp"
#include <llvm/IR/LLVMContext.h>
#include <llvm/Support/JSON.h>
#include <llvm/Support/raw_ostream.h>
#include <algorithm>
#include <format>
#include <set>
#if TAROO_HAS_BITWRIGHT
#include <bitwright.hpp>
#endif

namespace taroo::devirt {
Result<BlockSemantics> recover_block_semantics(const HandlerEvaluator &evaluate_handler,
    const image::BinaryImage &image, std::span<const std::uint64_t> handlers,
    ByteStore entry, const BlockSemanticOptions &options) {
    if (!symbolic_evaluation_available())
        return make_error(ErrorCode::Unsupported, "block semantics requires bitwright");
    if (!evaluate_handler || handlers.empty() || !options.max_paths || !options.max_evaluations ||
        !options.finite_word_values || options.finite_word_values > 256 ||
        !options.eval.branch_choices.empty() || !options.eval.indexed_choices.empty() || !options.eval.registers.empty())
        return make_error(ErrorCode::InvalidArgument, "block semantics requires a seeded state, handlers and positive budgets");
    std::vector<SemanticExpression> entry_guards;
#if TAROO_HAS_BITWRIGHT
    try {
#endif
        entry_guards = entry.begin_semantic_block(true, options.finite_word_values);
#if TAROO_HAS_BITWRIGHT
    } catch (const bitwright::Error &error) {
        return make_error(ErrorCode::Incomplete, std::format("semantic entry contract: {}", error.what()));
    }
#endif
    BlockSemantics out;
    out.entry_constants.insert(entry.written().begin(), entry.written().end());
    auto eval = options.eval;
    eval.seed_return_address = false;
    eval.capture_semantics = true;
    eval.capture_register_expressions = false;
    eval.capture_memory_effects = options.capture_memory_effects;
    eval.trace_dispatch_dependencies = true;
    eval.fork_indexed_reads = true;
    llvm::LLVMContext replay_context;
    lift::StateLayout replay_layout(replay_context, arch::RegisterFile::get(image.arch()));
    struct Pending {
        std::size_t handler = 0;
        ByteStore memory;
        EvalOptions eval;
        std::vector<SemanticExpression> guards;
        std::set<std::uint64_t> written;
        std::vector<std::string> gaps;
        std::vector<SemanticMemoryAccess> memory_accesses;
        bool memory_trace_complete = false;
    };
    std::vector<Pending> pending{{0, std::move(entry), eval, std::move(entry_guards), {}, {}, {}, options.capture_memory_effects}};
    auto finish = [&](Pending &path, const EvalResult &result) {
        BlockOutcome outcome;
        outcome.stop = result.stop;
        outcome.next = result.next;
        outcome.dispatch = identify_bytecode_dispatch(result, image);
        outcome.fault = result.fault;
        outcome.fault_divisor_zero = result.fault_divisor_zero;
        outcome.guards = std::move(path.guards);
        outcome.gaps = std::move(path.gaps);
        outcome.memory_accesses = std::move(path.memory_accesses);
        for (auto it = path.written.begin(); it != path.written.end();) {
            const auto first = *it++;
            unsigned bytes = 1;
            while (it != path.written.end() && *it == first + bytes && bytes < 8) { ++it; ++bytes; }
            outcome.effects.push_back({first, bytes, path.memory.semantic_value(first, bytes)});
        }
        outcome.exact = outcome.gaps.empty() &&
            std::ranges::all_of(outcome.guards, [](const auto &guard) { return guard.exact(); }) &&
            std::ranges::all_of(outcome.effects, [](const auto &write) { return write.value.exact(); });
        outcome.memory_trace_complete = outcome.exact && path.memory_trace_complete;
        // One predicate DAG retains sharing between guards from the same
        // replay prefix. Preserve the original exactness decision, including
        // any opaque guard that constant folding could otherwise hide.
        if (auto combined = SemanticExpression::conjunction(outcome.guards))
            outcome.guards = {std::move(*combined)};
        out.outcomes.push_back(std::move(outcome));
    };
    while (!pending.empty()) {
        auto path = std::move(pending.back()); pending.pop_back();
        if (out.evaluations >= options.max_evaluations) {
            EvalResult budget;
            path.gaps.push_back("block evaluation budget exhausted");
            finish(path, budget);
            continue;
        }
        if (auto prepared = detail::prepare_replay_inputs(path.memory, replay_layout, path.eval); !prepared) {
            // Do not build outcome expressions in an already exhausted arena.
            return std::unexpected(prepared.error());
        }
        auto after = path.memory;
        ++out.evaluations;
        auto result = evaluate_handler(handlers[path.handler], after, path.eval);
        if (!result) return std::unexpected(result.error());
        if (result->branches_taken > path.eval.branch_choices.size() ||
            result->indexed_choices_taken > path.eval.indexed_choices.size())
            return make_error(ErrorCode::Internal, "evaluator consumed unavailable semantic choices");
        if (result->stop == EvalStop::DataBranch) {
            if (!result->fork_expression)
                return make_error(ErrorCode::Unsupported, "evaluator did not expose the fork expression");
            const bool indexed = !result->read_choices.empty();
            const auto arms = indexed ? result->read_choices.size() : 2;
            if ((indexed ? result->indexed_choices_taken : result->branches_taken) !=
                (indexed ? path.eval.indexed_choices.size() : path.eval.branch_choices.size()))
                return make_error(ErrorCode::Internal, "semantic fork did not consume its prefix");
            if (pending.size() + out.outcomes.size() + arms > options.max_paths) {
                path.gaps.push_back("block path budget exhausted");
                finish(path, *result);
                continue;
            }
            for (std::size_t arm = arms; arm-- > 0;) {
                auto child = path;
                if (indexed) child.eval.indexed_choices.push_back(static_cast<unsigned>(arm));
                else child.eval.branch_choices.push_back(arm != 0);
                pending.push_back(std::move(child));
            }
            continue;
        }
        path.memory = std::move(after);
        if (result->guards.size() != result->branches_taken + result->indexed_choices_taken)
            return make_error(ErrorCode::Internal, "evaluator did not capture every selected semantic guard");
        path.guards.insert(path.guards.end(), result->guards.begin(), result->guards.end());
        path.gaps.insert(path.gaps.end(), result->semantic_gaps.begin(), result->semantic_gaps.end());
        path.memory_trace_complete &= result->memory_trace_complete;
        for (auto access : result->memory_accesses) {
            access.handler = handlers[path.handler];
            path.memory_accesses.push_back(std::move(access));
        }
        for (const auto &write : result->semantic_writes) {
            if (!write.value) path.gaps.push_back("write has no semantic expression");
            for (unsigned i = 0; i < write.bytes; ++i) path.written.insert(write.address + i);
        }
        if (result->stop == EvalStop::Dispatch && path.handler + 1 < handlers.size()) {
            if (result->next != handlers[path.handler + 1]) {
                path.gaps.push_back("transfer leaves the recovered block before its final instruction");
                finish(path, *result);
            } else {
                ++path.handler;
                path.eval = eval;
                pending.push_back(std::move(path));
            }
            continue;
        }
        const bool fault_exit = result->stop == EvalStop::Fault && options.fault_exits;
        if (result->stop != EvalStop::Dispatch && result->stop != EvalStop::Returned && !fault_exit)
            path.gaps.push_back(std::string(to_string(result->stop)) + ": " + result->detail);
        if (result->stop == EvalStop::Returned && path.handler + 1 < handlers.size())
            path.gaps.push_back("return before the recovered block's final instruction");
        finish(path, *result);
    }
    out.complete = !out.outcomes.empty() && std::ranges::all_of(out.outcomes, [&](const auto &outcome) {
        return outcome.exact && (outcome.stop == EvalStop::Returned || (outcome.stop == EvalStop::Fault && options.fault_exits) ||
                                 (outcome.stop == EvalStop::Dispatch && outcome.next));
    });
    return out;
}

std::string block_semantics_json(const BlockSemantics &semantics, bool shared_expressions) {
    std::string result;
    llvm::raw_string_ostream stream(result);
    llvm::json::OStream json(stream);
    write_block_semantics_json(semantics, json, shared_expressions);
    return result;
}

void write_block_semantics_json(const BlockSemantics &semantics, llvm::json::OStream &json,
                                bool shared_expressions) {
    std::optional<SemanticExpressionJsonWriter> expressions;
    std::optional<SemanticExpressionJsonTable> table;
    if (shared_expressions) table.emplace();
    else expressions.emplace();
    json.object([&] {
        json.attribute("schema", shared_expressions ? "taroo.block_semantics.v2" : "taroo.block_semantics.v1");
        json.attribute("complete", semantics.complete);
        json.attribute("evaluations", semantics.evaluations);
        json.attribute("feasibility", "unchecked");
        json.attributeObject("entry_constants", [&] {
            for (auto [at, value] : semantics.entry_constants) json.attribute(std::format("{:#x}", at), value);
        });
        json.attributeArray("outcomes", [&] {
            for (const auto &outcome : semantics.outcomes) json.object([&] {
                json.attribute("stop", std::string(to_string(outcome.stop)));
                json.attribute("exact", outcome.exact);
                json.attribute("memory_trace_complete", outcome.memory_trace_complete);
                json.attribute("memory_model", "ordered native runtime loads/stores over sequential mapped bytes; source volatility/atomicity not inferred");
                if (outcome.next) json.attribute("next", std::format("{:#x}", *outcome.next));
                if (outcome.stop == EvalStop::Fault) json.attribute("fault", outcome.fault);
                if (outcome.target_block) json.attribute("target_block", *outcome.target_block);
                if (outcome.dispatch) json.attribute("bytecode", std::format("{:#x}", outcome.dispatch->bytecode));
                json.attributeArray("gaps", [&] { for (const auto &gap : outcome.gaps) json.value(gap); });
                auto expression = [&](const SemanticExpression &value) {
                    if (table) table->write_reference(value, json);
                    else expressions->write(value, json);
                };
                json.attributeArray("guards", [&] { for (const auto &guard : outcome.guards) expression(guard); });
                if (outcome.fault_divisor_zero) {
                    json.attributeBegin("fault_divisor_zero"); expression(outcome.fault_divisor_zero); json.attributeEnd();
                }
                json.attributeArray("guard_text", [&] { for (const auto &guard : outcome.guards) json.value(guard.text()); });
                json.attributeArray("effects", [&] {
                    for (const auto &write : outcome.effects) json.object([&] {
                        json.attribute("address", std::format("{:#x}", write.address));
                        json.attribute("bytes", write.bytes);
                        json.attributeBegin("value"); expression(write.value); json.attributeEnd();
                    });
                });
                json.attributeArray("memory_accesses", [&] {
                    for (const auto &access : outcome.memory_accesses) json.object([&] {
                        if (const auto &call = access.call) {
                            json.attribute("kind", call->environment ? "environment" : "call");
                            json.attribute("function", call->function);
                            json.attribute("contract", call->contract);
                            json.attribute("slot", std::format("{:#x}", call->slot));
                            json.attribute("stack_pointer", std::format("{:#x}", call->stack_pointer));
                            json.attribute("return_address", std::format("{:#x}", call->return_address));
                            json.attribute("handler", std::format("{:#x}", access.handler));
                            json.attribute("step", access.step);
                            if (access.instruction) json.attribute("instruction", std::format("{:#x}", *access.instruction));
                            auto registers = [&](const char *key, const auto &values) {
                                json.attributeObject(key, [&] {
                                    for (const auto &[name, value] : values) {
                                        json.attributeBegin(name); expression(value); json.attributeEnd();
                                    }
                                });
                            };
                            registers("arguments", call->arguments);
                            json.attributeBegin("result"); expression(call->result); json.attributeEnd();
                            registers("clobbered", call->clobbered);
                            auto ranges = [&](const char *key, const auto &values) {
                                json.attributeArray(key, [&] {
                                    for (auto [at, bytes] : values) json.object([&] {
                                        json.attribute("address", std::format("{:#x}", at));
                                        json.attribute("bytes", bytes);
                                    });
                                });
                            };
                            ranges("reads", call->reads);
                            ranges("writes", call->writes);
                            return;
                        }
                        json.attribute("kind", access.write ? "write" : "read");
                        json.attribute("address", std::format("{:#x}", access.address));
                        json.attribute("bytes", access.bytes);
                        json.attribute("handler", std::format("{:#x}", access.handler));
                        json.attribute("step", access.step);
                        if (access.instruction) json.attribute("instruction", std::format("{:#x}", *access.instruction));
                        json.attributeBegin("value"); expression(access.value); json.attributeEnd();
                    });
                });
            });
        });
        if (table) {
            json.attributeBegin("expression_table"); table->write_table(json); json.attributeEnd();
        }
    });
}
} // namespace taroo::devirt
