// Recovering the guest program's control-flow graph (stage 4).
//
// Two algorithms share the name recover_guest_cfg:
//  - Trace projection folds an exploration path tree (explore.hpp) and its
//    per-handler observations into guest instructions.
//  - The abstract worklist (the main one) evaluates handler after handler
//    from the entry. States are kept per guest location -- the handler, the
//    bytecode location identify_bytecode_dispatch names, and for native
//    helpers the last bytecode context -- and partitioned further by the
//    concrete pointer-like words in memory. A revisit joins the new state
//    into the old one (ByteStore::widen_with, capped on loop back edges) and
//    re-queues it when it changed, until nothing changes or a budget runs
//    out. A data fork replays the handler once per arm.
// form_blocks then groups instructions into maximal basic blocks, and
// guest_cfg_json / guest_cfg_dot serialize the result.
//
// The first part of this file, GuestFailureDiagnosticBuilder, and the
// allocation profiles are optional, read-only diagnostics: they never choose
// or merge a recovery state.

#include "taroo/devirt/guest_cfg.hpp"
#include "replay_inputs.hpp"
#include "symbolic.hpp"
#include <llvm/Support/JSON.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/IR/LLVMContext.h>
#include <algorithm>
#include <deque>
#include <chrono>
#include <format>
#include <set>
#include <tuple>
#include <charconv>
#include <ranges>

namespace taroo::devirt {

// This inspector reads existing nodes/byte definitions only. In particular it
// must not call semantic_value, specialize, finite, known or exact: diagnostic
// allocation in the shared symbolic arena could change recovery's node budget.
struct GuestFailureDiagnosticBuilder {
    static constexpr std::size_t max_records = 16, max_nodes = 256, max_bytes = 128, max_reads = 16;
    static void write_effects(llvm::json::OStream &json, const EvalResult &result) {
        json.attribute("reads_truncated", result.reads.size() > 16);
        json.attributeArray("reads", [&] {
            const auto first = result.reads.size() > 16 ? result.reads.size() - 16 : 0;
            for (auto i = first; i < result.reads.size(); ++i) json.object([&] {
                json.attribute("address", std::format("{:#x}", result.reads[i].first));
                json.attribute("bytes", result.reads[i].second);
            });
        });
        json.attribute("writes_truncated", result.writes.size() > 16);
        json.attributeArray("writes", [&] {
            for (const auto &write : result.writes | std::views::take(16)) json.object([&] {
                json.attribute("address", std::format("{:#x}", write.address));
                json.attribute("bytes", write.bytes);
                if (write.value) json.attribute("value", std::format("{:#x}", *write.value));
                else json.attribute("source", write.symbolic.substr(0, 160));
            });
        });
        json.attribute("indexed_writes_truncated", result.indexed_writes.size() > 16);
        json.attributeArray("indexed_writes", [&] {
            for (const auto &write : result.indexed_writes | std::views::take(16)) json.object([&] {
                json.attribute("bytes", write.bytes);
                if (write.selected) {
                    json.attribute("selected", *write.selected);
                    if (*write.selected < write.addresses.size())
                        json.attribute("selected_address", std::format("{:#x}", write.addresses[*write.selected]));
                }
                json.attribute("addresses_truncated", write.addresses.size() > 16);
                json.attributeArray("addresses", [&] {
                    for (auto at : write.addresses | std::views::take(16)) json.value(std::format("{:#x}", at));
                });
            });
        });
    }
    static std::string capture_join(const ByteStoreJoinObservation &event,
        std::size_t instruction_id, std::size_t partition, std::uint64_t epoch,
        std::uint64_t evaluation, const GuestInstruction &instruction,
        std::optional<std::uint64_t> frame, std::optional<std::size_t> predecessor,
        bool overflow, const EvalResult *producer) {
        std::string text;
        llvm::raw_string_ostream stream(text);
        llvm::json::OStream json(stream);
#if TAROO_HAS_BITWRIGHT
        using Root = std::pair<std::size_t, std::uint64_t>;
        std::vector<std::shared_ptr<SymbolicArena>> arenas;
        std::vector<Root> roots;
        auto reference = [&](const SemanticExpression &value) {
            if (!value) { json.value(nullptr); return; }
            auto found = std::ranges::find(arenas, value.arena_);
            if (found == arenas.end()) { arenas.push_back(value.arena_); found = arenas.end() - 1; }
            const auto index = static_cast<std::size_t>(found - arenas.begin());
            roots.emplace_back(index, value.id_);
            json.object([&] { json.attribute("arena", index); json.attribute("id", value.id_); });
        };
#endif
        auto finite = [&](const auto &values) {
            if (!values) { json.value(nullptr); return; }
            json.array([&] { for (auto value : *values | std::views::take(16)) json.value(std::format("{:#x}", value)); });
        };
        auto finite_metadata = [&](std::string_view name, const auto &values) {
            json.attributeBegin(std::string(name) + "_count");
            if (values) json.value(values->size()); else json.value(nullptr);
            json.attributeEnd();
            json.attribute(std::string(name) + "_truncated", values && values->size() > 16);
        };
        json.object([&] {
            json.attribute("schema", "taroo.guest_join.v1");
            json.attribute("instruction", instruction_id); json.attribute("partition", partition);
            json.attribute("epoch", epoch); json.attribute("evaluation", evaluation);
            json.attribute("handler", std::format("{:#x}", instruction.handler));
            if (frame) json.attribute("frame_rsp", std::format("{:#x}", *frame));
            if (predecessor) json.attribute("predecessor", *predecessor);
            if (producer) json.attributeObject("predecessor_effects", [&] { write_effects(json, *producer); });
            json.attribute("overflow_merge", overflow);
            if (instruction.location) json.attributeObject("location", [&] {
                json.attribute("bytecode", std::format("{:#x}", instruction.location->bytecode));
                json.attribute("table", std::format("{:#x}", instruction.location->table));
                json.attribute("opcode", instruction.location->opcode);
            });
            if (instruction.context) json.attributeObject("context", [&] {
                json.attribute("bytecode", std::format("{:#x}", instruction.context->bytecode));
                json.attribute("table", std::format("{:#x}", instruction.context->table));
                json.attribute("opcode", instruction.context->opcode);
            });
            json.attribute("address", std::format("{:#x}", event.address));
            json.attribute("bytes", 8);
            json.attribute("drop_bindings", event.drop_bindings);
            json.attribute("left_expression_dropped", event.left_expression_dropped);
            json.attribute("finite_domain_dropped", event.finite_domain_dropped);
            json.attribute("decision", std::string(event.decision));
            auto operand = [&](const char *name, const llvm::KnownBits &known,
                const SemanticExpression &raw, const SemanticExpression &normalized,
                const auto &values, const auto &normalized_values,
                const auto &raw_values, const auto &stored_values, bool raw_evaluated, const auto &bytes) {
                json.attributeObject(name, [&] {
                    json.attribute("known_zero", std::format("{:#x}", known.Zero.getZExtValue()));
                    json.attribute("known_one", std::format("{:#x}", known.One.getZExtValue()));
                    json.attribute("raw_stage", "after existing path specialization, before existing simplify");
                    if (raw_evaluated) { json.attributeBegin("raw_finite"); finite(raw_values); json.attributeEnd(); }
                    else json.attribute("raw_finite", "not_evaluated");
                    json.attribute("raw_finite_evaluated", raw_evaluated);
                    finite_metadata("raw_finite", raw_values);
                    json.attributeBegin("stored_finite"); finite(stored_values); json.attributeEnd();
                    finite_metadata("stored_finite", stored_values);
                    json.attribute("finite_basis", stored_values
                        ? normalized_values || raw_values ? "stored_word_domain_intersection" : "stored_word_domain"
                        : raw_evaluated
                        ? raw_values ? normalized_values ? "raw_normalized_intersection" : "raw_expression" : "normalized_expression"
                        : normalized ? "normalized_expression" : "known_bits_cube");
                    json.attributeBegin("normalized_finite"); finite(normalized_values); json.attributeEnd();
                    finite_metadata("normalized_finite", normalized_values);
#if TAROO_HAS_BITWRIGHT
                    json.attributeBegin("raw"); reference(raw); json.attributeEnd();
                    json.attributeBegin("normalized"); reference(normalized); json.attributeEnd();
#endif
                    json.attributeBegin("finite"); finite(values); json.attributeEnd();
                    finite_metadata("finite", values);
                    json.attributeArray("raw_bytes", [&] {
                        for (unsigned i = 0; i < 8; ++i) json.object([&] {
                            const auto &byte = bytes[i];
                            json.attribute("address", std::format("{:#x}", event.address + i));
                            if (byte.value) json.attribute("value", *byte.value);
                            json.attribute("known_zero", byte.known_zero); json.attribute("known_one", byte.known_one);
                            json.attribute("source", byte.source);
#if TAROO_HAS_BITWRIGHT
                            if (byte.expression) {
                                json.attributeBegin("expression"); reference(byte.expression); json.attributeEnd();
                                json.attribute("offset", byte.offset);
                            }
#endif
                        });
                    });
                });
            };
            operand("left", event.left, event.left_raw, event.left_normalized, event.left_values,
                event.left_normalized_values, event.left_raw_values, event.left_stored_values, event.left_raw_finite_evaluated, event.left_bytes);
            operand("right", event.right, event.right_raw, event.right_normalized, event.right_values,
                event.right_normalized_values, event.right_raw_values, event.right_stored_values, event.right_raw_finite_evaluated, event.right_bytes);
            json.attributeObject("result", [&] {
                json.attribute("known_zero", std::format("{:#x}", event.joined.Zero.getZExtValue()));
                json.attribute("known_one", std::format("{:#x}", event.joined.One.getZExtValue()));
                json.attribute("retains_expression", static_cast<bool>(event.result));
                json.attributeArray("joined_values", [&] {
                    for (auto value : event.result_values | std::views::take(16)) json.value(std::format("{:#x}", value));
                });
                json.attribute("joined_values_count", event.result_values.size());
                json.attribute("joined_values_truncated", event.result_values.size() > 16);
#if TAROO_HAS_BITWRIGHT
                json.attributeBegin("expression"); reference(event.result); json.attributeEnd();
#endif
            });
            if (!event.related_words.empty() || event.related_words_truncated) {
                json.attribute("related_words_stage", "original stores before any widening word write");
                json.attribute("related_words_truncated", event.related_words_truncated);
                json.attributeArray("related_words", [&] {
                    for (const auto &word : event.related_words) json.object([&] {
                        json.attribute("address", std::format("{:#x}", word.address));
                        json.attribute("bytes", 8);
                        auto snapshot = [&](const char *name, const llvm::KnownBits &known,
                            const auto &bytes, const auto &joined_values, std::size_t count) {
                            json.attributeObject(name, [&] {
                                json.attribute("known_zero", std::format("{:#x}", known.Zero.getZExtValue()));
                                json.attribute("known_one", std::format("{:#x}", known.One.getZExtValue()));
                                json.attributeArray("joined_values", [&] {
                                    for (auto value : joined_values | std::views::take(16)) json.value(std::format("{:#x}", value));
                                });
                                json.attribute("joined_values_count", count);
                                json.attribute("joined_values_truncated", count > 16);
                                json.attributeArray("raw_bytes", [&] {
                                    for (unsigned i = 0; i < 8; ++i) json.object([&] {
                                        const auto &byte = bytes[i];
                                        json.attribute("address", std::format("{:#x}", word.address + i));
                                        if (byte.value) json.attribute("value", *byte.value);
                                        json.attribute("known_zero", byte.known_zero); json.attribute("known_one", byte.known_one);
                                        json.attribute("source", byte.source);
#if TAROO_HAS_BITWRIGHT
                                        if (byte.expression) {
                                            json.attributeBegin("expression"); reference(byte.expression); json.attributeEnd();
                                            json.attribute("offset", byte.offset);
                                        }
#endif
                                    });
                                });
                            });
                        };
                        snapshot("left", word.left, word.left_bytes, word.left_joined_values, word.left_joined_values_count);
                        snapshot("right", word.right, word.right_bytes, word.right_joined_values, word.right_joined_values_count);
                    });
                });
            }
#if TAROO_HAS_BITWRIGHT
            // Join comparisons need both raw and normalized roots even when
            // either operand has a deep DAG. Visit roots before descendants.
            std::deque<Root> work(roots.begin(), roots.end());
            std::set<Root> seen;
            std::size_t count = 0;
            json.attributeArray("nodes", [&] {
                while (!work.empty() && count < max_nodes) {
                    const auto reference = work.front(); work.pop_front();
                    if (!seen.insert(reference).second) continue;
                    ++count;
                    auto &arena = *arenas[reference.first];
                    const auto expression = arena.context.wrap(reference.second);
                    const auto node = expression.node();
                    json.object([&] {
                        json.attribute("arena", reference.first); json.attribute("id", reference.second);
                        json.attribute("width", node.width); json.attribute("kind", static_cast<int>(node.kind));
                        json.attribute("opcode", node.op);
                        if (auto value = expression.value()) json.attribute("value", value->hex());
                        if (node.kind == bw::Kind::Extract) json.attribute("offset", node.lo);
                        if (node.kind == bw::Kind::Symbol) {
                            const auto origin = arena.input_addresses.find(reference.second);
                            json.attribute("opaque", origin == arena.input_addresses.end());
                            if (origin != arena.input_addresses.end()) json.attribute("address", std::format("{:#x}", origin->second));
                            const auto facts = bw::facts(expression);
                            json.attribute("known_zero", facts.known_zero.hex()); json.attribute("known_one", facts.known_one.hex());
                        }
                        json.attributeArray("args", [&] {
                            for (auto child : node.children) { json.value(child.raw()); work.emplace_back(reference.first, child.raw()); }
                        });
                    });
                }
            });
            json.attribute("dag_truncated", !work.empty());
#else
            json.attribute("dag_unavailable", true);
#endif
        });
        return text;
    }
    static std::string capture(std::size_t instruction_id, std::size_t partition,
        std::uint64_t epoch, std::uint64_t evaluation, const GuestInstruction &instruction,
        const ByteStore &before, const ByteStore &after, const EvalResult &result,
        const EvalOptions &choices, const lift::StateLayout &layout) {
        std::string text;
        llvm::raw_string_ostream stream(text);
        llvm::json::OStream json(stream);
        std::vector<std::uint64_t> addresses;
        std::set<std::uint64_t> seen_addresses;
        bool bytes_truncated = false;
        auto add_range = [&](std::uint64_t at, unsigned bytes) {
            // Include surrounding aligned join words, without wrapping UINT64.
            const auto first = at & ~7ull;
            const auto span = std::min<unsigned>(bytes, 64);
            const auto last = at <= UINT64_MAX - (span ? span - 1 : 0)
                ? (at + (span ? span - 1 : 0)) | 7ull : UINT64_MAX;
            for (auto byte = first;; ++byte) {
                if (seen_addresses.insert(byte).second) {
                    if (addresses.size() < max_bytes) addresses.push_back(byte);
                    else bytes_truncated = true;
                }
                if (byte == last) break;
            }
            bytes_truncated |= bytes > 64;
        };
        const auto read_begin = result.reads.size() > max_reads ? result.reads.size() - max_reads : 0;
        // The last completed load is the most useful operand of a failed
        // indirect load. Prioritize it if earlier accesses fill the byte cap.
        for (auto i = result.reads.size(); i-- > read_begin;)
            add_range(result.reads[i].first, result.reads[i].second);
#if TAROO_HAS_BITWRIGHT
        using Root = std::pair<std::size_t, std::uint64_t>;
        std::vector<std::shared_ptr<SymbolicArena>> arenas;
        std::vector<Root> roots;
        auto arena_id = [&](const std::shared_ptr<SymbolicArena> &arena) {
            auto found = std::ranges::find(arenas, arena);
            if (found == arenas.end()) { arenas.push_back(arena); return arenas.size() - 1; }
            return static_cast<std::size_t>(found - arenas.begin());
        };
        auto root = [&](const std::shared_ptr<SymbolicArena> &arena, std::uint64_t id) {
            const Root reference{arena_id(arena), id};
            roots.push_back(reference);
            json.object([&] { json.attribute("arena", reference.first); json.attribute("id", id); });
        };
        auto operation = [](const bw::Node &node) -> std::string_view {
            if (node.kind == bw::Kind::Binary) switch (static_cast<bw::BinOp>(node.op)) {
#define OP(x, s) case bw::BinOp::x: return s;
                OP(Add,"add") OP(Sub,"sub") OP(Mul,"mul") OP(UMulHi,"umulhi") OP(SMulHi,"smulhi")
                OP(UDiv,"udiv") OP(URem,"urem") OP(SDiv,"sdiv") OP(SRem,"srem")
                OP(And,"and") OP(Or,"or") OP(Xor,"xor") OP(Shl,"shl") OP(LShr,"lshr") OP(AShr,"ashr")
                OP(RotL,"rotl") OP(RotR,"rotr") OP(Pdep,"pdep") OP(Pext,"pext")
#undef OP
            }
            if (node.kind == bw::Kind::Compare) return "compare";
            if (node.kind == bw::Kind::Unary) return "unary";
            switch (node.kind) {
            case bw::Kind::Const: return "constant";
            case bw::Kind::Symbol: return "input";
            case bw::Kind::Zext: return "zext";
            case bw::Kind::Sext: return "sext";
            case bw::Kind::Extract: return "extract";
            case bw::Kind::Concat: return "concat";
            case bw::Kind::Select: return "select";
            default: return "unsupported";
            }
        };
#endif
        auto bytes = [&](const ByteStore &memory) {
            json.attributeArray("bytes", [&] {
                for (auto at : addresses) json.object([&] {
                    const auto bits = memory.read_bits(at, 1);
                    json.attribute("address", std::format("{:#x}", at));
                    if (auto value = memory.read(at, 1)) json.attribute("value", *value);
                    json.attribute("known_zero", bits.Zero.getZExtValue());
                    json.attribute("known_one", bits.One.getZExtValue());
                    const auto source = memory.source(at);
                    if (!source.empty()) json.attribute("source", std::string(source.substr(0, 160)));
#if TAROO_HAS_BITWRIGHT
                    if (auto definition = memory.symbolic_bytes_.find(at); definition != memory.symbolic_bytes_.end()) {
                        json.attributeBegin("expression"); root(memory.symbolic_arena_, definition->second.expression); json.attributeEnd();
                        json.attribute("offset", definition->second.offset);
                    }
#endif
                });
            });
#if TAROO_HAS_BITWRIGHT
            json.attributeArray("joined_words", [&] {
                std::set<std::uint64_t> words;
                for (auto at : addresses) words.insert(at & ~7ull);
                for (auto at : words) if (auto domain = memory.joined_words_.find(at); domain != memory.joined_words_.end())
                    json.object([&] {
                        json.attribute("address", std::format("{:#x}", at));
                        json.attributeArray("values", [&] {
                            for (auto value : domain->second | std::views::take(16)) json.value(std::format("{:#x}", value));
                        });
                        json.attribute("truncated", domain->second.size() > 16);
                        json.attribute("count", domain->second.size());
                    });
            });
            const auto binding_begin = memory.symbolic_bindings_.size() > 32 ? memory.symbolic_bindings_.size() - 32 : 0;
            json.attribute("bindings_truncated", binding_begin != 0);
            json.attributeArray("bindings", [&] {
                for (auto i = binding_begin; i < memory.symbolic_bindings_.size(); ++i) json.object([&] {
                    json.attributeBegin("expression"); root(memory.symbolic_arena_, memory.symbolic_bindings_[i].first); json.attributeEnd();
                    json.attribute("value", std::format("{:#x}", memory.symbolic_bindings_[i].second));
                });
            });
#endif
        };
        json.object([&] {
            json.attribute("schema", "taroo.guest_failure.v1");
            json.attribute("instruction", instruction_id);
            json.attribute("partition", partition);
            json.attribute("epoch", epoch);
            json.attribute("evaluation", evaluation);
            json.attribute("handler", std::format("{:#x}", instruction.handler));
            json.attribute("stop", std::string(to_string(result.stop)));
            json.attribute("detail", result.detail.substr(0, 1024));
            json.attribute("detail_truncated", result.detail.size() > 1024);
            auto location = [&](const BytecodeDispatch &at) {
                json.attribute("bytecode", std::format("{:#x}", at.bytecode));
                json.attribute("table", std::format("{:#x}", at.table));
                json.attribute("opcode", at.opcode);
            };
            if (instruction.location) json.attributeObject("location", [&] { location(*instruction.location); });
            if (instruction.context) json.attributeObject("context", [&] { location(*instruction.context); });
            if (result.branch_address) json.attribute("native_instruction", std::format("{:#x}", *result.branch_address));
            else if (const auto at = result.detail.find(" at 0x"); at != std::string::npos) {
                const auto *first = result.detail.data() + at + 6;
                std::uint64_t pc = 0;
                if (std::from_chars(first, result.detail.data() + result.detail.size(), pc, 16).ec == std::errc{})
                    json.attribute("reported_instruction", std::format("{:#x}", pc));
            }
            json.attribute("recent_reads_truncated", read_begin != 0);
            json.attributeArray("recent_reads", [&] {
                for (auto i = read_begin; i < result.reads.size(); ++i) json.object([&] {
                    json.attribute("address", std::format("{:#x}", result.reads[i].first));
                    json.attribute("bytes", result.reads[i].second);
                });
            });
            write_effects(json, result);
            json.attributeArray("branch_choices", [&] { for (auto choice : choices.branch_choices | std::views::take(64)) json.value(static_cast<bool>(choice)); });
            json.attributeArray("indexed_choices", [&] { for (auto choice : choices.indexed_choices | std::views::take(64)) json.value(choice); });
            json.attribute("choices_truncated", choices.branch_choices.size() > 64 || choices.indexed_choices.size() > 64);
#if TAROO_HAS_BITWRIGHT
            if (result.unresolved_address) {
                json.attributeBegin("unresolved_address"); root(result.unresolved_address.arena_, result.unresolved_address.id_); json.attributeEnd();
            }
#endif
            json.attributeObject("entry_memory", [&] { bytes(before); });
            json.attributeObject("failure_memory", [&] { bytes(after); });
            json.attribute("operand_bytes_truncated", bytes_truncated);
            json.attributeArray("registers", [&] {
                unsigned count = 0;
                for (std::uint32_t reg = 0; reg < layout.registers().registers().size() && count < 32; ++reg) {
                    if (layout.registers().at(reg).cls != arch::RegClass::Gpr) continue;
                    ++count;
                    const auto at = choices.state_base + layout.offset_of(reg);
                    const auto size = static_cast<unsigned>(std::min<std::uint64_t>(layout.store_size_of(reg), 8));
                    json.object([&] {
                        json.attribute("name", std::string(layout.registers().at(reg).name).substr(0, 32));
                        json.attribute("address", std::format("{:#x}", at));
                        if (auto value = before.read(at, size)) json.attribute("entry_value", std::format("{:#x}", *value));
                        if (auto value = after.read(at, size)) json.attribute("failure_value", std::format("{:#x}", *value));
                    });
                }
            });
#if TAROO_HAS_BITWRIGHT
            std::vector<Root> work(roots.rbegin(), roots.rend());
            std::set<Root> seen;
            std::size_t count = 0;
            json.attributeArray("nodes", [&] {
                while (!work.empty() && count < max_nodes) {
                    const auto reference = work.back(); work.pop_back();
                    if (!seen.insert(reference).second) continue;
                    ++count;
                    auto &arena = *arenas[reference.first];
                    const auto expression = arena.context.wrap(reference.second);
                    const auto node = expression.node();
                    json.object([&] {
                        json.attribute("arena", reference.first);
                        json.attribute("id", reference.second);
                        json.attribute("width", node.width);
                        json.attribute("op", std::string(operation(node)));
                        json.attribute("opcode", node.op);
                        if (node.kind == bw::Kind::Extract) json.attribute("offset", node.lo);
                        if (auto value = expression.value()) json.attribute("value", value->hex());
                        if (node.kind == bw::Kind::Symbol) {
                            const auto origin = arena.input_addresses.find(reference.second);
                            json.attribute("opaque", origin == arena.input_addresses.end());
                            if (origin != arena.input_addresses.end()) json.attribute("address", std::format("{:#x}", origin->second));
                            // Facts of a leaf read only its declared constraints.
                            const auto facts = bw::facts(expression);
                            json.attribute("known_zero", facts.known_zero.hex());
                            json.attribute("known_one", facts.known_one.hex());
                        }
                        json.attributeArray("args", [&] {
                            for (auto child : node.children) { json.value(child.raw()); work.emplace_back(reference.first, child.raw()); }
                        });
                        if (auto mask = after.symbolic_masks_.find(reference.second);
                            after.symbolic_arena_ == arenas[reference.first] && mask != after.symbolic_masks_.end()) {
                            // Address constraints store (constrained mask, value),
                            // rather than the disjoint KnownBits zero/one pair.
                            const auto width_mask = llvm::APInt::getAllOnes(std::min<unsigned>(node.width, 64)).getZExtValue();
                            const auto constrained = mask->second.first & width_mask;
                            const auto value = mask->second.second & constrained;
                            json.attribute("path_known_zero", std::format("{:#x}", constrained & ~value));
                            json.attribute("path_known_one", std::format("{:#x}", value));
                        }
                    });
                }
            });
            json.attribute("dag_truncated", !work.empty());
#else
            json.attribute("dag_unavailable", true);
#endif
        });
        return text;
    }
};

namespace {
void form_blocks(GuestCfg &cfg, bool split_indexed_forks = false) {
    const auto count = cfg.instructions.size();
    cfg.split_indexed_forks = split_indexed_forks;
    std::vector<std::size_t> incoming(count), block_of(count, count);
    std::vector<bool> indexed_heads(count);
    for (const auto &instruction : cfg.instructions)
        for (const auto &edge : instruction.edges) {
            ++incoming[edge.target];
            if (split_indexed_forks && instruction.indexed_fork) indexed_heads[edge.target] = true;
        }
    auto build_block = [&](std::size_t start) {
        if (block_of[start] != count) return;
        const auto block = cfg.blocks.size();
        cfg.blocks.emplace_back();
        auto at = start;
        for (;;) {
            block_of[at] = block;
            cfg.blocks[block].instructions.push_back(at);
            const auto &edges = cfg.instructions[at].edges;
            if (cfg.instructions[at].returned || edges.size() != 1 || cfg.instructions[at].external_call ||
                (split_indexed_forks && cfg.instructions[at].indexed_fork)) break;
            const auto next = edges[0].target;
            if (next == cfg.entry || incoming[next] != 1 || indexed_heads[next] || block_of[next] != count) break;
            at = next;
        }
    };
    build_block(cfg.entry);
    for (std::size_t i = 0; i < count; ++i) if (incoming[i] != 1 || indexed_heads[i]) build_block(i);
    for (const auto &instruction : cfg.instructions)
        if (instruction.edges.size() > 1) for (auto &edge : instruction.edges) build_block(edge.target);
    for (std::size_t i = 0; i < count; ++i) build_block(i);
    for (auto &block : cfg.blocks)
        for (const auto &edge : cfg.instructions[block.instructions.back()].edges)
            block.successors.push_back(block_of[edge.target]);
    cfg.entry_block = block_of[cfg.entry];
}

// A guest instruction's identity: the handler, the bytecode location it
// executes and, only for native code with no location of its own (an
// interpreter helper, say), the last known bytecode context. So a helper
// reached from different guest instructions stays distinct, while a located
// instruction is the same whatever led to it.
using GuestLocationKey = std::tuple<std::uint64_t, std::optional<BytecodeDispatch>, std::optional<BytecodeDispatch>>;

GuestLocationKey location_key(std::uint64_t handler, const std::optional<BytecodeDispatch> &location,
                              const std::optional<BytecodeDispatch> &context) {
    return {handler, location, location ? std::nullopt : context};
}

// A recognized dispatch table holds int32 displacements relative to the
// table base, one per opcode, indexed by a one-byte opcode.
constexpr std::uint64_t kDispatchEntryBytes = 4;
constexpr std::uint64_t kDispatchTableEntries = 256;

// How far from the entry stack pointer, either way, a concrete word may point
// and still partition states as a stack pointer.
constexpr std::int64_t kPartitionStackReach = 65536;
// How far below the entry stack pointer a loop's word may point and still
// count as pointer-like: a stack's typical committed reach (1 MiB), since
// the VM's own frame can sit far below the entry stack pointer.
constexpr std::int64_t kLoopPointerStackReach = std::int64_t{1} << 20;

bool near_stack(std::uint64_t value, std::uint64_t origin, std::int64_t below, std::int64_t above) {
    const auto delta = static_cast<std::int64_t>(value - origin);
    return delta >= -below && delta <= above;
}

// Wall time since construction, for the optional profiles. A disabled
// stopwatch does not read the clock when it starts.
class Stopwatch {
public:
    explicit Stopwatch(bool enabled)
        : start_(enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {}
    double seconds() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count(); }
private:
    std::chrono::steady_clock::time_point start_;
};

} // namespace

std::optional<BytecodeDispatch> identify_bytecode_dispatch(
    const EvalResult &result, const image::BinaryImage &image) {
    if (result.stop != EvalStop::Dispatch || !result.next || !image.is_executable(*result.next))
        return std::nullopt;
    std::optional<BytecodeDispatch> found;
    for (const auto &source : result.dispatch_sources) {
        if (!source.image || source.bytes != 4 || !source.value) continue;
        const auto displacement = static_cast<std::int64_t>(static_cast<std::int32_t>(*source.value));
        const auto base = *result.next - static_cast<std::uint64_t>(displacement);
        if (source.address < base || source.address - base >= kDispatchTableEntries * kDispatchEntryBytes ||
            (source.address - base) % kDispatchEntryBytes)
            continue;
        // The base must itself be a dispatch input or a resulting register,
        // not merely an arithmetic coincidence in an arbitrary mapped word.
        const bool base_seen = std::ranges::any_of(result.dispatch_sources, [&](const auto &input) {
            return input.state && input.value == base;
        }) || std::ranges::any_of(result.registers, [&](const auto &reg) { return reg.second == base; });
        if (!base_seen || !image.is_mapped(base)) continue;
        std::optional<std::uint64_t> opcode_address;
        // A handler may consume operand bytes before the next opcode. The
        // last one-byte read contributing to the table address is its fetch.
        for (auto [address, bytes] : result.reads)
            if (bytes == 1 && std::ranges::find(source.address_image_reads, std::pair(address, bytes))
                                  != source.address_image_reads.end()) opcode_address = address;
        if (!opcode_address) continue;
        BytecodeDispatch candidate{*opcode_address, base, *result.next,
                                   static_cast<unsigned>((source.address - base) / kDispatchEntryBytes)};
        if (found && *found != candidate) return std::nullopt; // ambiguous evidence
        found = candidate;
    }
    return found;
}

Result<GuestCfg> recover_guest_cfg(const ExploreResult &exploration,
                                  std::span<const GuestObservation> observations) {
    if (exploration.nodes.empty() || exploration.paths.empty() || observations.empty())
        return make_error(ErrorCode::InvalidArgument, "guest CFG requires dispatch observations and a path tree");
    std::vector<std::vector<const GuestObservation *>> segments(exploration.nodes.size());
    for (const auto &observation : observations) {
        if (observation.segment >= segments.size())
            return make_error(ErrorCode::InvalidArgument, "dispatch observation has no tree segment");
        segments[observation.segment].push_back(&observation);
    }
    GuestCfg cfg;
    cfg.observations = observations.size();
    cfg.exploration_complete = !exploration.truncated && std::ranges::all_of(exploration.paths,
        [](const auto &path) { return path.result.stop == EvalStop::Returned; });
    using Key = GuestLocationKey;
    std::map<Key, std::size_t> locations;
    struct Cursor {
        std::optional<std::size_t> previous;
        std::optional<BytecodeDispatch> next, context;
        std::optional<std::uint64_t> expected;
        std::uint64_t completed = 0;
        bool terminal = false;
    };
    std::vector<bool> visited(segments.size()), covered_paths(exploration.paths.size());
    std::function<Result<void>(std::size_t, Cursor)> visit = [&](std::size_t segment, Cursor cursor) -> Result<void> {
        if (segment >= segments.size() || visited[segment])
            return make_error(ErrorCode::InvalidArgument, "invalid exploration tree");
        visited[segment] = true;
        for (const auto *observation : segments[segment]) {
            if (cursor.terminal)
                return make_error(ErrorCode::InvalidArgument, "dispatch trace continues after a terminal handler");
            if (cursor.expected && *cursor.expected != observation->handler)
                return make_error(ErrorCode::InvalidArgument, "dispatch trace is discontinuous");
            if (cursor.next && cursor.next->handler != observation->handler)
                return make_error(ErrorCode::InvalidArgument, "bytecode dispatch disagrees with trace");
            if (cursor.next) cursor.context = cursor.next;
            // The outer return is ordinary native code, shared by VM exits.
            auto context = observation->stop == EvalStop::Returned ? std::nullopt : cursor.context;
            const Key key = location_key(observation->handler, cursor.next, context);
            auto [it, inserted] = locations.try_emplace(key, cfg.instructions.size());
            const auto id = it->second;
            if (inserted) cfg.instructions.push_back({observation->handler, cursor.next,
                std::get<2>(key), observation->stop == EvalStop::Returned, {}});
            else cfg.instructions[id].returned |= observation->stop == EvalStop::Returned;
            if (cursor.previous) {
                auto &edges = cfg.instructions[*cursor.previous].edges;
                auto edge = std::ranges::find(edges, id, &GuestEdge::target);
                if (edge == edges.end()) edges.push_back({id, {segment}});
                else if (std::ranges::find(edge->segments, segment) == edge->segments.end()) edge->segments.push_back(segment);
            } else cfg.entry = id;
            cursor.previous = id;
            cursor.next = observation->dispatch;
            cursor.expected = observation->stop == EvalStop::Dispatch ? observation->next : std::nullopt;
            cursor.terminal = observation->stop != EvalStop::Dispatch;
            ++cursor.completed;
        }
        if (exploration.nodes[segment].edges.empty()) {
            const auto path_id = exploration.nodes[segment].path;
            if (!path_id || *path_id >= exploration.paths.size() || exploration.paths[*path_id].node != segment)
                return make_error(ErrorCode::InvalidArgument, "terminal segment has no matching path");
            const auto &path = exploration.paths[*path_id];
            covered_paths[*path_id] = true;
            if (path.result.stop == EvalStop::Returned &&
                (!cursor.previous || !cursor.terminal || !cfg.instructions[*cursor.previous].returned ||
                 cursor.completed != path.handlers))
                return make_error(ErrorCode::InvalidArgument, "returned path has missing dispatch observations");
            if (path.result.stop != EvalStop::Returned)
                cfg.unresolved.push_back(std::format("{:#x}: {} {}", path.address, to_string(path.result.stop), path.result.detail));
        }
        for (const auto &edge : exploration.nodes[segment].edges) {
            auto ok = visit(edge.target, cursor);
            if (!ok) return ok;
        }
        return {};
    };
    Cursor initial;
    initial.expected = exploration.entry;
    auto ok = visit(0, initial);
    if (!ok) return std::unexpected(ok.error());
    if (std::ranges::find(visited, false) != visited.end())
        return make_error(ErrorCode::InvalidArgument, "unreachable exploration segment");
    if (std::ranges::find(covered_paths, false) != covered_paths.end())
        return make_error(ErrorCode::InvalidArgument, "terminal path has no exploration segment");
    form_blocks(cfg);
    return cfg;
}

Result<GuestCfg> recover_guest_cfg(const HandlerEvaluator &evaluate_handler,
    const image::BinaryImage &image, std::uint64_t entry, ByteStore memory,
    const GuestRecoveryOptions &options) {
    if (!evaluate_handler || !options.max_states || !options.max_evaluations || !options.max_cached_handlers || !options.max_handler_paths)
        return make_error(ErrorCode::InvalidArgument, "guest recovery limits must be positive");
    if (!options.finite_word_values || options.finite_word_values > 256)
        return make_error(ErrorCode::InvalidArgument, "finite word value limit must be in 1..256");
    if (!options.eval.branch_choices.empty() || !options.eval.indexed_choices.empty())
        return make_error(ErrorCode::InvalidArgument, "guest recovery enumerates its own branch choices");
    if (options.diagnostic_join_address && (!options.diagnostic_join_bytes || options.diagnostic_join_bytes > 64 ||
        *options.diagnostic_join_address > UINT64_MAX - (options.diagnostic_join_bytes - 1)))
        return make_error(ErrorCode::InvalidArgument, "watched join span must contain 1..64 bytes without wrapping");
    if ((!options.diagnostic_join_related_addresses.empty() && !options.diagnostic_join_address) ||
        options.diagnostic_join_related_addresses.size() > 16)
        return make_error(ErrorCode::InvalidArgument, "related join words require a watch span and at most 16 addresses");
    std::set<std::uint64_t> related_addresses;
    for (auto address : options.diagnostic_join_related_addresses)
        if ((address & 7) || address > UINT64_MAX - 7 || !related_addresses.insert(address).second)
            return make_error(ErrorCode::InvalidArgument, "related join words must be distinct aligned nonwrapping 8-byte spans");
    llvm::LLVMContext llvm_context;
    lift::StateLayout layout(llvm_context, arch::RegisterFile::get(image.arch()));
    if (auto prepared = detail::prepare_replay_inputs(memory, layout, options.eval); !prepared)
        return std::unexpected(prepared.error());
    EvalOptions eval = options.eval;
    eval.registers.clear();
    eval.seed_return_address = false;
    eval.fork_indexed_reads = true;
    eval.trace_dispatch_dependencies = true;
    GuestCfg cfg;
    using Key = GuestLocationKey;
    cfg.method = "abstract_worklist";
    cfg.failure_diagnostics_enabled = options.capture_failure_diagnostics;
    cfg.join_diagnostics_enabled = options.diagnostic_join_address.has_value();
    cfg.join_allocations_enabled = options.profile_join_allocations;
    cfg.handler_allocations_enabled = options.profile_handler_allocations;
    cfg.partition_image_rvas = options.partition_image_rvas;
    using PointerContext = std::vector<std::pair<std::uint64_t, std::uint64_t>>;
    using FrameKey = std::pair<Key, std::optional<std::uint64_t>>;
    // Keep 32-bit image-relative words separate from 64-bit pointer contexts:
    // identical numeric values at one address must not alias different widths.
    using StateKey = std::tuple<FrameKey, PointerContext, PointerContext>;
    const auto stack_pointer_address = options.eval.state_base + layout.offset_of(layout.registers().stack_pointer());
    const auto stack_origin = memory.read(stack_pointer_address, 8);
    auto pointer_context = [&](const ByteStore &state) {
        PointerContext pointers;
        // written() is address ordered. Visit each aligned word once without
        // allocating a second tree for every scheduled state.
        std::optional<std::uint64_t> previous;
        for (auto [address, byte] : state.written()) {
            const auto at = address & ~7ull;
            if (previous == at) continue;
            previous = at;
            if (auto value = state.read(at, 8)) {
                const bool stack = stack_origin &&
                    near_stack(*value, *stack_origin, kPartitionStackReach, kPartitionStackReach);
                if (image.is_mapped(*value) || stack) pointers.emplace_back(at, *value);
            }
        }
        return pointers;
    };
    // The same classification pointer_context partitions states by, except
    // that it looks further down the stack (kLoopPointerStackReach). A loop
    // keeps every alternative of a pointer word.
    const std::function<bool(std::uint64_t)> pointer_like = [&](std::uint64_t value) {
        const bool stack = stack_origin &&
            near_stack(value, *stack_origin, kLoopPointerStackReach, kPartitionStackReach);
        return image.is_mapped(value) || stack;
    };
    // A join is a loop's back edge when its target instruction already reaches
    // the predecessor through discovered edges. An indexed fork's arms meeting
    // again share a predecessor but do not cycle, so they keep the full
    // domain. An edge not yet discovered only makes the answer conservative.
    std::vector<std::size_t> reach_stack;
    std::vector<bool> reach_seen;
    auto reaches = [&](std::size_t from, std::size_t to) {
        reach_seen.assign(cfg.instructions.size(), false);
        reach_stack.assign(1, from);
        reach_seen[from] = true;
        while (!reach_stack.empty()) {
            const auto at = reach_stack.back();
            reach_stack.pop_back();
            if (at == to) return true;
            for (const auto &edge : cfg.instructions[at].edges)
                if (edge.target < reach_seen.size() && !reach_seen[edge.target]) {
                    reach_seen[edge.target] = true;
                    reach_stack.push_back(edge.target);
                }
        }
        return false;
    };
    auto image_rva_context = [&](const ByteStore &state) {
        PointerContext rvas;
        if (!options.partition_image_rvas) return rvas;
        const auto base = image.image_base();
        std::optional<std::uint64_t> previous;
        for (auto [address, byte] : state.written()) {
            const auto at = address & ~3ull;
            if (previous == at) continue;
            previous = at;
            if (auto value = state.read(at, 4)) {
                if (*value <= UINT64_MAX - base && image.is_mapped(base + *value))
                    rvas.emplace_back(at, *value);
            }
        }
        return rvas;
    };
    struct State { ByteStore memory; std::size_t instruction; bool queued = false; std::uint64_t epoch = 0; };
    // MSVC's map move may allocate, so vector growth copies every ByteStore.
    // Stable segmented storage avoids repeatedly copying all prior snapshots.
    std::deque<State> states;
    std::vector<bool> join_information_loss;
    std::map<StateKey, std::size_t> locations;
    // Overflow identity is separate from an ordinary empty pointer context,
    // and never changes when widening makes its pointers non-concrete. Keep
    // known native frames separate; unknown stack pointers share a bucket.
    std::map<FrameKey, std::size_t> overflow_locations;
    std::map<FrameKey, std::size_t> exact_context_counts;
    std::map<Key, std::size_t> instructions;
    std::deque<std::size_t> work, replays;
    bool arena_failed = false;
    auto with_arena = [&](std::uint64_t handler, std::string_view phase, auto &&action) {
#if TAROO_HAS_BITWRIGHT
        try {
#endif
            action();
            return true;
#if TAROO_HAS_BITWRIGHT
        } catch (const bitwright::Error &error) {
            // A join may already have weakened some words. Retain its partial
            // evidence, but never replay it or claim completeness after failure.
            cfg.unresolved.push_back(std::format("{:#x}: symbolic arena during {}: {}", handler, phase, error.what()));
            arena_failed = true;
            return false;
        }
#endif
    };
    auto schedule = [&](std::uint64_t handler, const std::optional<BytecodeDispatch> &location,
                        const std::optional<BytecodeDispatch> &context, ByteStore incoming,
                        std::optional<std::size_t> predecessor, const EvalResult *producer) {
        struct ScheduleTimer {
            double *seconds;
            std::chrono::steady_clock::time_point start;
            ~ScheduleTimer() {
                if (seconds) *seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            }
        } timer{options.profile_handler_allocations ? &cfg.handler_allocation_totals.schedule_seconds : nullptr,
                options.profile_handler_allocations ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}};
        if (arena_failed) return;
        const Key key = location_key(handler, location, context);
        // The pointer-context filter can omit concrete RSP values outside the
        // initial stack range. Anchor capped exact states as well as overflow
        // states so those frames cannot accidentally widen together either.
        FrameKey frame_key{key, options.max_pointer_contexts_per_location
            ? incoming.read(stack_pointer_address, 8) : std::nullopt};
        StateKey state_key{frame_key, pointer_context(incoming), image_rva_context(incoming)};
        auto found = locations.find(state_key);
        std::optional<std::size_t> existing;
        bool overflow = false;
        if (found != locations.end()) existing = found->second;
        else if (options.max_pointer_contexts_per_location &&
                 exact_context_counts[frame_key] >= options.max_pointer_contexts_per_location) {
            overflow = true;
            if (auto bucket = overflow_locations.find(frame_key); bucket != overflow_locations.end())
                existing = bucket->second;
        }
        std::size_t id;
        bool changed = false;
        if (!existing) {
            if (states.size() >= options.max_states) {
                cfg.unresolved.push_back(std::format("state budget at {:#x}", handler));
                return;
            }
            id = states.size();
            auto [inst, inserted] = instructions.try_emplace(key, cfg.instructions.size());
            if (inserted) cfg.instructions.push_back({handler, location, std::get<2>(key), false, {}});
            if (options.profile_states) {
                cfg.state_profile.resize(cfg.instructions.size());
                auto &profile = cfg.state_profile[inst->second];
                ++profile.partitions;
                profile.max_pointer_words = std::max(profile.max_pointer_words, std::get<1>(state_key).size());
                for (auto [address, value] : std::get<1>(state_key)) {
                    auto &word = profile.pointer_words[address];
                    ++word.partitions_present;
                    if (word.value_sample.size() < 4) word.value_sample.insert(value);
                    else if (!word.value_sample.contains(value)) word.values_truncated = true;
                }
                profile.max_image_rva_words = std::max(profile.max_image_rva_words, std::get<2>(state_key).size());
                for (auto [address, value] : std::get<2>(state_key)) {
                    auto &word = profile.image_rva_words[address];
                    ++word.partitions_present;
                    if (word.value_sample.size() < 4) word.value_sample.insert(value);
                    else if (!word.value_sample.contains(value)) word.values_truncated = true;
                }
            }
            if (overflow) overflow_locations.emplace(frame_key, id);
            else {
                locations.emplace(std::move(state_key), id);
                if (options.max_pointer_contexts_per_location) ++exact_context_counts[frame_key];
            }
            states.push_back({std::move(incoming), inst->second});
            changed = true;
        } else {
            id = *existing;
            ByteStoreJoinWatch watch;
            if (options.diagnostic_join_address) {
                watch.address = *options.diagnostic_join_address;
                watch.bytes = options.diagnostic_join_bytes;
                watch.related_addresses = options.diagnostic_join_related_addresses;
                const auto frame = incoming.read(stack_pointer_address, 8);
                watch.observe = [&, frame](const ByteStoreJoinObservation &event) {
                    ++cfg.join_diagnostics_observed;
                    const bool loss = event.left_expression_dropped || event.finite_domain_dropped;
                    std::string record;
#if TAROO_HAS_BITWRIGHT
                    try {
#endif
                        record = GuestFailureDiagnosticBuilder::capture_join(event,
                            states[id].instruction, id, states[id].epoch, cfg.evaluations,
                            cfg.instructions[states[id].instruction], frame, predecessor, overflow, producer);
#if TAROO_HAS_BITWRIGHT
                    } catch (const bitwright::Error &) {
                        record = "{\"schema\":\"taroo.guest_join.v1\",\"diagnostic_error\":\"expression inspector failed\"}";
                    }
#endif
                    if (cfg.join_diagnostics.size() == 32) {
                        cfg.join_diagnostics_truncated = true;
                        auto disposable = std::ranges::find(join_information_loss, false);
                        if (disposable == join_information_loss.end() && !loss) return;
                        // Keep the first causal losses as well as recent ones.
                        // A long downstream cascade must not evict its origin.
                        const auto index = disposable == join_information_loss.end() ? 16 :
                            static_cast<std::size_t>(disposable - join_information_loss.begin());
                        cfg.join_diagnostics.erase(cfg.join_diagnostics.begin() + index);
                        join_information_loss.erase(join_information_loss.begin() + index);
                    }
                    cfg.join_diagnostics.push_back(std::move(record));
                    join_information_loss.push_back(loss);
                };
            }
            ByteStoreAllocationDiagnostic allocation;
            const bool back_edge = options.loop_data_word_values && predecessor &&
                reaches(states[id].instruction, *predecessor);
            const auto widened = with_arena(handler, "state widening", [&] {
                changed = states[id].memory.widen_with(incoming, options.diagnostic_join_address ? &watch : nullptr,
                    options.profile_join_allocations ? &allocation : nullptr, options.finite_word_values,
                    back_edge ? &pointer_like : nullptr,
                    back_edge ? std::min(options.loop_data_word_values, options.finite_word_values) : 1);
            });
            if (options.profile_join_allocations) {
                allocation.failed |= !widened;
                ++cfg.join_allocations_observed;
                for (unsigned i = 0; i < ByteStoreAllocationDiagnostic::Count; ++i) {
                    cfg.join_allocation_totals[i].calls += allocation.stages[i].calls;
                    cfg.join_allocation_totals[i].nodes += allocation.stages[i].nodes;
                    if (allocation.stages[i].peak_call_nodes > cfg.join_allocation_totals[i].peak_call_nodes) {
                        cfg.join_allocation_totals[i].peak_call_nodes = allocation.stages[i].peak_call_nodes;
                        cfg.join_allocation_totals[i].peak_word_address = allocation.stages[i].peak_word_address;
                    }
                }
                GuestJoinAllocationRecord record{states[id].instruction, id, states[id].epoch,
                    cfg.evaluations, handler, predecessor, allocation};
                if (cfg.join_allocations.size() < 32) cfg.join_allocations.push_back(record);
                else {
                    cfg.join_allocations_truncated = true;
                    auto least = std::ranges::min_element(cfg.join_allocations, {}, [](const auto &item) {
                        return item.allocation.nodes_after - item.allocation.nodes_before;
                    });
                    if (allocation.failed || allocation.nodes_after - allocation.nodes_before >
                            least->allocation.nodes_after - least->allocation.nodes_before) *least = record;
                }
            }
            if (!widened) return;
            cfg.widened_states += changed;
            if (options.profile_states) {
                auto &profile = cfg.state_profile[states[id].instruction];
                profile.widenings += changed;
                profile.overflow_merges += overflow;
            }
        }
        if (predecessor) {
            auto &edges = cfg.instructions[*predecessor].edges;
            const auto target = states[id].instruction;
            if (std::ranges::find(edges, target, &GuestEdge::target) == edges.end()) edges.push_back({target, {}});
        }
        if (changed && !states[id].queued) {
            states[id].queued = true;
            // Let a changed predecessor catch up to a queued first visit.
            // Otherwise two forward waves can reevaluate an entire suffix.
            // Already queued states absorb the join in place, in either FIFO.
            (existing ? replays : work).push_back(id);
        }
    };
    schedule(entry, {}, {}, std::move(memory), {}, nullptr);
    auto retain_handler_allocation = [&](GuestHandlerAllocationRecord record) {
        ++cfg.handler_allocations_observed;
        auto &totals = cfg.handler_allocation_totals;
        const auto &allocation = record.allocation;
        const auto delta = allocation.nodes_after - allocation.nodes_before;
        if (record.replay_inputs) {
            ++totals.replay_input_calls;
            totals.replay_input_nodes += delta;
            totals.replay_input_seconds += record.wall_seconds;
        } else {
            ++totals.handler_calls;
            totals.handler_nodes += delta;
            totals.callback_seconds += record.wall_seconds;
            if (allocation.cache_used) { if (allocation.cache_hit) ++totals.cache_hits; else ++totals.cache_misses; }
            totals.region_seconds += allocation.region_seconds;
            totals.lift_seconds += allocation.lift_seconds;
            totals.evaluation_seconds += allocation.evaluation_seconds;
            for (unsigned i = 0; i < EvalAllocationDiagnostic::Count; ++i) {
                totals.stages[i].calls += allocation.stages[i].calls;
                totals.stages[i].nodes += allocation.stages[i].nodes;
                totals.stages[i].seconds += allocation.stages[i].seconds;
                totals.stages[i].peak_call_nodes = std::max(totals.stages[i].peak_call_nodes, allocation.stages[i].peak_call_nodes);
            }
        }
        try {
            if (cfg.handler_allocations.size() < 32) cfg.handler_allocations.push_back(std::move(record));
            else {
                cfg.handler_allocations_truncated = true;
                auto least = cfg.handler_allocations.end();
                for (auto it = cfg.handler_allocations.begin(); it != cfg.handler_allocations.end(); ++it) {
                    if (it->allocation.failed) continue;
                    if (least == cfg.handler_allocations.end() || it->allocation.nodes_after - it->allocation.nodes_before <
                            least->allocation.nodes_after - least->allocation.nodes_before) least = it;
                }
                if (least != cfg.handler_allocations.end() && (allocation.failed || delta > least->allocation.nodes_after - least->allocation.nodes_before))
                    *least = std::move(record);
            }
        } catch (...) { cfg.handler_allocations_truncated = true; }
    };
    std::uint64_t last_progress = 0;
    unsigned replay_burst = 0;
    while (!arena_failed && (!work.empty() || !replays.empty()) && cfg.evaluations < options.max_evaluations) {
        // Bound priority so a changing cycle cannot starve an unvisited arm.
        // Conversely, continual discovery cannot starve queued replay work.
        const bool replay = !replays.empty() && (work.empty() || replay_burst < 8);
        auto &queue = replay ? replays : work;
        const auto id = queue.front();
        queue.pop_front();
        replay_burst = replay ? std::min(replay_burst + 1, 8u) : 0;
        states[id].queued = false;
        // Freeze the epoch: scheduling a self-edge can widen the stored entry,
        // but siblings must all replay the same pre-handler snapshot.
        // Materialization is local to this replay epoch: the authoritative
        // widened entry must retain its abstract bit-fact representation.
        const Stopwatch snapshot_timer(options.profile_handler_allocations);
        auto snapshot = states[id].memory;
        if (options.profile_handler_allocations)
            cfg.handler_allocation_totals.snapshot_copy_seconds += snapshot_timer.seconds();
        const auto instruction_id = states[id].instruction;
        const auto diagnostic_epoch = options.capture_failure_diagnostics || options.diagnostic_join_address ||
            options.profile_join_allocations || options.profile_handler_allocations ? ++states[id].epoch : 0;
        const auto instruction = cfg.instructions[instruction_id];
        EvalAllocationDiagnostic preparation;
        if (options.profile_handler_allocations) preparation.nodes_before = snapshot.symbolic_node_count();
        const Stopwatch preparation_timer(options.profile_handler_allocations);
        auto prepared = detail::prepare_replay_inputs(snapshot, layout, eval);
        if (options.profile_handler_allocations) {
            preparation.nodes_after = snapshot.symbolic_node_count();
            const auto seconds = preparation_timer.seconds();
            preparation.failed = !prepared;
            retain_handler_allocation({instruction_id, id, diagnostic_epoch, cfg.evaluations, instruction.handler, true, std::move(preparation), seconds});
        }
        if (!prepared) {
            cfg.unresolved.push_back(prepared.error().message);
            arena_failed = true;
            break;
        }
        if (options.profile_states) ++cfg.state_profile[instruction_id].epochs;
        std::vector<EvalOptions> pending{eval};
        std::size_t leaves = 0;
        while (!arena_failed && !pending.empty() && cfg.evaluations < options.max_evaluations) {
            auto choices = std::move(pending.back());
            pending.pop_back();
            const Stopwatch copy_timer(options.profile_handler_allocations);
            auto after = snapshot;
            if (options.profile_handler_allocations)
                cfg.handler_allocation_totals.snapshot_copy_seconds += copy_timer.seconds();
            ++cfg.evaluations;
            const Stopwatch handler_timer(options.profile_states || options.profile_handler_allocations);
            Result<EvalResult> result;
            EvalAllocationDiagnostic allocation;
            std::optional<EvalOptions> callback_options;
            if (options.profile_handler_allocations) {
                allocation.nodes_before = after.symbolic_node_count();
                callback_options = choices;
                callback_options->allocation_profile = &allocation;
            }
            const auto completed = with_arena(instruction.handler, "handler evaluation", [&] {
                result = evaluate_handler(instruction.handler, after, callback_options ? *callback_options : choices);
            });
            if (options.profile_handler_allocations) {
                allocation.nodes_after = after.symbolic_node_count();
                if (!completed || !result) allocation.mark_failed();
                const auto seconds = handler_timer.seconds();
                retain_handler_allocation({instruction_id, id, diagnostic_epoch, cfg.evaluations, instruction.handler, false, std::move(allocation), seconds});
            }
            if (!completed) break;
            if (options.profile_states) {
                auto &profile = cfg.state_profile[instruction_id];
                ++profile.evaluations;
                profile.evaluation_seconds += handler_timer.seconds();
            }
            if (!result) {
                cfg.unresolved.push_back(std::format("{:#x}: {}", instruction.handler, result.error().message));
                continue;
            }
            if (result->stop == EvalStop::DataBranch) {
                const bool indexed = !result->read_choices.empty();
                cfg.instructions[instruction_id].indexed_fork |= indexed;
                const auto arms = indexed ? result->read_choices.size() : 2;
                if (pending.size() + leaves + arms > options.max_handler_paths) {
                    cfg.unresolved.push_back(std::format("handler path budget at {:#x}", instruction.handler));
                    continue;
                }
                for (std::size_t arm = arms; arm-- > 0;) {
                    auto child = choices;
                    if (indexed) child.indexed_choices.push_back(static_cast<unsigned>(arm));
                    else child.branch_choices.push_back(arm != 0);
                    pending.push_back(std::move(child));
                }
                continue;
            }
            ++leaves;
            ++cfg.observations;
            if (result->stop == EvalStop::Returned) cfg.instructions[instruction_id].returned = true;
            else if (result->stop == EvalStop::Fault && options.fault_exits) cfg.instructions[instruction_id].faults = true;
            else if (result->stop == EvalStop::Dispatch && result->next) {
                if (result->import_slot) cfg.instructions[instruction_id].external_call = true;
                auto next = identify_bytecode_dispatch(*result, image);
                schedule(*result->next, next, instruction.location ? instruction.location : instruction.context,
                         std::move(after), instruction_id, &*result);
            } else {
                cfg.unresolved.push_back(std::format("{:#x}: {} {}", instruction.handler,
                    to_string(result->stop), result->detail));
                if (options.capture_failure_diagnostics) {
                    if (cfg.failure_diagnostics.size() >= GuestFailureDiagnosticBuilder::max_records)
                        cfg.failure_diagnostics_truncated = true;
                    else {
#if TAROO_HAS_BITWRIGHT
                        try {
#endif
                            cfg.failure_diagnostics.push_back(GuestFailureDiagnosticBuilder::capture(
                                instruction_id, id, diagnostic_epoch, cfg.evaluations, instruction,
                                snapshot, after, *result, choices, layout));
#if TAROO_HAS_BITWRIGHT
                        } catch (const bitwright::Error &) {
                            // Diagnostics must never turn an ordinary incomplete
                            // path into arena exhaustion or affect later replay.
                            cfg.failure_diagnostics.push_back("{\"schema\":\"taroo.guest_failure.v1\",\"diagnostic_error\":\"expression inspector failed\"}");
                        }
#endif
                    }
                }
            }
        }
        if (!arena_failed && !pending.empty()) cfg.unresolved.push_back("evaluation budget during handler replay");
        if (options.progress && cfg.evaluations - last_progress >= 100) {
            options.progress(cfg.evaluations, states.size(), cfg.instructions.size(), cfg.widened_states);
            last_progress = cfg.evaluations;
        }
    }
    if (!arena_failed && (!work.empty() || !replays.empty())) cfg.unresolved.push_back("evaluation budget with pending states");
    // A fault ends the function only if it propagates to the caller: no
    // exception or termination handler of this function (a __try/__except
    // or __finally) may see it. Native code is judged by the unwind entry
    // covering it. Virtualized code runs inside the protector's interpreter,
    // whose own handler only implements the guest's exception semantics; the
    // guest function's are on its own unwind entry, at its real start (past
    // export jump thunks), which protectors keep for unwinding.
    if (std::ranges::any_of(cfg.instructions, [](const auto &instruction) { return instruction.faults; })) {
        if (!image.exception_table_reliable())
            cfg.unresolved.push_back("a fault exit, but the exception table does not parse: a handler cannot be ruled out");
        auto handled = [&](std::uint64_t at) {
            std::uint64_t function = at;
            if (const auto *chunk = image.chunk_at(at)) function = chunk->function;
            return std::ranges::any_of(image.unwind_handlers(), [&](const image::UnwindHandler &handler) {
                return (handler.exception || handler.termination) &&
                       ((handler.begin <= at && at < handler.end) || handler.begin == function);
            });
        };
        std::uint64_t start = entry;
        for (unsigned hop = 0; hop < 4; ++hop) {
            std::uint8_t code[5]{};
            if (!image.read(start, code)) break;
            if (code[0] == 0xe9) start += 5 + static_cast<std::int32_t>(code[1] | code[2] << 8 | code[3] << 16 | std::uint32_t{code[4]} << 24);
            else if (code[0] == 0xeb) start += 2 + static_cast<std::int8_t>(code[1]);
            else break;
        }
        // An unwind range that also holds bytecode dispatch handlers is the
        // interpreter's: its handler serves every virtualized function.
        auto interpreter = [&](std::uint64_t at) {
            return std::ranges::any_of(image.unwind_handlers(), [&](const image::UnwindHandler &handler) {
                return handler.begin <= at && at < handler.end &&
                    std::ranges::any_of(cfg.instructions, [&](const auto &other) {
                        return other.location && handler.begin <= other.handler && other.handler < handler.end;
                    });
            });
        };
        std::optional<std::uint64_t> covered;
        if (handled(start)) covered = start;
        for (const auto &instruction : cfg.instructions)
            if (!covered && !instruction.location && !interpreter(instruction.handler) && handled(instruction.handler))
                covered = instruction.handler;
        if (covered)
            cfg.unresolved.push_back(std::format("{:#x}: a fault exit inside a frame with an exception handler", *covered));
    }
    cfg.state_partitions = states.size();
    cfg.exploration_complete = cfg.unresolved.empty();
    form_blocks(cfg, options.split_indexed_forks);
    // Do not hand an exhausted shared arena to semantic recovery.
    if (options.retain_block_entries && !arena_failed) {
        std::map<std::size_t, std::size_t> heads;
        for (std::size_t block = 0; block < cfg.blocks.size(); ++block)
            heads[cfg.blocks[block].instructions.front()] = block;
        for (auto &state : states) if (auto head = heads.find(state.instruction); head != heads.end())
            cfg.block_entries.push_back({head->second, std::move(state.memory)});
    }
    return cfg;
}

Result<GuestCfg> recover_guest_cfg(const sem::Lifter &lifter,
    const image::BinaryImage &image, std::uint64_t entry, ByteStore memory,
    const GuestRecoveryOptions &options) {
    NativeHandlerCache cache(lifter, image, options.region, options.max_cached_handlers);
    return recover_guest_cfg([&](auto at, auto &state, const auto &eval) {
        return cache.evaluate(at, state, eval);
    }, image, entry, std::move(memory), options);
}

std::string guest_cfg_json(const GuestCfg &cfg) {
    std::string text;
    llvm::raw_string_ostream stream(text);
    llvm::json::OStream json(stream, 2);
    json.object([&] {
        json.attribute("schema", "taroo.guest_cfg.v1");
        json.attribute("method", cfg.method);
        json.attribute("entry", cfg.entry);
        json.attribute("entry_block", cfg.entry_block);
        json.attribute("exploration_complete", cfg.exploration_complete);
        json.attribute("split_indexed_forks", cfg.split_indexed_forks);
        json.attribute("partition_image_rvas", cfg.partition_image_rvas);
        json.attribute("feasibility", "unchecked");
        json.attribute("observations", cfg.observations);
        json.attribute("evaluations", cfg.evaluations);
        json.attribute("widened_states", cfg.widened_states);
        if (cfg.state_partitions) json.attribute("state_partitions", *cfg.state_partitions);
        json.attributeArray("unresolved", [&] { for (const auto &detail : cfg.unresolved) json.value(detail); });
        if (cfg.failure_diagnostics_enabled) {
            json.attribute("failure_diagnostics_truncated", cfg.failure_diagnostics_truncated);
            json.attributeArray("failure_diagnostics", [&] {
                for (const auto &record : cfg.failure_diagnostics) {
                    auto value = llvm::json::parse(record);
                    if (value) json.value(*value);
                    else { llvm::consumeError(value.takeError()); json.value(nullptr); }
                }
            });
        }
        if (cfg.join_diagnostics_enabled) {
            json.attribute("join_diagnostics_observed", cfg.join_diagnostics_observed);
            json.attribute("join_diagnostics_truncated", cfg.join_diagnostics_truncated);
            json.attribute("join_diagnostics_retention", "prefer information-loss joins; retain first 16 and latest 16 when all records lose information");
            json.attributeArray("join_diagnostics", [&] {
                for (const auto &record : cfg.join_diagnostics) {
                    auto value = llvm::json::parse(record);
                    if (value) json.value(*value);
                    else { llvm::consumeError(value.takeError()); json.value(nullptr); }
                }
            });
        }
        if (cfg.join_allocations_enabled) {
            static constexpr std::array<std::string_view, ByteStoreAllocationDiagnostic::Count> names{
                "reconstruct", "specialize", "simplify", "finite", "choice"};
            auto counters = [&](const auto &stages) {
                for (unsigned i = 0; i < names.size(); ++i) json.attributeObject(names[i], [&] {
                    json.attribute("calls", stages[i].calls);
                    json.attribute("nodes", stages[i].nodes);
                    json.attribute("peak_call_nodes", stages[i].peak_call_nodes);
                    json.attribute("peak_word_address", std::format("{:#x}", stages[i].peak_word_address));
                });
            };
            json.attributeObject("join_allocation_profile", [&] {
                json.attribute("schema", "taroo.join_allocations.v1");
                json.attribute("observed", cfg.join_allocations_observed);
                json.attribute("truncated", cfg.join_allocations_truncated);
                json.attribute("retention", "top 32 joins by node growth; failed join always retained");
                json.attributeObject("totals", [&] { counters(cfg.join_allocation_totals); });
                json.attributeArray("records", [&] {
                    for (const auto &record : cfg.join_allocations) json.object([&] {
                        const auto &allocation = record.allocation;
                        json.attribute("instruction", record.instruction);
                        json.attribute("partition", record.partition);
                        json.attribute("epoch", record.epoch);
                        json.attribute("evaluation", record.evaluation);
                        json.attribute("handler", std::format("{:#x}", record.handler));
                        if (record.predecessor) json.attribute("predecessor", *record.predecessor);
                        json.attribute("word_address", std::format("{:#x}", allocation.word_address));
                        json.attribute("last_stage", std::string(names[allocation.last_stage]));
                        static constexpr std::array<const char *, 3> operands{"left", "right", "merged"};
                        json.attribute("last_operand", operands[allocation.last_operand]);
                        json.attribute("failed", allocation.failed);
                        json.attribute("nodes_before", allocation.nodes_before);
                        json.attribute("nodes_after", allocation.nodes_after);
                        json.attributeObject("stages", [&] { counters(allocation.stages); });
                    });
                });
            });
        }
        if (cfg.handler_allocations_enabled) {
            static constexpr std::array<const char *, 3> names{"initialize", "instruction", "finalize"};
            static constexpr std::array<const char *, 7> categories{"ordinary", "read", "write", "intrinsic", "call", "branch", "return"};
            auto counters = [&](const auto &stages) {
                for (unsigned i = 0; i < names.size(); ++i) json.attributeObject(names[i], [&] {
                    json.attribute("calls", stages[i].calls);
                    json.attribute("nodes", stages[i].nodes);
                    json.attribute("peak_call_nodes", stages[i].peak_call_nodes);
                    json.attribute("seconds", stages[i].seconds);
                });
            };
            auto instruction_record = [&](const EvalAllocationDiagnostic::InstructionRecord &record) {
                json.attribute("step", record.step);
                if (record.native_pc) json.attribute("native_pc", std::format("{:#x}", *record.native_pc));
                json.attribute("opcode", record.opcode);
                json.attribute("category", categories[record.category]);
                json.attribute("nodes_before", record.nodes_before);
                json.attribute("nodes_after", record.nodes_after);
                json.attribute("failed", record.failed);
            };
            json.attributeObject("handler_allocation_profile", [&] {
                json.attribute("schema", "taroo.handler_allocations.v1");
                json.attribute("observed", cfg.handler_allocations_observed);
                json.attribute("truncated", cfg.handler_allocations_truncated);
                json.attribute("retention", "top 32 handler callbacks or replay preparations by node growth; failures retained; top 32 LLVM instructions per callback");
                json.attribute("timing_note", "Callback time contains native cache preparation and evaluator times. Evaluator stages are disjoint. Nested timings must not be added to callback time.");
                const auto &totals = cfg.handler_allocation_totals;
                json.attributeObject("totals", [&] {
                    json.attribute("handler_calls", totals.handler_calls);
                    json.attribute("handler_nodes", totals.handler_nodes);
                    json.attribute("replay_input_calls", totals.replay_input_calls);
                    json.attribute("replay_input_nodes", totals.replay_input_nodes);
                    json.attribute("replay_input_seconds", totals.replay_input_seconds);
                    json.attribute("callback_seconds", totals.callback_seconds);
                    json.attribute("snapshot_copy_seconds", totals.snapshot_copy_seconds);
                    json.attribute("schedule_seconds", totals.schedule_seconds);
                    json.attribute("cache_hits", totals.cache_hits);
                    json.attribute("cache_misses", totals.cache_misses);
                    json.attribute("region_seconds", totals.region_seconds);
                    json.attribute("lift_seconds", totals.lift_seconds);
                    json.attribute("evaluation_seconds", totals.evaluation_seconds);
                    json.attributeObject("stages", [&] { counters(totals.stages); });
                });
                json.attributeArray("records", [&] {
                    for (const auto &record : cfg.handler_allocations) json.object([&] {
                        const auto &allocation = record.allocation;
                        json.attribute("instruction", record.instruction);
                        json.attribute("partition", record.partition);
                        json.attribute("epoch", record.epoch);
                        json.attribute("evaluation", record.evaluation);
                        json.attribute("handler", std::format("{:#x}", record.handler));
                        json.attribute("phase", record.replay_inputs ? "replay_inputs" : "handler");
                        json.attribute("wall_seconds", record.wall_seconds);
                        json.attribute("nodes_before", allocation.nodes_before);
                        json.attribute("nodes_after", allocation.nodes_after);
                        json.attribute("failed", allocation.failed);
                        json.attribute("last_stage", names[allocation.last_stage]);
                        json.attribute("cache_used", allocation.cache_used);
                        if (allocation.cache_used) json.attribute("cache_hit", allocation.cache_hit);
                        json.attribute("region_seconds", allocation.region_seconds);
                        json.attribute("lift_seconds", allocation.lift_seconds);
                        json.attribute("evaluation_seconds", allocation.evaluation_seconds);
                        json.attributeObject("stages", [&] { counters(allocation.stages); });
                        json.attribute("instructions_observed", allocation.instructions_observed);
                        json.attribute("instructions_truncated", allocation.instructions_truncated);
                        if (allocation.last_instruction) json.attributeObject("last_instruction", [&] { instruction_record(*allocation.last_instruction); });
                        json.attributeArray("instructions", [&] {
                            for (const auto &inst : allocation.instructions) json.object([&] { instruction_record(inst); });
                        });
                    });
                });
            });
        }
        json.attributeArray("instructions", [&] {
            for (std::size_t id = 0; id < cfg.instructions.size(); ++id) {
                const auto &inst = cfg.instructions[id];
                json.object([&] {
                    json.attribute("id", id);
                    json.attribute("kind", inst.location ? "bytecode" : "native");
                    json.attribute("handler", std::format("{:#x}", inst.handler));
                    auto location = [&](const auto &loc) {
                        json.attribute("bytecode", std::format("{:#x}", loc.bytecode));
                        json.attribute("table", std::format("{:#x}", loc.table));
                        json.attribute("opcode", loc.opcode);
                    };
                    if (inst.location) json.attributeObject("location", [&] { location(*inst.location); });
                    if (inst.context) json.attributeObject("context", [&] { location(*inst.context); });
                    json.attribute("returned", inst.returned);
                    json.attribute("indexed_fork", inst.indexed_fork);
                    if (inst.external_call) json.attribute("external_call", true);
                    if (inst.faults) json.attribute("faults", true);
                    if (!cfg.state_profile.empty()) {
                        const auto &profile = cfg.state_profile.at(id);
                        json.attributeObject("state_profile", [&] {
                            json.attribute("partitions", profile.partitions);
                            json.attribute("epochs", profile.epochs);
                            json.attribute("evaluations", profile.evaluations);
                            json.attribute("widenings", profile.widenings);
                            json.attribute("overflow_merges", profile.overflow_merges);
                            json.attribute("evaluation_seconds", profile.evaluation_seconds);
                            json.attribute("max_pointer_words", profile.max_pointer_words);
                            json.attributeArray("pointer_words", [&] {
                                for (const auto &[address, word] : profile.pointer_words) json.object([&] {
                                    json.attribute("address", std::format("{:#x}", address));
                                    json.attribute("partitions_present", word.partitions_present);
                                    json.attribute("values_truncated", word.values_truncated);
                                    json.attributeArray("value_sample", [&] {
                                        for (auto value : word.value_sample) json.value(std::format("{:#x}", value));
                                    });
                                });
                            });
                            if (cfg.partition_image_rvas) {
                                json.attribute("max_image_rva_words", profile.max_image_rva_words);
                                json.attributeArray("image_rva_words", [&] {
                                    for (const auto &[address, word] : profile.image_rva_words) json.object([&] {
                                        json.attribute("address", std::format("{:#x}", address));
                                        json.attribute("bytes", 4);
                                        json.attribute("partitions_present", word.partitions_present);
                                        json.attribute("values_truncated", word.values_truncated);
                                        json.attributeArray("value_sample", [&] {
                                            for (auto value : word.value_sample) json.value(std::format("{:#x}", value));
                                        });
                                    });
                                });
                            }
                        });
                    }
                    json.attributeArray("edges", [&] {
                        for (const auto &edge : inst.edges) json.object([&] {
                            json.attribute("target", edge.target);
                            json.attributeArray("segments", [&] { for (auto segment : edge.segments) json.value(segment); });
                        });
                    });
                });
            }
        });
        json.attributeArray("blocks", [&] {
            for (std::size_t id = 0; id < cfg.blocks.size(); ++id) json.object([&] {
                json.attribute("id", id);
                json.attributeArray("instructions", [&] { for (auto inst : cfg.blocks[id].instructions) json.value(inst); });
                json.attributeArray("successors", [&] { for (auto target : cfg.blocks[id].successors) json.value(target); });
            });
        });
    });
    return text;
}

std::string guest_cfg_dot(const GuestCfg &cfg) {
    std::string text = "digraph guest_cfg {\n  node [shape=box];\n";
    for (std::size_t id = 0; id < cfg.blocks.size(); ++id) {
        const auto &block = cfg.blocks[id];
        const auto &first = cfg.instructions[block.instructions.front()];
        auto label = first.location ? std::format("bytecode {:#x}", first.location->bytecode)
                                   : std::format("native {:#x}", first.handler);
        text += std::format("  b{} [label=\"block {}\\n{}\\n{} instructions{}\"];\n", id, id,
            label, block.instructions.size(), cfg.instructions[block.instructions.back()].returned ? "\\nreturn" : "");
        for (auto next : block.successors) text += std::format("  b{} -> b{};\n", id, next);
    }
    return text + "}\n";
}

} // namespace taroo::devirt
