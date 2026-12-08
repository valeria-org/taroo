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
// form_blocks then groups instructions into maximal basic blocks.

#include "taroo/devirt/guest_cfg.hpp"
#include "taroo/image/image.hpp"
#include "replay_inputs.hpp"
#include "symbolic.hpp"
#include <llvm/IR/LLVMContext.h>
#include <algorithm>
#include <deque>
#include <format>
#include <ranges>
#include <set>
#include <tuple>

namespace taroo::devirt {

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
                std::get<2>(key), observation->stop == EvalStop::Returned, false, {}});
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
    const std::function<bool(std::uint64_t)> pointer_like = [&](std::uint64_t value) {
        const bool stack = stack_origin &&
            near_stack(value, *stack_origin, kLoopPointerStackReach, kPartitionStackReach);
        return image.is_mapped(value) || stack;
    };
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
    struct State { ByteStore memory; std::size_t instruction; bool queued = false; };
    std::deque<State> states;
    std::map<StateKey, std::size_t> locations;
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
            cfg.unresolved.push_back(std::format("{:#x}: symbolic arena during {}: {}", handler, phase, error.what()));
            arena_failed = true;
            return false;
        }
#endif
    };
    auto schedule = [&](std::uint64_t handler, const std::optional<BytecodeDispatch> &location,
                        const std::optional<BytecodeDispatch> &context, ByteStore incoming,
                        std::optional<std::size_t> predecessor) {
        if (arena_failed) return;
        const Key key = location_key(handler, location, context);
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
            if (inserted) cfg.instructions.push_back({handler, location, std::get<2>(key), false, false, {}});
            if (overflow) overflow_locations.emplace(frame_key, id);
            else {
                locations.emplace(std::move(state_key), id);
                if (options.max_pointer_contexts_per_location) ++exact_context_counts[frame_key];
            }
            states.push_back({std::move(incoming), inst->second});
            changed = true;
        } else {
            id = *existing;
            const bool back_edge = options.loop_data_word_values && predecessor &&
                reaches(states[id].instruction, *predecessor);
            const auto widened = with_arena(handler, "state widening", [&] {
                changed = states[id].memory.widen_with(incoming, options.finite_word_values,
                    back_edge ? &pointer_like : nullptr,
                    back_edge ? std::min(options.loop_data_word_values, options.finite_word_values) : 1);
            });
            if (!widened) return;
            cfg.widened_states += changed;
        }
        if (predecessor) {
            auto &edges = cfg.instructions[*predecessor].edges;
            const auto target = states[id].instruction;
            if (std::ranges::find(edges, target, &GuestEdge::target) == edges.end()) edges.push_back({target, {}});
        }
        if (changed && !states[id].queued) {
            states[id].queued = true;
            (existing ? replays : work).push_back(id);
        }
    };
    schedule(entry, {}, {}, std::move(memory), {});
    std::uint64_t last_progress = 0;
    unsigned replay_burst = 0;
    while (!arena_failed && (!work.empty() || !replays.empty()) && cfg.evaluations < options.max_evaluations) {
        const bool replay = !replays.empty() && (work.empty() || replay_burst < 8);
        auto &queue = replay ? replays : work;
        const auto id = queue.front();
        queue.pop_front();
        replay_burst = replay ? std::min(replay_burst + 1, 8u) : 0;
        states[id].queued = false;
        auto snapshot = states[id].memory;
        const auto instruction_id = states[id].instruction;
        const auto instruction = cfg.instructions[instruction_id];
        auto prepared = detail::prepare_replay_inputs(snapshot, layout, eval);
        if (!prepared) {
            cfg.unresolved.push_back(prepared.error().message);
            arena_failed = true;
            break;
        }
        std::vector<EvalOptions> pending{eval};
        std::size_t leaves = 0;
        while (!arena_failed && !pending.empty() && cfg.evaluations < options.max_evaluations) {
            auto choices = std::move(pending.back());
            pending.pop_back();
            auto after = snapshot;
            ++cfg.evaluations;
            Result<EvalResult> result;
            const auto completed = with_arena(instruction.handler, "handler evaluation", [&] {
                result = evaluate_handler(instruction.handler, after, choices);
            });
            if (!completed) break;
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
                         std::move(after), instruction_id);
            } else {
                cfg.unresolved.push_back(std::format("{:#x}: {} {}", instruction.handler,
                    to_string(result->stop), result->detail));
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
    // exception or termination handler of this function may see it.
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

} // namespace taroo::devirt
