#include "taroo/devirt/block_semantics.hpp"
#include "taroo/devirt/export.hpp"
#include "taroo/image/loader.hpp"
#include "taroo/lift/state.hpp"
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <format>
#include <map>
#include <optional>
#include <tuple>

using namespace taroo;

namespace {
constexpr unsigned suffix_count = 8;
constexpr std::uint64_t final_handler = 0x1010 + suffix_count * 16;
constexpr std::uint64_t return_token = 39321;

Result<devirt::EvalResult> run_body(std::string_view body, devirt::ByteStore &memory,
                                   const devirt::EvalOptions &options) {
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(std::format(R"(
        target datalayout = "{}"
        declare i64 @__taroo_read_64(ptr, i64)
        declare void @__taroo_write_64(ptr, i64, i64)
        define i64 @region(ptr %state, ptr %mem) {{ {} }}
    )", lift::guest_data_layout(), body), diagnostic, context);
    if (!module || llvm::verifyModule(*module))
        return make_error(ErrorCode::Internal, "invalid indexed-block test IR");
    return devirt::evaluate(*module->getFunction("region"), layout, memory, options);
}

devirt::HandlerEvaluator fixture(bool cross_word = false) {
    return [cross_word](std::uint64_t at, devirt::ByteStore &memory,
                        const devirt::EvalOptions &options) -> Result<devirt::EvalResult> {
        if (at == 0x1000) {
            const auto copies = cross_word ? R"(
                %copy1 = getelementptr i8, ptr %state, i64 128
                %copy2 = getelementptr i8, ptr %state, i64 136
                store i64 %x, ptr %copy1
                store i64 %x, ptr %copy2
            )" : "";
            return run_body(std::format(R"(
                %x = call i64 @__taroo_read_64(ptr %mem, i64 36864)
                %bit = and i64 %x, 1
                %offset = shl i64 %bit, 3
                %address = add i64 %offset, 32768
                %selected = call i64 @__taroo_read_64(ptr %mem, i64 %address)
                %saved = getelementptr i8, ptr %state, i64 64
                store i64 %selected, ptr %saved
                call void @__taroo_write_64(ptr %mem, i64 40960, i64 %selected)
                {}
                ret i64 4112
            )", copies), memory, options);
        }
        if (at >= 0x1010 && at < final_handler && (at & 15) == 0) {
            return run_body(std::format(R"(
                %saved = getelementptr i8, ptr %state, i64 64
                %before = load i64, ptr %saved
                %after = add i64 %before, 1
                store i64 %after, ptr %saved
                call void @__taroo_write_64(ptr %mem, i64 {}, i64 %after)
                ret i64 {}
            )", 0xa010 + ((at - 0x1010) / 16) * 8, at + 16), memory, options);
        }
        if (at == final_handler) {
            const auto index = cross_word ? R"(
                %copy1 = getelementptr i8, ptr %state, i64 128
                %copy2 = getelementptr i8, ptr %state, i64 136
                %left = load i64, ptr %copy1
                %right = load i64, ptr %copy2
                %bit = xor i64 %left, %right
            )" : R"(
                %saved = getelementptr i8, ptr %state, i64 64
                %selected = load i64, ptr %saved
                %high = lshr i64 %selected, 8
                %bit = and i64 %high, 1
            )";
            return run_body(std::format(R"(
                {}
                %offset = shl i64 %bit, 3
                %address = add i64 %offset, 33024
                %value = call i64 @__taroo_read_64(ptr %mem, i64 %address)
                call void @__taroo_write_64(ptr %mem, i64 41216, i64 %value)
                ret i64 39321
            )", index), memory, options);
        }
        return make_error(ErrorCode::Internal, "unexpected indexed-block handler");
    };
}

devirt::ByteStore initial(const image::BinaryImage &image) {
    devirt::ByteStore memory(&image);
    // Distinct mapped selected values retain exact pointer-context variants.
    memory.write(0x8000, 8, 0x1100);
    memory.write(0x8008, 8, 0x1200);
    memory.write(0x8100, 8, 0x77);
    memory.write(0x8108, 8, 0x88);
    return memory;
}

devirt::GuestRecoveryOptions options(bool split) {
    devirt::GuestRecoveryOptions result;
    result.eval.return_address = return_token;
    result.eval.seed_return_address = false;
    result.max_evaluations = 1000;
    result.max_handler_paths = 32;
    result.retain_block_entries = true;
    result.split_indexed_forks = split;
    return result;
}

using Program = std::vector<std::pair<std::size_t, devirt::BlockSemantics>>;
Result<Program> transfers(const devirt::GuestCfg &cfg, const devirt::HandlerEvaluator &handler,
                          const image::BinaryImage &image) {
    Program result;
    devirt::BlockSemanticOptions semantic;
    semantic.eval.return_address = return_token;
    semantic.max_evaluations = 1000;
    semantic.max_paths = 32;
    semantic.capture_memory_effects = true;
    for (const auto &entry : cfg.block_entries) {
        std::vector<std::uint64_t> addresses;
        for (auto id : cfg.blocks[entry.block].instructions) addresses.push_back(cfg.instructions[id].handler);
        auto recovered = devirt::recover_block_semantics(handler, image, addresses, entry.memory, semantic);
        if (!recovered) return std::unexpected(recovered.error());
        result.emplace_back(entry.block, std::move(*recovered));
    }
    return result;
}

using Bytes = devirt::ByteStore::ConcreteBytes;
void write(Bytes &bytes, std::uint64_t at, unsigned size, std::uint64_t value) {
    for (unsigned i = 0; i < size; ++i) bytes[at + i] = static_cast<std::uint8_t>(value >> (i * 8));
}
std::optional<std::uint64_t> value(const devirt::SemanticExpression &expression, const Bytes &memory) {
    if (!expression || !expression.exact() || expression.width() > 64) return {};
    std::map<std::uint64_t, llvm::APInt> inputs;
    for (const auto &input : expression.inputs()) {
        if (input.opaque || !input.address) return {};
        llvm::APInt bits(input.width, 0);
        for (unsigned byte = 0; byte < (input.width + 7) / 8; ++byte)
            if (auto found = memory.find(*input.address + byte); found != memory.end())
                bits |= llvm::APInt(input.width, found->second).shl(byte * 8);
        if (!(bits & input.known.Zero).isZero() || (bits & input.known.One) != input.known.One) return {};
        inputs.emplace(input.id, std::move(bits));
    }
    auto evaluated = expression.evaluate(inputs);
    if (!evaluated) return {};
    return evaluated->getZExtValue();
}

using Access = std::tuple<bool, std::uint64_t, unsigned, std::uint64_t, std::uint64_t>;
struct Trace { Bytes memory; std::vector<Access> accesses; auto operator<=>(const Trace &) const = default; };
std::optional<Trace> execute(const devirt::GuestCfg &cfg, const Program &program,
                             Bytes memory, std::uint64_t seed) {
    write(memory, 0x9000, 8, seed);
    std::map<std::uint64_t, std::size_t> heads;
    for (std::size_t block = 0; block < cfg.blocks.size(); ++block)
        heads.emplace(cfg.instructions[cfg.blocks[block].instructions.front()].handler, block);
    Trace trace{std::move(memory), {}};
    auto block = cfg.entry_block;
    for (unsigned step = 0; step < 16; ++step) {
        using Match = std::tuple<devirt::EvalStop, std::optional<std::uint64_t>, Bytes, std::vector<Access>>;
        std::optional<Match> selected;
        for (const auto &[owner, transfer] : program) {
            if (owner != block || !transfer.complete) continue;
            const bool constants = std::ranges::all_of(transfer.entry_constants, [&](auto byte) {
                auto found = trace.memory.find(byte.first);
                return (found == trace.memory.end() ? 0 : found->second) == byte.second;
            });
            if (!constants) continue;
            for (const auto &outcome : transfer.outcomes) {
                if (!std::ranges::all_of(outcome.guards, [&](const auto &guard) {
                    auto evaluated = value(guard, trace.memory); return evaluated && *evaluated != 0;
                })) continue;
                auto updated = trace.memory;
                std::vector<Access> accesses;
                bool valid = true;
                for (const auto &effect : outcome.effects) {
                    auto evaluated = value(effect.value, trace.memory);
                    if (!evaluated) { valid = false; break; }
                    write(updated, effect.address, effect.bytes, *evaluated);
                }
                for (const auto &access : outcome.memory_accesses) {
                    auto evaluated = value(access.value, trace.memory);
                    if (!evaluated) { valid = false; break; }
                    accesses.emplace_back(access.write, access.address, access.bytes, *evaluated, access.handler);
                }
                if (!valid) continue;
                Match match{outcome.stop, outcome.next, std::move(updated), std::move(accesses)};
                if (selected && *selected != match) return {}; // Never weaken ambiguous-match checks.
                selected = std::move(match);
            }
        }
        if (!selected) return {};
        trace.memory = std::move(std::get<2>(*selected));
        const auto &accesses = std::get<3>(*selected);
        trace.accesses.insert(trace.accesses.end(), accesses.begin(), accesses.end());
        if (std::get<0>(*selected) == devirt::EvalStop::Returned) return trace;
        auto next = std::get<1>(*selected);
        if (!next || !heads.contains(*next)) return {};
        block = heads.at(*next);
    }
    return {};
}
}

TEST(DevirtIndexedBlock, OptionalBoundaryPreservesRealLookupGuardsEffectsAndOrder) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto image = image::load_raw(std::vector<std::uint8_t>(0x4000), Arch::X86_64, 0x1000);
    const auto handler = fixture();
    const auto memory = initial(image);
    auto plain = devirt::recover_guest_cfg(handler, image, 0x1000, memory, options(false));
    auto split = devirt::recover_guest_cfg(handler, image, 0x1000, memory, options(true));
    ASSERT_TRUE(plain) << plain.error().message;
    ASSERT_TRUE(split) << split.error().message;
    ASSERT_TRUE(plain->exploration_complete);
    ASSERT_TRUE(split->exploration_complete);
    EXPECT_FALSE(devirt::GuestRecoveryOptions{}.split_indexed_forks);
    ASSERT_EQ(plain->instructions.size(), suffix_count + 2u);
    ASSERT_EQ(split->instructions.size(), plain->instructions.size());
    for (std::size_t i = 0; i < plain->instructions.size(); ++i) {
        EXPECT_EQ(split->instructions[i].handler, plain->instructions[i].handler);
        EXPECT_EQ(split->instructions[i].returned, plain->instructions[i].returned);
        EXPECT_EQ(split->instructions[i].edges.size(), plain->instructions[i].edges.size());
        for (std::size_t edge = 0; edge < plain->instructions[i].edges.size(); ++edge)
            EXPECT_EQ(split->instructions[i].edges[edge].target, plain->instructions[i].edges[edge].target);
    }
    EXPECT_EQ(split->evaluations, plain->evaluations);
    EXPECT_EQ(split->state_partitions, plain->state_partitions);
    ASSERT_EQ(plain->blocks.size(), 1u);
    ASSERT_EQ(split->blocks.size(), 2u);
    ASSERT_EQ(split->blocks[0].instructions.size(), 1u);
    EXPECT_TRUE(split->instructions[0].indexed_fork);
    EXPECT_FALSE(split->instructions.back().indexed_fork);
    EXPECT_EQ(split->blocks[0].successors, (std::vector<std::size_t>{1}));
    EXPECT_EQ(split->block_entries.size(), 3u); // prefix plus both selected-value suffix variants.
    for (std::size_t block = 0; block < split->blocks.size(); ++block)
        EXPECT_TRUE(std::ranges::any_of(split->block_entries, [&](auto &entry) { return entry.block == block; }));
    const auto serialized = devirt::guest_cfg_json(*split);
    EXPECT_NE(serialized.find("\"split_indexed_forks\": true"), std::string::npos);
    EXPECT_NE(serialized.find("\"indexed_fork\": true"), std::string::npos);
    auto original = transfers(*plain, handler, image);
    auto partitioned = transfers(*split, handler, image);
    ASSERT_TRUE(original) << original.error().message;
    ASSERT_TRUE(partitioned) << partitioned.error().message;
    for (const auto &[block, transfer] : *partitioned) {
        ASSERT_TRUE(transfer.complete) << block;
        for (const auto &outcome : transfer.outcomes) EXPECT_TRUE(outcome.memory_trace_complete);
    }
    ASSERT_EQ(original->size(), 1u);
    ASSERT_EQ(original->front().second.outcomes.size(), 2u);
    EXPECT_FALSE(original->front().second.outcomes.front().guards.empty());
    for (auto seed : std::array<std::uint64_t, 8>{0, 1, 2, 3, 127, 128, 1ull << 63, ~0ull}) {
        auto before = execute(*plain, *original, memory.written(), seed);
        auto after = execute(*split, *partitioned, memory.written(), seed);
        ASSERT_TRUE(before) << seed;
        ASSERT_TRUE(after) << seed;
        EXPECT_EQ(*before, *after);
        ASSERT_EQ(after->accesses.size(), suffix_count + 5u);
        EXPECT_EQ(std::get<1>(after->accesses[1]), (seed & 1) ? 0x8008u : 0x8000u);
        EXPECT_EQ(after->memory.at(0xa100), (seed & 1) ? 0x77u : 0x88u);
    }
}

TEST(DevirtIndexedBlock, RestartedCrossWordCorrelationRemainsExplicitlyPartial) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto image = image::load_raw(std::vector<std::uint8_t>(0x4000), Arch::X86_64, 0x1000);
    const auto handler = fixture(true);
    auto plain = devirt::recover_guest_cfg(handler, image, 0x1000, initial(image), options(false));
    auto split = devirt::recover_guest_cfg(handler, image, 0x1000, initial(image), options(true));
    ASSERT_TRUE(plain);
    ASSERT_TRUE(split);
    ASSERT_TRUE(plain->exploration_complete);
    ASSERT_TRUE(split->exploration_complete);
    auto original = transfers(*plain, handler, image);
    auto partitioned = transfers(*split, handler, image);
    ASSERT_TRUE(original);
    ASSERT_TRUE(partitioned);
    ASSERT_EQ(original->size(), 1u);
    EXPECT_TRUE(original->front().second.complete);
    bool partial = false;
    for (const auto &[block, transfer] : *partitioned) {
        if (block == split->entry_block) { EXPECT_TRUE(transfer.complete); continue; }
        partial = true;
        EXPECT_FALSE(transfer.complete);
        EXPECT_TRUE(std::ranges::any_of(transfer.outcomes, [](const auto &outcome) {
            return !outcome.exact && !outcome.gaps.empty() && outcome.stop == devirt::EvalStop::Unknown;
        }));
    }
    EXPECT_TRUE(partial);
}

TEST(DevirtIndexedBlock, BooleanReplayDoesNotInventAnIndexedBoundary) {
    auto image = image::load_raw(std::vector<std::uint8_t>(0x100), Arch::X86_64, 0x1000);
    auto recovered = devirt::recover_guest_cfg([](auto at, auto &, const auto &eval) -> Result<devirt::EvalResult> {
        devirt::EvalResult result;
        if (at != 0x1000) { result.stop = devirt::EvalStop::Returned; return result; }
        if (eval.branch_choices.empty()) result.stop = devirt::EvalStop::DataBranch;
        else { result.stop = devirt::EvalStop::Dispatch; result.next = 0x1010; result.branches_taken = 1; }
        return result;
    }, image, 0x1000, devirt::ByteStore(&image), options(true));
    ASSERT_TRUE(recovered);
    EXPECT_TRUE(recovered->exploration_complete);
    EXPECT_EQ(recovered->blocks.size(), 1u);
    EXPECT_TRUE(std::ranges::none_of(recovered->instructions, [](auto &inst) { return inst.indexed_fork; }));
}

TEST(DevirtIndexedBlock, SparseJoinedEntryDomainHasAnExactMembershipContract) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto image = image::load_raw(std::vector<std::uint8_t>(0x100), Arch::X86_64, 0x1000);
    devirt::ByteStore left(&image);
    left.write(0x8100, 8, 17); left.write(0x1fed8, 8, 29);
    left.write(0xa000, 8, 0x8100);
    auto right = left; right.write(0xa000, 8, 0x1fed8);
    ASSERT_TRUE(left.widen_with(right));
    devirt::HandlerEvaluator handler = [](auto, auto &memory, const auto &options) {
        return run_body(R"(
            %address = call i64 @__taroo_read_64(ptr %mem, i64 40960)
            %value = call i64 @__taroo_read_64(ptr %mem, i64 %address)
            call void @__taroo_write_64(ptr %mem, i64 45056, i64 %value)
            ret i64 39321
        )", memory, options);
    };
    devirt::BlockSemanticOptions opts;
    opts.eval.seed_return_address = false;
    opts.eval.return_address = return_token;
    opts.capture_memory_effects = true;
    const std::array<std::uint64_t, 1> handlers{0x1000};
    auto recovered = devirt::recover_block_semantics(handler, image, handlers, left, opts);
    ASSERT_TRUE(recovered) << recovered.error().message;
    ASSERT_TRUE(recovered->complete);
    ASSERT_EQ(recovered->outcomes.size(), 2u);
    // 0x8108 satisfies the common bit mask but is not in the sparse set.
    for (auto address : {0x8100ull, 0x1fed8ull, 0x8108ull, 0ull}) {
        auto bytes = left.written(); write(bytes, 0xa000, 8, address);
        unsigned matches = 0;
        for (const auto &outcome : recovered->outcomes) {
            ASSERT_TRUE(outcome.exact); ASSERT_TRUE(outcome.memory_trace_complete);
            ASSERT_FALSE(outcome.guards.empty());
            const bool match = std::ranges::all_of(outcome.guards, [&](const auto &guard) {
                return value(guard, bytes) == 1;
            });
            if (!match) continue;
            ++matches;
            const auto effect = std::ranges::find_if(outcome.effects, [](const auto &e) { return e.address == 0xb000; });
            ASSERT_NE(effect, outcome.effects.end());
            EXPECT_EQ(value(effect->value, bytes), address == 0x8100 ? 17u : 29u);
        }
        EXPECT_EQ(matches, (address == 0x8100 || address == 0x1fed8) ? 1u : 0u);
    }
}

TEST(DevirtIndexedBlock, EntryDomainsDoNotSurviveWritesOrCreateCrossWordEquality) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore left;
    left.write(0xa000, 8, 2); left.write(0xa008, 8, 2);
    auto right = left; right.write(0xa000, 8, 5); right.write(0xa008, 8, 5);
    ASSERT_TRUE(left.widen_with(right));
    auto overwritten = left; overwritten.write(0xa000, 1, 9);
    auto overwritten_guards = overwritten.begin_semantic_block(true);
    ASSERT_EQ(overwritten_guards.size(), 1u); // containing domain invalidated
    auto guards = left.begin_semantic_block(true);
    ASSERT_EQ(guards.size(), 2u);
    auto bytes = left.written(); write(bytes, 0xa000, 8, 2); write(bytes, 0xa008, 8, 5);
    for (const auto &guard : guards) EXPECT_EQ(value(guard, bytes), 1u);
    EXPECT_EQ(value(left.semantic_value(0xa000, 8), bytes), 2u);
    EXPECT_EQ(value(left.semantic_value(0xa008, 8), bytes), 5u);
    // A second semantic restart drops historical assumptions and selectors.
    EXPECT_TRUE(left.begin_semantic_block().empty());
    write(bytes, 0xa000, 8, 7);
    EXPECT_EQ(value(left.semantic_value(0xa000, 8), bytes), 7u);
}

TEST(DevirtIndexedBlock, FiniteEntryContractCannotDiscardAnUnmappedMember) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto image = image::load_raw(std::vector<std::uint8_t>(0x100), Arch::X86_64, 0x1000);
    devirt::ByteStore left(&image);
    left.write(0xa000, 8, 0x1000);
    auto right = left; right.write(0xa000, 8, 0x9000);
    ASSERT_TRUE(left.widen_with(right));
    devirt::BlockSemanticOptions options;
    options.eval.seed_return_address = false;
    options.eval.return_address = return_token;
    const std::array<std::uint64_t, 1> handlers{0x1000};
    auto recovered = devirt::recover_block_semantics([](auto, auto &memory, const auto &eval) {
        return run_body(R"(
            %pointer = call i64 @__taroo_read_64(ptr %mem, i64 40960)
            %target = call i64 @__taroo_read_64(ptr %mem, i64 %pointer)
            ret i64 %target
        )", memory, eval);
    }, image, handlers, left, options);
    ASSERT_TRUE(recovered);
    EXPECT_FALSE(recovered->complete);
    EXPECT_TRUE(std::ranges::any_of(recovered->outcomes, [](const auto &outcome) {
        return !outcome.exact && !outcome.gaps.empty();
    }));
}

TEST(DevirtIndexedBlock, DerivedStoredDomainIsRebasedAtItsCurrentAddress) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    devirt::ByteStore memory;
    memory.write(0xa000, 8, 0x8100);
    auto other = memory; other.write(0xa000, 8, 0x1fed8);
    ASSERT_TRUE(memory.widen_with(other));
    devirt::EvalOptions opts;
    opts.seed_return_address = false;
    auto stored = run_body(R"(
        %pointer = call i64 @__taroo_read_64(ptr %mem, i64 40960)
        %derived = add i64 %pointer, 8
        call void @__taroo_write_64(ptr %mem, i64 40968, i64 %derived)
        ret i64 4112
    )", memory, opts);
    ASSERT_TRUE(stored);
    ASSERT_EQ(stored->stop, devirt::EvalStop::Dispatch);
    // Destroy the original source after copying. The derived word still has
    // its old value; an input's historical address is not a current alias.
    memory.write(0xa000, 8, 0);
    auto guards = memory.begin_semantic_block(true);
    ASSERT_EQ(guards.size(), 1u);
    for (const auto &input : guards[0].inputs()) EXPECT_EQ(input.address, 0xa008u);
    for (auto candidate : {0x8108ull, 0x1fee0ull, 0x8100ull, 0x8109ull}) {
        auto bytes = memory.written(); write(bytes, 0xa008, 8, candidate);
        const bool valid = candidate == 0x8108 || candidate == 0x1fee0;
        EXPECT_EQ(value(guards[0], bytes) == 1, valid);
        if (valid) EXPECT_EQ(value(memory.semantic_value(0xa008, 8), bytes), candidate);
    }
}
