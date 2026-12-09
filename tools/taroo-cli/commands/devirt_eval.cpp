// Partial/symbolic VM evaluation CLI subcommand: vmeval.
// Compiled only when TAROO_BUILD_DEVIRT is enabled.

#include "args.hpp"
#include "commands.hpp"

#include "taroo/arch/register_file.hpp"
#include "taroo/devirt/block_semantics.hpp"
#include "taroo/devirt/eval.hpp"
#include "taroo/devirt/explore.hpp"
#include "taroo/devirt/export.hpp"
#include "taroo/devirt/expression.hpp"
#include "taroo/devirt/guest_cfg.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/devirt/region.hpp"
#include "taroo/devirt/summary.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/lift/optimize.hpp"
#include "taroo/lift/state.hpp"
#include "taroo/sem/lifter.hpp"

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#include <limits>
#include <map>
#include <optional>
#include <print>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace taroo::cli {


namespace {

// ─── vmeval helpers ─────────────────────────────────────────────────────────

// The native address a lifted block stands for: from its "i_<hex>" name, else
// from the first taroo.pc metadata in it.
std::optional<std::uint64_t> native_block_address(const llvm::BasicBlock &block) {
    const auto name = block.getName();
    if (name.starts_with("i_")) {
        const auto suffix = name.drop_front(2);
        const auto hex = suffix.take_while([](char ch) {
            return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
        });
        if (!hex.empty())
            if (auto address = parse_hex(hex.str())) return address;
    }
    for (const auto &instruction : block)
        if (const auto *pc = instruction.getMetadata("taroo.pc"); pc && pc->getNumOperands() == 1)
            if (const auto *value =
                    llvm::mdconst::dyn_extract<llvm::ConstantInt>(pc->getOperand(0)))
                return value->getZExtValue();
    return std::nullopt;
}

// The native successors (taken, not taken) of the one conditional branch at
// native `address` in `function`; nullopt when there is none, or more than one.
std::optional<std::array<std::optional<std::uint64_t>, 2>>
native_branch_targets(const llvm::Function &function, std::uint64_t address) {
    std::optional<std::array<std::optional<std::uint64_t>, 2>> result;
    for (const auto &block : function) {
        const auto *branch = llvm::dyn_cast<llvm::BranchInst>(block.getTerminator());
        if (!branch || !branch->isConditional()) continue;
        const auto *pc = branch->getMetadata("taroo.pc");
        const auto *value = pc && pc->getNumOperands() == 1
                                ? llvm::mdconst::dyn_extract<llvm::ConstantInt>(pc->getOperand(0))
                                : nullptr;
        if (!value || value->getZExtValue() != address) continue;
        if (result) return std::nullopt;
        result = std::array{native_block_address(*branch->getSuccessor(0)),
                            native_block_address(*branch->getSuccessor(1))};
    }
    return result;
}

struct VmevalConfig {
    bool explore = false;
    bool inline_helpers = false;
    bool summarize = false;
    bool as_program = false;
    std::uint64_t chain = 1;
    std::optional<std::uint32_t> arena_nodes;
    std::optional<std::string> tree_dot;
    std::optional<std::uint64_t> max_paths;
    std::optional<std::uint64_t> max_evals;
    std::optional<std::uint64_t> max_cache;
    taroo::devirt::RegionLiftOptions lift_options;
    taroo::devirt::EvalOptions eval_options;
    std::set<std::uint64_t> carry_loop_entries;
    std::map<std::uint64_t, std::uint64_t> native_branch_choices;
    std::vector<std::pair<std::uint64_t, unsigned>> unknown_memory;
};


std::optional<VmevalConfig> parse_vmeval_config(const FileArgs &args, std::string &error) {
    VmevalConfig cfg;
    cfg.lift_options.fold_carry_loops = args.has("--fold-carry-loops");
    cfg.lift_options.optimize = cfg.lift_options.fold_carry_loops;
    cfg.lift_options.fold_image_reads = false;
    cfg.lift_options.stack_memory = false;
    cfg.inline_helpers = args.has("--inline-helpers");
    cfg.lift_options.inline_small_calls = cfg.inline_helpers;
    cfg.lift_options.preserve_static_frontiers = cfg.inline_helpers;
    cfg.explore = args.has("--explore");
    cfg.summarize = args.has("--summary");
    cfg.as_program = args.has("--program");

    for (std::string_view val : args.values("--fold-carry-loops-at")) {
        auto address = parse_hex(val);
        if (!address || cfg.explore) {
            error = "--fold-carry-loops-at requires a hex region entry and a linear walk";
            return std::nullopt;
        }
        cfg.carry_loop_entries.insert(*address);
    }
    if (cfg.explore && !args.values("--branch-to").empty()) {
        error = "--branch-to requires a linear walk";
        return std::nullopt;
    }
    if (cfg.explore && cfg.inline_helpers) {
        error = "--inline-helpers currently supports linear vmeval walks only";
        return std::nullopt;
    }
    if (auto dot = args.value("--tree-dot")) {
        if (!cfg.explore || dot->empty()) {
            error = "--tree-dot requires --explore and a nonempty output path";
            return std::nullopt;
        }
        cfg.tree_dot = std::string(*dot);
    }
    if (cfg.explore && (cfg.summarize || cfg.as_program)) {
        error = "--explore cannot be combined with --summary or --program";
        return std::nullopt;
    }

    cfg.chain = cfg.explore ? 4096 : 1;
    for (std::string_view text : args.values("--chain")) {
        auto value = parse_decimal<std::uint64_t>(text);
        if (!value || *value == 0) {
            error = "--chain requires a positive decimal integer";
            return std::nullopt;
        }
        cfg.chain = *value;
    }

    cfg.eval_options.prove_constants = args.has("--prove-constants");
    cfg.eval_options.normalize_expressions = cfg.inline_helpers || cfg.eval_options.prove_constants;
    cfg.eval_options.normalize_state_at_boundaries = args.has("--normalize-state");

    for (std::string_view text : args.values("--constant-proof-rounds")) {
        unsigned value = 0;
        if (!parse_bounded_unsigned("--constant-proof-rounds", text, 1u, 4u, value, error))
            return std::nullopt;
        cfg.eval_options.constant_proof_rounds = value;
    }
    for (std::string_view text : args.values("--constant-root-timeout-ms")) {
        unsigned value = 0;
        if (!parse_bounded_unsigned("--constant-root-timeout-ms", text, 1u, 300000u, value, error))
            return std::nullopt;
        cfg.eval_options.constant_root_timeout_ms = value;
    }
    for (std::string_view text : args.values("--arena-nodes")) {
        unsigned value = 0;
        if (!parse_bounded_unsigned("--arena-nodes", text, 1024u, 1u << 28, value, error))
            return std::nullopt;
        cfg.arena_nodes = value;
    }

    for (std::string_view text : args.values("--unknown-memory")) {
        const auto colon = text.find(':');
        const auto address = parse_hex(text.substr(0, colon));
        const auto count_text =
            colon == std::string_view::npos ? std::string_view{} : text.substr(colon + 1);
        const auto count = parse_decimal<unsigned>(count_text);
        if (!address || !count || *count == 0 || *count > 4096u ||
            *address > std::numeric_limits<std::uint64_t>::max() - (*count - 1)) {
            error = "--unknown-memory requires a hex address and 1..4096 decimal bytes";
            return std::nullopt;
        }
        cfg.unknown_memory.emplace_back(*address, *count);
    }

    cfg.eval_options.fork_indexed_reads = args.has("--fork-reads");
    for (std::string_view list : args.values("--pick")) {
        cfg.eval_options.fork_indexed_reads = true;
        do {
            const auto comma = list.find(',');
            const auto item = list.substr(0, comma);
            auto choice = parse_decimal<unsigned>(item);
            if (!choice) {
                error = "--pick requires comma-separated nonnegative indices";
                return std::nullopt;
            }
            cfg.eval_options.indexed_choices.push_back(*choice);
            if (comma == std::string_view::npos) break;
            list.remove_prefix(comma + 1);
        } while (true);
    }

    for (std::string_view text : args.values("--take"))
        for (char c : text)
            if (c == '0' || c == '1') cfg.eval_options.branch_choices.push_back(c == '1');

    for (std::string_view item : args.values("--take-at")) {
        const auto colon = item.find(':');
        const auto address = parse_hex(item.substr(0, colon));
        const auto bit = colon == std::string_view::npos ? std::string_view{} : item.substr(colon + 1);
        if (cfg.explore || !address || (bit != "0" && bit != "1")) {
            error = "--take-at requires <hex native address>:<0|1> and a linear walk";
            return std::nullopt;
        }
        const bool take = bit == "1";
        auto [found, inserted] = cfg.eval_options.branch_choices_at.emplace(*address, take);
        if (!inserted && found->second != take) {
            error = std::format("conflicting --take-at choices for {:#x}", *address);
            return std::nullopt;
        }
    }

    auto parse_address_map = [&](std::string_view opt_name,
                                 std::map<std::uint64_t, std::uint64_t> &dest) {
        for (std::string_view item : args.values(opt_name)) {
            const auto colon = item.find(':');
            const auto pc = parse_hex(item.substr(0, colon));
            const auto target =
                colon == std::string_view::npos ? std::nullopt : parse_hex(item.substr(colon + 1));
            if (cfg.explore || !pc || !target) {
                error = std::format("{} requires <hex native address>:<hex target> and a linear walk",
                                    opt_name);
                return false;
            }
            auto [found, inserted] = dest.emplace(*pc, *target);
            if (!inserted && found->second != *target) {
                error = std::format("conflicting {} choices for {:#x}", opt_name, *pc);
                return false;
            }
        }
        return true;
    };
    if (!parse_address_map("--memory-at", cfg.eval_options.memory_choices_at) ||
        !parse_address_map("--dispatch-at", cfg.eval_options.dispatch_choices_at))
        return std::nullopt;

    for (std::string_view spec : args.values("--branch-to")) {
        const auto colon = spec.find(':');
        const auto pc = parse_hex(spec.substr(0, colon));
        const auto target =
            colon == std::string_view::npos ? std::nullopt : parse_hex(spec.substr(colon + 1));
        if (!pc || !target || cfg.eval_options.branch_choices_at.contains(*pc) ||
            (cfg.native_branch_choices.contains(*pc) && cfg.native_branch_choices.at(*pc) != *target)) {
            error = "--branch-to requires distinct hex instruction:successor choices";
            return std::nullopt;
        }
        cfg.native_branch_choices.emplace(*pc, *target);
    }

    auto parse_positive_limit = [&](std::string_view opt_name,
                                    std::optional<std::uint64_t> &dest) {
        for (std::string_view text : args.values(opt_name)) {
            auto value = parse_decimal<std::uint64_t>(text);
            if (!value || *value == 0) {
                error = std::format("{} requires a positive decimal integer", opt_name);
                return false;
            }
            dest = *value;
        }
        return true;
    };
    if (!parse_positive_limit("--max-paths", cfg.max_paths) ||
        !parse_positive_limit("--max-evals", cfg.max_evals) ||
        !parse_positive_limit("--max-cache", cfg.max_cache))
        return std::nullopt;

    return cfg;
}

int run_vmeval_explore(taroo::sem::Lifter &lifter, const taroo::image::BinaryImage &image,
                       std::uint64_t entry, taroo::devirt::ByteStore memory,
                       const VmevalConfig &cfg) {
    if (!taroo::devirt::symbolic_evaluation_available()) {
        std::println(stderr, "error: --explore requires the bitwright expression backend");
        return 1;
    }
    taroo::devirt::ExploreOptions walk;
    walk.eval = cfg.eval_options;
    walk.eval.fork_indexed_reads = true;
    walk.max_handlers_per_path = cfg.chain;
    if (cfg.max_paths) walk.max_paths = static_cast<std::size_t>(*cfg.max_paths);
    if (cfg.max_evals) walk.max_evaluations = *cfg.max_evals;
    if (cfg.max_cache) walk.max_cached_handlers = static_cast<std::size_t>(*cfg.max_cache);

    std::size_t number = 0;
    walk.on_path = [&](const taroo::devirt::ExploredPath &path) {
        std::string take, pick;
        for (bool choice : path.branch_choices) take += choice ? '1' : '0';
        for (unsigned choice : path.indexed_choices) {
            if (!pick.empty()) pick += ',';
            pick += std::to_string(choice);
        }
        std::println("path {}: {} handlers -> {} at {:#x}  --take={} --pick={}", ++number,
                     path.handlers, taroo::devirt::to_string(path.result.stop), path.address, take,
                     pick);
        if (!path.result.detail.empty()) std::println("    {}", path.result.detail);
        for (auto candidate : path.result.read_choices)
            std::println("    unresolved candidate: {:#x}", candidate);
        std::fflush(stdout);
    };
    auto walked = taroo::devirt::explore_paths(lifter, image, entry, std::move(memory), walk);
    if (!walked) {
        std::println(stderr, "error: {}", walked.error().message);
        return 1;
    }
    const auto returned = std::ranges::count_if(walked->paths, [](const auto &path) {
        return path.result.stop == taroo::devirt::EvalStop::Returned;
    });
    if (cfg.tree_dot && !write_file(*cfg.tree_dot, taroo::devirt::exploration_dot(*walked)))
        return 1;
    std::println("{} paths, {} returned, {} unresolved; {} forks, {} evaluations, {} cached handlers{}",
                 walked->paths.size(), returned,
                 walked->paths.size() - static_cast<std::size_t>(returned), walked->forks,
                 walked->evaluations, walked->cached_handlers,
                 walked->truncated ? "; budget exhausted" : "");
    return returned == static_cast<std::ptrdiff_t>(walked->paths.size()) ? 0 : 2;
}

void print_vmeval_summary(const taroo::image::BinaryImage &image,
                          const std::vector<taroo::devirt::WalkStep> &steps, bool as_program) {
    const auto &file = taroo::arch::RegisterFile::get(image.arch());
    const auto summaries = taroo::devirt::summarize_walk(file, steps, &image);
    std::map<std::string_view, std::size_t> kinds;
    for (const auto &summary : summaries) {
        const auto op = taroo::devirt::classify(summary);
        ++kinds[taroo::devirt::to_string(op)];
        if (!as_program)
            std::println("{}", summary.line(file));
        else if (op != taroo::devirt::GuestOp::Decode)
            std::println("{}", taroo::devirt::program_line(summary));
    }
    if (as_program)
        for (const auto &[kind, count] : kinds) std::println("; {:>5}  {}", count, kind);
}

void print_vmeval_single_result(const taroo::image::BinaryImage &image,
                                const taroo::devirt::EvalResult &result) {
    const auto &file = taroo::arch::RegisterFile::get(image.arch());
    for (std::string_view name : {"rsp", "rbp", "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "r8",
                                  "r9", "r10", "r11", "r12", "r13", "r14", "r15"}) {
        if (auto reg = file.find(name)) {
            if (auto it = result.registers.find(*reg); it != result.registers.end())
                std::println("  {:<4} {:#x}", name, it->second);
            else if (result.symbolic_registers.contains(*reg))
                std::println("  {:<4} <guest data>", name);
        }
    }
    for (const std::string &root : result.unknown_roots)
        std::println("  guest data from {}", root);
    if (!result.writes.empty()) std::println("  writes:");
    for (const auto &write : result.writes) {
        if (write.value)
            std::println("    [{:#x}] {} = {:#x}", write.address, write.bytes * 8, *write.value);
        else
            std::println("    [{:#x}] {} = guest data from {}", write.address, write.bytes * 8,
                         write.symbolic);
    }
    if (!result.reads.empty()) {
        std::print("  reads:");
        for (const auto &[address, bytes] : result.reads)
            std::print(" {:#x}/{}", address, bytes * 8);
        std::println("");
    }
}

int run_vmeval_linear(taroo::sem::Lifter &lifter, const taroo::image::BinaryImage &image,
                      std::uint64_t entry, taroo::devirt::ByteStore memory, VmevalConfig cfg) {
    auto &options = cfg.eval_options;
    std::uint64_t at = entry;
    std::vector<taroo::devirt::WalkStep> steps;
    std::map<std::uint32_t, std::uint64_t> before = options.registers;
    std::optional<taroo::devirt::EvalResult> result;
    std::map<std::uint64_t, std::uint64_t> seen;

    for (std::uint64_t step = 0; step < cfg.chain; ++step) {
        taroo::devirt::RegionOptions discovery;
        discovery.retain_fragments = cfg.inline_helpers;
        auto walked = cfg.inline_helpers
                          ? taroo::devirt::recover_call_region(lifter, image, at, discovery)
                          : taroo::devirt::recover_region(lifter, image, at, discovery);
        if (!walked) {
            std::println("  {:#x}: {}", at, walked.error().message);
            break;
        }
        llvm::LLVMContext step_context;
        auto step_module = taroo::lift::create_module(step_context, image.name(), image.arch());
        taroo::lift::StateLayout step_layout(step_context,
                                             taroo::arch::RegisterFile::get(image.arch()));
        auto step_lift_options = cfg.lift_options;
        if (cfg.carry_loop_entries.contains(at)) {
            step_lift_options.fold_carry_loops = true;
            step_lift_options.optimize = true;
        }
        auto step_fn = taroo::devirt::lift_region(*step_module, step_layout, lifter, image,
                                                  *walked, std::format("region_{:x}", at),
                                                  step_lift_options);
        if (!step_fn) {
            std::println("  {:#x}: {}", at, step_fn.error().message);
            break;
        }
        for (const auto &[pc, target] : cfg.native_branch_choices) {
            options.branch_choices_at.erase(pc);
            const auto targets = native_branch_targets(**step_fn, pc);
            if (!targets) continue;
            const bool first = (*targets)[0] && *(*targets)[0] == target;
            const bool second = (*targets)[1] && *(*targets)[1] == target;
            if (first == second) {
                std::println(stderr, "error: native successor {:#x} is not unique at branch {:#x}",
                             target, pc);
                return 1;
            }
            options.branch_choices_at[pc] = first;
        }
        auto stepped = taroo::devirt::evaluate(**step_fn, step_layout, memory, options);
        if (!stepped) {
            std::println(stderr, "error: {}", stepped.error().message);
            return 1;
        }
        options.registers.clear();
        options.seed_return_address = false;
        if (stepped->branches_taken > 0 && stepped->branches_taken <= options.branch_choices.size())
            options.branch_choices.erase(
                options.branch_choices.begin(),
                options.branch_choices.begin() + static_cast<std::ptrdiff_t>(stepped->branches_taken));
        if (stepped->indexed_choices_taken > 0 &&
            stepped->indexed_choices_taken <= options.indexed_choices.size())
            options.indexed_choices.erase(
                options.indexed_choices.begin(),
                options.indexed_choices.begin() +
                    static_cast<std::ptrdiff_t>(stepped->indexed_choices_taken));

        const std::uint64_t count = ++seen[at];
        if (cfg.summarize) {
            steps.push_back({at, before, *stepped});
        } else {
            std::println("{:#x}: {} instructions, {} steps -> {}{}{}", at, walked->size(),
                         stepped->steps, taroo::devirt::to_string(stepped->stop),
                         stepped->next ? std::format(" {:#x}", *stepped->next) : "",
                         count > 1 ? std::format(" (seen {}x)", count) : "");
            std::fflush(stdout);
        }
        before = stepped->registers;
        for (const auto &read : stepped->indexed_reads) {
            if (read.selected)
                std::println("    selected candidate {}: {:#x} for a {}-byte read", *read.selected,
                             read.addresses[*read.selected], read.bytes);
            else
                std::println("    joined {} possible addresses for a {}-byte read",
                             read.addresses.size(), read.bytes);
        }
        for (std::size_t i = 0; i < stepped->read_choices.size(); ++i)
            std::println("    candidate {}: {:#x}", i, stepped->read_choices[i]);
        if (!stepped->detail.empty()) std::println("    {}", stepped->detail);
        std::fflush(stdout);
        result = std::move(*stepped);
        if (!result->next || result->stop != taroo::devirt::EvalStop::Dispatch) break;
        at = *result->next;
    }

    if (cfg.summarize) print_vmeval_summary(image, steps, cfg.as_program);
    if (!result) return 1;
    if (cfg.chain > 1) {
        std::uint64_t total = 0;
        for (const auto &[address, count] : seen) total += count;
        std::println("{} handlers walked, {} distinct", total, seen.size());
        return 0;
    }
    print_vmeval_single_result(image, *result);
    return 0;
}

} // namespace

// Evaluates VM handler regions from a concrete VM state, one after another:
// the bookkeeping comes out as numbers (including the next handler), the
// guest's data stays unknown, and a branch the evaluator cannot decide is the
// guest's own conditional. --explore forks at those branches instead.
int cmd_vmeval(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo vmeval <file> <hex address|symbol> [--arch <arch>] [--no-eh-frame]\n"
        "                    [--set <reg>=<hex>[,...]] [--unknown-memory <hex>:<bytes>]\n"
        "                    [--take-at <hex>:<0|1>] [--inline-helpers] [--prove-constants]\n"
        "                    [--chain <N>] [--take <01...>] [--fork-reads] [--pick <0,1>]\n"
        "                    [--normalize-state] [--summary [--program]]\n"
        "                    [--constant-proof-rounds <N>] [--constant-root-timeout-ms <N>]\n"
        "                    [--arena-nodes <N>] [--dispatch-at <hex>:<hex>]\n"
        "                    [--memory-at <hex>:<hex>] [--branch-to <hex>:<hex>]\n"
        "                    [--fold-carry-loops] [--fold-carry-loops-at <hex>]\n"
        "                    [--explore] [--max-paths <N>] [--max-evals <N>]\n"
        "                    [--max-cache <N>] [--tree-dot <path>]\n"
        "\n"
        "Partially/symbolically evaluate lifted VM handler regions.";
    constexpr std::array<OptionSpec, 25> kOptions = {{
        {"--set", OptionKind::Value},
        {"--unknown-memory", OptionKind::Value},
        {"--take-at", OptionKind::Value},
        {"--inline-helpers", OptionKind::Flag},
        {"--prove-constants", OptionKind::Flag},
        {"--chain", OptionKind::Value},
        {"--take", OptionKind::Value},
        {"--fork-reads", OptionKind::Flag},
        {"--pick", OptionKind::Value},
        {"--normalize-state", OptionKind::Flag},
        {"--summary", OptionKind::Flag},
        {"--program", OptionKind::Flag},
        {"--constant-proof-rounds", OptionKind::Value},
        {"--constant-root-timeout-ms", OptionKind::Value},
        {"--arena-nodes", OptionKind::Value},
        {"--dispatch-at", OptionKind::Value},
        {"--memory-at", OptionKind::Value},
        {"--branch-to", OptionKind::Value},
        {"--fold-carry-loops", OptionKind::Flag},
        {"--fold-carry-loops-at", OptionKind::Value},
        {"--explore", OptionKind::Flag},
        {"--max-paths", OptionKind::Value},
        {"--max-evals", OptionKind::Value},
        {"--max-cache", OptionKind::Value},
        {"--tree-dot", OptionKind::Value},
    }};
    auto parsed = parse_file_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.args) return usage_error(kUsage, parsed.error);
    if (parsed.args->rest.empty())
        return usage_error(kUsage, "an entry address or symbol is required");
    if (parsed.args->rest.size() > 1)
        return usage_error(kUsage, std::format("unexpected argument '{}'", parsed.args->rest[1]));

    std::string cfg_error;
    auto cfg = parse_vmeval_config(*parsed.args, cfg_error);
    if (!cfg) return usage_error(kUsage, cfg_error);
    if (cfg->eval_options.prove_constants && !taroo::devirt::constant_proving_available()) {
        std::println(stderr, "error: --prove-constants requires a build with TAROO_WITH_Z3=ON");
        return 1;
    }

    auto image = load_or_report(*parsed.args);
    if (!image) return 1;
    auto entry = resolve_address(*image, parsed.args->rest.front());
    if (!entry) {
        std::println(stderr, "error: no such address or symbol");
        return 1;
    }
    const std::map<std::string, std::uint64_t> by_name = parse_register_assignments(*parsed.args);

    auto lifter = taroo::sem::Lifter::create(image->arch());
    if (!lifter) {
        std::println(stderr, "error: {}", lifter.error().message);
        return 1;
    }
    if (cfg->arena_nodes) taroo::devirt::set_symbolic_arena_capacity(*cfg->arena_nodes);

    llvm::LLVMContext context;
    taroo::lift::StateLayout layout(context, taroo::arch::RegisterFile::get(image->arch()));
    taroo::devirt::ByteStore memory(&*image);
    for (const auto &[address, count] : cfg->unknown_memory)
        memory.forget(address, count, "explicit symbolic memory input");
    cfg->eval_options.registers =
        taroo::devirt::with_user_environment(layout, taroo::devirt::concrete_registers(layout, by_name));

    if (cfg->explore) return run_vmeval_explore(*lifter, *image, *entry, std::move(memory), *cfg);
    return run_vmeval_linear(*lifter, *image, *entry, std::move(memory), std::move(*cfg));
}


} // namespace taroo::cli
