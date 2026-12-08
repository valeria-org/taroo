// Running handler after handler, and forking at guest data (stage 3).
//
// explore_paths evaluates the handler at a guest entry, follows its dispatch
// to the next handler, and so on. When the evaluator stops at a DataBranch (a
// branch on guest data, or a read from a finite set of addresses) it replays
// that handler from its saved entry state once per arm, so the result is a
// bounded path tree (ExploreResult): nodes are straight runs of handlers,
// edges are the choices taken at forks.
//
// NativeHandlerCache is the default HandlerEvaluator: it recovers each
// handler's Region (region.cpp), lifts it (lift.cpp) -- preferably by
// appending to one shared, unoptimized function so overlapping handlers
// share IR -- and evaluates the result with the byte-level evaluator
// (eval.hpp).

#include "taroo/devirt/explore.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/lift/translator.hpp"
#include "native_entry.hpp"
#include "native_region.hpp"
#include "replay_inputs.hpp"
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <algorithm>
#include <format>

namespace taroo::devirt {

namespace {

// Native instruction addresses NativeHandlerCache remembers as reusable
// entries into already-lifted code. Past this, new handlers are still lifted
// and cached; they are just not offered as entries for later ones.
constexpr std::size_t kMaxSharedNativeEntries = 32768;

// The lifted function name of the handler at `address`.
std::string region_function_name(std::uint64_t address) { return std::format("region_{:x}", address); }

} // namespace

Result<ExploreResult> explore_paths(const HandlerEvaluator &evaluate_handler,
                                    std::uint64_t entry, ByteStore memory,
                                    const ExploreOptions &options) {
    if (!evaluate_handler || !options.max_paths || !options.max_evaluations ||
        !options.max_handlers_per_path || !options.eval.max_steps)
        return make_error(ErrorCode::InvalidArgument, "exploration limits must be positive");
    struct Pending {
        ExploredPath path;
        EvalOptions eval;
    };
    llvm::LLVMContext replay_context;
    std::unique_ptr<lift::StateLayout> replay_layout;
    auto state_arch = options.state_arch;
    if (!state_arch && memory.image()) state_arch = memory.image()->arch();
    if (state_arch)
        replay_layout = std::make_unique<lift::StateLayout>(replay_context, arch::RegisterFile::get(*state_arch));
    ExploredPath initial;
    initial.address = entry;
    initial.memory = std::move(memory);
    initial.branch_choices = options.eval.branch_choices;
    initial.indexed_choices = options.eval.indexed_choices;
    std::vector<Pending> pending;
    pending.push_back({std::move(initial), options.eval});
    ExploreResult out;
    out.entry = entry;
    out.nodes.emplace_back();
    auto record = [&](const ExploredPath &path, const EvalResult &result, std::uint64_t handlers) {
        auto &node = out.nodes[path.node];
        node.handler = path.address;
        node.handlers = handlers;
        node.stop = result.stop;
        node.branch_address = result.branch_address;
        node.read_choices = result.read_choices;
        node.detail = result.detail;
    };
    auto finish = [&](ExploredPath path) {
        record(path, path.result, path.handlers);
        out.nodes[path.node].path = out.paths.size();
        if (path.result.stop == EvalStop::Budget) out.truncated = true;
        if (options.on_path) options.on_path(path);
        out.paths.push_back(std::move(path));
    };
    while (!pending.empty()) {
        auto current = std::move(pending.back());
        pending.pop_back();
        auto &path = current.path;
        for (;;) {
            if (out.evaluations >= options.max_evaluations ||
                path.handlers >= options.max_handlers_per_path) {
                path.result = {};
                path.result.detail = out.evaluations >= options.max_evaluations
                    ? "total evaluation budget exhausted" : "per-path handler budget exhausted";
                finish(std::move(path));
                break;
            }
            // Evaluation may write before it reaches a fork. Those writes must
            // never become the entry state of the replay or of a sibling arm.
            if (replay_layout)
                if (auto prepared = detail::prepare_replay_inputs(path.memory, *replay_layout, current.eval); !prepared) {
                    path.result = {};
                    path.result.detail = prepared.error().message;
                    finish(std::move(path));
                    break;
                }
            ByteStore after = path.memory;
            ++out.evaluations;
            auto stepped = evaluate_handler(path.address, after, current.eval);
            if (!stepped) {
                path.result = {};
                path.result.stop = stepped.error().code == ErrorCode::Incomplete
                    ? EvalStop::Budget : EvalStop::Unsupported;
                path.result.detail = stepped.error().message;
                finish(std::move(path));
                break;
            }
            if (stepped->branches_taken > current.eval.branch_choices.size() ||
                stepped->indexed_choices_taken > current.eval.indexed_choices.size())
                return make_error(ErrorCode::Internal, "evaluator consumed unavailable choices");
            if (stepped->stop == EvalStop::DataBranch) {
                const bool indexed = !stepped->read_choices.empty();
                const std::size_t arms = indexed ? stepped->read_choices.size() : 2;
                // A reported fork must be exactly at the end of that stream.
                if ((indexed ? stepped->indexed_choices_taken : stepped->branches_taken) !=
                    (indexed ? current.eval.indexed_choices.size() : current.eval.branch_choices.size()))
                    return make_error(ErrorCode::Internal, "fork did not consume its choice prefix");
                if (arms > options.max_paths - out.paths.size() - pending.size()) {
                    path.result = std::move(*stepped);
                    path.result.stop = EvalStop::Budget;
                    path.result.detail = "path budget exhausted at fork: " + path.result.detail;
                    path.memory = std::move(after);
                    ++path.handlers;
                    finish(std::move(path));
                    break;
                }
                ++out.forks;
                record(path, *stepped, path.handlers + 1);
                const auto first_child = out.nodes.size();
                for (std::size_t arm = 0; arm < arms; ++arm)
                    out.nodes[path.node].edges.push_back({first_child + arm,
                        static_cast<unsigned>(arm), indexed
                            ? std::optional(stepped->read_choices[arm]) : std::nullopt});
                out.nodes.resize(first_child + arms);
                for (std::size_t arm = arms; arm-- > 0;) {
                    Pending child = current;
                    child.path.node = first_child + arm;
                    if (indexed) {
                        child.eval.indexed_choices.push_back(static_cast<unsigned>(arm));
                        child.path.indexed_choices.push_back(static_cast<unsigned>(arm));
                    } else {
                        child.eval.branch_choices.push_back(arm != 0);
                        child.path.branch_choices.push_back(arm != 0);
                    }
                    pending.push_back(std::move(child));
                }
                break;
            }
            if (options.on_step)
                options.on_step(path.node, path.address, path.memory, current.eval, *stepped, after);
            ++path.handlers;
            path.memory = std::move(after);
            path.result = std::move(*stepped);
            if (path.result.stop != EvalStop::Dispatch || !path.result.next) {
                finish(std::move(path));
                break;
            }
            current.eval.registers.clear();
            current.eval.seed_return_address = false;
            current.eval.branch_choices.erase(current.eval.branch_choices.begin(),
                current.eval.branch_choices.begin() + path.result.branches_taken);
            current.eval.indexed_choices.erase(current.eval.indexed_choices.begin(),
                current.eval.indexed_choices.begin() + path.result.indexed_choices_taken);
            path.address = *path.result.next;
        }
    }
    return out;
}

struct NativeHandlerCache::Impl {
    const sem::Lifter &lifter;
    const image::BinaryImage &image;
    RegionOptions region_options;
    std::size_t capacity;
    // Declaration order keeps modules and functions alive until evaluations
    // finish and destroys them before their shared LLVM context.
    llvm::LLVMContext context;
    lift::StateLayout layout;
    std::unique_ptr<llvm::Module> shared_module;
    detail::NativeRegionStorage shared_regions;
    struct Handler {
        std::unique_ptr<llvm::Module> module;
        llvm::Function *function;
        bool complete;
        const llvm::BasicBlock *entry = nullptr;
    };
    std::map<std::uint64_t, Handler> cache;
    struct Entry { llvm::Function *function; const llvm::BasicBlock *block; bool complete; };
    std::map<std::uint64_t, Entry> native_entries;
    RegionFragmentCache fragments;
    std::uint64_t lifted_instruction_instances = 0;
    std::uint64_t shared_native_entries = 0;
    std::uint64_t reuse_rejected_budget = 0, reuse_rejected_setup = 0;
    std::uint64_t reuse_rejected_dependencies = 0;

    void remember_entries(llvm::Function &fn, const Region &region) {
        const auto &start = fn.getEntryBlock();
        const auto *branch = llvm::dyn_cast<llvm::BranchInst>(start.getTerminator());
        if (std::ranges::any_of(region.exits, [](const auto &exit) {
                return exit.second == RegionExit::Budget;
            })) { ++reuse_rejected_budget; return; }
        if (start.size() != 1 || !branch || !branch->isUnconditional()) { ++reuse_rejected_setup; return; }
        for (const auto &block : fn) for (const auto &inst : block)
            for (const auto &operand : inst.operands())
                if (const auto *definition = llvm::dyn_cast<llvm::Instruction>(operand.get());
                    definition && (!lift::guest_pc(inst) || lift::guest_pc(*definition) != lift::guest_pc(inst))) {
                    ++reuse_rejected_dependencies; return;
                }
        for (const auto &block : fn) {
            if (native_entries.size() >= kMaxSharedNativeEntries) break;
            if (&block == &start || block.empty() || !block.phis().empty()) continue;
            if (auto pc = lift::guest_pc(block.front()); pc && region.steps.contains(*pc))
                native_entries.try_emplace(*pc, Entry{&fn, &block, region.complete()});
        }
    }

    Impl(const sem::Lifter &lifter, const image::BinaryImage &image,
         const RegionOptions &region, std::size_t capacity)
        : lifter(lifter), image(image), region_options(region), capacity(capacity),
          layout(context, arch::RegisterFile::get(image.arch())) {
        region_options.retain_fragments = true;
        context.setDiscardValueNames(true);
    }

    Result<EvalResult> evaluate(std::uint64_t at, ByteStore &state, const EvalOptions &eval) {
        auto found = cache.find(at);
        if (found == cache.end()) {
            if (cache.size() >= capacity)
                return make_error(ErrorCode::Incomplete, "handler cache budget exhausted");
            if (auto shared = native_entries.find(at); shared != native_entries.end()) {
                found = cache.emplace(at, Handler{nullptr, shared->second.function,
                    shared->second.complete, shared->second.block}).first;
                ++shared_native_entries;
            } else {
                auto region = recover_region(lifter, image, at, region_options, &fragments);
                if (!region) return std::unexpected(region.error());
                if (!shared_module) shared_module = lift::create_module(context, image.name(), image.arch());
                auto appended = detail::append_native_region(*shared_module, layout, lifter, image, *region,
                    region_function_name(at), shared_regions);
                if (appended) {
                    lifted_instruction_instances += appended->new_native_instructions;
                    found = cache.emplace(at, Handler{nullptr, appended->function,
                        region->complete(), appended->entry}).first;
                    const bool complete = region->complete();
                    for (const auto &[pc, step] : region->steps) {
                        if (native_entries.size() >= kMaxSharedNativeEntries) break;
                        native_entries.try_emplace(pc, Entry{appended->function,
                            shared_regions.blocks.at(pc), complete});
                    }
                } else {
                    auto module = lift::create_module(context, image.name(), image.arch());
                    RegionLiftOptions lift_options;
                    lift_options.optimize = false;
                    lift_options.fold_image_reads = false;
                    lift_options.stack_memory = false;
                    auto fn = lift_region(*module, layout, lifter, image, *region,
                                          region_function_name(at), lift_options);
                    if (!fn) return std::unexpected(fn.error());
                    lifted_instruction_instances += region->steps.size();
                    found = cache.emplace(at, Handler{std::move(module), *fn, region->complete()}).first;
                    remember_entries(*found->second.function, *region);
                }
            }
        }
        return detail::evaluate_native_entry(*found->second.function, layout, state, eval, found->second.entry);
    }
};

NativeHandlerCache::NativeHandlerCache(const sem::Lifter &lifter,
    const image::BinaryImage &image, const RegionOptions &region, std::size_t capacity)
    : impl_(std::make_unique<Impl>(lifter, image, region, capacity)) {}
NativeHandlerCache::~NativeHandlerCache() = default;
std::size_t NativeHandlerCache::size() const noexcept { return impl_->cache.size(); }
NativeHandlerStatistics NativeHandlerCache::statistics() const noexcept {
    return {impl_->lifted_instruction_instances, impl_->fragments.hits(),
            impl_->fragments.misses(), impl_->fragments.size(), impl_->shared_native_entries,
            impl_->reuse_rejected_budget, impl_->reuse_rejected_setup,
            impl_->reuse_rejected_dependencies};
}
Result<EvalResult> NativeHandlerCache::evaluate(std::uint64_t entry, ByteStore &memory,
                                               const EvalOptions &options) {
    return impl_->evaluate(entry, memory, options);
}

Result<ExploreResult> explore_paths(const sem::Lifter &lifter,
                                    const image::BinaryImage &image,
                                    std::uint64_t entry, ByteStore memory,
                                    const ExploreOptions &options) {
    if (!options.max_cached_handlers)
        return make_error(ErrorCode::InvalidArgument, "handler cache limit must be positive");
    NativeHandlerCache cache(lifter, image, options.region, options.max_cached_handlers);
    auto replay_options = options;
    replay_options.state_arch = image.arch();
    auto result = explore_paths([&](auto at, auto &state, const auto &eval) {
        return cache.evaluate(at, state, eval);
    }, entry, std::move(memory), replay_options);
    if (result) result->cached_handlers = cache.size();
    return result;
}

} // namespace taroo::devirt
