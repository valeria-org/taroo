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
// (eval.hpp). It can also save and load prepared bitcode snapshots.

#include "taroo/devirt/explore.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/lift/runtime.hpp"
#include "replay_inputs.hpp"
#include "native_entry.hpp"
#include "native_region.hpp"
#include "taroo/lift/translator.hpp"
#include <llvm/IR/Instructions.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/Local.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/IR/AutoUpgrade.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/Support/JSON.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SHA256.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/ADT/StringExtras.h>
#include <fstream>
#include <charconv>
#include <algorithm>
#include <format>
#include <chrono>

namespace taroo::devirt {

namespace {

// Native instruction addresses NativeHandlerCache remembers as reusable
// entries into already-lifted code. Past this, new handlers are still lifted
// and cached; they are just not offered as entries for later ones.
constexpr std::size_t kMaxSharedNativeEntries = 32768;

// Schema tag of a prepared-handler manifest, also mixed into its binding.
constexpr char kPreparedSchema[] = "taroo.prepared_handlers.v1";

// The lifted function of the handler at `address`, in every module the cache
// builds, saves or loads.
std::string region_function_name(std::uint64_t address) { return std::format("region_{:x}", address); }

// The bitcode file of one prepared handler inside a snapshot directory.
std::string prepared_handler_file(std::uint64_t address) { return std::format("{:016x}.bc", address); }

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
        // A budget-free region has visited every static successor. Its stable
        // decode/unmapped failures are preserved as the existing fault edges;
        // starting at a decoded boundary cannot discover additional code.
        // Budget exits differ: a fresh suffix walk could decode more code.
        const auto &start = fn.getEntryBlock();
        const auto *branch = llvm::dyn_cast<llvm::BranchInst>(start.getTerminator());
        if (std::ranges::any_of(region.exits, [](const auto &exit) {
                return exit.second == RegionExit::Budget;
            })) { ++reuse_rejected_budget; return; }
        if (start.size() != 1 || !branch || !branch->isUnconditional()) { ++reuse_rejected_setup; return; }
        // Reject cross-fragment SSA dependencies, including compiler-local
        // buffers. State accesses are explicit loads/stores, not SSA links.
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
                // Native instruction blocks precede translator helper blocks.
                native_entries.try_emplace(*pc, Entry{&fn, &block, region.complete()});
        }
    }

    Impl(const sem::Lifter &lifter, const image::BinaryImage &image,
         const RegionOptions &region, std::size_t capacity)
        : lifter(lifter), image(image), region_options(region), capacity(capacity),
          layout(context, arch::RegisterFile::get(image.arch())) {
        // Immutable decoded semantics can also serve overlapping regions.
        // The bounded fragment cache validates the current instruction bytes.
        region_options.retain_fragments = true;
        // These modules are interpreted, never presented as recovered IR.
        // Evaluation uses value identity and native-PC metadata, not local
        // SSA/block names. Avoid maintaining their per-function symbol tables.
        // Function/global names (including runtime helpers) remain intact.
        context.setDiscardValueNames(true);
    }

    Result<EvalResult> evaluate(std::uint64_t at, ByteStore &state,
                                const EvalOptions &eval) {
        auto *profile = eval.allocation_profile;
        auto timed = [&](double EvalAllocationDiagnostic::*field, auto &&operation) {
            if (!profile) return operation();
            const auto started = std::chrono::steady_clock::now();
            auto finish = [&] {
                profile->*field += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
                profile->nodes_after = state.symbolic_node_count();
            };
            try { auto result = operation(); finish(); return result; }
            catch (...) { finish(); profile->mark_failed(); throw; }
        };
        auto found = cache.find(at);
        if (profile) {
            profile->cache_used = true;
            profile->cache_hit = found != cache.end();
            profile->nodes_before = profile->nodes_after = state.symbolic_node_count();
        }
        if (found == cache.end()) {
            if (cache.size() >= capacity) {
                if (profile) profile->mark_failed();
                return make_error(ErrorCode::Incomplete, "handler cache budget exhausted");
            }
            if (auto shared = native_entries.find(at); shared != native_entries.end()) {
                found = cache.emplace(at, Handler{nullptr, shared->second.function,
                    shared->second.complete, shared->second.block}).first;
                ++shared_native_entries;
            } else {
                auto region = timed(&EvalAllocationDiagnostic::region_seconds, [&] {
                    return recover_region(lifter, image, at, region_options, &fragments);
                });
                if (!region) { if (profile) profile->mark_failed(); return std::unexpected(region.error()); }
                if (!shared_module) shared_module = lift::create_module(context, image.name(), image.arch());
                auto appended = timed(&EvalAllocationDiagnostic::lift_seconds, [&] {
                    return detail::append_native_region(*shared_module, layout, lifter, image, *region,
                        region_function_name(at), shared_regions);
                });
                if (appended) {
                    lifted_instruction_instances += appended->new_native_instructions;
                    found = cache.emplace(at, Handler{nullptr, appended->function,
                        region->complete(), appended->entry}).first;
                    // Publication follows successful append/ownership. The region
                    // supplies explicit native starts, never translator helpers.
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
                    auto fn = timed(&EvalAllocationDiagnostic::lift_seconds, [&] {
                        return lift_region(*module, layout, lifter, image, *region,
                                           region_function_name(at), lift_options);
                    });
                    if (!fn) { if (profile) profile->mark_failed(); return std::unexpected(fn.error()); }
                    lifted_instruction_instances += region->steps.size();
                    found = cache.emplace(at, Handler{std::move(module), *fn, region->complete()}).first;
                    remember_entries(*found->second.function, *region);
                }
            }
        }
        return timed(&EvalAllocationDiagnostic::evaluation_seconds, [&] {
            return detail::evaluate_native_entry(*found->second.function, layout, state, eval, found->second.entry);
        });
    }

    std::string binding(std::string_view producer) const {
        llvm::SHA256 hash;
        // Length-delimited strings and fixed-width numbers make this binding
        // unambiguous, including zero-fill tails and segment permissions.
        auto number = [&](std::uint64_t value) {
            std::uint8_t bytes[8];
            for (unsigned i = 0; i < 8; ++i) bytes[i] = value >> (8 * i);
            hash.update(llvm::ArrayRef(bytes));
        };
        auto string = [&](std::string_view value) {
            number(value.size()); hash.update(llvm::StringRef(value));
        };
        string(kPreparedSchema); string(producer);
        string(to_string(image.arch())); string(to_string(lifter.arch())); number(image.image_base());
        number(lifter.optimizes_fragments());
        number(region_options.max_instructions); number(region_options.max_states);
        number(region_options.obfuscated_flow);
        number(image.segments().size());
        for (const auto &segment : image.segments()) {
            number(segment.address); number(segment.size);
            number(static_cast<unsigned>(segment.perms)); number(segment.data.size());
            hash.update(llvm::ArrayRef(segment.data.data(), segment.data.size()));
        }
        return llvm::toHex(hash.final(), true);
    }

    Result<llvm::Function *> validate(llvm::Module &module, std::uint64_t entry) {
        auto expected = lift::create_module(context, "snapshot-abi", image.arch());
        if (module.getTargetTriple() != expected->getTargetTriple())
            return make_error(ErrorCode::InvalidArgument, "invalid prepared module target: " + module.getTargetTriple().str());
        // LLVM's bitcode reader adds target defaults (e.g. x86 address spaces
        // 270..272). Apply that same canonicalization on both sides.
        if (llvm::UpgradeDataLayoutString(module.getDataLayoutStr(), module.getTargetTriple().str()) !=
            llvm::UpgradeDataLayoutString(expected->getDataLayoutStr(), expected->getTargetTriple().str()))
            return make_error(ErrorCode::InvalidArgument, "invalid prepared module layout: " + module.getDataLayoutStr());
        std::string diagnostic;
        llvm::raw_string_ostream errors(diagnostic);
        if (llvm::verifyModule(module, &errors))
            return make_error(ErrorCode::InvalidArgument, "invalid prepared module IR: " + diagnostic);
        auto *fn = module.getFunction(region_function_name(entry));
        auto *ptr = llvm::PointerType::getUnqual(context);
        auto *type = llvm::FunctionType::get(llvm::Type::getInt64Ty(context), {ptr, ptr}, false);
        if (!fn || fn->isDeclaration() || fn->getFunctionType() != type ||
            fn->getCallingConv() != llvm::CallingConv::C)
            return make_error(ErrorCode::InvalidArgument, "invalid prepared handler signature");
        // Identified struct names may be renamed by the bitcode reader in the
        // shared context. Compare integer fields/packing and byte layout.
        for (auto *structure : module.getIdentifiedStructTypes()) {
            if (!structure->hasName() || !structure->getName().starts_with("taroo.state.")) continue;
            if (structure->isOpaque() || structure->isPacked() ||
                structure->getNumElements() != layout.type()->getNumElements())
                return make_error(ErrorCode::InvalidArgument, "invalid prepared state layout");
            for (unsigned i = 0; i < structure->getNumElements(); ++i)
                if (structure->getElementType(i) != layout.field_type(i) ||
                    module.getDataLayout().getStructLayout(structure)->getElementOffset(i) != layout.offset_of(i))
                    return make_error(ErrorCode::InvalidArgument, "invalid prepared state field");
        }
        using namespace lift::runtime;
        for (unsigned bits : {8u, 16u, 32u, 64u}) { read(*expected, bits); write(*expected, bits); }
        read_bytes(*expected); write_bytes(*expected); fault(*expected); stop(*expected);
        opaque(*expected); monitor_arm(*expected); monitor_check(*expected);
        call_indirect(*expected); tick(*expected); unresolved(*expected);
        environment(*expected); unwind(*expected); jump_site(*expected); return_site(*expected);
        for (auto &function : module) {
            if (&function == fn) continue;
            auto *runtime = expected->getFunction(function.getName());
            if (!function.isDeclaration() || (!function.isIntrinsic() &&
                (!runtime || runtime->getFunctionType() != function.getFunctionType() ||
                 runtime->getCallingConv() != function.getCallingConv())))
                return make_error(ErrorCode::InvalidArgument, "invalid prepared runtime declaration or extra definition");
        }
        return fn;
    }
};

namespace {
std::string prepared_digest(llvm::StringRef bytes) {
    llvm::SHA256 hash; hash.update(bytes); return llvm::toHex(hash.final(), true);
}
Result<void> prepared_write(const std::filesystem::path &path, llvm::StringRef bytes) {
    std::ofstream file(path, std::ios::binary);
    file.write(bytes.data(), bytes.size()); file.close();
    if (!file) return make_error(ErrorCode::Io, "cannot write prepared handler snapshot: " + path.string());
    return {};
}
}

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

Result<void> NativeHandlerCache::save_prepared(const std::filesystem::path &directory,
                                               std::string_view producer) const {
    if (producer.empty()) return make_error(ErrorCode::InvalidArgument, "prepared cache producer is required");
    std::error_code error;
    if (!std::filesystem::create_directory(directory, error))
        return make_error(ErrorCode::Io, "prepared cache directory must be new: " + directory.string());
    llvm::json::Array entries;
    for (const auto &[at, handler] : impl_->cache) {
        if (!handler.complete) continue;
        // Snapshots remain self-contained per requested handler. Materialize
        // an alias only for this optional export, never during normal recovery.
        std::unique_ptr<llvm::Module> alias;
        auto *module = handler.module.get();
        if (!module) {
            llvm::ValueToValueMapTy mapping;
            alias = llvm::CloneModule(*handler.function->getParent(), mapping);
            auto *fn = llvm::dyn_cast_or_null<llvm::Function>(mapping.lookup(handler.function));
            auto *block = llvm::dyn_cast_or_null<llvm::BasicBlock>(mapping.lookup(handler.entry));
            if (!fn || !block) return make_error(ErrorCode::InvalidArgument, "cannot materialize shared native entry");
            fn->setName(region_function_name(at));
            llvm::cast<llvm::BranchInst>(fn->getEntryBlock().getTerminator())->setSuccessor(0, block);
            llvm::removeUnreachableBlocks(*fn);
            module = alias.get();
        }
        if (auto valid = impl_->validate(*module, at); !valid) return std::unexpected(valid.error());
        llvm::SmallVector<char, 0> bytes;
        llvm::raw_svector_ostream stream(bytes);
        llvm::WriteBitcodeToFile(*module, stream);
        llvm::StringRef data(bytes.data(), bytes.size());
        const auto name = prepared_handler_file(at);
        if (auto written = prepared_write(directory / name, data); !written) return written;
        entries.push_back(llvm::json::Object{{"entry", std::format("{:x}", at)},
            {"bytes", bytes.size()}, {"sha256", prepared_digest(data)}});
    }
    std::string text;
    llvm::raw_string_ostream out(text);
    out << llvm::json::Value(llvm::json::Object{{"schema", kPreparedSchema},
        {"producer", std::string(producer)}, {"binding", impl_->binding(producer)}, {"handlers", std::move(entries)}});
    // The manifest is the completion marker; missing/truncated manifests fail
    // to load. This trusted-local format does not promise crash durability.
    return prepared_write(directory / "manifest.json", text);
}

Result<std::size_t> NativeHandlerCache::load_prepared(const std::filesystem::path &directory,
                                                     std::string_view producer,
                                                     std::string *loaded_manifest_sha256) {
    if (producer.empty() || !impl_->cache.empty())
        return make_error(ErrorCode::InvalidArgument, "prepared cache load requires a producer and empty cache");
    auto manifest = llvm::MemoryBuffer::getFile((directory / "manifest.json").string());
    if (!manifest) return make_error(ErrorCode::Io, "cannot read prepared cache manifest");
    auto parsed = llvm::json::parse((*manifest)->getBuffer());
    if (!parsed) return make_error(ErrorCode::InvalidArgument, llvm::toString(parsed.takeError()));
    const auto *root = parsed->getAsObject();
    if (!root || root->getString("schema") != kPreparedSchema ||
        root->getString("producer") != llvm::StringRef(producer) || root->getString("binding") != impl_->binding(producer))
        return make_error(ErrorCode::InvalidArgument, "prepared cache image, producer or options mismatch");
    const auto *entries = root->getArray("handlers");
    if (!entries || entries->size() > impl_->capacity)
        return make_error(ErrorCode::InvalidArgument, "invalid prepared cache count or insufficient capacity");
    std::map<std::uint64_t, Impl::Handler> pending;
    for (const auto &value : *entries) {
        const auto *entry = value.getAsObject();
        if (!entry) return make_error(ErrorCode::InvalidArgument, "invalid prepared handler entry");
        auto address = entry->getString("entry"), digest = entry->getString("sha256");
        auto size = entry->getInteger("bytes");
        std::uint64_t at = 0;
        if (!address || address->empty() || !digest || !size || *size <= 0)
            return make_error(ErrorCode::InvalidArgument, "incomplete prepared handler entry");
        auto [end, ec] = std::from_chars(address->data(), address->data() + address->size(), at, 16);
        if (ec != std::errc{} || end != address->data() + address->size() ||
            !impl_->image.is_executable(at) || pending.contains(at))
            return make_error(ErrorCode::InvalidArgument, "invalid or duplicate prepared handler address");
        // The path is derived from a parsed address, never from manifest text.
        auto bytes = llvm::MemoryBuffer::getFile((directory / prepared_handler_file(at)).string());
        if (!bytes) return make_error(ErrorCode::Io, "cannot read prepared handler bitcode");
        if ((*bytes)->getBufferSize() != static_cast<std::uint64_t>(*size) ||
            prepared_digest((*bytes)->getBuffer()) != *digest)
            return make_error(ErrorCode::InvalidArgument, "prepared handler length or SHA-256 mismatch");
        auto module = llvm::parseBitcodeFile((*bytes)->getMemBufferRef(), impl_->context);
        if (!module) return make_error(ErrorCode::InvalidArgument, llvm::toString(module.takeError()));
        auto fn = impl_->validate(**module, at);
        if (!fn) return std::unexpected(fn.error());
        pending.emplace(at, Impl::Handler{std::move(*module), *fn, true});
    }
    impl_->cache = std::move(pending);
    if (loaded_manifest_sha256) *loaded_manifest_sha256 = prepared_digest((*manifest)->getBuffer());
    return impl_->cache.size();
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
