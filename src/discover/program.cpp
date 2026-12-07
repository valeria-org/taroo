// Program-wide function discovery (the driver of the discover subsystem).
//
// discover_program() turns a loaded image into a Program: every function
// entry it can find, each with an archsem CFG and facts about it. The phases:
//   1. exception handlers from unwind data become seeds or block entries;
//   2. the image's seeds (entry point, exports, symbols, .pdata) are queued;
//   3. Discoverer::drain() recovers CFGs wave by wave (in parallel), growing
//      each with resolved jump-table targets, and queues callees and tail
//      targets;
//   4. code references and relocated code pointers add functions that are
//      only taken by address; refine() bounds functions whose CFG ran into a
//      neighbour;
//   5. handlers are attached and noreturn functions inferred.

#include "taroo/discover/program.hpp"

#include "taroo/core/parallel.hpp"
#include "taroo/sem/registers.hpp"

#include <algorithm>
#include <array>
#include <deque>
#include <map>
#include <set>

namespace taroo::discover {

bool is_noreturn_import(std::string_view name) noexcept {
    static constexpr std::array<std::string_view, 33> names{
        "exit",           "_exit",           "_Exit",          "abort",
        "quick_exit",     "ExitProcess",     "ExitThread",     "FatalExit",
        "FatalAppExitA",  "FatalAppExitW",   "RtlExitUserProcess", "RtlExitUserThread",
        "__fastfail",     "__stack_chk_fail", "__assert_fail", "__cxa_throw",
        "__cxa_rethrow",  "_CxxThrowException", "longjmp",     "_longjmp",
        "pthread_exit",   "__chk_fail",
        // MSVC runtime.
        "_amsg_exit",     "?terminate@@YAXXZ", "terminate",    "__std_terminate",
        "_invalid_parameter_noinfo_noreturn", "_invoke_watson", "_exit_app",
        "RaiseFailFastException", "RtlRaiseStatus", "RtlFailFast", "__report_rangecheckfailure",
    };
    auto listed = [](std::string_view n) { return std::ranges::find(names, n) != names.end(); };
    // PE and ELF import the C name as is ("_CxxThrowException", "_exit").
    if (listed(name)) return true;
    // Mach-O prepends one '_' to every C symbol ("___cxa_throw", "__exit").
    return name.starts_with('_') && listed(name.substr(1));
}

const FunctionInfo *Program::function(std::uint64_t entry) const {
    auto it = functions_.find(entry);
    return it == functions_.end() ? nullptr : &it->second;
}

const FunctionInfo *Program::containing(std::uint64_t address) const {
    auto it = block_ranges_.upper_bound(address);
    if (it == block_ranges_.begin()) return nullptr;
    --it;
    if (address >= it->second.end) return nullptr;
    return function(it->second.function);
}

namespace {

// Jump-table growth rounds per function: each round rediscovers the CFG with
// the targets resolved so far as block entries. Nested tables rarely go
// deeper; the closure check catches what the rounds leave.
constexpr int kGrowthRounds = 4;
// Rediscoveries the closure check may do before it gives up and reports the
// function as not closure_stable.
constexpr int kClosureChecks = 4;
// Rounds of refine(): each may expose new tail targets that need bounding.
constexpr int kRefineRounds = 4;

// The terminator's targets, copied out of archsem's iterator view.
std::vector<archsem::CfgTarget> targets_of(const sem::Terminator &terminator) {
    std::vector<archsem::CfgTarget> targets;
    for (archsem::CfgTarget t : terminator.targets()) targets.push_back(t);
    return targets;
}

// Address of the block's last instruction (the jump or call that ends it).
std::uint64_t last_instruction(const sem::Block &block) {
    std::uint64_t address = block.start_address();
    for (sem::FragmentRef fragment : block.fragments()) address = fragment.address().value_or(address);
    return address;
}

// One past the block's last instruction.
std::uint64_t block_end(const sem::Block &block) {
    std::uint64_t end = block.start_address();
    for (sem::FragmentRef fragment : block.fragments())
        end = fragment.address().value_or(end) + fragment.length();
    return end;
}

// The address a CFG target names: a direct address, or the start of one of
// the function's own blocks. Nullopt for indirect targets.
std::optional<std::uint64_t> direct_target(const sem::Function &function,
                                           const archsem::CfgTarget &target) {
    if (target.kind() == archsem::TargetKind::Direct) return target.address();
    if (target.kind() == archsem::TargetKind::Block)
        if (auto block = function.block(*target.block())) return block->start_address();
    return std::nullopt;
}

// The constant slot an indirect call's target is loaded from
// (`call [rip+slot]`), if any.
std::optional<std::uint64_t> call_slot(const sem::Block &block) {
    std::optional<sem::FragmentRef> last;
    for (sem::FragmentRef fragment : block.fragments()) last = fragment;
    if (!last) return std::nullopt;
    std::optional<sem::ValueId> target;
    for (archsem::Successor successor : last->control().successors())
        if (auto value = successor.target_value()) target = *value;
    if (!target) return std::nullopt;
    std::map<sem::ValueId, sem::Node> defs;
    for (sem::Node node : last->nodes())
        for (sem::ValueId out : node.outputs()) defs.emplace(out, node);
    auto load = defs.find(*target);
    if (load == defs.end() || load->second.kind() != sem::NodeKind::Load || load->second.inputs().empty())
        return std::nullopt;
    auto address = defs.find(load->second.inputs()[0]);
    if (address == defs.end() || address->second.kind() != sem::NodeKind::Const) return std::nullopt;
    return address->second.constant();
}

// Adds `from`'s targets to `into`, keeping each site's list sorted and
// unique. Returns whether any target was new.
bool merge(JumpTargets &into, const JumpTargets &from) {
    bool changed = false;
    for (const auto &[site, targets] : from) {
        std::vector<std::uint64_t> &existing = into[site];
        for (std::uint64_t t : targets)
            if (std::ranges::find(existing, t) == existing.end()) {
                existing.push_back(t);
                changed = true;
            }
        std::ranges::sort(existing);
    }
    return changed;
}

// The discovery worklist. Function entries are queued with enqueue(); drain()
// recovers their CFGs in parallel waves (recover(), thread-safe) and records
// the results in order (apply(), which queues the new callees and tail
// targets). refine() re-runs functions whose CFG ran into a neighbour.
class Discoverer {
public:
    Discoverer(const image::BinaryImage &image, const DiscoveryOptions &options,
               const sem::Lifter &lifter, std::map<std::uint64_t, FunctionInfo> &functions)
        : image_(image), options_(options), lifter_(lifter), functions_(functions) {}

    // Makes `target` a block entry of `function` (code only the unwinder
    // reaches). Takes effect for recoveries that start after the call.
    void add_handler_entry(std::uint64_t function, std::uint64_t target) {
        std::vector<std::uint64_t> &entries = handler_entries_[function];
        if (std::ranges::find(entries, target) == entries.end()) entries.push_back(target);
    }

    // Queues `entry` as a function, recording why it is believed to be one.
    void enqueue(std::uint64_t entry, FoundBy by, std::uint32_t seed_sources = 0) {
        if (!image_.is_executable(entry)) return;
        // Out-of-line pieces of a function are its blocks, not functions.
        if (by != FoundBy::Seed && image_.chunk_at(entry) != nullptr) return;
        // Past the cap new addresses are dropped (not kept as never-analysed
        // entries that would also bound refine()'s scopes); known functions
        // still record how else they were found.
        if (!functions_.contains(entry) && functions_.size() >= options_.max_functions) return;
        auto [it, inserted] = functions_.try_emplace(entry);
        FunctionInfo &info = it->second;
        info.entry = entry;
        info.found_by |= static_cast<std::uint32_t>(by);
        info.seed_sources |= seed_sources;
        if (inserted) queue_.push_back(entry);
    }

    // Processes the queue breadth-first: each wave's CFGs are recovered in
    // parallel, then applied (and their callees queued) in queue order.
    void drain() {
        while (!queue_.empty()) {
            std::vector<FunctionInfo *> wave;
            for (std::uint64_t entry : queue_) wave.push_back(&functions_.at(entry));
            queue_.clear();
            process(wave);
        }
    }

    // Re-discovers every function whose CFG runs into another known function
    // (tail jumps that archsem followed), bounded by the next known entry.
    // Returns whether anything changed.
    bool refine() {
        std::vector<FunctionInfo *> wave;
        for (auto it = functions_.begin(); it != functions_.end(); ++it) {
            FunctionInfo &info = it->second;
            if (!info.cfg) continue;
            auto next = std::next(it);
            std::uint64_t end = next == functions_.end() ? ~0ull : next->first;
            bool spills = false;
            for (sem::Block block : info.cfg->blocks()) {
                std::uint64_t at = block.start_address();
                if (at >= info.entry && at < end) continue;
                const image::FunctionChunk *chunk = image_.chunk_at(at);
                if (chunk == nullptr || chunk->function != info.entry) spills = true;
            }
            if (!spills || (info.scope_end && *info.scope_end == end)) continue;
            info.scope_end = end;
            info.callees.clear();
            info.tail_targets.clear();
            info.unresolved_indirect_jumps.clear();
            info.jump_tables.clear();
            info.pointer_tail_calls.clear();
            info.import_tail_calls.clear();
            info.import_calls.clear();
            wave.push_back(&info);
        }
        process(wave);
        return !wave.empty();
    }

private:
    // What recover() finds for one function; apply() stores it.
    struct Recovered {
        std::optional<sem::Function> cfg;
        std::string error;
        JumpTargets jump_tables;
        JumpTargets pointer_tail_calls;
        std::map<std::uint64_t, std::uint64_t> import_tail_calls;
        bool closure_stable = true;
    };

    // Recovers a wave's CFGs in parallel, then applies them in wave order.
    void process(const std::vector<FunctionInfo *> &wave) {
        std::vector<Recovered> results(wave.size());
        parallel_for(
            wave.size(), [&](std::size_t i) { results[i] = recover(*wave[i]); }, options_.threads);
        for (std::size_t i = 0; i < wave.size(); ++i) apply(*wave[i], std::move(results[i]));
    }

    // CFG recovery with jump-table rounds. Reads only the image and `info`'s
    // entry and scope: safe to run concurrently.
    Recovered recover(const FunctionInfo &info) const {
        Recovered out;
        JumpTargets &known = out.jump_tables;
        std::optional<sem::Function> &cfg = out.cfg;
        auto discover_with = [&](const JumpTargets &tables) {
            sem::DiscoverOptions discover;
            if (info.scope_end) {
                discover.scope = std::pair{info.entry, *info.scope_end};
                for (const image::FunctionChunk &chunk : image_.function_chunks())
                    if (chunk.function == info.entry) discover.extra_scopes.emplace_back(chunk.begin, chunk.end);
            }
            if (auto it = handler_entries_.find(info.entry); it != handler_entries_.end())
                discover.additional_entries = it->second;
            for (const auto &[site, targets] : tables)
                discover.additional_entries.insert(discover.additional_entries.end(), targets.begin(),
                                                   targets.end());
            auto function = lifter_.discover(image_, info.entry, discover);
            if (!function) {
                out.error = function.error().message;
                return false;
            }
            cfg.emplace(std::move(*function));
            return true;
        };

        // Growth: targets derived on the CFG so far become block entries
        // until no new ones appear. A derivation on an incomplete CFG may
        // rely on its shape (a range check that dominates the jump only
        // until another edge into the jump's block is found).
        for (int round = 0; round < kGrowthRounds; ++round) {
            if (!discover_with(known) || !options_.resolve_jump_tables) break;
            auto resolved = resolve_jump_tables(*cfg, image_, known, options_.jump_tables);
            if (!resolved) break;
            merge(out.pointer_tail_calls, resolved->tail_calls);
            out.import_tail_calls.insert(resolved->import_tail_calls.begin(),
                                         resolved->import_tail_calls.end());
            if (!merge(known, resolved->tables)) break;
        }

        // Closure check: every derivation is redone on the grown CFG and
        // its targets replace (not join) the earlier ones; derivations that
        // no longer hold lose their targets, and the CFG is rediscovered
        // until the derivations and the CFG agree.
        if (cfg && options_.resolve_jump_tables && !known.empty()) {
            out.closure_stable = false;
            for (int check = 0; check < kClosureChecks; ++check) {
                auto final = resolve_jump_tables(*cfg, image_, known, options_.jump_tables);
                if (!final) break;
                out.pointer_tail_calls = final->tail_calls;
                out.import_tail_calls = final->import_tail_calls;
                if (final->tables == known) {
                    out.closure_stable = true;
                    break;
                }
                known = final->tables;
                if (!discover_with(known)) break;
            }
        }
        return out;
    }

    // Stores what recover() found and queues the new callees and tail
    // targets. Runs single-threaded, in queue order.
    void apply(FunctionInfo &info, Recovered recovered) {
        if (!recovered.error.empty()) info.error = std::move(recovered.error);
        merge(info.pointer_tail_calls, recovered.pointer_tail_calls);
        info.import_tail_calls.insert(recovered.import_tail_calls.begin(),
                                      recovered.import_tail_calls.end());
        std::optional<sem::Function> cfg = std::move(recovered.cfg);
        if (!cfg) return;
        info.jump_tables = std::move(recovered.jump_tables);
        info.closure_stable = recovered.closure_stable;

        for (sem::Block block : cfg->blocks()) {
            sem::Terminator term = block.terminator();
            std::vector<archsem::CfgTarget> targets = targets_of(term);
            const std::uint64_t site = last_instruction(block);
            switch (term.kind()) {
            case archsem::TerminatorKind::Call:
                if (!targets.empty()) {
                    if (auto t = direct_target(*cfg, targets[0]))
                        info.callees.insert(*t);
                    else if (auto slot = call_slot(block); slot && image_.import_at_slot(*slot))
                        info.import_calls[site] = *slot;
                }
                break;
            case archsem::TerminatorKind::Jump:
            case archsem::TerminatorKind::Branch:
            case archsem::TerminatorKind::Switch:
                for (const archsem::CfgTarget &t : targets) {
                    if (t.kind() == archsem::TargetKind::Direct) info.tail_targets.insert(*t.address());
                    if (t.kind() == archsem::TargetKind::Indirect && !info.jump_tables.contains(site) &&
                        !info.pointer_tail_calls.contains(site) && !info.import_tail_calls.contains(site))
                        info.unresolved_indirect_jumps.push_back(site);
                }
                break;
            default: break;
            }
        }
        info.cfg = std::move(cfg);

        if (options_.follow_calls)
            for (std::uint64_t callee : info.callees) enqueue(callee, FoundBy::Call);
        if (options_.follow_tail_jumps) {
            for (std::uint64_t target : info.tail_targets) enqueue(target, FoundBy::TailJump);
            for (const auto &[site, targets] : info.pointer_tail_calls)
                for (std::uint64_t target : targets) enqueue(target, FoundBy::CodePointer);
        }
    }

    const image::BinaryImage &image_;
    const DiscoveryOptions &options_;
    const sem::Lifter &lifter_;
    std::map<std::uint64_t, FunctionInfo> &functions_;
    std::deque<std::uint64_t> queue_;
    // Block entries only unwind data reaches, by function entry.
    std::map<std::uint64_t, std::vector<std::uint64_t>> handler_entries_;
};

// The process-handle argument of a TerminateProcess call, traced back over
// the straight-line instructions before it: the current process (-1, or
// what GetCurrentProcess returned), rax (still to trace), or unknown.
enum class Handle { Unknown, Self, Rax };

// Nesting limit for evaluate()'s walk through `or` operands.
constexpr int kMaxHandleDepth = 8;

// What `value`, computed inside `fragment`, says about the process handle.
Handle evaluate(const sem::FragmentRef &fragment, archsem::ValueId value, std::uint32_t rax, int depth = 0) {
    if (depth > kMaxHandleDepth) return Handle::Unknown;
    const arch::RegisterFile &file = arch::RegisterFile::get(Arch::X86_64);
    for (sem::Node node : fragment.nodes()) {
        if (!std::ranges::contains(node.outputs(), value)) continue;
        switch (node.kind()) {
        case sem::NodeKind::Const: {
            std::uint64_t mask = node.bits() >= 64 ? ~0ull : (1ull << node.bits()) - 1;
            return node.bits() == 64 && (node.constant() & mask) == mask ? Handle::Self : Handle::Unknown;
        }
        case sem::NodeKind::ReadReg: {
            auto slice = sem::resolve(file, node.reg());
            return slice && slice->reg == rax && slice->offset == 0 && slice->bits == 64 ? Handle::Rax
                                                                                       : Handle::Unknown;
        }
        case sem::NodeKind::Convert:
            // `mov rcx, -1` encodes a sign-extended imm32.
            if (node.convert() == archsem::ConvertOp::Sext && node.bits() == 64) {
                for (sem::Node source : fragment.nodes())
                    if (std::ranges::contains(source.outputs(), node.input(0)) &&
                        source.kind() == sem::NodeKind::Const) {
                        std::uint64_t mask = source.bits() >= 64 ? ~0ull : (1ull << source.bits()) - 1;
                        return (source.constant() & mask) == mask ? Handle::Self : Handle::Unknown;
                    }
            }
            return Handle::Unknown;
        case sem::NodeKind::BinOp:
            // `or rcx, -1`.
            if (node.binop() == archsem::BinOp::Or)
                for (archsem::ValueId in : node.inputs())
                    if (evaluate(fragment, in, rax, depth + 1) == Handle::Self) return Handle::Self;
            return Handle::Unknown;
        default: return Handle::Unknown;
        }
    }
    return Handle::Unknown;
}

// What `fragment` writes to the whole of `reg`; nullopt when it does not
// write it.
std::optional<Handle> written(const sem::FragmentRef &fragment, std::uint32_t reg, std::uint32_t rax) {
    const arch::RegisterFile &file = arch::RegisterFile::get(Arch::X86_64);
    std::optional<Handle> out;
    for (sem::Node node : fragment.nodes()) {
        if (node.kind() != sem::NodeKind::WriteReg && node.kind() != sem::NodeKind::WriteRegCond) continue;
        auto slice = sem::resolve(file, node.reg());
        if (!slice || slice->reg != reg) continue;
        out = node.kind() == sem::NodeKind::WriteReg && slice->offset == 0 && slice->bits == 64
            ? evaluate(fragment, node.input(0), rax) : Handle::Unknown;
    }
    return out;
}

// How many instructions before a TerminateProcess call are searched for the
// handle argument (the setup is normally right before the call).
constexpr int kTerminateTraceSteps = 16;

// Whether the TerminateProcess call at `site` ends the calling process: its
// handle (rcx) is -1, or the result of an import call to GetCurrentProcess.
bool terminates_self(const image::BinaryImage &image, const FunctionInfo &info, std::uint64_t site) {
    if (image.arch() != Arch::X86_64 || !info.cfg) return false;
    const arch::RegisterFile &file = arch::RegisterFile::get(Arch::X86_64);
    auto rax = file.find("rax"), rcx = file.find("rcx");
    if (!rax || !rcx) return false;
    const sem::Function &cfg = *info.cfg;
    // Every instruction by its end address, with the block holding it.
    struct Placed {
        sem::FragmentRef fragment;
        std::uint32_t block;
    };
    std::map<std::uint64_t, Placed> by_end;
    // Block start -> block, and each block's CFG predecessors.
    std::map<std::uint64_t, std::uint32_t> block_at;
    std::map<std::uint32_t, std::set<std::uint32_t>> predecessors;
    for (sem::Block block : cfg.blocks()) {
        block_at.emplace(block.start_address(), block.id());
        for (sem::FragmentRef fragment : block.fragments())
            if (auto address = fragment.address())
                by_end.emplace(*address + fragment.length(), Placed{fragment, block.id()});
        for (archsem::CfgTarget target : block.terminator().targets())
            if (auto to = target.block()) predecessors[*to].insert(block.id());
    }
    std::uint32_t tracked = *rcx;
    std::uint64_t at = site;
    for (int step = 0; step < kTerminateTraceSteps; ++step) {
        auto it = by_end.find(at);
        if (it == by_end.end()) return false;
        // Stepping back over a block start: the instruction physically
        // before it must be the block's only way in (a fall-through or a
        // call's return), not one of several paths joining there.
        if (auto start = block_at.find(at); start != block_at.end()) {
            const std::set<std::uint32_t> &from = predecessors[start->second];
            if (start->second == cfg.entry_block() || from.size() != 1 || *from.begin() != it->second.block)
                return false;
        }
        const sem::FragmentRef &fragment = it->second.fragment;
        at = *fragment.address();
        if (fragment.flow() == archsem::Flow::Call || fragment.flow() == archsem::Flow::IndirectCall) {
            if (tracked != *rax) return false;
            auto slot = info.import_calls.find(at);
            const image::Import *import = slot == info.import_calls.end() ? nullptr : image.import_at_slot(slot->second);
            return import != nullptr && import->name == "GetCurrentProcess";
        }
        if (fragment.flow() != archsem::Flow::Sequential) return false;
        if (auto value = written(fragment, tracked, *rax)) {
            if (*value == Handle::Self) return true;
            if (*value != Handle::Rax || tracked == *rax) return false;
            tracked = *rax;
        }
    }
    return false;
}

bool is_terminate_process(std::string_view name) {
    return name == "TerminateProcess" || name == "NtTerminateProcess" || name == "ZwTerminateProcess";
}

// A function returns when a RETURN, a tail jump or an unresolved indirect
// jump is reachable from its entry without passing a call to a noreturn
// function. Iterated to a fixpoint over the call graph.
void infer_noreturn(const image::BinaryImage &image, std::map<std::uint64_t, FunctionInfo> &functions) {
    auto import_noreturn = [&](std::uint64_t slot) {
        const image::Import *import = image.import_at_slot(slot);
        return import != nullptr && is_noreturn_import(import->name);
    };
    auto terminating = [&](const FunctionInfo &info, std::uint64_t slot, std::uint64_t site) {
        const image::Import *import = image.import_at_slot(slot);
        return import != nullptr && is_terminate_process(import->name) && terminates_self(image, info, site);
    };
    auto callee_noreturn = [&](std::uint64_t target) {
        if (const image::Import *import = image.import_at_stub(target))
            return is_noreturn_import(import->name);
        auto it = functions.find(target);
        return it != functions.end() && it->second.noreturn;
    };
    // Optimistic start: every function without a CFG error is assumed not
    // to return until a returning path is found.
    for (auto &[entry, info] : functions) info.noreturn = info.ok();
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto &[entry, info] : functions) {
            if (!info.noreturn) continue;
            const sem::Function &cfg = *info.cfg;
            std::set<std::uint32_t> seen;
            std::vector<std::uint32_t> work{cfg.entry_block()};
            bool returns = false;
            while (!work.empty() && !returns) {
                std::uint32_t id = work.back();
                work.pop_back();
                if (!seen.insert(id).second) continue;
                auto block = cfg.block(id);
                if (!block) continue;
                sem::Terminator term = block->terminator();
                std::vector<archsem::CfgTarget> targets = targets_of(term);
                const std::uint64_t site = last_instruction(*block);
                switch (term.kind()) {
                case archsem::TerminatorKind::Return: returns = true; break;
                case archsem::TerminatorKind::Call: {
                    std::optional<std::uint64_t> callee =
                        targets.empty() ? std::nullopt : direct_target(cfg, targets[0]);
                    if (callee && callee_noreturn(*callee)) break;
                    if (auto slot = info.import_calls.find(site);
                        slot != info.import_calls.end() &&
                        (import_noreturn(slot->second) || terminating(info, slot->second, site)))
                        break;
                    if (targets.size() > 1 && targets[1].block()) work.push_back(*targets[1].block());
                    break;
                }
                case archsem::TerminatorKind::Trap:
                case archsem::TerminatorKind::Stop:
                case archsem::TerminatorKind::Unreachable: break;
                default:
                    // Jumps, branches and switches. Block targets are walked;
                    // a tail jump to a noreturn function or import ends the
                    // path; any other target, an indirect one included, is
                    // conservatively treated as leaving the function. That
                    // covers a resolved jump table's indirect edge too: its
                    // cases are block entries, not terminator targets, so
                    // they are not walked from this jump.
                    for (const archsem::CfgTarget &t : targets) {
                        if (t.block())
                            work.push_back(*t.block());
                        else if (t.kind() == archsem::TargetKind::Direct && callee_noreturn(*t.address()))
                            continue;
                        else if (auto slot = info.import_tail_calls.find(site);
                                 t.kind() == archsem::TargetKind::Indirect &&
                                 slot != info.import_tail_calls.end() &&
                                 (import_noreturn(slot->second) || terminating(info, slot->second, site)))
                            continue;
                        else
                            returns = true; // leaves the function some other way
                    }
                    break;
                }
            }
            if (returns) {
                info.noreturn = false;
                changed = true;
            }
        }
    }
}

// FH3 catch continuations. A __CxxFrameHandler3 catch funclet returns the
// address where its parent resumes (`lea rax, [rip+X]; ret`), and the unwind
// data does not record it: lift each catch funclet and take its 64-bit
// constants that point into the parent function.
std::vector<ExceptionHandler> fh3_continuations(const sem::Lifter &lifter, const image::BinaryImage &image,
                                                const std::vector<ExceptionHandler> &handlers) {
    std::vector<ExceptionHandler> continuations;
    for (const ExceptionHandler &h : handlers) {
        if (h.kind != HandlerKind::Catch || h.scheme != HandlerScheme::CxxFH3) continue;
        auto funclet = lifter.discover(image, h.target);
        if (!funclet) continue;
        for (sem::Block block : funclet->blocks())
            for (sem::FragmentRef fragment : block.fragments())
                for (sem::Node node : fragment.nodes())
                    if (node.kind() == sem::NodeKind::Const && node.bits() == 64 &&
                        node.constant() > h.function && node.constant() < h.function_end) {
                        ExceptionHandler c = h;
                        c.kind = HandlerKind::Continuation;
                        c.target = node.constant();
                        if (std::ranges::none_of(continuations, [&](const ExceptionHandler &o) {
                                return o.function == c.function && o.target == c.target;
                            }))
                            continuations.push_back(c);
                    }
    }
    return continuations;
}

// 64-bit constants in the lifted code of `functions` that address executable
// memory (`lea rcx, [rip+callback]`): candidate functions taken by address.
std::set<std::uint64_t> code_references(const image::BinaryImage &image,
                                        const std::map<std::uint64_t, FunctionInfo> &functions) {
    std::set<std::uint64_t> references;
    for (const auto &[entry, info] : functions) {
        if (!info.cfg) continue;
        for (sem::Block block : info.cfg->blocks())
            for (sem::FragmentRef fragment : block.fragments()) {
                // Not references: return addresses a call pushes and the
                // instruction's own control-flow successors.
                std::set<std::uint64_t> own{fragment.address().value_or(0) + fragment.length()};
                for (archsem::Successor successor : fragment.control().successors())
                    if (auto address = successor.address()) own.insert(*address);
                for (sem::Node node : fragment.nodes())
                    if (node.kind() == sem::NodeKind::Const && node.bits() == 64 &&
                        image.is_executable(node.constant()) && !own.contains(node.constant()))
                        references.insert(node.constant());
            }
    }
    return references;
}

} // namespace

Result<Program> discover_program(const image::BinaryImage &image, const DiscoveryOptions &options) {
    auto lifter = sem::Lifter::create(image.arch());
    if (!lifter) return std::unexpected(lifter.error());

    Program program;
    program.image_ = &image;
    Discoverer discoverer(image, options, *lifter, program.functions_);

    // 1. Exception handlers: separate functions are seeds, in-function ones
    //    block entries of their function.
    std::vector<ExceptionHandler> handlers;
    if (options.exception_handlers) {
        handlers = exception_handlers(image);
        std::vector<ExceptionHandler> continuations = fh3_continuations(*lifter, image, handlers);
        handlers.insert(handlers.end(), continuations.begin(), continuations.end());
        for (const ExceptionHandler &h : handlers) {
            if (h.in_function())
                discoverer.add_handler_entry(h.function, h.target);
            else
                discoverer.enqueue(h.target, FoundBy::ExceptionHandler);
        }
    }

    // 2-3. Image seeds, and everything reachable from them by calls, tail
    //      jumps and resolved jumps.
    for (const image::FunctionSeed &seed : image.seeds())
        if (std::uint32_t sources = seed.sources & options.seed_sources)
            discoverer.enqueue(seed.address, FoundBy::Seed, sources);
    discoverer.drain();

    auto index_blocks = [&] {
        program.block_ranges_.clear();
        for (const auto &[entry, info] : program.functions_) {
            if (!info.cfg) continue;
            for (sem::Block block : info.cfg->blocks())
                program.block_ranges_[block.start_address()] = {block_end(block), entry};
        }
    };
    index_blocks();

    // 4. Code references outside every known function: functions taken by
    //    address.
    if (options.code_references) {
        for (std::uint64_t target : code_references(image, program.functions_))
            if (program.containing(target) == nullptr) discoverer.enqueue(target, FoundBy::CodeReference);
        discoverer.drain();
        index_blocks();
    }

    // Code pointers in relocated data (function-pointer tables, vtables,
    // callbacks) that no discovered function already contains.
    if (options.code_pointers) {
        for (const auto &[slot, target] : image.pointers())
            if (image.is_executable(target) && program.containing(target) == nullptr)
                discoverer.enqueue(target, FoundBy::CodePointer);
        discoverer.drain();
        index_blocks();
    }

    // Bound functions that absorbed tail-jump targets; new tail targets found
    // that way are functions too.
    for (int round = 0; round < kRefineRounds && discoverer.refine(); ++round) {
        discoverer.drain();
        index_blocks();
    }

    // 5. Handlers on their functions, then noreturn inference.
    for (const ExceptionHandler &h : handlers)
        if (auto it = program.functions_.find(h.function); it != program.functions_.end())
            it->second.handlers.push_back(h);

    infer_noreturn(image, program.functions_);
    return program;
}

} // namespace taroo::discover
