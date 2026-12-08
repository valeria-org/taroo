// Recovering a handler's native extent (stage 1 of devirtualization).
//
// recover_region walks native code from a handler entry, decoding one
// instruction at a time with the archsem lifter and following every
// statically known successor -- both arms of a conditional branch, and in
// obfuscated mode a `call` as a jump -- until it reaches a computed transfer
// (the VM's dispatch), a trap, or a budget limit. The result is a Region:
// steps keyed by address plus the reason the walk stopped at each exit.
// RegionFragmentCache lets repeated walks reuse lifted fragments and their
// decoded control, validated against the current instruction bytes.
// recover_call_region unions regions across direct-call continuations.
// lift.cpp turns a Region into LLVM IR.

#include "taroo/devirt/region.hpp"

#include "taroo/image/image.hpp"
#include "taroo/sem/lifter.hpp"

#include <algorithm>
#include <format>
#include <optional>
#include <utility>

namespace taroo::devirt {

Result<Region> recover_call_region(const sem::Lifter &lifter, const image::BinaryImage &image,
                                   std::uint64_t entry, const RegionOptions &options) {
    Region result;
    result.entry = entry;
    RegionFragmentCache cache;
    std::vector<std::uint64_t> pending{entry};
    std::set<std::uint64_t> requested{entry};
    std::uint64_t decoded = 0;
    while (!pending.empty()) {
        const auto at = pending.back(); pending.pop_back();
        if (result.steps.contains(at)) continue;
        if (decoded >= options.max_instructions || requested.size() > options.max_states) {
            result.exits[at] = RegionExit::Budget;
            continue;
        }
        auto local = options;
        local.obfuscated_flow = true;
        local.retain_fragments = true;
        local.max_instructions = options.max_instructions - decoded;
        local.max_states = options.max_states - std::min<std::uint64_t>(result.steps.size(), options.max_states);
        auto region = recover_region(lifter, image, at, local, &cache);
        if (!region) {
            if (at == entry) return std::unexpected(region.error());
            result.exits[at] = image.is_executable(at) ? RegionExit::Undecoded : RegionExit::Unmapped;
            continue;
        }
        for (const auto &[site, step] : region->steps) {
            const auto control = step.retained->fragment->control();
            if (step.synthetic_flow && control.kind() == archsem::ControlKind::Call) {
                const auto continuation = site + step.length;
                if (requested.insert(continuation).second) pending.push_back(continuation);
            }
        }
        result.steps.merge(region->steps);
        // Different call continuations revisit shared helpers. They consume
        // only one instruction slot in the resulting closed region.
        decoded = result.steps.size();
        for (const auto &[site, reason] : region->exits) {
            auto [it, inserted] = result.exits.try_emplace(site, reason);
            if (!inserted && it->second == RegionExit::Budget) it->second = reason;
        }
    }
    // Another root may have decoded an earlier budget frontier.
    for (auto it = result.exits.begin(); it != result.exits.end();) {
        if (it->second == RegionExit::Budget && result.steps.contains(it->first)) it = result.exits.erase(it);
        else ++it;
    }
    if (!options.retain_fragments)
        for (auto &[site, step] : result.steps) step.retained.reset();
    return result;
}

std::string_view to_string(RegionExit exit) noexcept {
    switch (exit) {
    case RegionExit::Dispatch: return "dispatch";
    case RegionExit::Leave: return "leave";
    case RegionExit::Trap: return "trap";
    case RegionExit::Undecoded: return "undecoded";
    case RegionExit::Unmapped: return "unmapped";
    case RegionExit::Budget: return "budget";
    }
    return "?";
}

bool Region::complete() const noexcept {
    return std::ranges::none_of(exits, [](const auto &exit) {
        return exit.second == RegionExit::Budget || exit.second == RegionExit::Undecoded ||
               exit.second == RegionExit::Unmapped;
    });
}

std::vector<std::uint64_t> Region::dispatches() const {
    std::vector<std::uint64_t> out;
    for (const auto &[address, exit] : exits)
        if (exit == RegionExit::Dispatch) out.push_back(address);
    return out;
}

namespace {

// The longest instruction x86-64 encodes; also enough for AArch64.
constexpr std::size_t kMaxInstruction = 15;

} // namespace

Result<Region> recover_region(const sem::Lifter &lifter, const image::BinaryImage &image,
                              std::uint64_t entry, const RegionOptions &options,
                              RegionFragmentCache *fragments) {
    Region region;
    region.entry = entry;

    std::vector<std::uint64_t> work{entry};
    std::set<std::uint64_t> seen{entry};
    std::uint64_t decoded = 0;
    std::optional<Error> first_error;

    auto note = [&](std::uint64_t address, RegionExit exit) {
        // A definite reason outranks having merely run out of budget.
        auto [it, inserted] = region.exits.try_emplace(address, exit);
        if (!inserted && exit != RegionExit::Budget) it->second = exit;
    };

    while (!work.empty()) {
        if (decoded >= options.max_instructions || seen.size() > options.max_states) {
            note(work.back(), RegionExit::Budget);
            break;
        }
        const std::uint64_t at = work.back();
        work.pop_back();

        if (!image.is_executable(at)) {
            note(at, RegionExit::Unmapped);
            continue;
        }
        std::uint8_t bytes[kMaxInstruction] = {};
        std::size_t have = kMaxInstruction;
        if (!image.read(at, bytes)) {
            // A short mapped prefix can still contain a complete instruction.
            // Preserve the byte-wise boundary behavior when a bulk read fails.
            for (have = 0; have < kMaxInstruction; ++have)
                if (!image.read(at + have, {&bytes[have], 1})) break;
        }
        if (have == 0) {
            note(at, RegionExit::Unmapped);
            continue;
        }
        std::optional<RetainedRegionFragment> owner;
        RegionFragmentCache::CachedFragment *cached = nullptr;
        if (fragments) {
            const auto found = fragments->fragments_.find(at);
            if (found != fragments->fragments_.end()) {
                const auto &saved = found->second.retained;
                if (saved.fragment && saved.fragment->address() == at &&
                    saved.arch == lifter.arch() && saved.optimized == lifter.optimizes_fragments() &&
                    saved.encoding.size() == saved.fragment->length() && !saved.encoding.empty() &&
                    saved.encoding.size() <= have &&
                    std::equal(saved.encoding.begin(), saved.encoding.end(), bytes)) {
                    owner = saved;
                    cached = &found->second;
                }
            }
            if (owner) ++fragments->hits_; else ++fragments->misses_;
        }
        std::optional<sem::Fragment> fresh;
        if (!owner) {
            auto fragment = lifter.lift_instruction({bytes, have}, at);
            if (!fragment) {
                if (!first_error) first_error = fragment.error();
                note(at, RegionExit::Undecoded);
                continue;
            }
            const auto length = fragment->length();
            if ((fragments || options.retain_fragments) && length && length <= have) {
                owner = RetainedRegionFragment{
                    std::make_shared<const sem::Fragment>(std::move(*fragment)),
                    std::vector<std::uint8_t>(bytes, bytes + length),
                    lifter.arch(), lifter.optimizes_fragments()};
                if (fragments && (fragments->fragments_.contains(at) || fragments->size() < fragments->capacity_)) {
                    // A new encoding or lift mode invalidates both flow plans.
                    auto saved = fragments->fragments_.insert_or_assign(at,
                        RegionFragmentCache::CachedFragment{*owner, {}, {}});
                    cached = &saved.first->second;
                }
            } else fresh.emplace(std::move(*fragment));
        }
        ++decoded;

        const auto &fragment = owner ? *owner->fragment : *fresh;
        const std::uint32_t length = fragment.length();
        const std::uint64_t next = at + length;
        RegionStep &step = region.steps[at];
        step.address = at;
        step.length = length;
        if (step.disassembly.empty()) {
            if (cached && !cached->disassembly)
                cached->disassembly = std::string(fragment.disassembly());
            step.disassembly = cached ? *cached->disassembly : std::string(fragment.disassembly());
        }
        if (options.retain_fragments && length && length <= have) {
            step.retained = *owner;
        }

        // Decode only immutable instruction control. Every visit still applies
        // the same image checks, worklist insertion order, and budgets below.
        const unsigned mode = options.obfuscated_flow ? 1 : 0;
        RegionFragmentCache::StaticControl fresh_control;
        const RegionFragmentCache::StaticControl *decoded_control = nullptr;
        if (cached && cached->control[mode]) decoded_control = &*cached->control[mode];
        else {
            auto &targets = fresh_control.targets;
            const sem::Control control = fragment.control();
            const auto kind = control.kind();

            if (kind == archsem::ControlKind::Call && options.obfuscated_flow) {
                // Not a call: a jump that happens to push. A protector reaches
                // the next stretch of a handler with `call` and drops what it
                // pushed with an explicit stack adjustment rather than a `ret`,
                // so pairing the two would invent a return that never happens
                // (and a chain of them would never unwind).
                auto target = control.successor(archsem::SuccessorRole::CallTarget);
                std::optional<std::uint64_t> to = target ? target->address() : std::nullopt;
                if (!to) {
                    fresh_control.terminal = RegionExit::Dispatch; // a computed call
                } else {
                    fresh_control.synthetic_flow = true;
                    targets.push_back(*to);
                }
            } else if (kind == archsem::ControlKind::Return) {
                // Obfuscated, a `ret` is also not a return: it takes its target
                // from the stack, so where it goes is a value. Whether that is
                // the next handler or the VM leaving is for the summary to say,
                // once the stack pointer is concrete. Read as a function, it is
                // simply the end.
                fresh_control.terminal = options.obfuscated_flow ? RegionExit::Dispatch : RegionExit::Leave;
            } else if (kind == archsem::ControlKind::Trap || kind == archsem::ControlKind::Stop) {
                fresh_control.terminal = RegionExit::Trap;
            } else {
                // Jump, branch, switch, fallthrough: every successor whose
                // address is known. One that is not is the dispatch.
                for (archsem::Successor successor : control.successors()) {
                    if (successor.role() == archsem::SuccessorRole::CallTarget) continue;
                    if (auto address = successor.address()) {
                        targets.push_back(*address);
                    } else if (successor.destination() == archsem::Destination::Indirect) {
                        fresh_control.terminal = RegionExit::Dispatch;
                    }
                }
                if (targets.empty() && !fresh_control.terminal) {
                    // No control node of its own (a plain instruction): it falls
                    // through. ControlKind::Fallthrough reports this as a
                    // successor, but a fragment may carry none at all.
                    targets.push_back(next);
                }
            }
            if (cached) {
                cached->control[mode] = std::move(fresh_control);
                decoded_control = &*cached->control[mode];
            } else decoded_control = &fresh_control;
        }

        step.synthetic_flow = decoded_control->synthetic_flow;
        if (decoded_control->terminal) note(at, *decoded_control->terminal);
        if (decoded_control->terminal && decoded_control->targets.empty()) continue;
        for (std::uint64_t target : decoded_control->targets) {
            step.successors.push_back(target);
            if (seen.size() > options.max_states) {
                note(at, RegionExit::Budget);
                break;
            }
            if (seen.insert(target).second) work.push_back(target);
        }
        std::ranges::sort(step.successors);
        step.successors.erase(std::ranges::unique(step.successors).begin(), step.successors.end());
    }

    if (decoded == 0) {
        if (first_error) return std::unexpected(*first_error);
        return make_error(ErrorCode::InvalidArgument,
                          std::format("nothing decodes at {:#x}", entry));
    }
    return region;
}

} // namespace taroo::devirt
