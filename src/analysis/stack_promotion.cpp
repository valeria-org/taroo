// Stack promotion (see stack_promotion.hpp): moves a lifted function's
// private stack frame from guest memory into an LLVM alloca.
//
// For each function, the Promoter
//   1. checks with StackPointerAnalysis that no stack address escapes
//      (collect / allowed_use) and gathers the guest memory accesses at
//      constant offsets from the entry SP;
//   2. computes the promotable window: below the entry SP and above every
//      guest call's callee area (window_floor), where each callee's reach
//      above its entry SP comes from a fixpoint over the call graph
//      (summarize_reach / stack_reach);
//   3. rewrites the accesses inside the window into loads, stores and
//      memcpys on the alloca (rewrite).

#include "taroo/analysis/stack_promotion.hpp"

#include "taroo/analysis/stack_pointer.hpp"
#include "taroo/lift/function.hpp"
#include "taroo/lift/runtime.hpp"
#include "taroo/lift/state.hpp"

#include <llvm/IR/Constants.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <vector>

namespace taroo::analysis {
namespace {

// Bytes an unknown callee (an import, an indirect call) is assumed to access
// above the return-address slot and home space: its first 16 stack
// arguments. A heuristic: nothing bounds what such a callee reads.
constexpr std::int64_t kUnknownCalleeStackArgBytes = 16 * 8;

// Rounds of the reach fixpoint before functions still growing (recursion at
// an SP above its entry) are given up on as unknown.
constexpr int kReachRounds = 64;

// TAROO_DEBUG_PROMOTE set: trace why functions are not promoted (read once).
bool debug_promote() {
    static const bool enabled = std::getenv("TAROO_DEBUG_PROMOTE") != nullptr;
    return enabled;
}

bool is_named(const llvm::Function &fn, std::string_view name) {
    return fn.getName() == llvm::StringRef(name.data(), name.size());
}

// __taroo_read / __taroo_write: a guest memory access of any size.
bool is_byte_copy(const llvm::Function &fn) {
    return is_named(fn, lift::runtime::kReadBytes) || is_named(fn, lift::runtime::kWriteBytes);
}

enum class Access { Read, Write, ReadBytes, WriteBytes };

struct StackAccess {
    llvm::CallInst *call;
    Access kind;
    std::int64_t offset; // from the entry stack pointer
    std::uint64_t size;  // bytes
};

// A guest memory access runtime call, with its size in bytes in `size`;
// nullopt for any other call, or a byte copy of unknown length.
std::optional<Access> access_kind(const llvm::CallInst &call, std::uint64_t *size) {
    const llvm::Function *fn = call.getCalledFunction();
    if (fn == nullptr) return std::nullopt;
    llvm::StringRef name = fn->getName();
    for (unsigned bits : {8u, 16u, 32u, 64u}) {
        if (name == lift::runtime::read_name(bits)) return *size = bits / 8, Access::Read;
        if (name == lift::runtime::write_name(bits)) return *size = bits / 8, Access::Write;
    }
    auto bytes = [&](Access kind) -> std::optional<Access> {
        auto *n = llvm::dyn_cast<llvm::ConstantInt>(call.getArgOperand(3));
        if (n == nullptr) return std::nullopt;
        *size = n->getZExtValue();
        return kind;
    };
    if (is_named(*fn, lift::runtime::kReadBytes)) return bytes(Access::ReadBytes);
    if (is_named(*fn, lift::runtime::kWriteBytes)) return bytes(Access::WriteBytes);
    return std::nullopt;
}

// How far above the stack pointer at a guest call its callee may access
// guest memory (bytes); nullopt when unknown.
using CalleeReach = std::function<std::optional<std::int64_t>(const llvm::CallInst &)>;

// Promotes one function's frame.
class Promoter {
public:
    Promoter(llvm::Function &fn, std::uint64_t entry, std::uint64_t sp_field,
             std::vector<std::uint64_t> frame_fields, std::int64_t callee_adjust,
             std::int64_t outgoing_area, CalleeReach callee_reach)
        : fn_(fn), sp_(fn, entry, sp_field, callee_adjust, std::move(frame_fields)),
          outgoing_area_(outgoing_area), callee_reach_(std::move(callee_reach)) {}

    void trace(std::string_view why) const {
        if (debug_promote()) std::fputs((fn_.getName().str() + ": " + std::string(why) + '\n').c_str(), stderr);
    }

    enum class Outcome {
        Promoted,
        Escape,
        UnknownCallSp,
        CalleeUnknownReach,
        CalleesReachEntry,
        Straddle,
        NoWindowAccesses,
        TooLarge,
    };

    // Returns the number of accesses rewritten, and records the outcome.
    std::size_t run(Outcome &outcome) {
        if (!collect()) {
            trace("escape");
            outcome = Outcome::Escape;
            return 0;
        }
        std::optional<std::int64_t> floor = window_floor(outcome);
        if (!floor) return 0;

        // Accesses in [floor, entry SP); one straddling either end keeps
        // the whole frame in guest memory.
        std::vector<StackAccess> promoted;
        std::int64_t low = kEntry;
        for (const StackAccess &a : accesses_) {
            // An end that wraps lies wholly above the entry SP: outside
            // the window and straddling neither end of it.
            std::int64_t end = wrapping_add(a.offset, static_cast<std::int64_t>(a.size));
            if (end < a.offset) continue;
            bool inside = end <= kEntry && a.offset >= *floor;
            bool straddles = (a.offset < kEntry && end > kEntry) || (a.offset < *floor && end > *floor);
            if (straddles) {
                trace("access straddles the window");
                outcome = Outcome::Straddle;
                return 0;
            }
            if (inside) {
                promoted.push_back(a);
                low = std::min(low, a.offset);
            }
        }
        if (promoted.empty()) {
            trace(std::format("no accesses in window ({} total)", accesses_.size()));
            outcome = Outcome::NoWindowAccesses;
            return 0;
        }
        if (static_cast<std::uint64_t>(kEntry) - static_cast<std::uint64_t>(low) > kMaxFrameBytes) {
            trace("frame too large");
            outcome = Outcome::TooLarge;
            return 0;
        }
        rewrite(promoted, low);
        outcome = Outcome::Promoted;
        return promoted.size();
    }

private:
    // The window's top: the entry stack pointer (offset 0).
    static constexpr std::int64_t kEntry = 0;

    // The largest frame moved into an alloca; a larger one (an offset
    // that wrapped, a bogus access) stays in guest memory.
    static constexpr std::uint64_t kMaxFrameBytes = std::uint64_t{1} << 24;

    // The lowest promotable offset: above every callee's area, the highest
    // of call-site SP plus what the callee reaches above it (the
    // return-address slot, home space and stack arguments, which it reads
    // and writes through guest memory). Each call's area must stay in guest
    // memory, not only the deepest one's. INT64_MIN without calls; nullopt
    // (traced) when nothing may be promoted.
    //
    // A tail call (a return right after it) made at or above the entry
    // SP is no limit: its area lies wholly above the window, and the frame
    // is dead once it is made.
    std::optional<std::int64_t> window_floor(Outcome &outcome) const {
        std::int64_t floor = std::numeric_limits<std::int64_t>::min();
        for (const auto &[call, sp] : sp_.at_calls()) {
            if (!sp.is_const()) {
                trace("unknown SP at a call");
                outcome = Outcome::UnknownCallSp;
                return std::nullopt;
            }
            if (sp.value >= kEntry && is_tail(*call)) continue;
            std::optional<std::int64_t> reach = callee_reach_(*call);
            if (!reach) {
                trace("a callee reaches the stack at an unknown offset");
                outcome = Outcome::CalleeUnknownReach;
                return std::nullopt;
            }
            floor = std::max(floor, wrapping_add(sp.value, std::max(outgoing_area_, *reach)));
        }
        if (floor >= kEntry) {
            trace("callees reach the entry SP");
            outcome = Outcome::CalleesReachEntry;
            return std::nullopt;
        }
        return floor;
    }

    // Whether `call` is directly followed by a return (of its memory token,
    // or of the one passed in, which the callee returns).
    static bool is_tail(const llvm::CallInst &call) {
        return llvm::isa_and_nonnull<llvm::ReturnInst>(call.getNextNode());
    }

    // Moves `promoted` (the lowest at `low`) into an alloca named `frame`,
    // byte k of it holding the guest stack at entry SP + low + k.
    void rewrite(const std::vector<StackAccess> &promoted, std::int64_t low) {
        std::uint64_t frame_size = static_cast<std::uint64_t>(kEntry) - static_cast<std::uint64_t>(low);
        llvm::LLVMContext &ctx = fn_.getContext();
        llvm::IRBuilder<> entry(&fn_.getEntryBlock(), fn_.getEntryBlock().getFirstInsertionPt());
        llvm::AllocaInst *frame =
            entry.CreateAlloca(llvm::ArrayType::get(llvm::Type::getInt8Ty(ctx), frame_size), nullptr, "frame");
        frame->setAlignment(llvm::Align(16));

        for (const StackAccess &a : promoted) {
            llvm::IRBuilder<> b(a.call);
            llvm::Value *slot = b.CreateConstInBoundsGEP1_64(b.getInt8Ty(), frame,
                                                             static_cast<std::uint64_t>(a.offset) - static_cast<std::uint64_t>(low));
            switch (a.kind) {
            case Access::Read: {
                auto *load = b.CreateAlignedLoad(a.call->getType(), slot, llvm::Align(1));
                a.call->replaceAllUsesWith(load);
                break;
            }
            case Access::Write:
                b.CreateAlignedStore(a.call->getArgOperand(2), slot, llvm::Align(1));
                break;
            case Access::ReadBytes:
                b.CreateMemCpy(a.call->getArgOperand(2), llvm::Align(1), slot, llvm::Align(1), a.size);
                break;
            case Access::WriteBytes:
                b.CreateMemCpy(slot, llvm::Align(1), a.call->getArgOperand(2), llvm::Align(1), a.size);
                break;
            }
            a.call->eraseFromParent();
        }
    }

    // Finds the stack accesses and checks that the stack pointer does not
    // escape. False: leave the function alone.
    bool collect() {
        for (llvm::BasicBlock &block : fn_) {
            for (llvm::Instruction &inst : block) {
                SpValue value = sp_.offset(&inst);
                if (value.kind == SpValue::Bottom) {
                    // May hold a stack address at an unknown offset: allowed
                    // only as more such arithmetic or a register write-back.
                    for (llvm::User *user : inst.users()) {
                        if (llvm::isa<llvm::BinaryOperator>(user) || llvm::isa<llvm::PHINode>(user)) continue;
                        auto *store = llvm::dyn_cast<llvm::StoreInst>(user);
                        if (store != nullptr && store->getValueOperand() == &inst &&
                            sp_.tracked_field(store->getPointerOperand()))
                            continue;
                        trace("stack address at an unknown offset is used");
                        return false;
                    }
                    continue;
                }
                if (!value.is_const()) continue;
                for (llvm::User *user : inst.users())
                    if (!allowed_use(inst, *user)) return false;
            }
        }
        return true;
    }

    // A use of the SP-derived `value` that keeps the frame private.
    bool allowed_use(llvm::Instruction &value, llvm::User &user) {
        bool ok = allowed_use_impl(value, user);
        if (!ok && debug_promote()) {
            std::string text;
            llvm::raw_string_ostream stream(text);
            stream << fn_.getName() << ": escape via ";
            user.print(stream);
            std::fputs((text + "\n").c_str(), stderr);
        }
        return ok;
    }

    bool allowed_use_impl(llvm::Instruction &value, llvm::User &user) {
        // More stack arithmetic: checked on its own (a known offset, or the
        // unknown-offset rule in collect()).
        if (llvm::isa<llvm::BinaryOperator>(user) || llvm::isa<llvm::PHINode>(user)) {
            SpValue result = sp_.offset(&user);
            return result.is_const() || result.kind == SpValue::Bottom || result.kind == SpValue::Top;
        }
        // Written back to the SP or a frame-pointer register.
        if (auto *store = llvm::dyn_cast<llvm::StoreInst>(&user))
            return store->getValueOperand() == &value && sp_.tracked_field(store->getPointerOperand());
        if (auto *call = llvm::dyn_cast<llvm::CallInst>(&user)) {
            std::uint64_t size = 0;
            auto kind = access_kind(*call, &size);
            if (!kind || call->getArgOperand(1) != &value) return false; // escapes as a value
            for (unsigned i = 2; i < call->arg_size(); ++i)
                if (call->getArgOperand(i) == &value) return false; // stored as data
            accesses_.push_back({call, *kind, sp_.offset(&value).value, size});
            return true;
        }
        return false;
    }

    llvm::Function &fn_;
    StackPointerAnalysis sp_;
    std::int64_t outgoing_area_;
    CalleeReach callee_reach_;
    std::vector<StackAccess> accesses_;
};

// What a lifted function itself accesses above its entry stack pointer, and
// the guest calls through which it may reach further.
struct ReachSummary {
    // Highest byte (exclusive) above the entry SP it accesses through guest
    // memory, 0 for none; nullopt when it accesses the stack at an unknown
    // offset.
    std::optional<std::int64_t> own = 0;
    // Each guest call's target and the SP at it (the callee's entry SP);
    // nullopt when unknown.
    std::vector<std::pair<const llvm::Function *, std::optional<std::int64_t>>> calls;
};

// Limitation: a stack address the function passes elsewhere (`lea rcx,
// [rsp+0x28]` handed to a callee) is not followed.
ReachSummary summarize_reach(const llvm::Function &fn, const StackPointerAnalysis &sp) {
    ReachSummary out;
    for (const llvm::BasicBlock &block : fn)
        for (const llvm::Instruction &inst : block) {
            const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
            if (call == nullptr || call->getCalledFunction() == nullptr || call->arg_size() < 2) continue;
            std::uint64_t size = 0;
            std::optional<Access> kind = access_kind(*call, &size);
            if (!kind && !is_byte_copy(*call->getCalledFunction())) continue;
            SpValue at = sp.offset(call->getArgOperand(1));
            // A stack access at an unknown offset, or of unknown length.
            if (at.kind == SpValue::Bottom || (at.is_const() && !kind)) return {std::nullopt, {}};
            if (at.is_const() && out.own)
                out.own = std::max(*out.own, wrapping_add(at.value, static_cast<std::int64_t>(size)));
        }
    for (const auto &[call, at] : sp.at_calls())
        out.calls.emplace_back(call->getCalledFunction(), at.is_const() ? std::optional(at.value) : std::nullopt);
    return out;
}

// Each lifted function's reach above its entry SP: what it accesses there
// itself, or through a callee called at a known SP (a thunk, a tail call
// forwarding stack arguments): that callee's reach (at least the outgoing
// area) plus the SP at the call. A least fixpoint over the call graph;
// nullopt for unknown.
//
// A callee without a summary (an import, an indirect call) reads the stack
// arguments its caller wrote for it, which are the caller's own accesses,
// except in a tail call (made at the caller's entry SP, `jmp [__imp_X]`):
// there it reads those of the caller's caller, assumed as for a direct call.
std::map<const llvm::Function *, std::optional<std::int64_t>>
stack_reach(const std::map<const llvm::Function *, ReachSummary> &summaries, std::int64_t outgoing_area) {
    std::map<const llvm::Function *, std::optional<std::int64_t>> reach;
    for (const auto &[fn, summary] : summaries) reach[fn] = summary.own;
    auto target_reach = [&](const llvm::Function *target, std::int64_t at) -> std::optional<std::int64_t> {
        auto it = reach.find(target);
        if (it == reach.end()) return outgoing_area + (at >= 0 ? kUnknownCalleeStackArgBytes : 0);
        if (!it->second) return std::nullopt;
        return std::max(outgoing_area, *it->second);
    };
    for (int round = 0;; ++round) {
        std::vector<const llvm::Function *> changed;
        for (const auto &[fn, summary] : summaries) {
            std::optional<std::int64_t> &mine = reach[fn];
            if (!mine) continue;
            std::optional<std::int64_t> next = mine;
            for (const auto &[target, at] : summary.calls) {
                std::optional<std::int64_t> inner = at ? target_reach(target, *at) : std::nullopt;
                if (!inner) {
                    next = std::nullopt;
                    break;
                }
                next = std::max(*next, wrapping_add(*at, *inner));
            }
            if (next != mine) {
                mine = next;
                changed.push_back(fn);
            }
        }
        if (changed.empty()) return reach;
        // Still growing: unknown from now on (each such round settles at
        // least one function for good, so this ends).
        if (round >= kReachRounds)
            for (const llvm::Function *fn : changed) reach[fn] = std::nullopt;
    }
}

} // namespace

StackPromotionStats promote_stack(llvm::Module &module, const discover::Program &program,
                                  CallingConv cc) {
    const image::BinaryImage &image = program.image();
    const arch::RegisterFile &file = arch::RegisterFile::get(image.arch());
    lift::StateLayout layout(module.getContext(), file);
    // The return address a call pushes (x86-64), and the home space (Win64)
    // above it: the least each callee reaches above the SP at its call.
    std::int64_t adjust = image.arch() == Arch::X86_64 ? 8 : 0;
    std::int64_t outgoing = adjust + home_space_bytes(cc);

    // Frame pointers, tracked as callee-saved holders of stack addresses.
    std::vector<std::uint64_t> frame_fields{
        layout.offset_of(*file.find(image.arch() == Arch::X86_64 ? "rbp" : "x29"))};
    // What each lifted function reaches above its entry SP, from before any
    // frame is rewritten. A callee not lifted here (an import, an indirect
    // call) is assumed to read its first stack arguments.
    std::map<const llvm::Function *, ReachSummary> summaries;
    for (const llvm::Function &fn : module) {
        std::uint64_t fn_entry = 0;
        if (fn.isDeclaration() || !fn.getName().starts_with("sub_") ||
            fn.getName().drop_front(4).getAsInteger(16, fn_entry))
            continue;
        StackPointerAnalysis fn_sp(fn, fn_entry, layout.offset_of(file.stack_pointer()), adjust, frame_fields);
        summaries.emplace(&fn, summarize_reach(fn, fn_sp));
    }
    const std::map<const llvm::Function *, std::optional<std::int64_t>> reach = stack_reach(summaries, outgoing);
    auto callee_reach = [&](const llvm::CallInst &call) -> std::optional<std::int64_t> {
        auto it = reach.find(call.getCalledFunction());
        if (it == reach.end()) return outgoing + kUnknownCalleeStackArgBytes;
        return it->second;
    };

    StackPromotionStats stats;
    for (const auto &[entry, info] : program.functions()) {
        llvm::Function *fn = module.getFunction(lift::function_name(entry));
        if (fn == nullptr || fn->isDeclaration()) continue;
        ++stats.functions;
        Promoter::Outcome outcome = Promoter::Outcome::NoWindowAccesses;
        std::size_t rewritten = Promoter(*fn, entry, layout.offset_of(file.stack_pointer()),
                                         frame_fields, adjust, outgoing, callee_reach)
                                    .run(outcome);
        switch (outcome) {
        case Promoter::Outcome::Promoted:
            ++stats.promoted;
            stats.accesses += rewritten;
            break;
        case Promoter::Outcome::Escape: ++stats.rejected_escape; break;
        case Promoter::Outcome::UnknownCallSp: ++stats.rejected_unknown_call_sp; break;
        case Promoter::Outcome::CalleeUnknownReach: ++stats.rejected_callee_unknown_reach; break;
        case Promoter::Outcome::CalleesReachEntry: ++stats.rejected_callees_reach_entry; break;
        case Promoter::Outcome::Straddle: ++stats.rejected_straddle; break;
        case Promoter::Outcome::NoWindowAccesses: ++stats.rejected_no_window_accesses; break;
        case Promoter::Outcome::TooLarge: ++stats.rejected_too_large; break;
        }
    }
    return stats;
}

} // namespace taroo::analysis
