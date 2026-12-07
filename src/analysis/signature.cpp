// Native signature recovery (see signature.hpp), in three layers:
//   1. Calling-convention tables: argument, result, callee-saved and
//      scratch registers of Win64, SysV64 and AAPCS64.
//   2. Scanner: one function's register dataflow over its optimized IR. Each
//      tracked register is Clean (its entry value), Set (by this function),
//      Dirty or a CallResult along every path (RegState); def-use walks then
//      classify the entry values' uses (read as an integer, float or vector,
//      used as a pointer, only saved and restored). The result is LocalFacts.
//   3. recover_signatures: interprocedural fixpoints over all LocalFacts
//      (variadic functions, transparent result registers, parameters and
//      results passed along calls, import prototypes from their call
//      sites, forwarded registers), then the final Signatures.
// emit_native_wrapper builds `native.<name>` from a Signature.

#include "taroo/analysis/signature.hpp"

#include "taroo/analysis/stack_pointer.hpp"

#include "taroo/lift/function.hpp"
#include "taroo/lift/runtime.hpp"
#include "taroo/lift/state.hpp"

#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <format>
#include <set>

namespace taroo::analysis {

std::string_view to_string(CallingConv cc) noexcept {
    switch (cc) {
    case CallingConv::Win64: return "win64";
    case CallingConv::SysV64: return "sysv64";
    case CallingConv::Aapcs64: return "aapcs64";
    }
    return "?";
}

CallingConv default_calling_convention(const image::BinaryImage &image) noexcept {
    if (image.arch() == Arch::AArch64) return CallingConv::Aapcs64;
    return image.format() == image::Format::PE ? CallingConv::Win64 : CallingConv::SysV64;
}

std::vector<std::uint32_t> argument_registers(CallingConv cc, const arch::RegisterFile &file) {
    std::vector<std::string_view> names;
    switch (cc) {
    case CallingConv::Win64: names = {"rcx", "rdx", "r8", "r9"}; break;
    case CallingConv::SysV64: names = {"rdi", "rsi", "rdx", "rcx", "r8", "r9"}; break;
    case CallingConv::Aapcs64: names = {"x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"}; break;
    }
    std::vector<std::uint32_t> out;
    for (std::string_view name : names) out.push_back(*file.find(name));
    return out;
}

std::uint32_t return_register(CallingConv cc, const arch::RegisterFile &file) {
    return *file.find(cc == CallingConv::Aapcs64 ? "x0" : "rax");
}

std::vector<std::uint32_t> float_argument_registers(CallingConv cc, const arch::RegisterFile &file) {
    std::size_t count = cc == CallingConv::Win64 ? 4 : 8;
    std::vector<std::uint32_t> out;
    for (std::size_t i = 0; i < count; ++i)
        out.push_back(*file.find(std::format("{}{}", cc == CallingConv::Aapcs64 ? "v" : "zmm", i)));
    return out;
}

std::vector<std::uint32_t> callee_saved_registers(CallingConv cc, const arch::RegisterFile &file) {
    std::vector<std::string_view> names;
    switch (cc) {
    case CallingConv::Win64: names = {"rbx", "rbp", "rdi", "rsi", "r12", "r13", "r14", "r15"}; break;
    case CallingConv::SysV64: names = {"rbx", "rbp", "r12", "r13", "r14", "r15"}; break;
    case CallingConv::Aapcs64:
        names = {"x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27", "x28", "x29"};
        break;
    }
    std::vector<std::uint32_t> out;
    for (std::string_view name : names) out.push_back(*file.find(name));
    return out;
}

std::set<std::uint64_t> dispatch_thunks(const discover::Program &program) {
    std::set<std::uint64_t> out;
    if (program.image().arch() != Arch::X86_64) return out;
    auto single = [](const discover::FunctionInfo &info) -> std::optional<std::string> {
        if (!info.cfg) return std::nullopt;
        std::optional<std::string> text;
        for (sem::Block block : info.cfg->blocks())
            for (sem::FragmentRef fragment : block.fragments()) {
                if (text) return std::nullopt;
                text = std::string(fragment.disassembly());
            }
        return text;
    };
    for (const auto &[entry, info] : program.functions())
        if (single(info) == "jmp rax") out.insert(entry);
    // A single jump to one: through a slot holding it, or direct (a thunk
    // in front of the slot jump).
    for (bool changed = true; changed;) {
        changed = false;
        for (const auto &[entry, info] : program.functions()) {
            if (out.contains(entry) || !single(info)) continue;
            bool to_thunk = false;
            if (info.pointer_tail_calls.size() == 1 && info.tail_targets.empty()) {
                const auto &targets = info.pointer_tail_calls.begin()->second;
                to_thunk = !targets.empty() && std::ranges::all_of(targets, [&](std::uint64_t t) { return out.contains(t); });
            } else if (info.pointer_tail_calls.empty() && info.tail_targets.size() == 1) {
                to_thunk = out.contains(*info.tail_targets.begin());
            }
            if (to_thunk) {
                out.insert(entry);
                changed = true;
            }
        }
    }
    return out;
}

std::vector<std::pair<std::uint32_t, unsigned>> vector_callee_saved_registers(CallingConv cc,
                                                                              const arch::RegisterFile &file) {
    std::vector<std::pair<std::uint32_t, unsigned>> out;
    switch (cc) {
    case CallingConv::Win64:
        for (int i = 6; i <= 15; ++i) out.emplace_back(*file.find(std::format("zmm{}", i)), 128);
        break;
    case CallingConv::Aapcs64:
        for (int i = 8; i <= 15; ++i)
            if (auto reg = file.find(std::format("v{}", i))) out.emplace_back(*reg, 64);
        break;
    case CallingConv::SysV64: break;
    }
    return out;
}

std::vector<std::uint32_t> scratch_registers(CallingConv cc, const arch::RegisterFile &file) {
    std::vector<std::string_view> names;
    switch (cc) {
    case CallingConv::Win64:
    case CallingConv::SysV64: names = {"r10", "r11"}; break; // rax: the result register, tracked apart
    case CallingConv::Aapcs64:
        names = {"x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17"};
        break;
    }
    std::vector<std::uint32_t> out;
    for (std::string_view name : names) out.push_back(*file.find(name));
    return out;
}

std::uint32_t float_return_register(CallingConv cc, const arch::RegisterFile &file) {
    return *file.find(cc == CallingConv::Aapcs64 ? "v0" : "zmm0");
}

namespace {

Param param_of(std::uint32_t reg, std::uint16_t bits) {
    Param p;
    p.reg = reg;
    p.bits = bits;
    return p;
}

std::string param_type(const Param &p) {
    switch (p.kind) {
    case ParamKind::Int: return p.pointer ? std::string("ptr") : std::format("i{}", p.bits);
    case ParamKind::Float: return std::format("f{}", p.bits);
    case ParamKind::Vector: return std::format("v{}", p.bits);
    }
    return "?";
}

// x86 vector arguments live in the low 128 bits of zmmN: name them xmmN.
std::string param_register(const Param &p, const arch::RegisterFile &file) {
    std::string name = file.at(p.reg).name;
    if (p.kind != ParamKind::Int && name.starts_with("zmm")) name[0] = 'x';
    return name;
}

} // namespace

std::string format_fields(const std::vector<FieldAccess> &fields) {
    std::string out = "{";
    for (std::size_t i = 0; i < fields.size(); ++i)
        out += std::format("{}{}{} i{} {}{}", i ? ", " : "", fields[i].offset < 0 ? "-" : "+",
                           fields[i].offset < 0 ? -fields[i].offset : fields[i].offset, fields[i].bits,
                           fields[i].read ? "r" : "", fields[i].write ? "w" : "");
    return out + "}";
}

std::string format_signature(const Signature &signature, std::string_view name,
                             const arch::RegisterFile &file) {
    std::string out = signature.ret ? param_type(*signature.ret) + " " : "void ";
    out += std::format("{}(", name);
    for (std::size_t i = 0; i < signature.params.size(); ++i) {
        const Param &p = signature.params[i];
        std::string where = p.stack_offset ? std::format("[sp+0x{:x}]", *p.stack_offset) : param_register(p, file);
        out += std::format("{}{} {}", i ? ", " : "", param_type(p), where);
    }
    if (signature.variadic) out += signature.params.empty() ? "..." : ", ...";
    return out + ")";
}

namespace {

// Whether `and` with `mask` clears the low byte, keeping only upper bytes:
// the merge of a partial write (`mov al, 1`). Any width: vector register
// fields are i128 / i512, beyond what getZExtValue() may be asked for.
bool clears_low_byte(const llvm::ConstantInt &mask) {
    return mask.getValue().countr_zero() >= std::min(8u, mask.getBitWidth());
}

// Sorts a pointer's field accesses by offset and width, merging the
// read / write flags of accesses to the same field.
std::vector<FieldAccess> normalize_fields(std::vector<FieldAccess> fields) {
    std::ranges::sort(fields, {}, [](const FieldAccess &f) { return std::pair(f.offset, f.bits); });
    std::vector<FieldAccess> out;
    for (const FieldAccess &f : fields) {
        if (!out.empty() && out.back().offset == f.offset && out.back().bits == f.bits) {
            out.back().read |= f.read;
            out.back().write |= f.write;
        } else {
            out.push_back(f);
        }
    }
    return out;
}

// TAROO_DEBUG_ABI set: trace callee-saved registers found changed at a
// return (read once).
bool debug_abi() {
    static const bool enabled = std::getenv("TAROO_DEBUG_ABI") != nullptr;
    return enabled;
}

// Whether `fn` is the runtime function (or marker) named `name`.
bool is_named(const llvm::Function *fn, std::string_view name) {
    return fn != nullptr && fn->getName() == llvm::StringRef(name.data(), name.size());
}

// Register content along a path: the entry value, a value this function
// stored since the last call (Set, with what it looks like), something
// else, or the result of a call. The meet of two different states is Dirty,
// or Set when both are Set; the may-information (maybe_entry, maybe_results)
// remembers what any path into the merge held.
struct RegState {
    enum Kind { Clean, Set, Dirty, CallResult } kind = Clean;
    std::string callee;
    // CallResult: the register's kind before the call (and its callee).
    Kind prior = Clean;
    std::string prior_callee;
    std::uint16_t bits = 0;
    bool pointer = false;
    bool fp = false;
    std::optional<std::uint64_t> constant;
    // Not Clean, but holding the entry value along some path into here.
    bool maybe_entry = false;
    // Callees whose result it may hold along some path (besides `callee`).
    std::set<std::string> maybe_results;
    // Set: another argument register's entry value plus a constant
    // (`mov rdx, rcx`, `lea rdx, [rcx+8]`).
    std::optional<std::pair<std::uint32_t, std::int64_t>> copy_of;
    friend bool operator==(const RegState &, const RegState &) = default;
    bool may_hold_entry() const { return kind == Clean || maybe_entry; }
    std::set<std::string> may_results() const {
        std::set<std::string> out = maybe_results;
        if (kind == CallResult) out.insert(callee);
        return out;
    }
    RegState meet(const RegState &o) const {
        if (*this == o) return *this;
        RegState m = of(Dirty);
        if (kind == Set && o.kind == Set) {
            m = of(Set);
            m.bits = std::max(bits, o.bits);
            m.pointer = pointer && o.pointer;
            m.fp = fp && o.fp;
            if (constant == o.constant) m.constant = constant;
        }
        m.maybe_entry = may_hold_entry() || o.may_hold_entry();
        m.maybe_results = may_results();
        m.maybe_results.merge(o.may_results());
        return m;
    }
    static RegState of(Kind kind, std::string callee = {}) {
        RegState s;
        s.kind = kind;
        s.callee = std::move(callee);
        return s;
    }
};

using Regs = std::map<std::uint32_t, RegState>;

// Bounds of the Scanner's def-use walks. Hitting one stops the walk with
// the plain answer: not the entry value, not a restore, a 64-bit width, no
// further uses or accesses.
constexpr int kMaxValueDepth = 8;           // phi / select / cast chains
constexpr int kMaxLowBitsDepth = 12;        // merges of a vector register's low part
constexpr int kMaxAddressDepth = 16;        // pointer arithmetic to an access
constexpr int kMaxStackStoreDepth = 4;      // truncations before a stack store
constexpr std::size_t kMaxMergeValues = 64; // values visited through merges
// Rounds of the per-function register dataflow; loops settle within them.
// When the optimistic phase does not, dataflow() keeps the proven result.
constexpr int kMaxDataflowRounds = 16;
// Rounds of recover_signatures' parameter / result propagation; the result
// after the last round stands.
constexpr int kMaxInterproceduralRounds = 32;
// Stack parameters are looked for in 32 slots from the first one; a call
// site's stack arguments in 32 slots above the SP at the call.
constexpr std::int64_t kMaxStackParamBytes = 32 * 8;
// A constant set in an argument register is a pointer when it is an image
// address and at least this large (small values are counts and flags).
constexpr std::uint64_t kMinPointerConstant = 0x100;

// What a return register held before the call whose result a function
// returns: its kind, and the callee when that was another call's result.
struct PriorState {
    RegState::Kind kind = RegState::Clean;
    std::string callee;
    friend bool operator==(const PriorState &, const PriorState &) = default;
};

// What a function does with its argument and return registers, from one
// forward pass over its optimized IR.
struct LocalFacts {
    std::set<std::uint32_t> direct_inputs;
    std::map<std::uint32_t, std::uint16_t> input_bits;
    std::map<std::uint32_t, ParamKind> input_kind; // vector registers: Float or Vector
    // Integer arguments used as guest addresses, with their accesses.
    std::map<std::uint32_t, std::vector<FieldAccess>> pointers;
    // Callers' evidence about callees' results: the result register is read
    // after the call (and used as an address).
    std::set<std::string> result_used;
    std::set<std::string> result_pointer;
    // Arguments whose entry value may be the integer result (`return a`).
    std::set<std::uint32_t> returned_args;
    // Callee-saved registers not holding their entry value at some return;
    // registers whose entry value is used (other than saved to the stack).
    std::set<std::uint32_t> clobbered;
    std::set<std::uint32_t> entry_reads;
    struct Call {
        std::string callee;
        std::set<std::uint32_t> clean; // argument registers still holding entry values
        // Argument (and integer result) registers set since the previous
        // call, with what was stored; stack arguments written since then,
        // by offset from the stack pointer at the call.
        std::map<std::uint32_t, RegState> set;
        std::map<std::int64_t, std::uint16_t> stack_args;
        // Stack pointer at the call, from the entry stack pointer.
        std::optional<std::int64_t> sp;
        // A tail call (the function returns right after it): registers it
        // passes on unchanged (a thunk's) are arguments too.
        bool tail = false;
    };
    std::vector<Call> calls;
    // Per return register (integer, FP): written at a return point, the
    // widest value written, and callees whose result may be returned.
    std::map<std::uint32_t, bool> writes_return;
    // Set by the function itself (not just clobbered by a callee) at a return point.
    std::map<std::uint32_t, bool> sets_return;
    std::map<std::uint32_t, std::uint16_t> return_bits;
    std::map<std::uint32_t, std::set<std::string>> returns_from;
    // Return registers some return point hands back holding their entry value.
    std::set<std::uint32_t> returns_entry;
    // Per return register: callees whose result some return point may hand
    // back (through merges too).
    std::map<std::uint32_t, std::set<std::string>> maybe_returns_from;
    // Callees whose result may be returned, with what the register held
    // before the call (its kind, and the callee of a CallResult): a callee
    // that leaves it alone (__security_check_cookie) returns that.
    std::map<std::uint32_t, std::map<std::string, PriorState>> returned_prior;
    // Stack parameters read, by offset from the entry stack pointer.
    std::map<std::int64_t, std::uint16_t> stack_params;
    // Variadic prologues: SysV reads al (vector-register count); Win64
    // spills r8 / r9 to their home slots.
    bool reads_al = false;
    bool spills_home = false;
    // Argument registers whose entry value is only stored to the stack
    // (a variadic function's register save area).
    std::set<std::uint32_t> only_stack_stored;
};

class Scanner {
public:
    Scanner(const llvm::Function &fn, std::uint64_t entry, const lift::StateLayout &layout,
            std::vector<std::uint32_t> tracked, std::set<std::uint32_t> vector_args,
            std::vector<std::uint32_t> rets, std::uint32_t sp, CallingConv cc,
            std::vector<std::uint64_t> frame_fields, std::function<bool(std::uint64_t)> mapped,
            std::vector<std::uint32_t> callee_saved = {}, std::vector<std::uint32_t> scratch = {},
            std::vector<std::pair<std::uint32_t, unsigned>> vector_saved = {})
        : fn_(fn), entry_(entry), layout_(layout), data_layout_(fn.getParent()->getDataLayout()),
          tracked_(std::move(tracked)), vectors_(std::move(vector_args)), rets_(std::move(rets)), sp_(sp),
          cc_(cc), mapped_(std::move(mapped)),
          stack_(fn, entry, layout.offset_of(sp), return_address_bytes(cc), std::move(frame_fields)) {
        args_.insert(tracked_.begin(), tracked_.end());
        for (std::uint32_t ret : rets_)
            if (std::ranges::find(tracked_, ret) == tracked_.end()) tracked_.push_back(ret);
        // Also followed, not parameters: callee-saved registers (kept across
        // calls, per the ABI) and scratch registers (for entry reads).
        preserved_.insert(callee_saved.begin(), callee_saved.end());
        for (std::uint32_t reg : callee_saved) tracked_.push_back(reg);
        for (std::uint32_t reg : scratch) tracked_.push_back(reg);
        // Vector callee-saved registers: only their low bits are preserved.
        for (const auto &[reg, bits] : vector_saved) {
            preserved_.insert(reg);
            preserved_bits_[reg] = bits;
            tracked_.push_back(reg);
        }
    }

    LocalFacts run() {
        dataflow();
        LocalFacts out = facts_;
        for (const auto &[reg, loads] : entry_loads_) {
            if (!args_.contains(reg)) continue;
            if (vectors_.contains(reg)) {
                VectorUse use;
                for (const llvm::LoadInst *load : loads) {
                    std::set<const llvm::Value *> seen;
                    vector_use(load, reg, seen, use);
                }
                if (use.vector) {
                    out.direct_inputs.insert(reg);
                    out.input_kind[reg] = ParamKind::Vector;
                    out.input_bits[reg] = 128;
                } else if (use.scalar_bits != 0) {
                    out.direct_inputs.insert(reg);
                    out.input_kind[reg] = ParamKind::Float;
                    out.input_bits[reg] = use.scalar_bits <= 32 ? 32 : 64;
                }
                continue;
            }
            bool used = false;
            bool narrow = true;
            for (const llvm::LoadInst *load : loads) {
                std::set<const llvm::Value *> seen;
                if (meaningful(load, reg, seen, narrow)) used = true;
            }
            if (used) {
                out.direct_inputs.insert(reg);
                out.input_bits[reg] = narrow ? 32 : 64;
                std::vector<FieldAccess> fields;
                bool pointer = false;
                for (const llvm::LoadInst *load : loads) {
                    std::set<const llvm::Value *> seen;
                    address_uses(load, 0, seen, fields, pointer);
                }
                if (pointer) out.pointers[reg] = normalize_fields(std::move(fields));
            }
        }
        scan_stack(out);
        // Entry values used: not stored back, saved to the stack, or merged
        // into a partial write (`mov al, 1` keeps the upper bytes).
        for (const auto &[reg, loads] : entry_loads_)
            for (const llvm::LoadInst *load : loads) {
                std::set<const llvm::Value *> seen;
                if (used_beyond_merges(load, reg, seen)) out.entry_reads.insert(reg);
            }
        // Accesses through a copy of a pointer argument are accesses through it.
        for (const auto &[load, copy] : copy_loads_) {
            const auto [source, offset] = copy;
            if (!out.direct_inputs.contains(source)) continue;
            std::vector<FieldAccess> fields;
            bool pointer = false;
            std::set<const llvm::Value *> seen;
            address_uses(load, offset, seen, fields, pointer);
            if (!pointer) continue;
            std::vector<FieldAccess> &mine = out.pointers[source];
            mine.insert(mine.end(), fields.begin(), fields.end());
            mine = normalize_fields(std::move(mine));
            out.input_bits[source] = 64;
        }
        for (const auto &[load, callee] : result_loads_) {
            bool narrow = true;
            std::set<const llvm::Value *> seen;
            if (!meaningful(load, rets_[0], seen, narrow)) continue;
            out.result_used.insert(callee);
            std::vector<FieldAccess> fields;
            bool pointer = false;
            std::set<const llvm::Value *> seen2;
            address_uses(load, 0, seen2, fields, pointer);
            if (pointer) out.result_pointer.insert(callee);
        }
        return out;
    }

private:
    // Tracked registers whose fields lie in [pointer, pointer + bytes) of
    // the State, other than the one starting exactly at `pointer` when
    // `except_exact` (a memset, or a wide store, writes them all).
    std::vector<std::uint32_t> fields_covered(const llvm::Value *pointer, std::uint64_t bytes, bool except_exact) const {
        std::vector<std::uint32_t> out;
        std::int64_t offset = 0;
        const llvm::Value *base = llvm::GetPointerBaseWithConstantOffset(pointer, offset, data_layout_);
        if (base != fn_.getArg(0) || offset < 0) return out;
        for (std::uint32_t reg : tracked_) {
            std::uint64_t at = layout_.offset_of(reg);
            if (at < static_cast<std::uint64_t>(offset) || at >= static_cast<std::uint64_t>(offset) + bytes) continue;
            if (except_exact && at == static_cast<std::uint64_t>(offset)) continue;
            out.push_back(reg);
        }
        return out;
    }

    std::optional<std::uint32_t> field_of(const llvm::Value *pointer) const {
        std::int64_t offset = 0;
        const llvm::Value *base = llvm::GetPointerBaseWithConstantOffset(pointer, offset, data_layout_);
        if (base != fn_.getArg(0)) return std::nullopt;
        for (std::uint32_t reg : tracked_)
            if (layout_.offset_of(reg) == static_cast<std::uint64_t>(offset)) return reg;
        return std::nullopt;
    }

    bool is_entry_value(const llvm::Value *v, std::uint32_t reg, int depth = 0) const {
        if (depth > kMaxValueDepth) return false;
        if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(v)) {
            if (auto assumed = assumed_.find(load); assumed != assumed_.end())
                return assumed->second && field_of(load->getPointerOperand()) == reg;
            auto it = entry_loads_.find(reg);
            return it != entry_loads_.end() && it->second.contains(load);
        }
        if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
            for (const llvm::Value *in : phi->incoming_values())
                if (in != phi && !is_entry_value(in, reg, depth + 1)) return false;
            return true;
        }
        return false;
    }

    // A use of the entry value other than writing it back to its register.
    bool meaningful(const llvm::Value *v, std::uint32_t reg, std::set<const llvm::Value *> &seen,
                    bool &narrow) const {
        if (!seen.insert(v).second) return false;
        bool any = false;
        for (const llvm::User *user : v->users()) {
            if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(user)) {
                if (store->getValueOperand() == v && field_of(store->getPointerOperand()) == reg) continue;
            }
            if (llvm::isa<llvm::PHINode>(user)) {
                any |= meaningful(user, reg, seen, narrow);
                continue;
            }
            any = true;
            if (const auto *trunc = llvm::dyn_cast<llvm::TruncInst>(user)) {
                if (trunc->getType()->getIntegerBitWidth() > 32) narrow = false;
            } else if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(user);
                       binary && binary->getOpcode() == llvm::Instruction::And) {
                const auto *mask = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1));
                if (mask == nullptr || mask->getValue().getActiveBits() > 32) narrow = false;
            } else {
                narrow = false;
            }
        }
        return any;
    }

    // How a vector register's entry value is used: the widest scalar lane
    // read (trunc to <= 64 bits), or as a whole vector. Uses that only carry
    // the untouched upper lanes into the new value (`and` with a mask whose
    // low 32 bits are clear, a store back) are not reads.
    struct VectorUse {
        unsigned scalar_bits = 0;
        bool vector = false;
    };
    void vector_use(const llvm::Value *v, std::uint32_t reg, std::set<const llvm::Value *> &seen,
                    VectorUse &use) const {
        if (!seen.insert(v).second) return;
        for (const llvm::User *user : v->users()) {
            if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(user)) {
                if (store->getValueOperand() == v && field_of(store->getPointerOperand()) == reg) continue;
                // A copy into another vector register (`movdqa xmm1, xmm0`,
                // an argument set up for a call): how that register is used
                // decides, not the copy.
                if (auto other = field_of(store->getPointerOperand()); other && vectors_.contains(*other)) continue;
                use.vector = true;
                continue;
            }
            if (llvm::isa<llvm::PHINode>(user)) {
                vector_use(user, reg, seen, use);
                continue;
            }
            // The 128-bit part moved into another register's value (the merge
            // `(other & HIGH) | zext(lo)`): followed to where it goes.
            if (llvm::isa<llvm::ZExtInst>(user) ||
                (llvm::isa<llvm::BinaryOperator>(user) &&
                 llvm::cast<llvm::BinaryOperator>(user)->getOpcode() == llvm::Instruction::Or)) {
                vector_use(user, reg, seen, use);
                continue;
            }
            if (const auto *trunc = llvm::dyn_cast<llvm::TruncInst>(user)) {
                unsigned bits = trunc->getType()->getIntegerBitWidth();
                if (bits <= 64)
                    use.scalar_bits = std::max(use.scalar_bits, bits);
                else
                    vector_use(user, reg, seen, use);
                continue;
            }
            if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(user);
                binary && binary->getOpcode() == llvm::Instruction::And)
                if (const auto *mask = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1))) {
                    if (mask->getValue().extractBitsAsZExtValue(32, 0) == 0) continue;
                    // Some low lanes selected (the 128-bit part a register
                    // copy moves): followed to where they go.
                    vector_use(user, reg, seen, use);
                    continue;
                }
            use.vector = true;
        }
    }

    // The FP width of a value written to a vector register: the float or
    // double its low lane is built from (through or / zext / phi), else 64.
    std::uint16_t float_bits(const llvm::Value *v, int depth = 0) const {
        if (depth > kMaxValueDepth) return 64;
        if (const auto *cast = llvm::dyn_cast<llvm::BitCastInst>(v)) {
            llvm::Type *from = cast->getSrcTy();
            if (from->isFloatTy()) return 32;
            if (from->isDoubleTy()) return 64;
        }
        if (const auto *zext = llvm::dyn_cast<llvm::ZExtInst>(v)) {
            // A lane built from 32 bits is a float even when the bits do not
            // come straight from one: archsem models x86 NaN propagation, so
            // `addss` writes select(NaN input ? quieted input : sum).
            if (zext->getSrcTy()->getIntegerBitWidth() <= 32) return 32;
            return float_bits(zext->getOperand(0), depth + 1);
        }
        if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(v);
            binary && binary->getOpcode() == llvm::Instruction::Or) {
            std::uint16_t a = float_bits(binary->getOperand(0), depth + 1);
            std::uint16_t b = float_bits(binary->getOperand(1), depth + 1);
            return std::min(a, b);
        }
        if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
            std::uint16_t bits = 0;
            for (const llvm::Value *in : phi->incoming_values())
                if (in != phi) bits = std::max(bits, float_bits(in, depth + 1));
            return bits == 0 ? 64 : bits;
        }
        return 64;
    }

    // The values `v` is built from by adding constants, through phis (a
    // pointer advanced in a loop): its roots.
    static void roots(const llvm::Value *v, std::set<const llvm::Value *> &seen, std::set<const llvm::Value *> &out,
                      int depth = 0) {
        if (depth > kMaxAddressDepth || !seen.insert(v).second) return;
        if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(v);
            binary && (binary->getOpcode() == llvm::Instruction::Add || binary->getOpcode() == llvm::Instruction::Sub) &&
            llvm::isa<llvm::ConstantInt>(binary->getOperand(1))) {
            roots(binary->getOperand(0), seen, out, depth + 1);
        } else if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
            for (const llvm::Value *in : phi->incoming_values()) roots(in, seen, out, depth + 1);
        } else {
            out.insert(v);
        }
    }
    static bool same_root(const llvm::Value *a, const llvm::Value *b) {
        std::set<const llvm::Value *> seen_a, seen_b, ra, rb;
        roots(a, seen_a, ra);
        roots(b, seen_b, rb);
        return std::ranges::any_of(ra, [&](const llvm::Value *r) { return rb.contains(r); });
    }

    // Where a value reaches the address operand of a guest memory access,
    // directly or plus / minus a constant: it is a pointer, and each access
    // is a field at that offset. `exact`: `offset` is known (else the
    // accesses only show a pointer).
    void address_uses(const llvm::Value *v, std::int64_t offset, std::set<const llvm::Value *> &seen,
                      std::vector<FieldAccess> &fields, bool &pointer, int depth = 0, bool exact = true) const {
        if (depth > kMaxAddressDepth || !seen.insert(v).second) return;
        for (const llvm::User *user : v->users()) {
            if (const auto *call = llvm::dyn_cast<llvm::CallInst>(user)) {
                const llvm::Function *fn = call->getCalledFunction();
                if (fn == nullptr || call->arg_size() < 2 || call->getArgOperand(1) != v) continue;
                llvm::StringRef name = fn->getName();
                unsigned bits = 0;
                if (name.consume_front("__taroo_read_")) {
                    if (name == "bytes") { pointer = true; continue; }
                    if (name.getAsInteger(10, bits)) continue;
                    pointer = true;
                    if (exact) fields.push_back({offset, static_cast<std::uint16_t>(bits), true, false});
                } else if (name.consume_front("__taroo_write_")) {
                    if (name == "bytes") { pointer = true; continue; }
                    if (name.getAsInteger(10, bits)) continue;
                    pointer = true;
                    if (exact) fields.push_back({offset, static_cast<std::uint16_t>(bits), false, true});
                }
                continue;
            }
            if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(user)) {
                const auto *c = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1));
                if (c == nullptr && binary->getOpcode() == llvm::Instruction::Sub && binary->getOperand(0) == v) {
                    // The distance to a second pointer (MSVC's copy loops:
                    // `sub rdi, r8` then `[rdi + r8]` with r8 advanced): an
                    // address again where that pointer, moved, is added back.
                    const llvm::Value *other = binary->getOperand(1);
                    for (const llvm::User *again : binary->users())
                        if (const auto *add = llvm::dyn_cast<llvm::BinaryOperator>(again);
                            add && add->getOpcode() == llvm::Instruction::Add) {
                            const llvm::Value *moved = add->getOperand(0) == binary ? add->getOperand(1) : add->getOperand(0);
                            if (same_root(moved, other)) address_uses(add, offset, seen, fields, pointer, depth + 1, false);
                        }
                    continue;
                }
                if (c == nullptr || binary->getOperand(0) != v || c->getBitWidth() > 64) continue;
                // Offsets wrap as guest addresses do (no signed overflow).
                const std::int64_t step = c->getSExtValue();
                if (binary->getOpcode() == llvm::Instruction::Add)
                    address_uses(user, wrapping_add(offset, step), seen, fields, pointer, depth + 1, exact);
                else if (binary->getOpcode() == llvm::Instruction::Sub)
                    address_uses(user, wrapping_add(offset, wrapping_neg(step)), seen, fields, pointer, depth + 1, exact);
                continue;
            }
            if (llvm::isa<llvm::PHINode>(user) || llvm::isa<llvm::SelectInst>(user))
                address_uses(user, offset, seen, fields, pointer, depth + 1, exact);
        }
    }

    // Argument registers whose entry value `v` may be, through phi / select.
    void sources(const llvm::Value *v, std::set<std::uint32_t> &out, int depth = 0) const {
        if (depth > kMaxValueDepth) return;
        if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(v)) {
            for (const auto &[reg, loads] : entry_loads_)
                if (args_.contains(reg) && !vectors_.contains(reg) && loads.contains(load)) out.insert(reg);
            return;
        }
        if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
            for (const llvm::Value *in : phi->incoming_values())
                if (in != phi) sources(in, out, depth + 1);
            return;
        }
        if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(v)) {
            sources(select->getTrueValue(), out, depth + 1);
            sources(select->getFalseValue(), out, depth + 1);
        }
    }

    // Guest memory access calls: (kind, bits, address, value).
    struct GuestAccess {
        bool write = false;
        unsigned bits = 0;
        const llvm::Value *address = nullptr;
        const llvm::Value *value = nullptr;
    };
    static std::optional<GuestAccess> guest_access(const llvm::Instruction &inst) {
        const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
        const llvm::Function *fn = call ? call->getCalledFunction() : nullptr;
        if (fn == nullptr || call->arg_size() < 2) return std::nullopt;
        llvm::StringRef name = fn->getName();
        GuestAccess a;
        if (name.consume_front("__taroo_read_")) {
            a.write = false;
        } else if (name.consume_front("__taroo_write_")) {
            a.write = true;
            if (call->arg_size() < 3) return std::nullopt;
            a.value = call->getArgOperand(2);
        } else {
            return std::nullopt;
        }
        if (name.getAsInteger(10, a.bits)) return std::nullopt;
        a.address = call->getArgOperand(1);
        return a;
    }

    // Stack parameters, variadic prologues and save-area-only arguments.
    void scan_stack(LocalFacts &out) const {
        const std::int64_t first = first_stack_param_offset(cc_);
        std::map<std::uint32_t, std::int64_t> home; // entry value of reg stored at entry SP + offset
        for (const llvm::BasicBlock &block : fn_)
            for (const llvm::Instruction &inst : block) {
                auto access = guest_access(inst);
                if (!access) continue;
                SpValue at = stack_.offset(access->address);
                if (!at.is_const()) continue;
                if (!access->write && at.value >= first && at.value < first + kMaxStackParamBytes) {
                    std::uint16_t &bits = out.stack_params[at.value];
                    bits = std::max<std::uint16_t>(bits, static_cast<std::uint16_t>(access->bits));
                }
                if (access->write)
                    for (std::uint32_t reg : tracked_)
                        if (is_entry_value(access->value, reg)) home[reg] = at.value;
            }
        if (cc_ == CallingConv::SysV64) {
            if (auto loads = entry_loads_.find(rets_[0]); loads != entry_loads_.end())
                for (const llvm::LoadInst *load : loads->second) {
                    std::set<const llvm::Value *> seen;
                    if (reads_low_byte(load, seen)) out.reads_al = true;
                }
        } else if (cc_ == CallingConv::Win64) {
            // r8 and r9 (the third and fourth argument registers) spilled
            // to their own home slots, the third and fourth above the
            // return address.
            const std::uint32_t r8 = tracked_[2], r9 = tracked_[3];
            const std::int64_t r8_home = return_address_bytes(cc_) + 2 * 8, r9_home = r8_home + 8;
            out.spills_home =
                home.contains(r8) && home.at(r8) == r8_home && home.contains(r9) && home.at(r9) == r9_home;
        }
        for (const auto &[reg, loads] : entry_loads_) {
            if (!args_.contains(reg)) continue;
            bool only = !loads.empty();
            for (const llvm::LoadInst *load : loads)
                if (!only_stack_stores(load, reg, 0)) only = false;
            if (only) out.only_stack_stored.insert(reg);
        }
    }

    bool used_beyond_merges(const llvm::Value *v, std::uint32_t reg, std::set<const llvm::Value *> &seen) const {
        if (!seen.insert(v).second) return false;
        for (const llvm::User *user : v->users()) {
            if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(user);
                store && store->getValueOperand() == v && field_of(store->getPointerOperand()) == reg)
                continue;
            if (llvm::isa<llvm::PHINode>(user) || llvm::isa<llvm::SelectInst>(user)) {
                if (used_beyond_merges(user, reg, seen)) return true;
                continue;
            }
            if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(user);
                binary && binary->getOpcode() == llvm::Instruction::And)
                if (const auto *mask = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1));
                    mask && clears_low_byte(*mask))
                    continue;
            if (const auto *inst = llvm::dyn_cast<llvm::Instruction>(user)) {
                auto access = guest_access(*inst);
                if (access && access->write && access->value == v && stack_.offset(access->address).is_const()) continue;
                if (const auto *write = llvm::dyn_cast<llvm::StoreInst>(inst); write && write->getValueOperand() == v &&
                                                                              llvm::isa<llvm::AllocaInst>(write->getPointerOperand()))
                    if (only_stack_stores(v, reg, 0)) continue;
            }
            return true;
        }
        return false;
    }

    // Whether the low byte (al) of the integer result register's entry value
    // is read: not merged away by a partial write (`and` keeping the upper
    // bytes), stored back, or saved to the stack.
    bool reads_low_byte(const llvm::Value *v, std::set<const llvm::Value *> &seen) const {
        if (!seen.insert(v).second) return false;
        for (const llvm::User *user : v->users()) {
            if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(user);
                store && store->getValueOperand() == v && field_of(store->getPointerOperand()) == rets_[0])
                continue;
            if (llvm::isa<llvm::PHINode>(user)) {
                if (reads_low_byte(user, seen)) return true;
                continue;
            }
            if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(user);
                binary && binary->getOpcode() == llvm::Instruction::And)
                if (const auto *mask = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1));
                    mask && clears_low_byte(*mask))
                    continue;
            if (const auto *inst = llvm::dyn_cast<llvm::Instruction>(user)) {
                auto access = guest_access(*inst);
                if (access && access->write && access->value == v && stack_.offset(access->address).is_const()) continue;
            }
            return true;
        }
        return false;
    }

    // The constant a store sets the low byte to (`mov al, N`: or of the
    // upper bytes kept with N), or the whole constant.
    static std::optional<std::uint64_t> stored_constant(const llvm::Value *value) {
        if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(value); c && c->getBitWidth() <= 64) return c->getZExtValue();
        if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(value);
            binary && binary->getOpcode() == llvm::Instruction::Or)
            if (const auto *low = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1)); low && low->getValue().ule(0xff))
                if (const auto *keep = llvm::dyn_cast<llvm::BinaryOperator>(binary->getOperand(0));
                    keep && keep->getOpcode() == llvm::Instruction::And)
                    if (const auto *mask = llvm::dyn_cast<llvm::ConstantInt>(keep->getOperand(1));
                        mask && clears_low_byte(*mask))
                        return low->getZExtValue();
        return std::nullopt;
    }

    // Every use of `v` stores it (or a truncation) to the stack, or back
    // to its own register.
    bool only_stack_stores(const llvm::Value *v, std::uint32_t reg, int depth) const {
        if (depth > kMaxStackStoreDepth) return false;
        for (const llvm::User *user : v->users()) {
            if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(user)) {
                if (store->getValueOperand() != v) return false;
                if (field_of(store->getPointerOperand()) == reg) continue;
                // Wide values go to guest memory through a buffer and the
                // byte-copy runtime call.
                const auto *buffer = llvm::dyn_cast<llvm::AllocaInst>(store->getPointerOperand());
                if (buffer == nullptr) return false;
                for (const llvm::User *buffer_user : buffer->users()) {
                    if (buffer_user == store) continue;
                    const auto *copy = llvm::dyn_cast<llvm::CallInst>(buffer_user);
                    if (copy == nullptr || !is_named(copy->getCalledFunction(), lift::runtime::kWriteBytes) ||
                        !stack_.offset(copy->getArgOperand(1)).is_const())
                        return false;
                }
                continue;
            }
            if (llvm::isa<llvm::TruncInst>(user) || llvm::isa<llvm::PHINode>(user)) {
                if (!only_stack_stores(user, reg, depth + 1)) return false;
                continue;
            }
            const auto *inst = llvm::dyn_cast<llvm::Instruction>(user);
            auto access = inst ? guest_access(*inst) : std::nullopt;
            if (!access || !access->write || access->value != v || !stack_.offset(access->address).is_const())
                return false;
        }
        return true;
    }

    // A merge (phi, select) one of whose inputs is `reg`'s entry value: the
    // paths merged before the store, one of them leaving it unchanged.
    bool may_be_entry(const llvm::Value *v, std::uint32_t reg, std::set<const llvm::Value *> &seen) const {
        if (!seen.insert(v).second || seen.size() > kMaxMergeValues) return false;
        if (is_entry_value(v, reg)) return true;
        if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v))
            return std::ranges::any_of(phi->incoming_values(),
                                       [&](const llvm::Value *in) { return may_be_entry(in, reg, seen); });
        if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(v))
            return may_be_entry(select->getTrueValue(), reg, seen) || may_be_entry(select->getFalseValue(), reg, seen);
        return false;
    }

    // Callees whose result (a result register load after the call) a merge
    // stored to a register may be.
    void may_be_results(const llvm::Value *v, std::set<const llvm::Value *> &seen, std::set<std::string> &out) const {
        if (!seen.insert(v).second || seen.size() > kMaxMergeValues) return;
        if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(v)) {
            if (auto it = result_loads_.find(load); it != result_loads_.end()) out.insert(it->second);
        } else if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
            for (const llvm::Value *in : phi->incoming_values()) may_be_results(in, seen, out);
        } else if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(v)) {
            may_be_results(select->getTrueValue(), seen, out);
            may_be_results(select->getFalseValue(), seen, out);
        }
    }

    // `value` as an argument register's entry value plus a constant.
    std::optional<std::pair<std::uint32_t, std::int64_t>> entry_copy(const llvm::Value *v) const {
        std::int64_t offset = 0;
        if (const auto *add = llvm::dyn_cast<llvm::BinaryOperator>(v); add && add->getOpcode() == llvm::Instruction::Add)
            if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(add->getOperand(1)); c && c->getBitWidth() <= 64) {
                offset = c->getSExtValue();
                v = add->getOperand(0);
            }
        for (std::uint32_t reg : args_)
            if (!vectors_.contains(reg) && is_entry_value(v, reg)) return std::pair{reg, offset};
        return std::nullopt;
    }

    // What a store of `value` to argument register `reg` looks like.
    RegState set_state(std::uint32_t reg, const llvm::Value *value) const {
        RegState s;
        s.kind = RegState::Set;
        if (vectors_.contains(reg)) {
            s.fp = true;
            s.bits = float_bits(value);
            return s;
        }
        s.bits = value_bits(value);
        s.constant = stored_constant(value);
        if (llvm::isa<llvm::ConstantInt>(value)) {
            s.pointer = *s.constant >= kMinPointerConstant && mapped_ && mapped_(*s.constant);
        } else if (stack_.offset(value).is_const()) {
            s.pointer = true;
        }
        if (s.pointer) s.bits = 64;
        return s;
    }

    // A register's value at entry being saved (`push rbx`): a State field
    // load in the entry block before any guest call.
    bool saves_entry_register(const llvm::Value *v) const {
        const auto *load = llvm::dyn_cast<llvm::LoadInst>(v);
        if (load == nullptr || load->getParent() != &fn_.getEntryBlock()) return false;
        std::int64_t offset = 0;
        if (llvm::GetPointerBaseWithConstantOffset(load->getPointerOperand(), offset, data_layout_) != fn_.getArg(0))
            return false;
        for (const llvm::Instruction *inst = load->getPrevNode(); inst != nullptr; inst = inst->getPrevNode())
            if (StackPointerAnalysis::is_guest_call(*inst)) return false;
        return true;
    }

    // Stack arguments written before `call` since the previous guest call in
    // its block, by offset from the stack pointer at the call.
    std::map<std::int64_t, std::uint16_t> stack_arguments(const llvm::CallInst &call) const {
        std::map<std::int64_t, std::uint16_t> out;
        auto at_call = stack_.at_calls().find(&call);
        if (at_call == stack_.at_calls().end() || !at_call->second.is_const()) return out;
        for (const llvm::Instruction *inst = call.getPrevNode(); inst != nullptr; inst = inst->getPrevNode()) {
            if (StackPointerAnalysis::is_guest_call(*inst)) break;
            auto access = guest_access(*inst);
            if (!access || !access->write || saves_entry_register(access->value)) continue;
            SpValue at = stack_.offset(access->address);
            if (!at.is_const()) continue;
            std::int64_t offset = wrapping_add(at.value, wrapping_neg(at_call->second.value));
            if (offset >= 0 && offset < kMaxStackParamBytes)
                out.try_emplace(offset, static_cast<std::uint16_t>(access->bits));
        }
        return out;
    }

    // Stack slots holding a callee-saved register's entry value (`push rbx`,
    // `mov [rsp+8], rbx`): offset from the entry SP → register.
    void find_saved_slots() {
        saved_.clear();
        for (const llvm::BasicBlock &block : fn_)
            for (const llvm::Instruction &inst : block) {
                auto access = guest_access(inst);
                if (!access) access = buffer_access(inst);
                if (!access || !access->write || access->value == nullptr) continue;
                SpValue at = stack_.offset(access->address);
                if (!at.is_const()) continue;
                for (std::uint32_t reg : preserved_) {
                    auto bits = preserved_bits_.find(reg);
                    bool saved = bits == preserved_bits_.end()
                                     ? is_entry_value(access->value, reg)
                                     : access->bits >= bits->second && low_is_entry(access->value, reg, bits->second);
                    if (saved) saved_[at.value] = reg;
                }
            }
    }

    // A byte-buffer guest access (`__taroo_read` / `__taroo_write` of n bytes
    // through a local buffer, as 16-byte vector spills are lifted), with the
    // value written: what was stored to the buffer before the call.
    std::optional<GuestAccess> buffer_access(const llvm::Instruction &inst) const {
        const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
        const llvm::Function *fn = call ? call->getCalledFunction() : nullptr;
        if (fn == nullptr || call->arg_size() < 4) return std::nullopt;
        bool write = is_named(fn, lift::runtime::kWriteBytes);
        bool read = is_named(fn, lift::runtime::kReadBytes);
        const auto *size = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(3));
        if ((!write && !read) || size == nullptr) return std::nullopt;
        GuestAccess a;
        a.write = write;
        a.bits = static_cast<unsigned>(size->getZExtValue() * 8);
        a.address = call->getArgOperand(1);
        if (write) {
            const llvm::Value *buffer = call->getArgOperand(2);
            for (const llvm::Instruction *i = call->getPrevNode(); i != nullptr; i = i->getPrevNode())
                if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(i);
                    store != nullptr && store->getPointerOperand() == buffer) {
                    a.value = store->getValueOperand();
                    break;
                }
        }
        return a;
    }

    // Whether the low `bits` of `v` hold vector register `reg`'s entry value:
    // the entry value, a merge that replaces only higher bits
    // (`(x & HIGH) | zext(lo)`), a truncation or extension of such a value, a
    // reload from the slot the low part was saved to, or a phi / select of
    // those.
    bool low_is_entry(const llvm::Value *v, std::uint32_t reg, unsigned bits, int depth = 0) const {
        if (depth > kMaxLowBitsDepth) return false;
        if (is_entry_value(v, reg) || is_restore(v, reg)) return true;
        const auto *type = llvm::dyn_cast<llvm::IntegerType>(v->getType());
        if (type == nullptr || type->getBitWidth() < bits) return false;
        auto low = [&](const llvm::Value *in) { return low_is_entry(in, reg, bits, depth + 1); };
        if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
            for (const llvm::Value *in : phi->incoming_values())
                if (in != phi && !low(in)) return false;
            return true;
        }
        if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(v))
            return low(select->getTrueValue()) && low(select->getFalseValue());
        if (llvm::isa<llvm::TruncInst>(v) || llvm::isa<llvm::ZExtInst>(v) || llvm::isa<llvm::SExtInst>(v) ||
            llvm::isa<llvm::BitCastInst>(v))
            return low(llvm::cast<llvm::Instruction>(v)->getOperand(0));
        if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
            auto low_zero = [&](const llvm::Value *in) {
                return llvm::computeKnownBits(in, data_layout_).Zero.countr_one() >= bits;
            };
            auto low_ones = [&](const llvm::Value *in) {
                return llvm::computeKnownBits(in, data_layout_).One.countr_one() >= bits;
            };
            const llvm::Value *a = binary->getOperand(0), *b = binary->getOperand(1);
            switch (binary->getOpcode()) {
            case llvm::Instruction::Or:
            case llvm::Instruction::Xor:
                if (low_zero(a)) return low(b);
                if (low_zero(b)) return low(a);
                return false;
            case llvm::Instruction::And:
                if (low_ones(a)) return low(b);
                if (low_ones(b)) return low(a);
                return false;
            default: return false;
            }
        }
        // A reload of the low part through a byte buffer.
        if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(v)) {
            const llvm::Value *buffer = load->getPointerOperand();
            for (const llvm::Instruction *i = load->getPrevNode(); i != nullptr; i = i->getPrevNode()) {
                auto access = buffer_access(*i);
                if (!access || llvm::cast<llvm::CallInst>(i)->getArgOperand(2) != buffer) continue;
                if (access->write || access->bits < bits) return false;
                SpValue at = stack_.offset(access->address);
                auto slot = at.is_const() ? saved_.find(at.value) : saved_.end();
                return slot != saved_.end() && slot->second == reg;
            }
        }
        return false;
    }

    // A reload of `reg` from the slot its entry value was saved to, or a
    // merge (phi / select, as merged return paths leave) of such reloads
    // and the entry value itself.
    bool is_restore(const llvm::Value *v, std::uint32_t reg, int depth = 0) const {
        if (!preserved_.contains(reg) || depth > kMaxValueDepth) return false;
        auto preserved = [&](const llvm::Value *in) {
            return is_entry_value(in, reg) || is_restore(in, reg, depth + 1);
        };
        if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
            for (const llvm::Value *in : phi->incoming_values())
                if (in != phi && !preserved(in)) return false;
            return true;
        }
        if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(v))
            return preserved(select->getTrueValue()) && preserved(select->getFalseValue());
        const auto *inst = llvm::dyn_cast<llvm::Instruction>(v);
        auto access = inst ? guest_access(*inst) : std::nullopt;
        if (!access || access->write) return false;
        SpValue at = stack_.offset(access->address);
        auto slot = at.is_const() ? saved_.find(at.value) : saved_.end();
        return slot != saved_.end() && slot->second == reg;
    }

    // A guest load from the stack (`pop rax` after `push rax` to align the
    // stack): the address is the stack pointer plus a constant.
    bool is_stack_reload(const llvm::Value *v) const {
        const auto *call = llvm::dyn_cast<llvm::CallInst>(v);
        const llvm::Function *callee = call ? call->getCalledFunction() : nullptr;
        if (callee == nullptr || !callee->getName().starts_with("__taroo_read_") || call->arg_size() < 2)
            return false;
        const llvm::Value *address = call->getArgOperand(1);
        for (int depth = 0; depth < kMaxValueDepth; ++depth) {
            if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(address)) {
                std::int64_t offset = 0;
                const llvm::Value *base =
                    llvm::GetPointerBaseWithConstantOffset(load->getPointerOperand(), offset, data_layout_);
                return base == fn_.getArg(0) && static_cast<std::uint64_t>(offset) == layout_.offset_of(sp_);
            }
            const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(address);
            if (binary == nullptr || !llvm::isa<llvm::ConstantInt>(binary->getOperand(1)) ||
                (binary->getOpcode() != llvm::Instruction::Add && binary->getOpcode() != llvm::Instruction::Sub))
                return false;
            address = binary->getOperand(0);
        }
        return false;
    }

    // A call to guest code (see StackPointerAnalysis::is_guest_call), with
    // the callee's name in `callee`: empty for an indirect call.
    static bool is_guest_call(const llvm::CallInst &call, std::string &callee) {
        if (!StackPointerAnalysis::is_guest_call(call)) return false;
        if (is_named(call.getCalledFunction(), lift::runtime::kCallIndirect))
            callee.clear();
        else
            callee = call.getCalledFunction()->getName().str();
        return true;
    }

    std::uint16_t value_bits(const llvm::Value *v, int depth = 0) const {
        if (depth > kMaxValueDepth) return 64;
        if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(v)) {
            std::uint16_t bits = 0;
            for (const llvm::Value *in : phi->incoming_values())
                if (in != phi) bits = std::max(bits, value_bits(in, depth + 1));
            return bits == 0 ? 64 : bits;
        }
        if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(v))
            return std::max(value_bits(select->getTrueValue(), depth + 1),
                            value_bits(select->getFalseValue(), depth + 1));
        if (const auto *zext = llvm::dyn_cast<llvm::ZExtInst>(v))
            return zext->getSrcTy()->getIntegerBitWidth() <= 32 ? 32 : 64;
        if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(v);
            binary && binary->getOpcode() == llvm::Instruction::And)
            if (const auto *mask = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1)))
                return mask->getValue().getActiveBits() <= 32 ? 32 : 64;
        if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(v)) return c->getValue().getActiveBits() <= 32 ? 32 : 64;
        return 64;
    }

    void return_point(const Regs &regs) {
        for (std::uint32_t reg : preserved_)
            if (regs.at(reg).kind != RegState::Clean) {
                facts_.clobbered.insert(reg);
                if (debug_abi())
                    std::fprintf(stderr, "%s: reg %u kind %d at return\n", fn_.getName().str().c_str(), reg,
                                 static_cast<int>(regs.at(reg).kind));
            }
        for (std::uint32_t ret : rets_) {
            const RegState &state = regs.at(ret);
            if (state.kind == RegState::CallResult) {
                facts_.returns_from[ret].insert(state.callee);
                PriorState prior{state.prior, state.prior_callee};
                auto [it, inserted] = facts_.returned_prior[ret].try_emplace(state.callee, prior);
                if (!inserted && it->second != prior) it->second = {RegState::Dirty, {}};
            }
            if (state.kind == RegState::Dirty || state.kind == RegState::Set) facts_.writes_return[ret] = true;
            if (state.kind == RegState::Set) facts_.sets_return[ret] = true;
            if (state.may_hold_entry()) facts_.returns_entry.insert(ret);
            facts_.maybe_returns_from[ret].merge(state.may_results());
        }
    }

    void dataflow() {
        llvm::ReversePostOrderTraversal<const llvm::Function *> order(&fn_);
        // Twice from scratch: the first pass collects the entry loads (and
        // so the slots callee-saved registers are saved to); the second
        // classifies every store with them known, before any state went
        // Dirty on a restore not yet recognised (the lattice only descends).
        for (int pass = 0; pass < 2; ++pass)
            fixpoint(order);
        // A callee-saved register "unchanged since entry" is a greatest
        // fixpoint: in a loop that flushes it around a call and reloads it,
        // the reload holds the entry value only if the store before the call
        // did — which the reload itself feeds (a phi). So, as SCCP does, each
        // other load of such a field starts out assumed to see the entry
        // value and flips (once, for good) when the dataflow reaches it with
        // the register changed; a straight chain of flush / call / reload
        // settles in one round. The save slots stay as proven (a slot is not
        // a save slot because an assumed load was written to it: a callee may
        // write it through a pointer the scanner does not see). Not settled
        // within the bound: the proven result stands.
        const auto proven = entry_loads_;
        for (const llvm::BasicBlock &block : fn_)
            for (const llvm::Instruction &inst : block)
                if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst))
                    if (auto reg = field_of(load->getPointerOperand());
                        reg && preserved_.contains(*reg) &&
                        !(proven.contains(*reg) && proven.at(*reg).contains(load)))
                        assumed_.emplace(load, true);
        if (assumed_.empty()) return;
        freeze_slots_ = true;
        bool settled = fixpoint(order);
        freeze_slots_ = false;
        if (settled) {
            for (const auto &[load, holds] : assumed_)
                if (holds) entry_loads_[*field_of(load->getPointerOperand())].insert(load);
            assumed_.clear();
            return;
        }
        assumed_.clear();
        entry_loads_ = proven;
        fixpoint(order);
    }

    // Whether the dataflow settled within the bound.
    bool fixpoint(llvm::ReversePostOrderTraversal<const llvm::Function *> &order) {
        std::map<const llvm::BasicBlock *, Regs> in;
        Regs start;
        for (std::uint32_t reg : tracked_) start[reg] = {};
        in[&fn_.getEntryBlock()] = start;
        // Loops converge within the bound.
        for (int round = 0; round < kMaxDataflowRounds; ++round) {
            bool changed = false;
            facts_ = {};
            copy_loads_.clear();
            if (!freeze_slots_) find_saved_slots();
            for (const llvm::BasicBlock *block : order) {
                auto found = in.find(block);
                if (found == in.end()) continue;
                Regs cur = found->second;
                for (const llvm::Instruction &inst : *block) {
                    if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
                        changed |= transfer_load(*load, cur);
                    } else if (const auto *set = llvm::dyn_cast<llvm::MemSetInst>(&inst)) {
                        transfer_memset(*set, cur);
                    } else if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
                        transfer_store(*store, cur);
                    } else if (const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
                        std::string callee;
                        if (is_guest_call(*call, callee)) {
                            transfer_guest_call(*call, callee, cur);
                        } else if (is_named(call->getCalledFunction(), lift::runtime::kReturnSite)) {
                            auto *owner = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1));
                            if (owner && owner->getZExtValue() == entry_) return_point(cur);
                        }
                    } else if (const auto *ret = llvm::dyn_cast<llvm::ReturnInst>(&inst)) {
                        // A guest call right before `ret` is a tail call: the
                        // function returns whatever the callee returns.
                        std::string callee;
                        const auto *prev = llvm::dyn_cast_or_null<llvm::CallInst>(ret->getPrevNode());
                        // A named tail call (a real return of whatever the
                        // callee returns). A bare call_indirect before a ret
                        // with no return-site marker is a resolved table's
                        // safety-net dispatch, not a return of this function.
                        if (prev != nullptr && is_guest_call(*prev, callee) && !callee.empty()) return_point(cur);
                    }
                }
                for (const llvm::BasicBlock *succ : llvm::successors(block)) {
                    auto [it, inserted] = in.try_emplace(succ, cur);
                    if (inserted) {
                        changed = true;
                        continue;
                    }
                    for (auto &[reg, state] : it->second) {
                        RegState next = state.meet(cur[reg]);
                        if (!(next == state)) {
                            state = next;
                            changed = true;
                        }
                    }
                }
            }
            if (!changed && round > 0) return true;
        }
        return false;
    }

    // A load of a tracked register: an entry load while the register is
    // Clean, a call's result, or a copy of an argument. Whether the
    // classification changed (an entry load found, an assumed load flipped).
    bool transfer_load(const llvm::LoadInst &load, Regs &cur) {
        bool changed = false;
        auto reg = field_of(load.getPointerOperand());
        if (auto it = assumed_.find(&load); it != assumed_.end()) {
            // An assumed load (see dataflow): flips once.
            if (it->second && cur[*reg].kind != RegState::Clean) {
                it->second = false;
                changed = true;
            }
        } else if (reg && cur[*reg].kind == RegState::Clean) {
            changed |= entry_loads_[*reg].insert(&load).second;
        }
        if (reg && *reg == rets_[0] && cur[*reg].kind == RegState::CallResult)
            result_loads_[&load] = cur[*reg].callee;
        if (reg && cur[*reg].kind == RegState::Set && cur[*reg].copy_of) copy_loads_[&load] = *cur[*reg].copy_of;
        return changed;
    }

    // Merged register writes (`xor r13d, r13d; xor r14d, r14d`): a register
    // the fill covers whole holds the fill value (an argument set before a
    // call), any other is clobbered.
    void transfer_memset(const llvm::MemSetInst &set, Regs &cur) const {
        const auto *length = llvm::dyn_cast<llvm::ConstantInt>(set.getLength());
        if (length == nullptr) return;
        std::int64_t offset = 0;
        llvm::GetPointerBaseWithConstantOffset(set.getDest(), offset, data_layout_);
        const std::uint64_t end = static_cast<std::uint64_t>(offset) + length->getZExtValue();
        const auto *fill = llvm::dyn_cast<llvm::ConstantInt>(set.getValue());
        for (std::uint32_t reg : fields_covered(set.getDest(), length->getZExtValue(), false)) {
            const std::uint64_t bytes = data_layout_.getTypeStoreSize(layout_.field_type(reg));
            if (fill == nullptr || !fill->isZero() || layout_.offset_of(reg) + bytes > end || vectors_.contains(reg)) {
                cur[reg] = RegState::of(RegState::Dirty);
                continue;
            }
            RegState zero = RegState::of(RegState::Set);
            zero.bits = 64;
            zero.constant = 0;
            cur[reg] = zero;
        }
    }

    // A store to a tracked register: unchanged (its entry value written
    // back or restored), or Set to what the value looks like. Return
    // registers also record the result's width and where it may come from.
    void transfer_store(const llvm::StoreInst &store, Regs &cur) {
        const llvm::Value *value = store.getValueOperand();
        // A store wider than its field writes the following ones too.
        for (std::uint32_t reg :
             fields_covered(store.getPointerOperand(), data_layout_.getTypeStoreSize(value->getType()), true))
            cur[reg] = RegState::of(RegState::Dirty);
        auto reg = field_of(store.getPointerOperand());
        if (!reg) return;
        auto vector_bits = preserved_bits_.find(*reg);
        if (vector_bits != preserved_bits_.end() && low_is_entry(value, *reg, vector_bits->second)) {
            cur[*reg] = {}; // the preserved low part unchanged
            return;
        }
        if (is_entry_value(value, *reg) || is_restore(value, *reg) ||
            (*reg == rets_[0] && is_stack_reload(value))) {
            // Unchanged, or the integer return register restored from the
            // stack: no result there.
            cur[*reg] = {};
            return;
        }
        cur[*reg] = set_state(*reg, value);
        std::set<const llvm::Value *> seen;
        cur[*reg].maybe_entry = may_be_entry(value, *reg, seen);
        if (!vectors_.contains(*reg)) cur[*reg].copy_of = entry_copy(value);
        seen.clear();
        may_be_results(value, seen, cur[*reg].maybe_results);
        if (*reg == rets_[0]) sources(value, facts_.returned_args);
        if (std::ranges::contains(rets_, *reg)) {
            std::uint16_t bits = vectors_.contains(*reg) || *reg != rets_[0] ? float_bits(value) : value_bits(value);
            std::uint16_t &widest = facts_.return_bits.try_emplace(*reg, 0).first->second;
            widest = std::max(widest, bits);
        }
    }

    // Whether only return-site markers lie between `call` and its block's
    // `ret`: the function returns right after it.
    static bool is_tail_call(const llvm::CallInst &call) {
        for (const llvm::Instruction *next = call.getNextNode(); next != nullptr; next = next->getNextNode()) {
            if (llvm::isa<llvm::ReturnInst>(next)) return true;
            const auto *marker = llvm::dyn_cast<llvm::CallInst>(next);
            if (marker == nullptr || !is_named(marker->getCalledFunction(), lift::runtime::kReturnSite)) return false;
        }
        return false;
    }

    // A guest call (`callee` empty for an indirect one): records the call
    // site, then clobbers the registers the callee may change and gives the
    // return registers its result.
    void transfer_guest_call(const llvm::CallInst &call, const std::string &callee, Regs &cur) {
        LocalFacts::Call record{callee, {}, {}, stack_arguments(call), std::nullopt, is_tail_call(call)};
        if (auto at = stack_.at_calls().find(&call); at != stack_.at_calls().end() && at->second.is_const())
            record.sp = at->second.value;
        for (const auto &[reg, state] : cur) {
            if (state.kind == RegState::Clean) record.clean.insert(reg);
            if (state.kind == RegState::Set) record.set.emplace(reg, state);
        }
        facts_.calls.push_back(std::move(record));
        const Regs before = cur;
        // A register the callee never writes (a stack probe keeps them all)
        // holds what it held.
        const llvm::Function *target = callee.empty() ? nullptr : call.getCalledFunction();
        auto kept = [&](std::uint32_t reg) {
            return target != nullptr && stack_.preserves(target, layout_.offset_of(reg));
        };
        for (auto &[reg, state] : cur)
            if (!preserved_.contains(reg) && !kept(reg)) state = RegState::of(RegState::Dirty);
        for (std::uint32_t ret : rets_) {
            if (kept(ret)) continue;
            RegState result =
                callee.empty() ? RegState::of(RegState::Dirty) : RegState::of(RegState::CallResult, callee);
            result.prior = before.at(ret).kind;
            if (result.prior == RegState::CallResult) result.prior_callee = before.at(ret).callee;
            cur[ret] = result;
        }
    }

    const llvm::Function &fn_;
    std::uint64_t entry_;
    const lift::StateLayout &layout_;
    const llvm::DataLayout &data_layout_;
    std::vector<std::uint32_t> tracked_;
    std::set<std::uint32_t> args_;
    std::set<std::uint32_t> vectors_;
    std::vector<std::uint32_t> rets_; // integer return register first
    std::uint32_t sp_;
    CallingConv cc_;
    std::function<bool(std::uint64_t)> mapped_; // an image address
    std::set<std::uint32_t> preserved_;            // callee-saved registers followed
    std::map<std::uint32_t, unsigned> preserved_bits_; // vector ones: the low bits preserved
    std::map<std::int64_t, std::uint32_t> saved_;  // see find_saved_slots
    StackPointerAnalysis stack_;
    std::map<std::uint32_t, std::set<const llvm::LoadInst *>> entry_loads_;
    bool freeze_slots_ = false; // keep saved_ (the optimistic phase)
    // The optimistic phase's loads: still assumed to see the entry value.
    std::map<const llvm::LoadInst *, bool> assumed_;
    std::map<const llvm::LoadInst *, std::string> result_loads_; // result register after a call
    // Loads of a register holding a copy of an argument's entry value (plus
    // a constant): `mov rdi, rdx` kept across a call.
    std::map<const llvm::LoadInst *, std::pair<std::uint32_t, std::int64_t>> copy_loads_;
    LocalFacts facts_;
};

// A prototype's parameter list, in `cc`'s order. Win64 is positional: slot i
// is the i-th integer argument register or, when `use_float(i)`, the i-th
// vector one. SysV / AAPCS64 list the integer registers, then the vector
// ones. Registers count up to the last one used (`count_used(regs)` gives
// how many of `regs` that is), or all integer ones when stack parameters
// follow: from the first stack parameter up to `last_stack`, one 8-byte slot
// each, with the width `stack_bits` records (a slot never seen is 64-bit).
template <class CountUsed, class UseFloat, class MakeParam>
std::vector<Param> layout_params(CallingConv cc, const std::vector<std::uint32_t> &args,
                                 const std::vector<std::uint32_t> &fargs, CountUsed count_used, UseFloat use_float,
                                 MakeParam make_param, std::optional<std::int64_t> last_stack,
                                 const std::map<std::int64_t, std::uint16_t> &stack_bits) {
    std::vector<Param> out;
    const bool on_stack = last_stack.has_value();
    if (cc == CallingConv::Win64) {
        // One sequence of slots: slot i is rcx/rdx/r8/r9 or xmm0-3; stack
        // parameters come after all four.
        std::size_t count = on_stack ? args.size() : std::max(count_used(args), count_used(fargs));
        for (std::size_t i = 0; i < count; ++i)
            out.push_back(use_float(i) ? make_param(fargs[i]) : make_param(args[i]));
    } else {
        std::size_t ints = on_stack ? args.size() : count_used(args);
        for (std::size_t i = 0; i < ints; ++i) out.push_back(make_param(args[i]));
        for (std::size_t i = 0, n = count_used(fargs); i < n; ++i) out.push_back(make_param(fargs[i]));
    }
    if (on_stack)
        for (std::int64_t offset = first_stack_param_offset(cc); offset <= *last_stack; offset += 8) {
            Param p = param_of(0, 64);
            if (auto bits = stack_bits.find(offset); bits != stack_bits.end()) p.bits = bits->second <= 32 ? 32 : 64;
            p.stack_offset = offset;
            out.push_back(p);
        }
    return out;
}

} // namespace

std::map<std::uint64_t, Signature> recover_signatures(const discover::Program &program,
                                                      const llvm::Module &module,
                                                      std::map<std::string, Signature> *imports) {
    const image::BinaryImage &image = program.image();
    const arch::RegisterFile &file = arch::RegisterFile::get(image.arch());
    lift::StateLayout layout(const_cast<llvm::LLVMContext &>(module.getContext()), file);
    CallingConv cc = default_calling_convention(image);
    std::vector<std::uint32_t> args = argument_registers(cc, file);
    std::vector<std::uint32_t> fargs = float_argument_registers(cc, file);
    std::uint32_t ret = return_register(cc, file);
    std::uint32_t fret = float_return_register(cc, file);
    std::vector<std::uint32_t> tracked = args;
    tracked.insert(tracked.end(), fargs.begin(), fargs.end());
    std::set<std::uint32_t> vectors(fargs.begin(), fargs.end());

    std::map<std::string, std::uint64_t> by_name;
    std::map<std::uint64_t, LocalFacts> local;
    for (const auto &[entry, info] : program.functions()) {
        const llvm::Function *fn = module.getFunction(lift::function_name(entry));
        if (fn == nullptr || fn->isDeclaration()) continue;
        by_name[lift::function_name(entry)] = entry;
        std::vector<std::uint64_t> frame_fields;
        if (auto fp = file.find(cc == CallingConv::Aapcs64 ? "x29" : "rbp")) frame_fields.push_back(layout.offset_of(*fp));
        local[entry] = Scanner(*fn, entry, layout, tracked, vectors, {ret, fret}, file.stack_pointer(), cc,
                               frame_fields, [&image](std::uint64_t a) { return image.is_mapped(a); },
                               callee_saved_registers(cc, file), scratch_registers(cc, file),
                               vector_callee_saved_registers(cc, file))
                           .run();
    }

    // Variadic: the callee's prologue, or (SysV) callers that set al to a
    // small count at every call.
    std::map<std::string, std::pair<std::size_t, std::size_t>> al_sites; // callee → (sites, sites setting al)
    for (const auto &[entry, facts] : local)
        for (const LocalFacts::Call &call : facts.calls) {
            if (call.callee.empty()) continue;
            auto &[sites, with_al] = al_sites[call.callee];
            ++sites;
            if (auto rax = call.set.find(ret); rax != call.set.end() && rax->second.constant && *rax->second.constant <= 8)
                ++with_al;
        }
    auto variadic_callee = [&](const std::string &name) {
        if (cc == CallingConv::SysV64) {
            auto it = al_sites.find(name);
            return it != al_sites.end() && it->second.first > 0 && it->second.first == it->second.second;
        }
        return false;
    };
    std::map<std::uint64_t, bool> variadic;
    for (auto &[entry, facts] : local) {
        variadic[entry] = facts.reads_al || facts.spills_home || variadic_callee(lift::function_name(entry));
        // A variadic function's register save area is not a parameter.
        if (variadic[entry])
            for (std::uint32_t reg : facts.only_stack_stored) {
                facts.direct_inputs.erase(reg);
                facts.input_bits.erase(reg);
                facts.input_kind.erase(reg);
            }
    }

    // Interprocedural fixpoint: parameters forwarded unchanged to callees,
    // and return values passed through from (tail) callees.
    std::map<std::uint64_t, std::map<std::int64_t, std::uint16_t>> stack_params;
    for (const auto &[entry, facts] : local) stack_params[entry] = facts.stack_params;
    const std::int64_t first_stack = first_stack_param_offset(cc);
    // Variadic callees: the stack arguments their call sites write.
    std::map<std::uint64_t, std::int64_t> variadic_top;
    for (const auto &[caller, facts] : local)
        for (const LocalFacts::Call &call : facts.calls) {
            auto callee = by_name.find(call.callee);
            if (callee == by_name.end() || !variadic[callee->second]) continue;
            for (const auto &[offset, bits] : call.stack_args)
                if (offset >= first_stack) {
                    std::int64_t &top = variadic_top[callee->second];
                    top = std::max(top, offset);
                }
        }
    std::map<std::uint64_t, std::set<std::uint32_t>> params;
    std::map<std::uint64_t, std::map<std::uint32_t, std::uint16_t>> widths;
    std::map<std::uint64_t, std::map<std::uint32_t, ParamKind>> kinds;
    std::map<std::uint64_t, std::map<std::uint32_t, std::vector<FieldAccess>>> pointers;
    std::set<std::uint64_t> returns_pointer;
    // Which return register carries a value: the integer one wins when
    // both are written.
    std::map<std::uint64_t, std::optional<std::uint32_t>> returns;
    auto written = [&](const LocalFacts &facts, std::uint32_t reg) {
        auto it = facts.writes_return.find(reg);
        return it != facts.writes_return.end() && it->second;
    };
    // Return registers a function hands back holding their entry value on
    // every path (never written, or only by callees that leave them alone):
    // no result, and a caller's value survives the call.
    std::map<std::uint64_t, std::set<std::uint32_t>> transparent;
    for (const auto &[entry, facts] : local)
        for (std::uint32_t reg : {ret, fret})
            if (!written(facts, reg)) transparent[entry].insert(reg);
    auto keeps = [&](const std::string &name, std::uint32_t reg) {
        auto callee = by_name.find(name);
        return callee != by_name.end() && transparent[callee->second].contains(reg);
    };
    // A tail call that never returns is no return point.
    auto never_returns = [&](const std::string &name) {
        if (auto callee = by_name.find(name); callee != by_name.end())
            return program.functions().at(callee->second).noreturn;
        return name.starts_with("import.") && discover::is_noreturn_import(name.substr(7));
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (const auto &[entry, facts] : local)
            for (std::uint32_t reg : {ret, fret}) {
                auto from = facts.returned_prior.find(reg);
                if (!transparent[entry].contains(reg) || from == facts.returned_prior.end()) continue;
                for (const auto &[name, prior] : from->second)
                    if (!never_returns(name) && (prior.kind != RegState::Clean || !keeps(name, reg))) {
                        transparent[entry].erase(reg);
                        changed = true;
                        break;
                    }
            }
    }
    // An integer result register (not an argument one) that some return
    // point hands back holding its entry value while others write it: code
    // returning a value writes it on every path, so the function returns
    // nothing there (what the others leave is a leftover). Nor does one that
    // passes on such a function's "result".
    std::set<std::uint64_t> undefined_result;
    if (std::ranges::find(args, ret) == args.end()) {
        for (const auto &[entry, facts] : local)
            if (facts.returns_entry.contains(ret) && !transparent[entry].contains(ret)) undefined_result.insert(entry);
        for (bool changed = true; changed;) {
            changed = false;
            for (const auto &[entry, facts] : local) {
                auto from = facts.maybe_returns_from.find(ret);
                if (undefined_result.contains(entry) || from == facts.maybe_returns_from.end()) continue;
                if (std::ranges::any_of(from->second, [&](const std::string &name) {
                        auto callee = by_name.find(name);
                        return callee != by_name.end() && undefined_result.contains(callee->second);
                    })) {
                    undefined_result.insert(entry);
                    changed = true;
                }
            }
        }
    }
    // A callee that writes a return register itself returns a value there:
    // a caller passing on its result returns that, not whatever the other
    // return register still holds from before the call.
    auto returns_value = [&](const std::string &name) {
        auto callee = by_name.find(name);
        if (callee == by_name.end()) return true; // an import: assumed to
        const LocalFacts &facts = local.at(callee->second);
        // A tail call that never returns (__report_gsfailure) passes on no result.
        return written(facts, ret) || written(facts, fret) ||
               std::ranges::any_of(facts.returns_from, [&](const auto &from) {
                   return !std::ranges::all_of(from.second, never_returns);
               });
    };
    // Written at a return point: directly, or before a call that keeps it
    // and returns nothing itself (__security_check_cookie).
    auto writes = [&](const LocalFacts &facts, std::uint32_t reg) {
        if (written(facts, reg)) return true;
        auto from = facts.returned_prior.find(reg);
        return from != facts.returned_prior.end() && std::ranges::any_of(from->second, [&](const auto &callee) {
                   RegState::Kind kind = callee.second.kind;
                   return (kind == RegState::Set || kind == RegState::Dirty) && keeps(callee.first, reg) &&
                          !never_returns(callee.first) && !returns_value(callee.first);
               });
    };
    for (const auto &[entry, facts] : local) {
        params[entry] = facts.direct_inputs;
        widths[entry] = facts.input_bits;
        kinds[entry] = facts.input_kind;
        pointers[entry] = facts.pointers;
        if (undefined_result.contains(entry))
            continue;
        if (writes(facts, ret))
            returns[entry] = ret;
        // The FP register only clobbered (a callee's leftover) while the
        // integer one holds a call's result: that result decides, below.
        else if (writes(facts, fret) && (facts.sets_return.contains(fret) || !facts.returns_from.contains(ret)))
            returns[entry] = fret;
    }
    // Callers that read a callee's result: it returns one (in the integer
    // register; a pointer when they dereference it), unless it keeps the
    // register (the caller reads its own value).
    for (const auto &[entry, facts] : local) {
        for (const std::string &name : facts.result_used)
            if (auto callee = by_name.find(name);
                callee != by_name.end() && !returns[callee->second] && !keeps(name, ret))
                returns[callee->second] = ret;
        for (const std::string &name : facts.result_pointer)
            if (auto callee = by_name.find(name); callee != by_name.end() && returns[callee->second] == ret)
                returns_pointer.insert(callee->second);
    }
    auto callee_of = [&](const std::string &name) -> std::optional<std::uint64_t> {
        auto it = by_name.find(name);
        if (it == by_name.end()) return std::nullopt;
        return it->second;
    };
    std::map<std::string, Signature> import_sigs;
    {
        // Import prototypes from their call sites: the argument registers
        // set before the call (positional, up to the last one set at any
        // site) and the stack arguments written for it.
        struct Evidence {
            std::size_t sites = 0;
            std::map<std::uint32_t, RegState> regs; // meet over the sites that set them
            std::map<std::uint32_t, std::size_t> reg_sites;   // sites setting each register
            std::map<std::int64_t, std::uint16_t> stack;
            std::map<std::int64_t, std::size_t> stack_sites;
            bool result_used = false;
            bool result_pointer = false;
        };
        std::map<std::string, Evidence> evidence;
        // A frameless tail call (`jmp [__imp_X]`) passes on what its own
        // callers set up, stack arguments included: their call sites are the
        // import's.
        std::map<std::uint64_t, std::string> name_at;
        for (const auto &[name, at] : by_name) name_at.emplace(at, name);
        std::map<std::string, std::vector<const LocalFacts::Call *>> calls_to;
        for (const auto &[entry, facts] : local)
            for (const LocalFacts::Call &call : facts.calls) calls_to[call.callee].push_back(&call);
        auto add_site = [&](Evidence &e, const std::map<std::uint32_t, RegState> &given,
                            const std::map<std::int64_t, std::uint16_t> &stack_args) {
            ++e.sites;
            for (const auto &[reg, state] : given) {
                if (reg == ret) continue;
                auto [it, inserted] = e.regs.try_emplace(reg, state);
                if (!inserted) it->second = it->second.meet(state);
                ++e.reg_sites[reg];
            }
            // Offsets from the SP at the call (after it pushed the return
            // address) are the callee's entry offsets; below the first
            // stack parameter: return address and home space.
            std::int64_t next = first_stack;
            for (const auto &[offset, bits] : stack_args) {
                if (offset < first_stack) continue;
                if (offset != next) break; // contiguous from the first slot
                std::uint16_t &b = e.stack[offset];
                b = std::max(b, bits);
                ++e.stack_sites[offset];
                next += 8;
            }
        };
        for (const auto &[entry, facts] : local) {
            for (const LocalFacts::Call &call : facts.calls) {
                if (!call.callee.starts_with("import.")) continue;
                Evidence &e = evidence[call.callee];
                std::map<std::uint32_t, RegState> given = call.set;
                if (call.tail)
                    for (std::uint32_t reg : call.clean)
                        if (std::ranges::contains(args, reg) || std::ranges::contains(fargs, reg)) {
                            RegState passed = RegState::of(RegState::Set);
                            passed.bits = 64;
                            passed.fp = std::ranges::contains(fargs, reg);
                            given.emplace(reg, passed);
                        }
                const std::vector<const LocalFacts::Call *> *callers = nullptr;
                if (call.tail && call.sp == 0)
                    if (auto name = name_at.find(entry); name != name_at.end())
                        if (auto it = calls_to.find(name->second); it != calls_to.end()) callers = &it->second;
                if (callers == nullptr) {
                    add_site(e, given, call.stack_args);
                    continue;
                }
                for (const LocalFacts::Call *site : *callers) {
                    std::map<std::uint32_t, RegState> passed = given;
                    for (const auto &[reg, state] : site->set)
                        if (call.clean.contains(reg)) passed.insert_or_assign(reg, state);
                    std::map<std::int64_t, std::uint16_t> stack = call.stack_args;
                    stack.insert(site->stack_args.begin(), site->stack_args.end());
                    add_site(e, passed, stack);
                }
            }
            for (const std::string &name : facts.result_used)
                if (name.starts_with("import.")) evidence[name].result_used = true;
            for (const std::string &name : facts.result_pointer)
                if (name.starts_with("import.")) evidence[name].result_pointer = true;
        }
        for (const auto &[name, e] : evidence) {
            Signature sig;
            sig.cc = cc;
            sig.call_sites = e.sites;
            auto param = [&](std::uint32_t reg) {
                Param p = param_of(reg, 64);
                auto it = e.regs.find(reg);
                if (it == e.regs.end()) return p;
                const RegState &s = it->second;
                if (vectors.contains(reg)) {
                    p.kind = ParamKind::Float;
                    p.bits = s.kind == RegState::Set && s.bits == 32 ? 32 : 64;
                } else if (s.kind == RegState::Set) {
                    p.pointer = s.pointer;
                    p.bits = s.pointer || s.bits > 32 ? 64 : 32;
                }
                return p;
            };
            // A slot is an argument when at least half the call sites set
            // it: a register a caller used as a temporary before one call is
            // not.
            auto often = [&](std::size_t count) { return count * 2 >= e.sites; };
            auto last_set = [&](const std::vector<std::uint32_t> &regs) {
                std::size_t count = 0;
                for (std::size_t i = 0; i < regs.size(); ++i)
                    if (auto it = e.reg_sites.find(regs[i]); it != e.reg_sites.end() && often(it->second)) count = i + 1;
                return count;
            };
            std::optional<std::int64_t> last_stack;
            for (const auto &[offset, count] : e.stack_sites)
                if (often(count)) last_stack = std::max(last_stack.value_or(offset), offset);
            auto use_float = [&](std::size_t i) { return e.regs.contains(fargs[i]) && !e.regs.contains(args[i]); };
            sig.params = layout_params(cc, args, fargs, last_set, use_float, param, last_stack, e.stack);
            if (e.result_used) {
                sig.ret = param_of(ret, 64);
                sig.ret->pointer = e.result_pointer;
            }
            sig.variadic = variadic_callee(name);
            import_sigs[name] = std::move(sig);
        }
    }
    for (int round = 0; round < kMaxInterproceduralRounds; ++round) {
        bool changed = false;
        for (const auto &[entry, facts] : local) {
            // Results passed through from a (tail) callee: evidence that
            // the caller returns something (a pointer) holds for the callee.
            if (returns[entry] == ret)
                if (auto from = facts.returns_from.find(ret); from != facts.returns_from.end())
                    for (const std::string &name : from->second)
                        if (auto callee = callee_of(name); callee && !keeps(name, ret)) {
                            if (!returns[*callee]) {
                                returns[*callee] = ret;
                                changed = true;
                            }
                            if (returns_pointer.contains(entry) && returns[*callee] == ret &&
                                returns_pointer.insert(*callee).second)
                                changed = true;
                        }
            // `return a`: a pointer result makes `a` a pointer, and back.
            if (returns[entry] == ret)
                for (std::uint32_t reg : facts.returned_args) {
                    if (!params[entry].contains(reg)) continue;
                    if (returns_pointer.contains(entry) && pointers[entry].try_emplace(reg).second) changed = true;
                    if (pointers[entry].contains(reg) && returns_pointer.insert(entry).second) changed = true;
                }
            for (const LocalFacts::Call &call : facts.calls) {
                // An argument register passed on unchanged to an import that
                // takes it (from its other call sites or its later slots).
                if (auto import = import_sigs.find(call.callee); import != import_sigs.end()) {
                    for (const Param &p : import->second.params) {
                        if (p.stack_offset) {
                            // A stack argument in the caller's own incoming
                            // area (`jmp [__imp_X]`): the caller's parameter too.
                            if (!call.sp || call.stack_args.contains(*p.stack_offset)) continue;
                            const std::int64_t mine = *call.sp + *p.stack_offset;
                            if (mine >= first_stack && stack_params[entry].try_emplace(mine, p.bits).second)
                                changed = true;
                            continue;
                        }
                        if (call.clean.contains(p.reg) && params[entry].insert(p.reg).second) {
                            widths[entry][p.reg] = p.bits;
                            if (vectors.contains(p.reg)) kinds[entry][p.reg] = p.kind;
                            changed = true;
                        }
                    }
                }
                auto callee = by_name.find(call.callee);
                if (callee == by_name.end()) continue;
                // A callee's stack parameter in the caller's own incoming
                // argument area (a forwarding stub, a tail call) that the
                // caller did not write: the caller's stack parameter too.
                if (call.sp)
                    for (const auto &[offset, bits] : stack_params[callee->second]) {
                        std::int64_t mine = wrapping_add(*call.sp, offset);
                        if (mine < first_stack || call.stack_args.contains(offset)) continue;
                        if (stack_params[entry].try_emplace(mine, bits).second) changed = true;
                    }
                for (std::uint32_t reg : params[callee->second])
                    if (call.clean.contains(reg) && params[entry].insert(reg).second) {
                        widths[entry][reg] = widths[callee->second][reg];
                        if (auto kind = kinds[callee->second].find(reg); kind != kinds[callee->second].end())
                            kinds[entry][reg] = kind->second;
                        changed = true;
                    }
                // A pointer moved to another argument register (at an
                // offset into it): the callee's accesses, shifted, are ours.
                for (const auto &[reg, state] : call.set) {
                    if (!state.copy_of) continue;
                    const auto [source, offset] = *state.copy_of;
                    auto fields = pointers[callee->second].find(reg);
                    if (fields == pointers[callee->second].end() || !params[entry].contains(source) ||
                        vectors.contains(source))
                        continue;
                    auto [mine, inserted] = pointers[entry].try_emplace(source);
                    std::vector<FieldAccess> merged = mine->second;
                    for (FieldAccess f : fields->second) {
                        f.offset = wrapping_add(f.offset, offset);
                        merged.push_back(f);
                    }
                    merged = normalize_fields(std::move(merged));
                    if (inserted || merged != mine->second) {
                        mine->second = std::move(merged);
                        changed = true;
                    }
                }
                // A pointer passed on unchanged: the callee's accesses are
                // accesses through it too.
                for (const auto &[reg, fields] : pointers[callee->second]) {
                    if (!call.clean.contains(reg) || !params[entry].contains(reg)) continue;
                    auto [mine, inserted] = pointers[entry].try_emplace(reg);
                    std::vector<FieldAccess> merged = mine->second;
                    merged.insert(merged.end(), fields.begin(), fields.end());
                    merged = normalize_fields(std::move(merged));
                    if (inserted || merged != mine->second) {
                        mine->second = std::move(merged);
                        changed = true;
                    }
                }
            }
            if (!returns[entry] && !undefined_result.contains(entry))
                for (std::uint32_t reg : {ret, fret}) {
                    auto from_set = facts.returns_from.find(reg);
                    if (from_set == facts.returns_from.end()) continue;
                    // Through a callee that keeps the register: what it held
                    // before (another call's result).
                    std::set<std::string> sources = from_set->second;
                    if (auto prior = facts.returned_prior.find(reg); prior != facts.returned_prior.end())
                        for (const auto &[name, before] : prior->second)
                            if (before.kind == RegState::CallResult && keeps(name, reg)) sources.insert(before.callee);
                    for (const std::string &from : sources) {
                        auto callee = by_name.find(from);
                        // Imports are assumed to return an integer.
                        std::optional<std::uint32_t> r;
                        if (callee == by_name.end()) {
                            if (from.starts_with("import.") && reg == ret) r = ret;
                        } else {
                            r = returns[callee->second];
                        }
                        if (r && *r == reg) {
                            returns[entry] = r;
                            changed = true;
                            break;
                        }
                    }
                    if (returns[entry]) break;
                }
        }
        if (!changed) break;
    }

    // Argument registers passed on unchanged to a callee no one can see (an
    // indirect call, a CFG dispatch) — or to a callee that forwards them.
    const std::set<std::uint64_t> dispatch = dispatch_thunks(program);
    std::map<std::uint64_t, std::set<std::uint32_t>> forwarded;
    for (bool changed = true; changed;) {
        changed = false;
        for (const auto &[entry, facts] : local)
            for (const LocalFacts::Call &call : facts.calls) {
                auto callee = by_name.find(call.callee);
                std::set<std::uint32_t> wanted;
                if (call.callee.empty() || (callee != by_name.end() && dispatch.contains(callee->second))) {
                    wanted.insert(args.begin(), args.end());
                    wanted.insert(fargs.begin(), fargs.end());
                } else if (callee != by_name.end()) {
                    wanted = forwarded[callee->second];
                }
                for (std::uint32_t reg : wanted)
                    if (call.clean.contains(reg) && !params[entry].contains(reg) && forwarded[entry].insert(reg).second)
                        changed = true;
            }
    }

    std::map<std::uint64_t, Signature> out;
    for (const auto &[entry, facts] : local) {
        Signature sig;
        sig.cc = cc;
        auto param = [&](std::uint32_t reg) {
            auto width = widths[entry].find(reg);
            Param p = param_of(reg, width == widths[entry].end() ? std::uint16_t{64} : width->second);
            if (vectors.contains(reg)) {
                auto kind = kinds[entry].find(reg);
                p.kind = kind == kinds[entry].end() ? ParamKind::Float : kind->second;
            } else if (auto fields = pointers[entry].find(reg); fields != pointers[entry].end()) {
                p.pointer = true;
                p.bits = 64;
                p.fields = fields->second;
            }
            return p;
        };
        // Positional: every argument register up to the last one used.
        auto last_used = [&](const std::vector<std::uint32_t> &regs) {
            std::size_t count = 0;
            for (std::size_t i = 0; i < regs.size(); ++i)
                if (params[entry].contains(regs[i])) count = i + 1;
            return count;
        };
        // Stack parameters: every slot up to the last one read.
        const std::map<std::int64_t, std::uint16_t> &mine = stack_params[entry];
        sig.params = layout_params(
            cc, args, fargs, last_used, [&](std::size_t i) { return params[entry].contains(fargs[i]); }, param,
            mine.empty() ? std::nullopt : std::optional(mine.rbegin()->first), mine);
        sig.variadic = variadic[entry];
        if (auto it = forwarded.find(entry); it != forwarded.end())
            for (std::uint32_t reg : it->second)
                if (std::ranges::none_of(sig.params, [&](const Param &p) { return !p.stack_offset && p.reg == reg; }))
                    sig.forwarded.push_back(reg);
        if (sig.variadic)
            if (auto top = variadic_top.find(entry); top != variadic_top.end()) sig.variadic_stack_top = top->second;
        sig.clobbered_callee_saved.assign(facts.clobbered.begin(), facts.clobbered.end());
        for (std::uint32_t reg : facts.entry_reads) {
            if (params[entry].contains(reg) || reg == file.stack_pointer()) continue;
            if (std::ranges::contains(callee_saved_registers(cc, file), reg) && !facts.clobbered.contains(reg)) {
                // Its entry value used, not only saved: a custom convention.
                sig.unexpected_entry_reads.push_back(reg);
                continue;
            }
            if (reg == ret && cc == CallingConv::SysV64 && sig.variadic) continue; // al
            if (reg == ret || std::ranges::contains(scratch_registers(cc, file), reg))
                sig.unexpected_entry_reads.push_back(reg);
        }
        if (std::optional<std::uint32_t> reg = returns[entry]) {
            Param p = param_of(*reg, 64);
            if (auto bits = facts.return_bits.find(*reg); bits != facts.return_bits.end() && writes(facts, *reg))
                p.bits = *reg == ret ? std::max<std::uint16_t>(32, bits->second) : bits->second;
            if (*reg == fret) p.kind = ParamKind::Float;
            if (returns_pointer.contains(entry)) {
                p.pointer = true;
                p.bits = 64;
            }
            sig.ret = p;
        }
        for (std::uint32_t reg : transparent[entry])
            if (!sig.ret || sig.ret->reg != reg) sig.preserved_results.push_back(reg);
        out[entry] = sig;
    }

    if (imports != nullptr) *imports = import_sigs;
    return out;
}

Result<llvm::Function *> emit_native_wrapper(llvm::Module &module, std::uint64_t entry,
                                             const Signature &signature, std::string_view name) {
    llvm::Function *target = module.getFunction(lift::function_name(entry));
    if (target == nullptr || target->isDeclaration())
        return make_error(ErrorCode::InvalidArgument,
                          std::format("{} is not defined", lift::function_name(entry)));
    llvm::LLVMContext &ctx = module.getContext();
    Arch arch = signature.cc == CallingConv::Aapcs64 ? Arch::AArch64 : Arch::X86_64;
    const arch::RegisterFile &file = arch::RegisterFile::get(arch);
    lift::StateLayout layout(ctx, file);

    llvm::Type *ptr = llvm::PointerType::getUnqual(ctx);
    std::vector<llvm::Type *> params{ptr, llvm::Type::getInt64Ty(ctx)};
    auto type_of = [&](const Param &p) -> llvm::Type * {
        switch (p.kind) {
        case ParamKind::Float: return p.bits == 32 ? llvm::Type::getFloatTy(ctx) : llvm::Type::getDoubleTy(ctx);
        case ParamKind::Vector: return llvm::FixedVectorType::get(llvm::Type::getInt64Ty(ctx), 2);
        case ParamKind::Int: break;
        }
        return llvm::IntegerType::get(ctx, p.bits);
    };
    for (const Param &p : signature.params) params.push_back(type_of(p));
    llvm::Type *ret = signature.ret ? type_of(*signature.ret) : llvm::Type::getVoidTy(ctx);
    auto *fn = llvm::Function::Create(llvm::FunctionType::get(ret, params, false),
                                      llvm::Function::ExternalLinkage,
                                      std::format("native.{}", name), module);
    fn->getArg(0)->setName("mem");
    fn->getArg(1)->setName("sp");

    llvm::IRBuilder<> b(llvm::BasicBlock::Create(ctx, "entry", fn));
    llvm::Value *state = b.CreateAlloca(layout.type(), nullptr, "state");
    b.CreateMemSet(state, b.getInt8(0), layout.size(), llvm::MaybeAlign(16));
    b.CreateStore(fn->getArg(1), layout.pointer(b, state, file.stack_pointer()));
    // Integers zero-extended into their register; FP values in the low lane
    // of theirs (the rest stays zero).
    for (std::size_t i = 0; i < signature.params.size(); ++i) {
        const Param &p = signature.params[i];
        llvm::Value *arg = fn->getArg(static_cast<unsigned>(i + 2));
        if (p.kind == ParamKind::Int) arg = b.CreateZExt(arg, b.getInt64Ty());
        if (p.stack_offset) {
            // At the callee's entry SP plus the offset, in guest memory.
            if (!arg->getType()->isIntegerTy()) arg = b.CreateBitCast(arg, b.getIntNTy(arg->getType()->getPrimitiveSizeInBits()));
            arg = b.CreateZExtOrTrunc(arg, b.getInt64Ty());
            b.CreateCall(lift::runtime::write(module, 64),
                         {fn->getArg(0), b.CreateAdd(fn->getArg(1), b.getInt64(static_cast<std::uint64_t>(*p.stack_offset))), arg});
            continue;
        }
        b.CreateStore(arg, layout.pointer(b, state, p.reg));
    }
    b.CreateCall(target, {state, fn->getArg(0)});
    if (!signature.ret) {
        b.CreateRetVoid();
    } else {
        if (signature.ret->kind != ParamKind::Int) {
            b.CreateRet(b.CreateLoad(ret, layout.pointer(b, state, signature.ret->reg)));
        } else {
            llvm::Value *value = b.CreateLoad(b.getInt64Ty(), layout.pointer(b, state, signature.ret->reg));
            b.CreateRet(b.CreateTrunc(value, ret));
        }
    }
    return fn;
}

} // namespace taroo::analysis
