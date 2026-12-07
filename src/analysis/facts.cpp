// Program facts for reporting (see facts.hpp): strings in the data
// segments, cross-references from the discovery CFG (calls, jumps, jump
// tables) and from the lifted IR (memory reads / writes, address
// constants), stack-pointer deltas, frame sizes and stack slots from
// StackPointerAnalysis, signatures from recover_signatures with the
// calling-convention deviations they show, and the runtime helpers
// (__chkstk, CFG dispatch, delay-load thunks) recognized by their code.

#include "taroo/analysis/facts.hpp"

#include "taroo/analysis/program_module.hpp"
#include "taroo/analysis/stack_pointer.hpp"
#include "taroo/lift/function.hpp"
#include "taroo/lift/runtime.hpp"
#include "taroo/lift/translator.hpp"

#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>

#include <algorithm>
#include <format>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace taroo::analysis {

std::string_view to_string(XrefKind kind) noexcept {
    switch (kind) {
    case XrefKind::Call: return "call";
    case XrefKind::Jump: return "jump";
    case XrefKind::Read: return "read";
    case XrefKind::Write: return "write";
    case XrefKind::Address: return "address";
    }
    return "?";
}

std::set<std::uint64_t> ProgramFacts::callers(std::uint64_t entry) const {
    std::set<std::uint64_t> out;
    for (const auto &[caller, f] : functions)
        for (const Xref &x : f.xrefs)
            if (x.to == entry && (x.kind == XrefKind::Call || x.kind == XrefKind::Jump)) {
                out.insert(caller);
                break;
            }
    return out;
}

// ─── strings ────────────────────────────────────────────────────────────────

std::vector<StringInfo> find_strings(const image::BinaryImage &image, std::size_t min_length) {
    std::vector<StringInfo> out;
    auto printable = [](std::uint32_t c) { return (c >= 0x20 && c < 0x7f) || c == '\t' || c == '\n' || c == '\r'; };
    for (const image::Segment &segment : image.segments()) {
        if (image::has(segment.perms, image::Perm::Execute) || segment.data.empty()) continue;
        std::span<const std::uint8_t> data = segment.data;
        // ASCII
        for (std::size_t i = 0; i < data.size();) {
            std::size_t j = i;
            while (j < data.size() && printable(data[j])) ++j;
            if (j - i >= min_length && (j == data.size() || data[j] == 0))
                out.push_back({segment.address + i, std::string(data.begin() + i, data.begin() + j), false});
            i = j + 1;
        }
        // UTF-16LE (ASCII range only)
        for (std::size_t i = 0; i + 1 < data.size();) {
            std::size_t j = i;
            while (j + 1 < data.size() && data[j + 1] == 0 && printable(data[j])) j += 2;
            std::size_t chars = (j - i) / 2;
            if (chars >= min_length && (j + 1 >= data.size() || (data[j] == 0 && data[j + 1] == 0))) {
                std::string text;
                for (std::size_t k = i; k < j; k += 2) text += static_cast<char>(data[k]);
                out.push_back({segment.address + i, std::move(text), true});
                i = j + 2; // past the terminator
            } else {
                // No string here: retry from the next byte, so strings at
                // either parity are found. (No start inside a run of wide
                // characters can match: their high bytes are 0, not printable.)
                i = j + 1;
            }
        }
    }
    std::ranges::sort(out, {}, &StringInfo::address);
    return out;
}

// ─── IR facts ───────────────────────────────────────────────────────────────

namespace {

bool is_runtime(const llvm::CallInst &call, std::string_view name) {
    const llvm::Function *fn = call.getCalledFunction();
    return fn != nullptr && fn->getName() == llvm::StringRef(name.data(), name.size());
}

// A guest memory access runtime call: its width in bits (0 for a byte copy
// of unknown length), and in `write` whether it writes.
std::optional<unsigned> access_bits(const llvm::CallInst &call, bool *write) {
    const llvm::Function *fn = call.getCalledFunction();
    if (fn == nullptr) return std::nullopt;
    for (unsigned n : {8u, 16u, 32u, 64u}) {
        if (fn->getName() == lift::runtime::read_name(n)) return *write = false, n;
        if (fn->getName() == lift::runtime::write_name(n)) return *write = true, n;
    }
    if (is_runtime(call, lift::runtime::kReadBytes) || is_runtime(call, lift::runtime::kWriteBytes)) {
        *write = is_runtime(call, lift::runtime::kWriteBytes);
        if (auto *size = llvm::dyn_cast<llvm::ConstantInt>(call.getArgOperand(3)))
            return static_cast<unsigned>(size->getZExtValue() * 8);
        return 0u;
    }
    return std::nullopt;
}

// One lifted function's IR facts: its stack-pointer delta, frame depth and
// stack slots, memory xrefs at constant addresses, import calls, and
// constants that are image addresses.
class FunctionScan {
public:
    FunctionScan(const llvm::Function &fn, std::uint64_t entry, std::uint64_t sp_field,
                 std::uint64_t pc_field, const image::BinaryImage &image,
                 std::int64_t callee_return_adjust, std::vector<std::uint64_t> frame_fields)
        : fn_(fn), sp_(fn, entry, sp_field, callee_return_adjust, std::move(frame_fields)), pc_field_(pc_field),
          image_(image) {}

    void run(FunctionFacts &facts) {
        // The stack pointer at every guest return of this function.
        if (SpValue at_return = sp_.at_returns(); at_return.is_const()) facts.sp_delta = at_return.value;

        for (const llvm::BasicBlock &block : fn_) {
            for (const llvm::Instruction &inst : block) {
                if (const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
                    scan_call(*call, facts);
                    continue;
                }
                if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
                    if (sp_.is_sp_field(store->getPointerOperand())) {
                        frame(sp_.offset(store->getValueOperand()), facts);
                        continue;
                    }
                    if (sp_.is_state_field(store->getPointerOperand(), pc_field_)) continue;
                }
                if (llvm::isa<llvm::SwitchInst>(inst) || llvm::isa<llvm::ICmpInst>(inst)) continue;
                for (const llvm::Value *op : inst.operands()) address_reference(op, inst, facts);
            }
        }
    }

private:
    static void frame(const SpValue &sp, FunctionFacts &facts) {
        if (sp.is_const()) facts.frame_bytes = std::max<std::int64_t>(facts.frame_bytes, wrapping_neg(sp.value));
    }

    void scan_call(const llvm::CallInst &call, FunctionFacts &facts) {
        std::uint64_t pc = lift::guest_pc(call).value_or(0);
        bool write = false;
        if (auto bits = access_bits(call, &write)) {
            const llvm::Value *address = call.getArgOperand(1);
            if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(address)) {
                facts.xrefs.push_back({pc, c->getZExtValue(), write ? XrefKind::Write : XrefKind::Read,
                                       static_cast<std::uint16_t>(*bits), {}});
            } else if (SpValue sp = sp_.offset(address); sp.is_const()) {
                frame(sp, facts);
                auto &slot = facts.stack_slots[sp.value];
                slot.bits = std::max<std::uint16_t>(slot.bits, static_cast<std::uint16_t>(*bits));
                (write ? slot.writes : slot.reads)++;
            }
            // A value written to memory can itself be an address reference.
            if (write && call.arg_size() > 2) address_reference(call.getArgOperand(2), call, facts);
            return;
        }
        const llvm::Function *callee = call.getCalledFunction();
        if (callee == nullptr) return;
        llvm::StringRef name = callee->getName();
        if (name.starts_with("import.")) {
            facts.imports.insert(name.str());
            facts.xrefs.push_back({pc, 0, XrefKind::Call, 0, name.str()});
        }
    }

    void address_reference(const llvm::Value *op, const llvm::Instruction &inst, FunctionFacts &facts) {
        const auto *c = llvm::dyn_cast<llvm::ConstantInt>(op);
        if (c == nullptr || c->getBitWidth() < 32 || c->getBitWidth() > 64) return;
        std::uint64_t value = c->getZExtValue();
        if (!image_.is_mapped(value) || value == image_.image_base()) return;
        facts.xrefs.push_back({lift::guest_pc(inst).value_or(0), value, XrefKind::Address, 0, {}});
    }

    const llvm::Function &fn_;
    StackPointerAnalysis sp_;
    std::uint64_t pc_field_;
    const image::BinaryImage &image_;
};

// The address of a block's last guest instruction (its terminator's site).
std::uint64_t last_instruction(const sem::Block &block) {
    std::uint64_t address = block.start_address();
    for (sem::FragmentRef fragment : block.fragments()) address = fragment.address().value_or(address);
    return address;
}

// The guest instructions of a function, in address order.
std::vector<std::string> instructions_of(const discover::FunctionInfo &info) {
    std::map<std::uint64_t, std::string> out;
    if (info.cfg)
        for (sem::Block block : info.cfg->blocks())
            for (sem::FragmentRef fragment : block.fragments())
                if (auto address = fragment.address()) out.emplace(*address, std::string(fragment.disassembly()));
    std::vector<std::string> list;
    for (auto &[address, text] : out) list.push_back(std::move(text));
    return list;
}

// Runtime helpers (FunctionFacts::Helper): their custom convention is their
// meaning, not a deviation. A stack probe reads rax (the frame size) and the
// TEB stack limit (gs:[10h]), calls nothing and preserves every register; a
// CFG dispatch thunk is `jmp rax`, or a single jump through a slot that holds
// one; a delay-load tail-merge thunk takes the import slot in rax, calls the
// resolver and ends in `jmp rax`.
void recognize_helpers(const discover::Program &program, ProgramFacts &out) {
    const arch::RegisterFile &file = arch::RegisterFile::get(program.image().arch());
    if (program.image().arch() != Arch::X86_64) return;
    auto reads_rax = [&](const Signature &sig) {
        return std::ranges::any_of(sig.unexpected_entry_reads, [&](std::uint32_t r) { return file.at(r).name == "rax"; });
    };
    const std::set<std::uint64_t> dispatch = dispatch_thunks(program);
    for (auto &[entry, f] : out.functions) {
        const discover::FunctionInfo *info = program.function(entry);
        if (info == nullptr || !f.signature) continue;
        std::vector<std::string> code = instructions_of(*info);
        const Signature &sig = *f.signature;
        if (dispatch.contains(entry)) {
            f.helper = FunctionFacts::Helper::DispatchThunk;
        } else if (reads_rax(sig) && sig.unexpected_entry_reads.size() == 1 && sig.clobbered_callee_saved.empty() &&
                   f.callees.empty() && f.imports.empty() &&
                   std::ranges::any_of(code, [](const std::string &i) { return i.find("gs:[10h]") != std::string::npos; })) {
            f.helper = FunctionFacts::Helper::StackProbe;
        } else if (reads_rax(sig) && !code.empty() && code.back() == "jmp rax" && !f.callees.empty()) {
            f.helper = FunctionFacts::Helper::DelayLoadThunk;
        }
    }
    for (auto &[entry, f] : out.functions)
        if (f.helper != FunctionFacts::Helper::None) {
            f.abi_deviations.clear();
            f.abi_conforming = false; // not a function of the program: lowered by its meaning
        }
}

// The facts the discovery CFG gives: block and instruction counts, and the
// call / jump xrefs. A call transfers only through targets[0] (its callee,
// which may be indirect); targets[1] is its continuation, not an xref. A
// jump, branch or switch transfers to every target.
void add_cfg_facts(const discover::FunctionInfo &info, const image::BinaryImage &image, FunctionFacts &facts) {
    for (sem::Block block : info.cfg->blocks()) {
        ++facts.blocks;
        for ([[maybe_unused]] sem::FragmentRef fragment : block.fragments()) ++facts.instructions;
        sem::Terminator term = block.terminator();
        std::uint64_t site = last_instruction(block);
        const bool is_call = term.kind() == archsem::TerminatorKind::Call;
        std::size_t index = 0;
        for (archsem::CfgTarget target : term.targets()) {
            if (is_call && index++ > 0) break;
            if (target.kind() != archsem::TargetKind::Direct) continue;
            std::string name;
            if (const image::Import *import = image.import_at_stub(*target.address()))
                name = import_function_name(import->name);
            facts.xrefs.push_back({site, *target.address(), is_call ? XrefKind::Call : XrefKind::Jump, 0, name});
            if (!name.empty()) facts.imports.insert(name);
        }
    }
    for (const auto &[site, targets] : info.jump_tables)
        for (std::uint64_t t : targets) facts.xrefs.push_back({site, t, XrefKind::Jump, 0, {}});
    for (const auto &[site, targets] : info.pointer_tail_calls)
        for (std::uint64_t t : targets) facts.xrefs.push_back({site, t, XrefKind::Jump, 0, {}});
}

// A function's signature and how it deviates from the calling convention:
// the stack delta (a returning function pops exactly the return address),
// callee-saved registers clobbered, registers read at entry unexpectedly.
void add_signature_facts(const Signature &sig, const arch::RegisterFile &file, FunctionFacts &f) {
    f.signature = sig;
    f.prototype = format_signature(sig, f.name, file);
    const std::int64_t abi_delta = return_address_bytes(sig.cc);
    if (!f.noreturn && f.sp_delta != abi_delta)
        f.abi_deviations.push_back(f.sp_delta ? std::format("sp delta {}", *f.sp_delta) : "sp delta unknown");
    for (std::uint32_t reg : sig.clobbered_callee_saved) {
        // A Win64 vector register preserves only its low 128 bits: xmmN.
        std::string name = file.at(reg).name;
        if (name.starts_with("zmm")) name = "xmm" + name.substr(3);
        f.abi_deviations.push_back(std::format("clobbers {}", name));
    }
    for (std::uint32_t reg : sig.unexpected_entry_reads)
        f.abi_deviations.push_back(std::format("reads {} at entry", file.at(reg).name));
    f.abi_conforming = f.abi_deviations.empty();
}

} // namespace

std::string_view helper_name(FunctionFacts::Helper helper) noexcept {
    switch (helper) {
    case FunctionFacts::Helper::StackProbe: return "stack probe";
    case FunctionFacts::Helper::DispatchThunk: return "CFG dispatch";
    case FunctionFacts::Helper::DelayLoadThunk: return "delay-load thunk";
    case FunctionFacts::Helper::None: break;
    }
    return "";
}

ProgramFacts analyze(const discover::Program &program, const llvm::Module &module) {
    const image::BinaryImage &image = program.image();
    const arch::RegisterFile &file = arch::RegisterFile::get(image.arch());
    lift::StateLayout layout(const_cast<llvm::LLVMContext &>(module.getContext()), file);
    const CallingConv cc = default_calling_convention(image);
    // Frame pointers, so frame-pointer-relative slots resolve too.
    std::vector<std::uint64_t> frame_fields;
    if (auto fp = file.find(image.arch() == Arch::AArch64 ? "x29" : "rbp"))
        frame_fields.push_back(layout.offset_of(*fp));
    ProgramFacts out;
    out.strings = find_strings(image);

    for (const auto &[entry, info] : program.functions()) {
        if (!info.ok() || image.import_at_stub(entry)) continue;
        FunctionFacts &facts = out.functions[entry];
        facts.entry = entry;
        facts.name = image.name_for(entry).value_or(lift::function_name(entry));
        facts.noreturn = info.noreturn;
        facts.callees = info.callees;
        add_cfg_facts(info, image, facts);
        if (const llvm::Function *fn = module.getFunction(lift::function_name(entry));
            fn != nullptr && !fn->isDeclaration()) {
            FunctionScan scan(*fn, entry, layout.offset_of(file.stack_pointer()),
                              layout.offset_of(file.program_counter()), image, return_address_bytes(cc), frame_fields);
            scan.run(facts);
        }
        std::ranges::sort(facts.xrefs);
        facts.xrefs.erase(std::unique(facts.xrefs.begin(), facts.xrefs.end()), facts.xrefs.end());
        for (const Xref &x : facts.xrefs)
            if (x.to != 0) out.xrefs_to.emplace(x.to, x);
    }
    // Native signatures (interprocedural).
    for (const auto &[entry, sig] : recover_signatures(program, module, &out.import_signatures))
        if (auto it = out.functions.find(entry); it != out.functions.end()) add_signature_facts(sig, file, it->second);
    recognize_helpers(program, out);
    for (const auto &[name, sig] : out.import_signatures) {
        std::string_view plain = name;
        if (plain.starts_with("import.")) plain.remove_prefix(7);
        out.import_prototypes[name] = format_signature(sig, plain, file);
    }
    return out;
}

} // namespace taroo::analysis
