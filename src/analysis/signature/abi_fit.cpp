// Calling-convention ABI accessors, dispatch-thunk detection, signature
// formatting, parameter layout, final signature assembly, the recover_signatures
// driver, and native-wrapper emission.

#include "signature_internal.hpp"

#include "taroo/arch/abi.hpp"
#include "taroo/lift/function.hpp"
#include "taroo/lift/runtime.hpp"
#include "taroo/lift/state.hpp"

#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>

#include <format>

namespace taroo::analysis {

CallingConv default_calling_convention(const image::BinaryImage &image) noexcept {
    if (image.arch() == Arch::AArch64) return CallingConv::Aapcs64;
    return image.format() == image::Format::PE ? CallingConv::Win64 : CallingConv::SysV64;
}

std::vector<std::uint32_t> argument_registers(CallingConv cc, const arch::RegisterFile &) {
    return arch::Abi::get(cc).int_args;
}

std::uint32_t return_register(CallingConv cc, const arch::RegisterFile &) {
    return arch::Abi::get(cc).int_return;
}

std::vector<std::uint32_t> float_argument_registers(CallingConv cc, const arch::RegisterFile &) {
    return arch::Abi::get(cc).float_args;
}

std::vector<std::uint32_t> callee_saved_registers(CallingConv cc, const arch::RegisterFile &) {
    return arch::Abi::get(cc).callee_saved_gprs;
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
                                                                              const arch::RegisterFile &) {
    std::vector<std::pair<std::uint32_t, unsigned>> out;
    for (const arch::PreservedVector &v : arch::Abi::get(cc).callee_saved_vectors)
        out.emplace_back(v.reg, v.bits);
    return out;
}

std::vector<std::uint32_t> scratch_registers(CallingConv cc, const arch::RegisterFile &) {
    return arch::Abi::get(cc).scratch_gprs;
}

std::uint32_t float_return_register(CallingConv cc, const arch::RegisterFile &) {
    return arch::Abi::get(cc).float_return;
}

namespace {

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

namespace detail {

std::vector<Param> layout_params(CallingConv cc, const std::vector<std::uint32_t> &args,
                                 const std::vector<std::uint32_t> &fargs,
                                 const std::function<std::size_t(const std::vector<std::uint32_t> &)> &count_used,
                                 const std::function<bool(std::size_t)> &use_float,
                                 const std::function<Param(std::uint32_t)> &make_param,
                                 std::optional<std::int64_t> last_stack,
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

std::map<std::uint64_t, Signature> fit_signatures(const discover::Program &program,
                                                  const InterproceduralState &state) {
    const arch::RegisterFile &file = arch::RegisterFile::get(program.image().arch());
    const CallingConv cc = state.cc;
    const std::vector<std::uint32_t> &args = state.args;
    const std::vector<std::uint32_t> &fargs = state.fargs;
    const std::set<std::uint32_t> &vectors = state.vectors;
    const std::uint32_t ret = state.ret;
    const std::uint32_t fret = state.fret;

    const std::set<std::uint32_t> empty_regs;
    const std::map<std::uint32_t, std::uint16_t> empty_widths;
    const std::map<std::uint32_t, ParamKind> empty_kinds;
    const std::map<std::uint32_t, std::vector<FieldAccess>> empty_pointers;
    const std::map<std::int64_t, std::uint16_t> empty_stack;

    auto lookup = [](const auto &map, std::uint64_t entry, const auto &empty) -> const auto & {
        auto it = map.find(entry);
        return it == map.end() ? empty : it->second;
    };

    std::map<std::uint64_t, Signature> out;
    for (const auto &[entry, facts] : state.local) {
        const auto &fn_params = lookup(state.params, entry, empty_regs);
        const auto &fn_widths = lookup(state.widths, entry, empty_widths);
        const auto &fn_kinds = lookup(state.kinds, entry, empty_kinds);
        const auto &fn_pointers = lookup(state.pointers, entry, empty_pointers);
        const auto &mine = lookup(state.stack_params, entry, empty_stack);
        const auto &fn_transparent = lookup(state.transparent, entry, empty_regs);

        Signature sig;
        sig.cc = cc;
        auto param = [&](std::uint32_t reg) {
            auto width = fn_widths.find(reg);
            Param p = param_of(reg, width == fn_widths.end() ? std::uint16_t{64} : width->second);
            if (vectors.contains(reg)) {
                auto kind = fn_kinds.find(reg);
                p.kind = kind == fn_kinds.end() ? ParamKind::Float : kind->second;
            } else if (auto fields = fn_pointers.find(reg); fields != fn_pointers.end()) {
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
                if (fn_params.contains(regs[i])) count = i + 1;
            return count;
        };
        // Stack parameters: every slot up to the last one read.
        sig.params = layout_params(
            cc, args, fargs, last_used, [&](std::size_t i) { return fn_params.contains(fargs[i]); }, param,
            mine.empty() ? std::nullopt : std::optional(mine.rbegin()->first), mine);
        if (auto v = state.variadic.find(entry); v != state.variadic.end()) sig.variadic = v->second;
        if (auto it = state.forwarded.find(entry); it != state.forwarded.end())
            for (std::uint32_t reg : it->second)
                if (std::ranges::none_of(sig.params, [&](const Param &p) { return !p.stack_offset && p.reg == reg; }))
                    sig.forwarded.push_back(reg);
        if (sig.variadic)
            if (auto top = state.variadic_top.find(entry); top != state.variadic_top.end())
                sig.variadic_stack_top = top->second;
        sig.clobbered_callee_saved.assign(facts.clobbered.begin(), facts.clobbered.end());
        for (std::uint32_t reg : facts.entry_reads) {
            if (fn_params.contains(reg) || reg == file.stack_pointer()) continue;
            if (std::ranges::contains(callee_saved_registers(cc, file), reg) && !facts.clobbered.contains(reg)) {
                // Its entry value used, not only saved: a custom convention.
                sig.unexpected_entry_reads.push_back(reg);
                continue;
            }
            if (reg == ret && cc == CallingConv::SysV64 && sig.variadic) continue; // al
            if (reg == ret || std::ranges::contains(scratch_registers(cc, file), reg))
                sig.unexpected_entry_reads.push_back(reg);
        }
        if (auto rit = state.returns.find(entry); rit != state.returns.end() && rit->second) {
            const std::uint32_t reg = *rit->second;
            Param p = param_of(reg, 64);
            if (auto bits = state.return_widths.find(entry); bits != state.return_widths.end() && bits->second != 0)
                p.bits = reg == ret ? std::max<std::uint16_t>(32, bits->second) : bits->second;
            if (reg == fret) p.kind = ParamKind::Float;
            if (state.returns_pointer.contains(entry)) {
                p.pointer = true;
                p.bits = 64;
            }
            sig.ret = p;
        }
        for (std::uint32_t reg : fn_transparent)
            if (!sig.ret || sig.ret->reg != reg) sig.preserved_results.push_back(reg);
        out[entry] = sig;
    }
    return out;
}

} // namespace detail

std::map<std::uint64_t, Signature> recover_signatures(const discover::Program &program,
                                                      const llvm::Module &module,
                                                      std::map<std::string, Signature> *imports) {
    detail::InterproceduralState state = detail::scan_local_facts(program, module);
    detail::solve_interprocedural(program, state);
    std::map<std::uint64_t, Signature> out = detail::fit_signatures(program, state);
    if (imports != nullptr) *imports = std::move(state.import_sigs);
    return out;
}

Result<llvm::Function *> emit_native_wrapper(llvm::Module &module, std::uint64_t entry,
                                             const Signature &signature, std::string_view name) {
    llvm::Function *target = module.getFunction(lift::function_name(entry));
    if (target == nullptr || target->isDeclaration())
        return make_error(ErrorCode::InvalidArgument,
                          std::format("{} is not defined", lift::function_name(entry)));
    llvm::LLVMContext &ctx = module.getContext();
    Arch arch = arch::arch_of(signature.cc);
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
    layout.store_user_environment(b, state);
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
