// Whole-program lifting, the first step after discovery. Every discovered
// function is translated into one module as a state-passing function
// `ptr sub_<entry>(ptr State, ptr mem)`. Import stubs and import slots become
// `import.<name>` declarations, and unresolved indirect transfers call
// `__taroo_call_indirect`, which emit_dispatcher defines as a switch over the
// lifted entries. After optimization, resolve_indirect_calls turns calls
// through constant import slots and relocated code pointers into direct
// calls. The result feeds analyze() (facts.cpp) and lift_clean (clean.cpp).

#include "taroo/analysis/program_module.hpp"

#include "taroo/analysis/signature.hpp"
#include "taroo/analysis/stack_promotion.hpp"
#include "taroo/arch/abi.hpp"
#include "taroo/lift/function.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/lift/optimize.hpp"
#include "taroo/lift/runtime.hpp"
#include "taroo/lift/state.hpp"

#include <llvm/IR/Constants.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <format>
#include <map>
#include <optional>

namespace taroo::analysis {

std::string import_function_name(std::string_view import_name) {
    return std::format("{}{}", kImportPrefix, import_name);
}

std::optional<std::string_view> parse_import_name(std::string_view name) noexcept {
    if (!name.starts_with(kImportPrefix)) return std::nullopt;
    return name.substr(kImportPrefix.size());
}

namespace {

llvm::Function *declare_lifted(llvm::Module &module, const std::string &name) {
    if (llvm::Function *existing = module.getFunction(name)) return existing;
    llvm::Type *ptr = llvm::PointerType::getUnqual(module.getContext());
    auto *fn = llvm::Function::Create(llvm::FunctionType::get(ptr, {ptr, ptr}, false),
                                      llvm::Function::ExternalLinkage, name, module);
    fn->addParamAttr(0, llvm::Attribute::NoAlias);
    return fn;
}

std::string import_label(const image::Import &import) {
    if (!import.name.empty()) return import.name;
    return std::format("{}#{}", import.module, import.ordinal.value_or(0));
}

// The translator's options for one discovered function. The result points
// into `info` and into `import_tail_calls` (filled here: tail-call site →
// `import.<name>`), and its callbacks capture `program`; all three must
// outlive the translate_function call that uses it.
lift::FunctionOptions function_options(const discover::Program &program, const discover::FunctionInfo &info,
                                       const ProgramLiftOptions &options,
                                       std::map<std::uint64_t, std::string> &import_tail_calls) {
    const image::BinaryImage &image = program.image();
    lift::FunctionOptions fn_options;
    fn_options.abi_flags_dead = options.abi_flags_dead;
    fn_options.jump_targets = &info.jump_tables;
    fn_options.tail_call_targets = &info.pointer_tail_calls;
    for (const auto &[site, slot] : info.import_tail_calls)
        if (const image::Import *import = image.import_at_slot(slot))
            import_tail_calls[site] = import_function_name(import_label(*import));
    fn_options.import_tail_calls = &import_tail_calls;
    // Direct calls to import stubs (PLT, __stubs) name the import.
    fn_options.callee_name = [&image](std::uint64_t address) {
        if (const image::Import *import = image.import_at_stub(address))
            return import_function_name(import_label(*import));
        return lift::function_name(address);
    };
    fn_options.mark_returns = options.analysis_markers;
    fn_options.dispatch_indirect_jumps = options.dispatcher;
    fn_options.block_budget = options.block_budget;
    for (const discover::ExceptionHandler &h : info.handlers)
        if (h.in_function()) fn_options.exception_edges.push_back({h.try_begin, h.try_end, h.target});
    fn_options.is_noreturn = [&program, &image](std::uint64_t address) {
        if (const image::Import *import = image.import_at_stub(address))
            return discover::is_noreturn_import(import->name);
        const discover::FunctionInfo *callee = program.function(address);
        return callee != nullptr && callee->noreturn;
    };
    fn_options.is_noreturn_call = [&info, &image](std::uint64_t site) {
        auto slot = info.import_calls.find(site);
        if (slot == info.import_calls.end()) return false;
        const image::Import *import = image.import_at_slot(slot->second);
        return import != nullptr && discover::is_noreturn_import(import->name);
    };
    return fn_options;
}

} // namespace

std::size_t resolve_indirect_calls(llvm::Module &module, const image::BinaryImage &image) {
    llvm::Function *call_indirect = module.getFunction(std::string(lift::runtime::kCallIndirect));
    if (call_indirect == nullptr) return 0;
    std::vector<llvm::CallInst *> calls;
    for (llvm::User *user : call_indirect->users())
        if (auto *call = llvm::dyn_cast<llvm::CallInst>(user)) calls.push_back(call);

    std::size_t rewritten = 0;
    for (llvm::CallInst *call : calls) {
        auto *load = llvm::dyn_cast<llvm::CallInst>(call->getArgOperand(2));
        if (load == nullptr) continue;
        auto access = lift::runtime::match_scalar_access(*load);
        if (!access || access->kind != lift::runtime::AccessKind::Read || access->scalar_bits != 64) continue;
        auto *slot = llvm::dyn_cast<llvm::ConstantInt>(access->address);
        if (slot == nullptr) continue;
        std::string name;
        if (const image::Import *import = image.import_at_slot(slot->getZExtValue())) {
            name = import_function_name(import_label(*import));
        } else {
            auto pointer = std::ranges::lower_bound(image.pointers(), slot->getZExtValue(), {},
                                                    &std::pair<std::uint64_t, std::uint64_t>::first);
            if (pointer == image.pointers().end() || pointer->first != slot->getZExtValue() ||
                !image.is_executable(pointer->second))
                continue;
            name = lift::function_name(pointer->second);
        }
        llvm::Function *target = declare_lifted(module, name);
        auto *direct = llvm::CallInst::Create(target, {call->getArgOperand(0), call->getArgOperand(1)},
                                              "", call->getIterator());
        direct->copyMetadata(*call);
        call->replaceAllUsesWith(direct);
        call->eraseFromParent();
        ++rewritten;
    }
    return rewritten;
}

std::size_t emit_dispatcher(llvm::Module &module, const discover::Program &program) {
    llvm::LLVMContext &ctx = module.getContext();
    llvm::FunctionCallee callee = lift::runtime::call_indirect(module);
    auto *dispatch = llvm::cast<llvm::Function>(callee.getCallee());
    if (!dispatch->isDeclaration()) return 0;
    dispatch->setLinkage(llvm::Function::InternalLinkage);
    dispatch->removeFnAttr(llvm::Attribute::NoUnwind);
    llvm::Value *state = dispatch->getArg(0);
    llvm::Value *mem = dispatch->getArg(1);
    llvm::Value *target = dispatch->getArg(2);

    llvm::IRBuilder<> b(llvm::BasicBlock::Create(ctx, "entry", dispatch));
    auto *other = llvm::BasicBlock::Create(ctx, "unresolved", dispatch);
    std::vector<std::pair<std::uint64_t, llvm::Function *>> cases;
    for (const auto &[entry, info] : program.functions())
        if (llvm::Function *fn = module.getFunction(lift::function_name(entry)); fn && !fn->isDeclaration())
            cases.emplace_back(entry, fn);
    auto *sw = b.CreateSwitch(target, other, static_cast<unsigned>(cases.size()));
    for (const auto &[entry, fn] : cases) {
        auto *block = llvm::BasicBlock::Create(ctx, lift::function_name(entry), dispatch);
        llvm::IRBuilder<> cb(block);
        llvm::CallInst *call = cb.CreateCall(fn, {state, mem});
        call->setTailCall();
        cb.CreateRet(call);
        sw->addCase(b.getInt64(entry), block);
    }
    llvm::IRBuilder<> ob(other);
    llvm::CallInst *call = ob.CreateCall(lift::runtime::unresolved(module), {state, mem, target});
    call->setTailCall();
    ob.CreateRet(call);
    return cases.size();
}

namespace {

// The State field a pointer addresses: a constant struct GEP into the State
// type, from any State object (the argument, a function's local copy).
std::optional<std::uint32_t> state_field(const llvm::Value *pointer, const llvm::StructType *state) {
    const auto *gep = llvm::dyn_cast<llvm::GEPOperator>(pointer);
    if (gep == nullptr || gep->getSourceElementType() != state || gep->getNumIndices() != 2 ||
        !gep->hasAllConstantIndices())
        return std::nullopt;
    const auto *index = llvm::cast<llvm::ConstantInt>(gep->getOperand(2));
    return static_cast<std::uint32_t>(index->getZExtValue());
}

// ProgramLiftOptions::assume_user_environment. A store of a load of the same
// field is a copy between State objects (function entry/exit), not a write.
std::size_t fold_user_environment(llvm::Module &module, const lift::StateLayout &layout) {
    std::map<std::uint32_t, std::uint64_t> values;
    for (const arch::EnvironmentValue &env : arch::user_mode_environment(layout.registers().arch()))
        if (auto reg = layout.registers().find(env.reg)) values.emplace(*reg, env.value);
    std::vector<llvm::LoadInst *> loads;
    for (llvm::Function &fn : module)
        for (llvm::Instruction &inst : llvm::instructions(fn)) {
            if (auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
                if (auto field = state_field(load->getPointerOperand(), layout.type()); field && values.contains(*field))
                    loads.push_back(load);
            } else if (auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
                auto field = state_field(store->getPointerOperand(), layout.type());
                if (!field || !values.contains(*field)) continue;
                const auto *copied = llvm::dyn_cast<llvm::LoadInst>(store->getValueOperand());
                if (copied == nullptr || state_field(copied->getPointerOperand(), layout.type()) != field)
                    values.erase(*field); // written: not invariant
            }
        }
    std::size_t folded = 0;
    for (llvm::LoadInst *load : loads) {
        auto field = state_field(load->getPointerOperand(), layout.type());
        auto it = values.find(*field);
        if (it == values.end() || !load->getType()->isIntegerTy()) continue;
        load->replaceAllUsesWith(llvm::ConstantInt::get(load->getType(), it->second));
        load->eraseFromParent();
        ++folded;
    }
    return folded;
}

} // namespace

Result<ProgramModule> lift_program(llvm::LLVMContext &context, const discover::Program &program,
                                   const ProgramLiftOptions &options) {
    const image::BinaryImage &image = program.image();
    ProgramModule out;
    out.module = lift::create_module(context, image.name(), image.arch());
    lift::StateLayout layout(context, arch::RegisterFile::get(image.arch()));

    for (const auto &[entry, info] : program.functions()) {
        if (!info.ok()) {
            out.failed.emplace_back(entry, info.error);
            continue;
        }
        if (image.import_at_stub(entry)) continue; // a stub, not a function
        std::map<std::uint64_t, std::string> import_tail_calls; // referenced by fn_options
        const lift::FunctionOptions fn_options = function_options(program, info, options, import_tail_calls);
        auto fn = lift::translate_function(*out.module, layout, *info.cfg, fn_options);
        if (!fn) {
            out.failed.emplace_back(entry, fn.error().message);
            continue;
        }
        if (auto name = image.name_for(entry))
            (*fn)->addFnAttr("taroo.symbol", *name);
        // Per-function facts need functions to stay separate.
        if (options.analysis_markers) (*fn)->addFnAttr(llvm::Attribute::NoInline);
        ++out.lifted;
    }

    if (options.assume_user_environment) fold_user_environment(*out.module, layout);

    if (options.dispatcher) {
        emit_dispatcher(*out.module, program);
        // Analyses read a dispatched call as an unknown callee, not as a
        // call to every function.
        if (options.analysis_markers)
            if (llvm::Function *dispatch = out.module->getFunction(lift::runtime::kCallIndirect))
                dispatch->addFnAttr(llvm::Attribute::NoInline);
    }
    if (options.optimize) {
        lift::optimize(*out.module);
        // Import slots become constant addresses only after optimization;
        // resolve them, then clean up again.
        bool again = resolve_indirect_calls(*out.module, image) != 0;
        if (options.promote_stack) {
            StackPromotionStats stats =
                promote_stack(*out.module, program, default_calling_convention(image));
            out.stack_promoted = stats.promoted;
            again |= stats.promoted != 0;
        }
        if (again) lift::optimize(*out.module);
    } else {
        resolve_indirect_calls(*out.module, image);
    }
    return out;
}

} // namespace taroo::analysis
