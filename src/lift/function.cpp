#include "taroo/lift/function.hpp"

#include "taroo/lift/runtime.hpp"
#include "taroo/lift/translator.hpp"
#include "taroo/sem/registers.hpp"

#include <llvm/IR/MDBuilder.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/Transforms/Utils/Cloning.h>

#include <format>
#include <map>
#include <set>

namespace taroo::lift {

std::string function_name(std::uint64_t address) { return std::format("sub_{:x}", address); }

namespace {

// Function attribute on block functions that contain a fault path.
constexpr const char *kMayExitAttribute = "taroo.may-exit";
// What a block function returns when it leaves through a fault. Ignored by
// the caller, which tests the fault slot instead (see block_function).
constexpr std::uint64_t kFaultNext = 0;

using archsem::TargetKind;
using archsem::TerminatorKind;

// Registers (parent indices) any node of `function` reads or writes.
std::set<std::uint32_t> touched_registers(const arch::RegisterFile &file,
                                          const sem::Function &function) {
    std::set<std::uint32_t> touched{file.program_counter()};
    for (sem::Block block : function.blocks()) {
        for (sem::FragmentRef fragment : block.fragments()) {
            for (sem::Node node : fragment.nodes()) {
                switch (node.kind()) {
                case sem::NodeKind::ReadReg:
                case sem::NodeKind::WriteReg:
                case sem::NodeKind::WriteRegCond:
                    if (auto slice = sem::resolve(file, node.reg())) touched.insert(slice->reg);
                    break;
                case sem::NodeKind::IndexedRegisterRead:
                case sem::NodeKind::IndexedRegisterWrite: {
                    arch::RegKey key = sem::key_of(node.reg());
                    for (std::uint32_t i = 0; i < node.lane(); ++i)
                        if (auto index = file.index_of({key.bank, key.role, key.cid + i}))
                            touched.insert(*index);
                    break;
                }
                default: break;
                }
            }
        }
    }
    return touched;
}

class FunctionBuilder {
public:
    FunctionBuilder(llvm::Module &module, const StateLayout &layout,
                    const sem::Function &function, const FunctionOptions &options)
        : module_(module), ctx_(module.getContext()), layout_(layout),
          file_(layout.registers()), function_(function), options_(options) {}

    Result<llvm::Function *> build(std::string_view name) {
        llvm::Type *ptr = llvm::PointerType::getUnqual(ctx_);
        auto *type = llvm::FunctionType::get(ptr, {ptr, ptr}, false);
        std::string fn_name(name);
        fn_ = module_.getFunction(fn_name);
        if (fn_ != nullptr && !fn_->isDeclaration())
            return make_error(ErrorCode::InvalidArgument,
                              std::format("{} is already defined", fn_name));
        if (fn_ == nullptr)
            fn_ = llvm::Function::Create(type, llvm::Function::ExternalLinkage, fn_name, module_);
        state_ = fn_->getArg(0);
        mem_ = fn_->getArg(1);
        state_->setName("state");
        mem_->setName("mem");
        fn_->addParamAttr(0, llvm::Attribute::NoAlias);

        touched_ = touched_registers(file_, function_);
        for (sem::Block block : function_.blocks())
            for (sem::FragmentRef fragment : block.fragments())
                if (needs_strict_fp(fragment)) strict_fp_ = true;
        if (strict_fp_) fn_->addFnAttr(llvm::Attribute::StrictFP);

        auto *entry = llvm::BasicBlock::Create(ctx_, "entry", fn_);
        Builder b(entry);
        local_ = b.CreateAlloca(layout_.type(), nullptr, "local");
        for (std::uint32_t reg : touched_) copy(b, state_, local_, reg);

        for (sem::Block block : function_.blocks())
        {
            blocks_[block.id()] =
                llvm::BasicBlock::Create(ctx_, std::format("bb_{:x}", block.start_address()), fn_);
            // Blocks can share a start address: a REP instruction's guard
            // and its body. Only the guard may be entered from an address
            // (jump tables, exception handlers), and it is the first one:
            // blocks() runs in BlockId order and archsem allocates the
            // guard's id before the body's.
            by_address_.try_emplace(block.start_address(), blocks_[block.id()]);
        }
        b.CreateBr(blocks_.at(function_.entry_block()));

        for (sem::Block block : function_.blocks())
            if (auto ok = emit_block(block); !ok) {
                fn_->deleteBody();
                return std::unexpected(ok.error());
            }
        // The CFG is complete: splice the block functions in.
        std::set<llvm::Function *> used;
        for (llvm::CallInst *call : block_calls_) {
            used.insert(call->getCalledFunction());
            llvm::InlineFunctionInfo info;
            // No lifetime markers: the block's temporaries stay plain allocas.
            if (!llvm::InlineFunction(*call, info, /*MergeAttributes=*/false, /*CalleeAAR=*/nullptr,
                                      /*InsertLifetime=*/false)
                     .isSuccess()) {
                fn_->deleteBody();
                return make_error(ErrorCode::Internal, "block function did not inline");
            }
        }
        for (llvm::Function *blk : used)
            if (blk->use_empty()) blk->eraseFromParent();
        return fn_;
    }

private:
    void copy(Builder &b, llvm::Value *from, llvm::Value *to, std::uint32_t reg) {
        auto *value = b.CreateLoad(layout_.field_type(reg), layout_.pointer(b, from, reg));
        // The stack pointer is never within 64 KiB of zero: `lea r12,
        // [rsp+80h]; test r12, r12` (a va_list null check) folds, instead of
        // GVN substituting rsp = -0x80 on a path that cannot run.
        if (from == state_ && reg == file_.stack_pointer() && value->getType()->isIntegerTy(64)) {
            llvm::MDBuilder md(ctx_);
            value->setMetadata(llvm::LLVMContext::MD_range,
                               md.createRange(llvm::APInt(64, 0x10000), llvm::APInt(64, -0x10000, true)));
        }
        b.CreateStore(value, layout_.pointer(b, to, reg));
    }

    bool is_abi_dead_flag(std::uint32_t reg) const {
        const arch::Register &r = file_.at(reg);
        return r.cls == arch::RegClass::Flag && r.name != "df";
    }

    // Writes the local State back. At call and return boundaries the ABI
    // option leaves status flags out.
    llvm::Value *flush(Builder &b, bool abi_boundary) {
        for (std::uint32_t reg : touched_) {
            if (abi_boundary && options_.abi_flags_dead && is_abi_dead_flag(reg)) continue;
            copy(b, local_, state_, reg);
        }
        return state_;
    }

    // In-function handler blocks guarding a call at `site`.
    std::vector<llvm::BasicBlock *> handlers_at(std::uint64_t site) {
        std::vector<llvm::BasicBlock *> out;
        for (const FunctionOptions::ExceptionEdge &e : options_.exception_edges) {
            bool covers = (e.try_begin == 0 && e.try_end == 0) || (site >= e.try_begin && site < e.try_end);
            auto it = by_address_.find(e.target);
            if (!covers || it == by_address_.end() || std::ranges::contains(out, it->second)) continue;
            out.push_back(it->second);
            handler_address_[it->second] = e.target;
        }
        return out;
    }

    void reload(Builder &b) {
        for (std::uint32_t reg : touched_) copy(b, state_, local_, reg);
    }

    void set_pc(Builder &b, llvm::Value *pc) {
        b.CreateStore(b.CreateZExtOrTrunc(pc, b.getInt64Ty()),
                      layout_.pointer(b, local_, file_.program_counter()));
    }

    llvm::Function *callee(std::uint64_t address) {
        std::string name = options_.callee_name ? options_.callee_name(address) : function_name(address);
        if (llvm::Function *existing = module_.getFunction(name)) return existing;
        llvm::Type *ptr = llvm::PointerType::getUnqual(ctx_);
        auto *fn = llvm::Function::Create(llvm::FunctionType::get(ptr, {ptr, ptr}, false),
                                          llvm::Function::ExternalLinkage, name, module_);
        fn->addParamAttr(0, llvm::Attribute::NoAlias);
        return fn;
    }

    // Ends the path with a tail call. Analysis modules mark it as a return of
    // this function (after the call, whose callee pops its return address),
    // so functions ending only in tail calls still have a stack delta.
    void tail_call(Builder &b, llvm::CallInst *call) {
        if (options_.mark_returns) {
            b.CreateCall(runtime::return_site(module_),
                         {state_, b.getInt64(function_.entry().start_address()), b.getInt64(0)});
            b.CreateRet(call);
            return;
        }
        call->setTailCall();
        b.CreateRet(call);
    }

    // Leaves the function with the program counter at `pc`.
    void leave(Builder &b, llvm::Value *pc, bool abi_boundary, const char *exit_kind = nullptr) {
        set_pc(b, pc);
        flush(b, abi_boundary);
        if (exit_kind != nullptr && options_.mark_returns)
            b.CreateCall(runtime::return_site(module_),
                         {state_, b.getInt64(function_.entry().start_address()),
                          b.CreateZExtOrTrunc(pc, b.getInt64Ty())});
        llvm::ReturnInst *ret = b.CreateRet(mem_);
        if (exit_kind != nullptr)
            ret->setMetadata(kExitMetadata, llvm::MDNode::get(ctx_, llvm::MDString::get(ctx_, exit_kind)));
    }

    Result<llvm::Value *> value(const std::vector<std::vector<llvm::Value *>> &values,
                                const archsem::BlockValue &v) {
        if (v.fragment >= values.size() || v.value >= values[v.fragment].size() ||
            values[v.fragment][v.value] == nullptr)
            return make_error(ErrorCode::LiftFailed,
                              std::format("terminator value f{}:v{} missing", v.fragment, v.value));
        return values[v.fragment][v.value];
    }

    // A block that transfers to `target`: an in-function block, or a tail
    // jump out of the function.
    Result<llvm::BasicBlock *> edge(const archsem::CfgTarget &target, llvm::Value *next) {
        switch (target.kind()) {
        case TargetKind::Block: return blocks_.at(*target.block());
        case TargetKind::Direct: {
            std::uint64_t address = *target.address();
            auto *block = llvm::BasicBlock::Create(ctx_, std::format("tail_{:x}", address), fn_);
            Builder b(block);
            if (options_.stop_at_calls) {
                leave(b, b.getInt64(address), false);
            } else {
                set_pc(b, b.getInt64(address));
                flush(b, false);
                tail_call(b, b.CreateCall(callee(address), {state_, mem_}));
            }
            return block;
        }
        case TargetKind::Indirect: {
            // The block function returned the computed target.
            auto *block = llvm::BasicBlock::Create(ctx_, "indirect", fn_);
            Builder b(block);
            llvm::Value *target_pc = next;
            bool resolved_table = false;
            if (options_.mark_indirect_jumps)
                b.CreateCall(runtime::jump_site(module_), {b.getInt64(site_), target_pc});
            // Resolved targets (jump tables): switch to the in-function blocks.
            if (options_.jump_targets != nullptr) {
                if (auto it = options_.jump_targets->find(site_); it != options_.jump_targets->end()) {
                    auto *out = llvm::BasicBlock::Create(ctx_, "indirect.other", fn_);
                    auto *sw = b.CreateSwitch(target_pc, out, static_cast<unsigned>(it->second.size()));
                    for (std::uint64_t address : it->second)
                        if (auto bb = by_address_.find(address); bb != by_address_.end())
                            sw->addCase(b.getInt64(address), bb->second);
                    // The default keeps the call_indirect fallback below: a
                    // resolved table may be incomplete, and an out-of-table
                    // index must still dispatch (verified by the difftest).
                    b.SetInsertPoint(out);
                    resolved_table = true;
                }
            }
            // A tail call through an import slot.
            if (options_.import_tail_calls != nullptr && !options_.stop_at_calls) {
                if (auto it = options_.import_tail_calls->find(site_); it != options_.import_tail_calls->end()) {
                    set_pc(b, target_pc);
                    flush(b, false);
                    llvm::Function *import = module_.getFunction(it->second);
                    if (import == nullptr) {
                        llvm::Type *ptr = llvm::PointerType::getUnqual(ctx_);
                        import = llvm::Function::Create(llvm::FunctionType::get(ptr, {ptr, ptr}, false),
                                                        llvm::Function::ExternalLinkage, it->second, module_);
                    }
                    tail_call(b, b.CreateCall(import, {state_, mem_}));
                    return block;
                }
            }
            // Resolved tail calls: call the target function.
            if (options_.tail_call_targets != nullptr) {
                if (auto it = options_.tail_call_targets->find(site_);
                    it != options_.tail_call_targets->end() && !options_.stop_at_calls) {
                    auto *out = llvm::BasicBlock::Create(ctx_, "tail.other", fn_);
                    auto *sw = b.CreateSwitch(target_pc, out, static_cast<unsigned>(it->second.size()));
                    for (std::uint64_t address : it->second) {
                        auto *call_block =
                            llvm::BasicBlock::Create(ctx_, std::format("tail_{:x}", address), fn_);
                        Builder cb(call_block);
                        set_pc(cb, cb.getInt64(address));
                        flush(cb, false);
                        tail_call(cb, cb.CreateCall(callee(address), {state_, mem_}));
                        sw->addCase(b.getInt64(address), call_block);
                    }
                    b.SetInsertPoint(out);
                }
            }
            if (options_.dispatch_indirect_jumps && !options_.stop_at_calls) {
                set_pc(b, target_pc);
                flush(b, false);
                llvm::CallInst *call = b.CreateCall(runtime::call_indirect(module_), {state_, mem_, target_pc});
                // A resolved table's default is a safety-net dispatch for an
                // out-of-table index, not a genuine return of this function, so
                // it carries no return-site marker: the ABI / stack analysis
                // must not read the function's return state at the dispatcher's
                // stack pointer (a flattened function returns only after the
                // dispatch pops its frame). A fully unresolved jump is a real
                // (tail-call) exit and keeps its marker.
                if (resolved_table) {
                    call->setTailCall();
                    b.CreateRet(call);
                } else {
                    tail_call(b, call);
                }
                return block;
            }
            leave(b, target_pc, false);
            return block;
        }
        }
        return make_error(ErrorCode::Unsupported, "cfg target kind");
    }

    llvm::Value *as_bool(Builder &b, llvm::Value *v) {
        if (v->getType()->isIntegerTy(1)) return v;
        return b.CreateICmpNE(v, llvm::ConstantInt::get(v->getType(), 0));
    }

    // The guest address a CFG target names, when it is not computed.
    std::optional<std::uint64_t> target_address(const archsem::CfgTarget &target) const {
        if (target.kind() == TargetKind::Direct) return target.address();
        if (target.kind() == TargetKind::Block)
            if (auto block = function_.block(*target.block())) return block->start_address();
        return std::nullopt;
    }

    struct BlockFunction {
        llvm::Function *fn = nullptr;
        bool may_exit = false; // can leave through a fault
    };

    // `i64 @blk.<start>.<end>.<shape>(ptr noalias %state, ptr %mem,
    // ptr %fault)`: the block's fragments on a working State, returning the
    // guest address control transfers to next. A fault (and a
    // ConditionalTrap that fires) instead stores the fault's PC to the
    // working State and its name to *%fault, and returns kFaultNext. The
    // caller clears *%fault before the call and tests it afterwards, so no
    // return value is reserved: any 64-bit value can be a guest address.
    // Only may_exit block functions use %fault; others get null. The cache
    // by name only dedups within one translate_function call.
    Result<BlockFunction> block_function(const sem::Block &block) {
        sem::Terminator term = block.terminator();
        std::vector<archsem::CfgTarget> targets;
        for (archsem::CfgTarget t : term.targets()) targets.push_back(t);
        std::uint64_t end = block.start_address();
        for (sem::FragmentRef fragment : block.fragments())
            end = fragment.address().value_or(end) + fragment.length();
        // Blocks can share a start address (a REP instruction's guard and
        // body): the name covers the fragments too.
        std::string shape = std::format("{}", static_cast<unsigned>(term.kind()));
        for (sem::FragmentRef fragment : block.fragments()) {
            std::size_t nodes = 0;
            for (sem::Node node : fragment.nodes()) (void)node, ++nodes;
            shape += std::format("/{:x}.{}.{}.{}", fragment.address().value_or(0), fragment.length(),
                                 static_cast<unsigned>(fragment.control().kind()), nodes);
        }
        for (const archsem::CfgTarget &t : targets)
            shape += std::format(".{:x}", target_address(t).value_or(0));
        std::string name = std::format("blk.{:x}.{:x}.{:x}{}", block.start_address(), end,
                                       std::hash<std::string>{}(shape), strict_fp_ ? ".s" : "");
        if (llvm::Function *existing = module_.getFunction(name))
            return BlockFunction{existing, existing->hasFnAttribute(kMayExitAttribute)};

        llvm::Type *ptr = llvm::PointerType::getUnqual(ctx_);
        auto *type = llvm::FunctionType::get(llvm::Type::getInt64Ty(ctx_), {ptr, ptr, ptr}, false);
        auto *fn = llvm::Function::Create(type, llvm::Function::InternalLinkage, name, module_);
        fn->addFnAttr(llvm::Attribute::AlwaysInline);
        fn->addParamAttr(0, llvm::Attribute::NoAlias);
        if (strict_fp_) fn->addFnAttr(llvm::Attribute::StrictFP);
        llvm::Value *state = fn->getArg(0);
        llvm::Value *mem = fn->getArg(1);
        llvm::Value *fault = fn->getArg(2);
        Builder b(llvm::BasicBlock::Create(ctx_, "entry", fn));
        if (strict_fp_) make_strict_fp(*fn, b);

        bool may_exit = false;
        // Leaves through a fault named `name`, with its PC already in the
        // working State; emit_block calls the runtime after the write-back.
        auto exit_with_fault = [&](Builder &fb, llvm::StringRef name) {
            may_exit = true;
            fb.CreateStore(fb.CreateGlobalString(name), fault);
            fb.CreateRet(fb.getInt64(kFaultNext));
        };
        FragmentTranslator translator(module_, layout_);
        translator.set_fault_hook([&](Builder &fb, std::string_view fault_name) {
            exit_with_fault(fb, llvm::StringRef(fault_name.data(), fault_name.size()));
        });
        std::vector<std::vector<llvm::Value *>> values;
        std::optional<archsem::BlockValue> fallback;
        std::uint64_t last_address = block.start_address();
        std::uint64_t end_address = block.start_address();
        for (sem::FragmentRef fragment : block.fragments()) {
            if (auto ok = translator.emit(b, state, mem, fragment); !ok) {
                fn->eraseFromParent();
                return std::unexpected(ok.error());
            }
            values.push_back(translator.values());
            last_address = fragment.address().value_or(last_address);
            end_address = last_address + fragment.length();
            // archsem sometimes leaves the block-level indirect value unset;
            // the last instruction's own control successor still names it.
            fallback.reset();
            for (archsem::Successor successor : fragment.control().successors())
                if (auto value = successor.target_value()) {
                    fallback = archsem::BlockValue{static_cast<std::uint32_t>(values.size() - 1), *value};
                    break;
                }
        }

        auto fail = [&](Error error) -> Result<BlockFunction> {
            fn->eraseFromParent();
            return std::unexpected(std::move(error));
        };
        // The PC a target transfers to: its address, or the computed value.
        auto pc_of = [&](const archsem::CfgTarget &target) -> Result<llvm::Value *> {
            if (auto address = target_address(target)) return b.getInt64(*address);
            auto v = target.value();
            if (!v) v = fallback;
            if (!v) return make_error(ErrorCode::Unsupported, "unresolved indirect target");
            auto pc = value(values, *v);
            if (!pc) return std::unexpected(pc.error());
            return b.CreateZExtOrTrunc(*pc, b.getInt64Ty());
        };
        auto condition = [&]() -> Result<llvm::Value *> {
            auto c = term.condition();
            if (!c) return make_error(ErrorCode::LiftFailed, "terminator without condition");
            return value(values, *c);
        };

        llvm::Value *next = nullptr;
        switch (term.kind()) {
        case TerminatorKind::Jump:
        case TerminatorKind::Call: {
            if (targets.empty()) return fail(Error{ErrorCode::LiftFailed, "jump arity"});
            auto pc = pc_of(targets[0]);
            if (!pc) return fail(pc.error());
            next = *pc;
            break;
        }
        case TerminatorKind::Branch: {
            if (targets.size() != 2) return fail(Error{ErrorCode::LiftFailed, "branch arity"});
            auto c = condition();
            if (!c) return fail(c.error());
            auto taken = pc_of(targets[0]), fallthrough = pc_of(targets[1]);
            if (!taken) return fail(taken.error());
            if (!fallthrough) return fail(fallthrough.error());
            next = b.CreateSelect(as_bool(b, *c), *taken, *fallthrough);
            break;
        }
        case TerminatorKind::Switch: {
            auto c = condition();
            if (!c) return fail(c.error());
            next = b.CreateZExtOrTrunc(*c, b.getInt64Ty());
            break;
        }
        case TerminatorKind::Return: {
            next = b.getInt64(end_address);
            if (auto c = term.condition()) {
                auto v = value(values, *c);
                if (!v) return fail(v.error());
                next = b.CreateZExtOrTrunc(*v, b.getInt64Ty());
            }
            break;
        }
        case TerminatorKind::ConditionalTrap: {
            if (targets.size() != 1) return fail(Error{ErrorCode::LiftFailed, "trap arity"});
            auto c = condition();
            if (!c) return fail(c.error());
            auto fallthrough = pc_of(targets[0]);
            if (!fallthrough) return fail(fallthrough.error());
            // The trap fires at the last instruction, like a fault there.
            auto *trap = llvm::BasicBlock::Create(ctx_, "trap", fn);
            auto *cont = llvm::BasicBlock::Create(ctx_, "no.trap", fn);
            b.CreateCondBr(as_bool(b, *c), trap, cont);
            Builder tb(trap);
            tb.CreateStore(tb.getInt64(last_address), layout_.pointer(tb, state, file_.program_counter()));
            exit_with_fault(tb, std::string(term.detail()));
            b.SetInsertPoint(cont);
            next = *fallthrough;
            break;
        }
        case TerminatorKind::Trap:
        case TerminatorKind::Stop:
        case TerminatorKind::Unreachable: next = b.getInt64(last_address); break;
        default:
            return fail(Error{ErrorCode::Unsupported,
                              std::format("terminator {} at 0x{:x}", archsem::to_string(term.kind()),
                                          block.start_address())});
        }
        b.CreateRet(next);
        if (may_exit) fn->addFnAttr(kMayExitAttribute);
        return BlockFunction{fn, may_exit};
    }

    // The function's fault slot (see block_function), allocated on first use.
    llvm::Value *fault_slot() {
        if (fault_slot_ == nullptr) {
            llvm::BasicBlock &entry = fn_->getEntryBlock();
            llvm::IRBuilder<> eb(&entry, entry.begin());
            fault_slot_ = eb.CreateAlloca(llvm::PointerType::getUnqual(ctx_), nullptr, "fault");
        }
        return fault_slot_;
    }

    // The program counter of the local State, as an i64.
    llvm::Value *local_pc(Builder &b) {
        std::uint32_t pc = file_.program_counter();
        return b.CreateZExtOrTrunc(b.CreateLoad(layout_.field_type(pc), layout_.pointer(b, local_, pc)),
                                   b.getInt64Ty());
    }

    // One guest block in the function: a call to its block function, then
    // the terminator lowered on the returned next PC.
    Result<void> emit_block(const sem::Block &block) {
        Builder b(blocks_.at(block.id()));
        if (strict_fp_) make_strict_fp(*fn_, b);

        if (options_.block_budget) {
            llvm::Value *more = b.CreateCall(runtime::tick(module_), {mem_});
            auto *body = llvm::BasicBlock::Create(ctx_, "body", fn_);
            auto *out = llvm::BasicBlock::Create(ctx_, "budget", fn_);
            b.CreateCondBr(more, body, out);
            Builder ob(out);
            leave(ob, ob.getInt64(block.start_address()), false);
            b.SetInsertPoint(body);
        }

        auto blk = block_function(block);
        if (!blk) return std::unexpected(blk.error());
        llvm::PointerType *ptr = llvm::PointerType::getUnqual(ctx_);
        llvm::Value *no_fault = llvm::ConstantPointerNull::get(ptr);
        llvm::Value *slot = blk->may_exit ? fault_slot() : no_fault;
        if (blk->may_exit) b.CreateStore(no_fault, slot);
        llvm::CallInst *call = b.CreateCall(blk->fn, {local_, mem_, slot});
        block_calls_.push_back(call);
        llvm::Value *next = call;
        if (blk->may_exit) {
            // A fault inside the block: write the State back, then report the
            // fault to the runtime with the real State, and leave.
            llvm::Value *fault_name = b.CreateLoad(ptr, slot);
            auto *exit = llvm::BasicBlock::Create(ctx_, "fault.exit", fn_);
            auto *go = llvm::BasicBlock::Create(ctx_, "cont", fn_);
            b.CreateCondBr(b.CreateIsNotNull(fault_name), exit, go);
            Builder eb(exit);
            llvm::Value *state = flush(eb, false);
            eb.CreateCall(runtime::fault(module_), {state, mem_, local_pc(eb), fault_name});
            eb.CreateRet(mem_);
            b.SetInsertPoint(go);
        }

        std::uint64_t last_address = block.start_address();
        for (sem::FragmentRef fragment : block.fragments()) last_address = fragment.address().value_or(last_address);
        site_ = last_address;
        sem::Terminator term = block.terminator();
        std::vector<archsem::CfgTarget> targets;
        for (archsem::CfgTarget t : term.targets()) targets.push_back(t);

        switch (term.kind()) {
        case TerminatorKind::Jump: {
            auto to = edge(targets[0], next);
            if (!to) return std::unexpected(to.error());
            b.CreateBr(*to);
            return {};
        }
        case TerminatorKind::Branch: {
            // next = select(cond, taken, fallthrough): recover the condition
            // from whichever target is a known address.
            auto taken = edge(targets[0], next), fallthrough = edge(targets[1], next);
            if (!taken) return std::unexpected(taken.error());
            if (!fallthrough) return std::unexpected(fallthrough.error());
            auto a = target_address(targets[0]), c = target_address(targets[1]);
            llvm::Value *cond = nullptr;
            if (a && (!c || *a != *c))
                cond = b.CreateICmpEQ(next, b.getInt64(*a));
            else if (c && !a)
                cond = b.CreateICmpNE(next, b.getInt64(*c));
            if (cond == nullptr)
                b.CreateBr(*taken); // both edges reach the same address
            else
                b.CreateCondBr(cond, *taken, *fallthrough);
            return {};
        }
        case TerminatorKind::Switch: {
            auto cases = term.case_values();
            if (targets.size() != cases.size() + 1)
                return make_error(ErrorCode::LiftFailed, "switch arity");
            auto fallback = edge(targets.back(), next);
            if (!fallback) return std::unexpected(fallback.error());
            auto *sw = b.CreateSwitch(next, *fallback, static_cast<unsigned>(cases.size()));
            std::set<std::uint64_t> seen;
            for (std::size_t i = 0; i < cases.size(); ++i) {
                if (!seen.insert(cases[i]).second) continue;
                auto to = edge(targets[i], next);
                if (!to) return std::unexpected(to.error());
                sw->addCase(b.getInt64(cases[i]), *to);
            }
            return {};
        }
        case TerminatorKind::Call: {
            std::optional<std::uint64_t> direct = target_address(targets[0]);
            llvm::Value *pc = next;
            if (options_.stop_at_calls) {
                leave(b, pc, true);
                return {};
            }
            set_pc(b, pc);
            flush(b, true);
            if (direct)
                b.CreateCall(callee(*direct), {state_, mem_});
            else
                b.CreateCall(runtime::call_indirect(module_), {state_, mem_, pc});
            bool noreturn = (direct && options_.is_noreturn && options_.is_noreturn(*direct)) ||
                            (!direct && options_.is_noreturn_call && options_.is_noreturn_call(last_address));
            bool ends = targets.size() < 2 || noreturn;
            // A noreturn callee that returns anyway (a stubbed
            // TerminateProcess) stops the machine.
            auto end_path = [&](Builder &eb) {
                if (noreturn)
                    eb.CreateCall(runtime::stop(module_), {state_, mem_, eb.getInt64(last_address),
                                                           eb.CreateGlobalString("noreturn call returned")});
                eb.CreateRet(mem_);
            };
            std::vector<llvm::BasicBlock *> handlers = handlers_at(last_address);
            if (ends && handlers.empty()) {
                // No continuation, or a noreturn callee: the path ends here.
                end_path(b);
                return {};
            }
            reload(b);
            llvm::BasicBlock *normal = nullptr;
            if (ends) {
                normal = llvm::BasicBlock::Create(ctx_, "noreturn", fn_);
                Builder nb(normal);
                end_path(nb);
            } else {
                auto continuation = edge(targets[1], next);
                if (!continuation) return std::unexpected(continuation.error());
                normal = *continuation;
            }
            if (handlers.empty()) {
                b.CreateBr(normal);
                return {};
            }
            // The callee may raise: resume at the handler the unwinder picks.
            llvm::Value *resume = b.CreateCall(runtime::unwind(module_), {mem_, b.getInt64(last_address)});
            auto *sw = b.CreateSwitch(resume, normal, static_cast<unsigned>(handlers.size()));
            for (llvm::BasicBlock *handler : handlers)
                sw->addCase(b.getInt64(handler_address_.at(handler)), handler);
            return {};
        }
        case TerminatorKind::Return:
            leave(b, next, true, "return");
            return {};
        case TerminatorKind::Trap:
        case TerminatorKind::Stop:
        case TerminatorKind::Unreachable: {
            set_pc(b, b.getInt64(last_address));
            llvm::Value *state = flush(b, false);
            std::string detail(term.detail());
            if (term.kind() == TerminatorKind::Unreachable) detail = "unreachable";
            b.CreateCall(term.kind() == TerminatorKind::Trap ? runtime::fault(module_)
                                                             : runtime::stop(module_),
                         {state, mem_, b.getInt64(last_address), b.CreateGlobalString(detail)});
            b.CreateRet(mem_);
            return {};
        }
        case TerminatorKind::ConditionalTrap: {
            // The block function took the fault exit above if the trap fired.
            auto fallthrough = edge(targets[0], next);
            if (!fallthrough) return std::unexpected(fallthrough.error());
            b.CreateBr(*fallthrough);
            return {};
        }
        default: break;
        }
        return make_error(ErrorCode::Unsupported,
                          std::format("terminator {} at 0x{:x}", archsem::to_string(term.kind()),
                                      block.start_address()));
    }

    llvm::Module &module_;
    llvm::LLVMContext &ctx_;
    const StateLayout &layout_;
    const arch::RegisterFile &file_;
    const sem::Function &function_;
    const FunctionOptions &options_;
    llvm::Function *fn_ = nullptr;
    llvm::Value *state_ = nullptr;
    llvm::Value *mem_ = nullptr;
    llvm::Value *local_ = nullptr;
    llvm::Value *fault_slot_ = nullptr; // `ptr` slot block functions report faults in
    std::set<std::uint32_t> touched_;
    std::map<std::uint32_t, llvm::BasicBlock *> blocks_;
    std::map<std::uint64_t, llvm::BasicBlock *> by_address_;
    std::map<llvm::BasicBlock *, std::uint64_t> handler_address_;
    std::uint64_t site_ = 0; // address of the current block's last instruction
    bool strict_fp_ = false;
    std::vector<llvm::CallInst *> block_calls_; // inlined once the function is built
};

} // namespace

Result<llvm::Function *> translate_function(llvm::Module &module, const StateLayout &layout,
                                            const sem::Function &function,
                                            const FunctionOptions &options,
                                            std::string_view name) {
    std::string fn_name =
        name.empty() ? function_name(function.entry().start_address()) : std::string(name);
    FunctionBuilder builder(module, layout, function, options);
    return builder.build(fn_name);
}

} // namespace taroo::lift
