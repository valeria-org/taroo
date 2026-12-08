// Declarations of the __taroo_* runtime ABI (see taroo/lift/runtime.hpp)
// with the LLVM attributes that describe what each call may touch.

#include "taroo/lift/runtime.hpp"

#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/ModRef.h>

#include <charconv>
#include <format>
#include <string>

namespace taroo::lift::runtime {

std::string read_name(unsigned bits) { return std::format("{}_{}", kReadBytes, bits); }
std::string write_name(unsigned bits) { return std::format("{}_{}", kWriteBytes, bits); }

bool has_scalar_access(unsigned bits) noexcept {
    return bits == 8 || bits == 16 || bits == 32 || bits == 64;
}

bool is_call_to(const llvm::Function *callee, std::string_view name) noexcept {
    return callee != nullptr && callee->getName() == llvm::StringRef(name.data(), name.size());
}

bool is_call_to(const llvm::Instruction &inst, std::string_view name) noexcept {
    const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
    return call != nullptr && is_call_to(call->getCalledFunction(), name);
}

bool is_runtime_call(const llvm::Function *callee) noexcept {
    return callee != nullptr && callee->getName().starts_with(llvm::StringRef(kPrefix.data(), kPrefix.size()));
}

bool is_runtime_call(const llvm::Instruction &inst) noexcept {
    const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
    return call != nullptr && is_runtime_call(call->getCalledFunction());
}

bool is_opaque_op(const llvm::Function *callee) noexcept {
    return callee != nullptr &&
           callee->getName().starts_with(llvm::StringRef(kOpaqueOpPrefix.data(), kOpaqueOpPrefix.size()));
}

std::optional<std::string_view> opaque_op_name(const llvm::Function *callee) noexcept {
    if (!is_opaque_op(callee)) return std::nullopt;
    llvm::StringRef name = callee->getName();
    return std::string_view(name.data(), name.size()).substr(kOpaqueOpPrefix.size());
}

namespace {

std::optional<unsigned> parse_scalar_bits(std::string_view suffix) noexcept {
    unsigned bits = 0;
    auto [end, ec] = std::from_chars(suffix.data(), suffix.data() + suffix.size(), bits);
    if (ec != std::errc{} || end != suffix.data() + suffix.size() || !has_scalar_access(bits))
        return std::nullopt;
    return bits;
}

} // namespace

std::optional<MemoryAccess> match_scalar_access(const llvm::Instruction &inst) noexcept {
    const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
    if (call == nullptr) return std::nullopt;
    const llvm::Function *callee = call->getCalledFunction();
    if (callee == nullptr) return std::nullopt;
    llvm::StringRef raw = callee->getName();
    std::string_view name(raw.data(), raw.size());
    if (name.starts_with(kReadPrefix)) {
        auto bits = parse_scalar_bits(name.substr(kReadPrefix.size()));
        if (!bits || call->arg_size() < 2) return std::nullopt;
        return MemoryAccess{AccessKind::Read, *bits, *bits / 8, call->getArgOperand(kAddressArg)};
    }
    if (name.starts_with(kWritePrefix)) {
        auto bits = parse_scalar_bits(name.substr(kWritePrefix.size()));
        if (!bits || call->arg_size() < 3) return std::nullopt;
        return MemoryAccess{AccessKind::Write, *bits, *bits / 8, call->getArgOperand(kAddressArg),
                            call->getArgOperand(kValueArg)};
    }
    return std::nullopt;
}

std::optional<MemoryAccess> match_memory_access(const llvm::Instruction &inst) noexcept {
    if (auto scalar = match_scalar_access(inst)) return scalar;
    const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
    if (call == nullptr || call->arg_size() < 4) return std::nullopt;
    const llvm::Function *callee = call->getCalledFunction();
    const bool is_read = is_call_to(callee, kReadBytes);
    const bool is_write = !is_read && is_call_to(callee, kWriteBytes);
    if (!is_read && !is_write) return std::nullopt;
    std::optional<std::uint64_t> bytes;
    if (const auto *len = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(kLengthArg));
        len != nullptr && len->getBitWidth() <= 64) {
        bytes = len->getZExtValue();
    }
    return MemoryAccess{is_read ? AccessKind::ReadBytes : AccessKind::WriteBytes, 0, bytes,
                        call->getArgOperand(kAddressArg), nullptr, call->getArgOperand(kBufferArg),
                        call->getArgOperand(kLengthArg)};
}

bool is_return_site(const llvm::Instruction &inst) noexcept {
    return is_call_to(inst, kReturnSite);
}

std::optional<std::uint64_t> return_site_function(const llvm::Instruction &inst) noexcept {
    const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
    if (call == nullptr || !is_call_to(call->getCalledFunction(), kReturnSite) || call->arg_size() < 2)
        return std::nullopt;
    const auto *fn_addr = llvm::dyn_cast<llvm::ConstantInt>(call->getArgOperand(1));
    if (fn_addr == nullptr) return std::nullopt;
    return fn_addr->getZExtValue();
}

namespace {

// What a runtime function may do, as far as the IR can see.
enum class Effects {
    GuestRead,  // reads guest memory only; always returns
    GuestWrite, // reads and writes guest memory only; always returns
    Any,        // anything (faults, stops, calls into lifted code)
};

// Whether a function also reads or writes the buffer its third (`ptr`)
// argument points to (the byte-buffer __taroo_read / __taroo_write).
enum class ArgBuffer { No, Yes };

// Guest memory lives behind the opaque `mem` token, never in IR-visible
// memory: telling LLVM so (inaccessiblemem) lets it keep the promoted State
// in registers across guest loads and stores.
llvm::FunctionCallee declare(llvm::Module &module, std::string_view name, llvm::Type *result,
                             std::initializer_list<llvm::Type *> params,
                             Effects effects = Effects::Any, ArgBuffer buffer = ArgBuffer::No) {
    auto *type = llvm::FunctionType::get(result, llvm::ArrayRef(params.begin(), params.size()),
                                         false);
    llvm::FunctionCallee callee =
        module.getOrInsertFunction(llvm::StringRef(name.data(), name.size()), type);
    if (auto *fn = llvm::dyn_cast<llvm::Function>(callee.getCallee())) {
        fn->addFnAttr(llvm::Attribute::NoUnwind);
        if (effects != Effects::Any) {
            fn->addFnAttr(llvm::Attribute::WillReturn);
            llvm::ModRefInfo mode = effects == Effects::GuestRead ? llvm::ModRefInfo::Ref
                                                                  : llvm::ModRefInfo::ModRef;
            llvm::MemoryEffects memory = llvm::MemoryEffects::inaccessibleMemOnly(mode);
            if (buffer == ArgBuffer::Yes) memory |= llvm::MemoryEffects::argMemOnly(llvm::ModRefInfo::ModRef);
            fn->setMemoryEffects(memory);
        }
    }
    return callee;
}

llvm::Type *ptr(llvm::Module &m) { return llvm::PointerType::getUnqual(m.getContext()); }
llvm::Type *i64(llvm::Module &m) { return llvm::Type::getInt64Ty(m.getContext()); }
llvm::Type *void_type(llvm::Module &m) { return llvm::Type::getVoidTy(m.getContext()); }

} // namespace

llvm::FunctionCallee read(llvm::Module &m, unsigned bits) {
    return declare(m, read_name(bits), llvm::IntegerType::get(m.getContext(), bits),
                   {ptr(m), i64(m)}, Effects::GuestRead);
}

llvm::FunctionCallee write(llvm::Module &m, unsigned bits) {
    return declare(m, write_name(bits), void_type(m),
                   {ptr(m), i64(m), llvm::IntegerType::get(m.getContext(), bits)},
                   Effects::GuestWrite);
}

llvm::FunctionCallee read_bytes(llvm::Module &m) {
    return declare(m, kReadBytes, void_type(m), {ptr(m), i64(m), ptr(m), i64(m)},
                   Effects::GuestRead, ArgBuffer::Yes);
}

llvm::FunctionCallee write_bytes(llvm::Module &m) {
    return declare(m, kWriteBytes, void_type(m), {ptr(m), i64(m), ptr(m), i64(m)},
                   Effects::GuestWrite, ArgBuffer::Yes);
}

llvm::FunctionCallee fault(llvm::Module &m) {
    return declare(m, kFault, void_type(m), {ptr(m), ptr(m), i64(m), ptr(m)});
}

llvm::FunctionCallee stop(llvm::Module &m) {
    return declare(m, kStop, void_type(m), {ptr(m), ptr(m), i64(m), ptr(m)});
}

llvm::FunctionCallee opaque(llvm::Module &m) {
    auto callee = declare(m, kOpaque, void_type(m), {ptr(m), ptr(m), ptr(m), ptr(m), ptr(m)});
    if (auto *fn = llvm::dyn_cast<llvm::Function>(callee.getCallee())) {
        // CPU state and operand/result buffers are explicit pointer arguments.
        // Guest memory and environment effects are behind the memory token.
        // An opaque operation cannot mutate unrelated IR-visible memory (e.g.
        // RSP when the state argument is null). Keep side effects and possible
        // nonreturn, while preventing spurious register clobbers across it.
        fn->setMemoryEffects(llvm::MemoryEffects::argMemOnly(llvm::ModRefInfo::ModRef) |
                             llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::ModRef));
    }
    return callee;
}

llvm::FunctionCallee monitor_arm(llvm::Module &m) {
    return declare(m, kMonitorArm, void_type(m), {ptr(m), i64(m), i64(m)}, Effects::GuestWrite);
}

llvm::FunctionCallee monitor_check(llvm::Module &m) {
    return declare(m, kMonitorCheck, llvm::Type::getInt1Ty(m.getContext()),
                   {ptr(m), i64(m), i64(m)}, Effects::GuestWrite);
}

llvm::FunctionCallee call_indirect(llvm::Module &m) {
    return declare(m, kCallIndirect, ptr(m), {ptr(m), ptr(m), i64(m)});
}

llvm::FunctionCallee environment(llvm::Module &m) {
    llvm::Type *i32 = llvm::Type::getInt32Ty(m.getContext());
    return declare(m, kEnvironment, i64(m), {ptr(m), i32, i32, i64(m)}, Effects::GuestWrite);
}

llvm::FunctionCallee unwind(llvm::Module &m) {
    return declare(m, kUnwind, i64(m), {ptr(m), i64(m)}, Effects::GuestRead);
}

llvm::FunctionCallee unresolved(llvm::Module &m) {
    return declare(m, kUnresolved, ptr(m), {ptr(m), ptr(m), i64(m)});
}

llvm::FunctionCallee tick(llvm::Module &m) {
    return declare(m, kTick, llvm::Type::getInt1Ty(m.getContext()), {ptr(m)},
                   Effects::GuestWrite);
}

llvm::FunctionCallee return_site(llvm::Module &m) {
    // __taroo_return_site(ptr state, i64 function, i64 pc): a marker on a
    // guest return. It reads the state (argmem Ref) so the register flush
    // before the return cannot be sunk past it into a shared tail block (the
    // scanner reads the register file at the marker). nomerge keeps one
    // marker per return (merged, it would see several returns' state).
    llvm::FunctionCallee callee =
        declare(m, kReturnSite, void_type(m), {ptr(m), i64(m), i64(m)}, Effects::GuestWrite);
    if (auto *fn = llvm::dyn_cast<llvm::Function>(callee.getCallee())) {
        fn->addFnAttr(llvm::Attribute::NoMerge);
        // Writes inaccessible memory (a side effect, so it is never dead) and
        // reads its argument state (so the register flush cannot sink past).
        fn->setMemoryEffects(llvm::MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::ModRef) |
                             llvm::MemoryEffects::argMemOnly(llvm::ModRefInfo::Ref));
    }
    return callee;
}

llvm::FunctionCallee jump_site(llvm::Module &m) {
    // Writes inaccessible memory so optimization keeps it; nomerge keeps one
    // call per jump site (tail merging would turn the site into a phi).
    llvm::FunctionCallee callee =
        declare(m, kJumpSite, void_type(m), {i64(m), i64(m)}, Effects::GuestWrite);
    if (auto *fn = llvm::dyn_cast<llvm::Function>(callee.getCallee())) fn->addFnAttr(llvm::Attribute::NoMerge);
    return callee;
}

} // namespace taroo::lift::runtime
