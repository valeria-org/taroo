// Clean-IR generation (lift_clean), the last stage of the static pipeline:
//
//   Program -> lift_program -> analyze (ProgramFacts) -> lift_clean -> CleanProgram
//
// It takes a fresh state-passing lift of the program and, guided by the
// facts (recovered signatures, ABI conformance, frame sizes), removes the
// guest machine from it: the State struct, the memory token and the
// __taroo_read/write runtime calls. Cleaner::run() is the phase driver; the
// phases, in order, are:
//
//   1. index the state-passing bodies and collect their calls;
//   2. declare a native function per signature and define it as a wrapper
//      that sets up a State and a private stack alloca around the body;
//   3. rewrite calls between bodies, to imports and through pointers into
//      native calls (@taroo.icall for indirect ones);
//   4. inline the ABI-conforming bodies (O1) so the State becomes SSA;
//   5. build the single @image global and map guest data addresses to it;
//   6. lower the guest memory accesses to loads and stores by provenance,
//      and the remaining runtime calls to traps or constants;
//   7. simplify MBA, fold read-only image loads, optimize, name the data.

#include "taroo/analysis/clean.hpp"

#include "taroo/analysis/mba.hpp"
#include "taroo/analysis/program_module.hpp"
#include "taroo/analysis/signature.hpp"
#include "taroo/lift/function.hpp"
#include "taroo/lift/optimize.hpp"
#include "taroo/lift/runtime.hpp"
#include "taroo/lift/state.hpp"

#include <llvm/Analysis/ConstantFolding.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/GlobalAlias.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <functional>
#include <map>
#include <set>

namespace taroo::analysis {

namespace {

namespace rt = lift::runtime;

// x86-64 `call` pushes an 8-byte return address; AArch64 keeps it in x30.
constexpr std::uint64_t kX86ReturnAddressBytes = 8;
// The Win64 home space: 32 bytes above the return address that every caller
// reserves for the callee's four register arguments.
constexpr std::uint64_t kWin64HomeSpace = 0x20;
// A Win64 callee's first stack argument: above the return address and the
// home space.
constexpr std::uint64_t kWin64FirstStackArg = kX86ReturnAddressBytes + kWin64HomeSpace;
// Win64 TEB: gs:[0x30] holds the TEB's own linear address. LLVM's x86
// backend maps address space 256 to the GS segment.
constexpr std::uint64_t kTebSelfOffset = 0x30;
constexpr unsigned kGsAddressSpace = 256;
// Images whose lowest segment lies below this are told apart from small
// integers too poorly to map their addresses (an ELF shared object at 0).
constexpr std::uint64_t kMinHostDomainBase = 0x100000;
// @image holds every segment at its offset from the lowest one; past this
// span a global (and 32-bit RIP-relative offsets into it) is not practical.
constexpr std::uint64_t kMaxImageSpan = 1ull << 31;
// Recursion limit of the provenance walks over address arithmetic.
constexpr int kMaxProvenanceDepth = 16;
// Bytes scanned for a NUL-terminated string when naming data.
constexpr std::size_t kMaxStringScan = 512;
// Stack frames are kept 16-byte aligned (x86-64 and AArch64 ABIs).
constexpr std::uint64_t kStackAlign = 16;
std::uint64_t align_stack(std::uint64_t bytes) { return (bytes + kStackAlign - 1) & ~(kStackAlign - 1); }

std::vector<std::uint32_t> named(const arch::RegisterFile &file, std::initializer_list<std::string_view> names) {
    std::vector<std::uint32_t> out;
    for (std::string_view name : names)
        if (auto reg = file.find(name)) out.push_back(*reg);
    return out;
}

// Registers a call leaves undefined (the caller cannot rely on them).
std::vector<std::uint32_t> volatile_registers(CallingConv cc, const arch::RegisterFile &file) {
    switch (cc) {
    case CallingConv::Win64:
        return named(file, {"rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4",
                            "zmm5"});
    case CallingConv::SysV64:
        return named(file, {"rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11", "zmm0", "zmm1", "zmm2",
                            "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12",
                            "zmm13", "zmm14", "zmm15"});
    case CallingConv::Aapcs64: {
        std::vector<std::uint32_t> out;
        for (int i = 0; i <= 18; ++i)
            if (auto reg = file.find(std::format("x{}", i))) out.push_back(*reg);
        for (int i : {0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31})
            if (auto reg = file.find(std::format("v{}", i))) out.push_back(*reg);
        return out;
    }
    }
    return {};
}

class Cleaner {
public:
    Cleaner(llvm::LLVMContext &ctx, const discover::Program &program, const ProgramFacts &facts,
            const CleanOptions &options, llvm::Module &module)
        : ctx_(ctx), image_(program.image()), facts_(facts), options_(options),
          module_(module), file_(arch::RegisterFile::get(image_.arch())), layout_(ctx, file_),
          cc_(default_calling_convention(image_)), x86_(image_.arch() == Arch::X86_64) {
        int_args_ = argument_registers(cc_, file_);
        fp_args_ = float_argument_registers(cc_, file_);
        ret_ = return_register(cc_, file_);
        fret_ = float_return_register(cc_, file_);
        volatile_ = volatile_registers(cc_, file_);
        // Image addresses are told apart from small integers only when the
        // image sits away from zero (not an ELF shared object at base 0).
        std::uint64_t low = ~0ull;
        for (const image::Segment &segment : image_.segments()) low = std::min(low, segment.address);
        host_domain_ = low != ~0ull && low >= kMinHostDomainBase;
    }

    // The phase driver (see the file comment). The order matters:
    //   - calls are collected before the bodies are renamed and rewritten;
    //   - natives_ exists before make_icall, make_image_global (relocated slots
    //     pointing at a native hold its address) and convert_data_constants;
    //   - the State is promoted (O1) before memory is lowered, so stack
    //     addresses are visible as the stack alloca plus a constant;
    //   - @taroo.guest is created after O1 (which would drop it unused) and
    //     before convert_data_constants, which must skip it.
    Result<CleanProgram> run() {
        CleanProgram out;
        // 1. The state-passing bodies and their calls.
        index_bodies();
        collect_calls();
        for (const auto &[entry, body] : bodies_) body->setName("state." + lift::function_name(entry));
        make_placeholders();
        // 2. Native entries, then 3. native calls.
        declare_natives();
        make_icall();
        for (const auto &[entry, native] : natives_) define_native(entry, native);
        rewrite_calls();
        mark_bodies(out);
        // 4. Inline the conforming bodies and promote the State, so stack
        // addresses show as the stack alloca plus a constant...
        lift::optimize(module_, lift::OptLevel::O1);
        // 5. ...then turn guest memory accesses into loads and stores (the
        // optimizer dropped the helpers nothing used).
        to_ptr_ = module_.getFunction("taroo.ptr");
        make_image_global();
        // Without @image every image address would be dereferenced as a raw
        // host pointer (and @taroo.guest would be a plain inttoptr).
        if (image_global_.global == nullptr &&
            std::ranges::any_of(image_.segments(), [](const image::Segment &s) { return s.size != 0; }))
            return make_error(ErrorCode::Unsupported,
                              "clean: image segments span more than 2 GiB; cannot build @image");
        make_guest_helper();
        if (host_domain_) convert_data_constants();
        // 6. Memory accesses and the remaining runtime calls.
        lower_memory();
        lower_leftovers();
        // 7. Fold the MBA the guest carried (LLVM's InstCombine does not),
        // then optimize around the rewrites.
        if (options_.deobfuscate) (void)simplify_mba(module_);
        if (options_.optimize) optimize_to_fixpoint();
        name_data();

        std::string errors;
        llvm::raw_string_ostream stream(errors);
        if (llvm::verifyModule(module_, &stream))
            return make_error(ErrorCode::Internal, "clean module does not verify: " + errors.substr(0, 400));
        return out;
    }

private:
    // ── phases of run() ──
    // State-passing bodies: sub_<entry> definitions (renamed state.sub_<entry>
    // by run(), so the native entries can take the names).
    void index_bodies() {
        for (llvm::Function &fn : module_) {
            std::uint64_t entry = 0;
            if (fn.isDeclaration() || !fn.getName().starts_with("sub_") ||
                fn.getName().drop_front(4).getAsInteger(16, entry))
                continue;
            bodies_[entry] = &fn;
            body_entry_[&fn] = entry;
        }
    }

    // A native entry for every lifted function with a signature; conforming_
    // records which may be called natively (and inlined into their entry).
    void declare_natives() {
        for (const auto &[entry, f] : facts_.functions) {
            if (!bodies_.contains(entry) || !f.signature) continue;
            Signature sig = *f.signature;
            // A variadic function takes more than its fixed parameters: on
            // Win64 its native entry takes the machine's view (every register
            // position and the stack slots callers fill); elsewhere calls to
            // it keep passing the whole register state.
            bool expanded = !sig.variadic || expand_variadic(sig);
            // Registers passed on to a callee no one can see travel too. A
            // vector argument register carries a float or double (Win64 and
            // SysV pass wider vectors by reference or on the stack): its low
            // 64 bits.
            for (std::uint32_t reg : sig.forwarded) {
                Param p;
                p.reg = reg;
                p.kind = std::ranges::contains(fp_args_, reg) ? ParamKind::Float : ParamKind::Int;
                p.bits = 64;
                sig.params.push_back(p);
            }
            native_sigs_[entry] = sig;
            natives_[entry] = declare_native(entry, f);
            conforming_[entry] = f.abi_conforming && expanded;
        }
    }

    // Bodies behind a native entry become internal: a conforming one is
    // inlined into its entry (its State then promoted to SSA); the others
    // stay out of line, keeping their State.
    void mark_bodies(CleanProgram &out) {
        for (const auto &[entry, native] : natives_) {
            llvm::Function *body = bodies_.at(entry);
            body->setLinkage(llvm::Function::InternalLinkage);
            if (conforming_[entry]) {
                body->addFnAttr(llvm::Attribute::AlwaysInline);
                out.native.push_back(entry);
            } else {
                body->addFnAttr(llvm::Attribute::NoInline);
                out.state_kept.push_back(entry);
            }
            out.names[entry] = native->getName().str();
        }
    }

    // O2, then rounds of fold-and-reoptimize. Folding a read-only load can
    // expose another constant address (a table read through a table), and
    // rebasing inttoptr into GEPs off @image lets LLVM see through the
    // arithmetic. A round stops the loop when it finds nothing to fold or
    // rebase, or when it only rebased and the module did not shrink.
    void optimize_to_fixpoint() {
        constexpr int kMaxFoldRounds = 8;
        lift::optimize(module_, lift::OptLevel::O2);
        std::size_t size = module_.getInstructionCount();
        for (int round = 0; round < kMaxFoldRounds; ++round) {
            const bool rebased = rebase_int_pointers();
            const bool folded = fold_readonly_loads();
            if (!rebased && !folded) break;
            lift::optimize(module_, lift::OptLevel::O2);
            const std::size_t new_size = module_.getInstructionCount();
            if (!folded && new_size >= size) break; // only rebasing, and it gained nothing
            size = new_size;
        }
    }

    // ── naming the data the code refers to ──
    // Each image address the code takes (`gep @image, C`) becomes a named
    // alias into @image — the same address, so pointer identity and
    // arithmetic are unchanged: a string literal by its text (str. / wstr.
    // for UTF-16), a data export or symbol by its name, anything else by its
    // address (data_ for writable memory, rdata_ for read-only).
    static std::string sanitize(std::string_view text, std::size_t limit = 40) {
        std::string out;
        for (char c : text) {
            if (out.size() >= limit) break;
            bool word = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
            if (word)
                out += c;
            else if (!out.empty() && out.back() != '_')
                out += '_';
        }
        while (!out.empty() && out.back() == '_') out.pop_back();
        return out;
    }

    // The bytes at `address` (the segment's file bytes, zeros past them).
    std::vector<std::uint8_t> image_bytes(std::uint64_t address, std::size_t count) const {
        std::vector<std::uint8_t> out;
        for (const image::Segment &segment : image_.segments()) {
            if (!segment.contains(address)) continue;
            for (std::uint64_t at = address; at < segment.end() && out.size() < count; ++at) {
                std::uint64_t index = at - segment.address;
                out.push_back(index < segment.data.size() ? segment.data[index] : 0);
            }
            break;
        }
        return out;
    }

    // A NUL-terminated string at `address`: ASCII (`wide` false) or UTF-16.
    std::optional<std::string> string_at(std::uint64_t address, bool wide) const {
        std::vector<std::uint8_t> bytes = image_bytes(address, kMaxStringScan);
        std::string text;
        std::size_t step = wide ? 2 : 1;
        for (std::size_t i = 0; i + step <= bytes.size(); i += step) {
            std::uint8_t c = bytes[i];
            if (wide && bytes[i + 1] != 0) return std::nullopt;
            if (c == 0) return text.size() >= 3 ? std::optional(text) : std::nullopt;
            if ((c < 0x20 || c > 0x7e) && c != '\t' && c != '\n' && c != '\r') return std::nullopt;
            text += static_cast<char>(c);
        }
        return std::nullopt;
    }

    std::string data_name(std::uint64_t address, const std::map<std::uint64_t, std::string> &symbols) const {
        if (auto symbol = symbols.find(address); symbol != symbols.end()) {
            std::string name = sanitize(symbol->second, 64);
            if (!name.empty()) return name;
        }
        bool writable = true;
        for (const image::Segment &segment : image_.segments())
            if (segment.contains(address)) writable = image::has(segment.perms, image::Perm::Write);
        if (!writable && !image_.is_executable(address)) {
            for (bool wide : {false, true})
                if (auto text = string_at(address, wide)) {
                    std::string name = sanitize(*text);
                    if (!name.empty()) return std::format("{}.{}", wide ? "wstr" : "str", name);
                }
        }
        return std::format("{}_{:x}", writable ? "data" : "rdata", address);
    }

    void name_data() {
        llvm::GlobalVariable *image = image_global_.global;
        if (image == nullptr) return;
        const llvm::DataLayout &layout = module_.getDataLayout();
        std::map<std::uint64_t, std::string> symbols;
        for (const image::Export &e : image_.exports())
            if (!e.name.empty() && e.address != 0 && !image_.is_executable(e.address)) symbols[e.address] = e.name;
        for (const image::Symbol &s : image_.symbols())
            if (s.kind == image::SymbolKind::Data && !s.name.empty()) symbols.try_emplace(s.address, s.name);
        // `gep @image, C` with C > 0: the offset C.
        auto offset_of = [&](const llvm::Constant *c) -> std::optional<std::uint64_t> {
            const auto *gep = llvm::dyn_cast<llvm::GEPOperator>(c);
            if (gep == nullptr || gep->getPointerOperand() != image) return std::nullopt;
            llvm::APInt offset(64, 0);
            if (!gep->accumulateConstantOffset(layout, offset) || offset.isNegative() || offset.isZero() ||
                offset.getZExtValue() >= image_global_.size)
                return std::nullopt;
            return offset.getZExtValue();
        };
        std::map<std::uint64_t, llvm::GlobalAlias *> aliases;
        auto alias_for = [&](std::uint64_t offset) {
            auto [it, inserted] = aliases.try_emplace(offset, nullptr);
            if (inserted) {
                llvm::Constant *target = llvm::ConstantExpr::getInBoundsGetElementPtr(
                    llvm::Type::getInt8Ty(ctx_), image, llvm::ConstantInt::get(i64(), offset));
                it->second = llvm::GlobalAlias::create(llvm::Type::getInt8Ty(ctx_), 0,
                                                       llvm::GlobalValue::PrivateLinkage,
                                                       data_name(image_global_.address + offset, symbols), target,
                                                       &module_);
            }
            return it->second;
        };
        for (llvm::Function &fn : module_)
            for (llvm::Instruction &inst : llvm::instructions(fn))
                for (llvm::Use &use : inst.operands()) {
                    auto *expr = llvm::dyn_cast<llvm::ConstantExpr>(use.get());
                    if (expr == nullptr) continue;
                    if (auto offset = offset_of(expr)) {
                        use.set(alias_for(*offset));
                    } else if (expr->getOpcode() == llvm::Instruction::PtrToInt) {
                        if (auto inner = offset_of(llvm::cast<llvm::Constant>(expr->getOperand(0))))
                            use.set(llvm::ConstantExpr::getPtrToInt(alias_for(*inner), expr->getType()));
                    }
                }
    }

    // ── stack addresses through integers ──
    // Guest code computes addresses as integers; where the optimizer has
    // reduced one to a known object's address plus a constant
    // (`inttoptr(ptrtoint(%stack) + 24)`, a va_list walk once inlined), it is
    // a pointer into that object again: a GEP, which SROA can promote. LLVM
    // keeps the inttoptr (it cannot assume the provenance); in the clean IR
    // every such integer derives from the function's own stack (or the image).
    static std::optional<std::pair<llvm::Value *, std::int64_t>> int_pointer(llvm::Value *v, int depth = 0) {
        if (depth > kMaxProvenanceDepth) return std::nullopt;
        if (auto *cast = llvm::dyn_cast<llvm::PtrToIntInst>(v)) return std::pair{cast->getOperand(0), std::int64_t{0}};
        if (auto *expr = llvm::dyn_cast<llvm::ConstantExpr>(v);
            expr && expr->getOpcode() == llvm::Instruction::PtrToInt)
            return std::pair{expr->getOperand(0), std::int64_t{0}};
        auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(v);
        if (binary == nullptr) return std::nullopt;
        auto *constant = llvm::dyn_cast<llvm::ConstantInt>(binary->getOperand(1));
        if (constant == nullptr) return std::nullopt;
        std::int64_t c = constant->getSExtValue();
        auto base = int_pointer(binary->getOperand(0), depth + 1);
        if (!base) return std::nullopt;
        switch (binary->getOpcode()) {
        case llvm::Instruction::Add: base->second += c; return base;
        case llvm::Instruction::Sub: base->second -= c; return base;
        default: return std::nullopt;
        }
    }

    // Replaces each `inttoptr` whose integer is a stack alloca's or @image's
    // address plus a constant (see int_pointer) with a GEP off that object.
    // Returns whether any was replaced.
    bool rebase_int_pointers() {
        bool changed = false;
        for (llvm::Function &fn : module_)
            for (llvm::Instruction &inst : llvm::make_early_inc_range(llvm::instructions(fn))) {
                auto *cast = llvm::dyn_cast<llvm::IntToPtrInst>(&inst);
                if (cast == nullptr) continue;
                auto source = int_pointer(cast->getOperand(0));
                if (!source) continue;
                const llvm::Value *object = llvm::getUnderlyingObject(source->first);
                if (!llvm::isa<llvm::AllocaInst>(object) && object != image_global_.global) continue;
                llvm::IRBuilder<> b(cast);
                llvm::Value *pointer = b.CreateGEP(b.getInt8Ty(), source->first, b.getInt64(source->second));
                cast->replaceAllUsesWith(pointer);
                cast->eraseFromParent();
                changed = true;
            }
        return changed;
    }

    // ── read-only memory ──
    // A load from non-writable image memory at a constant offset reads what
    // the image holds: the program cannot write there (natively it would
    // fault). Excluded is what the loader writes despite read-only pages:
    // import slots (the IAT often lives in .rdata) and .00cfg (the Control
    // Flow Guard check pointer).
    bool fold_readonly_loads() {
        if (image_global_.global == nullptr || !image_global_.global->hasInitializer()) return false;
        llvm::Constant *init = image_global_.global->getInitializer();
        const llvm::DataLayout &layout = module_.getDataLayout();
        auto readonly = [&](std::uint64_t address, std::uint64_t size) {
            for (const image::Segment &segment : image_.segments())
                if (segment.contains(address))
                    return address + size <= segment.end() && !image::has(segment.perms, image::Perm::Write) &&
                           segment.name != ".00cfg";
            return false;
        };
        auto loader_written = [&](std::uint64_t address, std::uint64_t size) {
            for (std::uint64_t slot = address & ~7ull; slot < address + size; slot += 8)
                if (image_.import_at_slot(slot) != nullptr) return true;
            return false;
        };
        bool changed = false;
        for (llvm::Function &fn : module_)
            for (llvm::Instruction &inst : llvm::make_early_inc_range(llvm::instructions(fn))) {
                auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst);
                if (load == nullptr || !load->isSimple()) continue;
                llvm::Type *type = load->getType();
                if (!type->isIntegerTy() && !type->isPointerTy() && !type->isFloatingPointTy()) continue;
                llvm::APInt offset(64, 0);
                const llvm::Value *base =
                    load->getPointerOperand()->stripAndAccumulateConstantOffsets(layout, offset, true);
                if (base != image_global_.global || offset.isNegative()) continue;
                std::uint64_t at = offset.getZExtValue(), size = layout.getTypeStoreSize(type);
                if (at + size > image_global_.size) continue;
                std::uint64_t address = image_global_.address + at;
                if (!readonly(address, size) || loader_written(address, size)) continue;
                if (llvm::Constant *value = llvm::ConstantFoldLoadFromConst(init, type, offset, layout)) {
                    load->replaceAllUsesWith(value);
                    load->eraseFromParent();
                    changed = true;
                    ++folded_loads_;
                }
            }
        if (std::getenv("TAROO_DEBUG_FOLD")) std::fprintf(stderr, "fold: %zu read-only loads\n", folded_loads_);
        return changed;
    }

    // ── types ──
    llvm::Type *type_of(const Param &p) const {
        switch (p.kind) {
        case ParamKind::Float: return p.bits == 32 ? llvm::Type::getFloatTy(ctx_) : llvm::Type::getDoubleTy(ctx_);
        case ParamKind::Vector: return llvm::FixedVectorType::get(llvm::Type::getInt64Ty(ctx_), 2);
        case ParamKind::Int: break;
        }
        if (p.pointer) return ptr_type();
        return llvm::IntegerType::get(ctx_, p.bits);
    }
    llvm::PointerType *ptr_type() const { return llvm::PointerType::getUnqual(ctx_); }
    llvm::Type *i64() const { return llvm::Type::getInt64Ty(ctx_); }

    llvm::FunctionType *native_type(const Signature &sig) const {
        std::vector<llvm::Type *> params;
        for (const Param &p : sig.params) params.push_back(type_of(p));
        llvm::Type *ret = sig.ret ? type_of(*sig.ret) : llvm::Type::getVoidTy(ctx_);
        return llvm::FunctionType::get(ret, params, false);
    }

    // ── guest memory in the IR before lowering: the runtime's calls ──
    llvm::Value *guest_read(llvm::IRBuilderBase &b, unsigned bits, llvm::Value *address) {
        return b.CreateCall(rt::read(module_, bits), {llvm::ConstantPointerNull::get(ptr_type()), address});
    }
    void guest_write(llvm::IRBuilderBase &b, llvm::Value *address, llvm::Value *value) {
        unsigned bits = value->getType()->getIntegerBitWidth();
        b.CreateCall(rt::write(module_, bits), {llvm::ConstantPointerNull::get(ptr_type()), address, value});
    }

    // A value of `p`'s type from the i64 guest value `raw`.
    llvm::Value *from_raw(llvm::IRBuilderBase &b, const Param &p, llvm::Value *raw) {
        llvm::Type *type = type_of(p);
        if (type->isPointerTy()) return b.CreateCall(to_ptr_, {raw});
        if (type->isFloatingPointTy())
            return b.CreateBitCast(b.CreateTrunc(raw, b.getIntNTy(type->getPrimitiveSizeInBits())), type);
        if (type->isVectorTy()) return b.CreateInsertElement(llvm::PoisonValue::get(type), raw, b.getInt64(0));
        return b.CreateTrunc(raw, type);
    }
    // The i64 guest value of `v` (a native argument or result).
    llvm::Value *to_raw(llvm::IRBuilderBase &b, llvm::Value *v) {
        llvm::Type *type = v->getType();
        if (type->isPointerTy()) return b.CreatePtrToInt(v, i64());
        if (type->isFloatingPointTy())
            return b.CreateZExt(b.CreateBitCast(v, b.getIntNTy(type->getPrimitiveSizeInBits())), i64());
        if (type->isVectorTy()) return b.CreateExtractElement(v, b.getInt64(0));
        return b.CreateZExt(v, i64());
    }

    // The guest address of stack parameter `p` for entry stack pointer `sp`.
    static llvm::Value *stack_slot(llvm::IRBuilderBase &b, llvm::Value *sp, const Param &p) {
        return b.CreateAdd(sp, b.getInt64(static_cast<std::uint64_t>(*p.stack_offset)));
    }

    // `p` from a State (at a call: the callee's entry stack pointer is `sp`).
    llvm::Value *load_param(llvm::IRBuilderBase &b, llvm::Value *state, const Param &p, llvm::Value *sp) {
        if (p.stack_offset) return from_raw(b, p, guest_read(b, 64, stack_slot(b, sp, p)));
        llvm::Type *type = type_of(p);
        llvm::Value *field = layout_.pointer(b, state, p.reg);
        if (type->isFloatingPointTy() || type->isVectorTy()) return b.CreateLoad(type, field);
        return from_raw(b, p, b.CreateLoad(i64(), field));
    }
    // `value` of `p` into a State (a native entry's parameters).
    void store_param(llvm::IRBuilderBase &b, llvm::Value *state, const Param &p, llvm::Value *value, llvm::Value *sp) {
        if (p.stack_offset) {
            guest_write(b, stack_slot(b, sp, p), to_raw(b, value));
            return;
        }
        llvm::Value *field = layout_.pointer(b, state, p.reg);
        if (value->getType()->isFloatingPointTy() || value->getType()->isVectorTy()) {
            b.CreateStore(value, field);
            return;
        }
        b.CreateStore(to_raw(b, value), field);
    }

    // ── the image ──
    // @image: one packed global holding every segment at its offset from the
    // lowest one, so addresses computed across sections (the image base plus
    // an RVA) stay inside it. Leaves image_global_ empty when the segments
    // span more than kMaxImageSpan.
    void make_image_global() {
        if (image_.segments().empty()) return;
        std::uint64_t low = ~0ull, high = 0;
        for (const image::Segment &segment : image_.segments()) {
            if (segment.size == 0) continue;
            low = std::min(low, segment.address);
            high = std::max(high, segment.address + segment.size);
        }
        if (low >= high || high - low > kMaxImageSpan) return;
        std::vector<std::uint8_t> bytes(high - low, 0);
        for (const image::Segment &segment : image_.segments())
            std::copy_n(segment.data.data(), std::min<std::size_t>(segment.data.size(), segment.size),
                        bytes.begin() + static_cast<std::ptrdiff_t>(segment.address - low));
        // Relocated pointer slots hold their relocated guest value; with
        // host-domain data, those that point at data hold its host address.
        // (slot offset, value): a data offset in the image, or a native
        // function's entry (as the guest entry with the high bit marking it).
        std::vector<std::pair<std::uint64_t, std::uint64_t>> data_slots;
        constexpr std::uint64_t kNative = 1ull << 63;
        for (const auto &[slot, value] : image_.pointers()) {
            if (slot < low || slot + 8 > high) continue;
            for (unsigned i = 0; i < 8; ++i) bytes[slot - low + i] = static_cast<std::uint8_t>(value >> (8 * i));
            if (!host_domain_ || (!data_slots.empty() && slot - low < data_slots.back().first + 8)) continue;
            if (natives_.contains(value))
                data_slots.emplace_back(slot - low, value | kNative);
            else if (value >= low && value < high && !image_.is_executable(value))
                data_slots.emplace_back(slot - low, value - low);
        }
        // Pieces: byte runs between the data-pointer slots.
        std::vector<llvm::Type *> types;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> runs; // [begin, end) of byte runs
        std::uint64_t at = 0;
        for (const auto &[slot, value] : data_slots) {
            if (slot > at) {
                runs.emplace_back(at, slot);
                types.push_back(llvm::ArrayType::get(llvm::Type::getInt8Ty(ctx_), slot - at));
            }
            types.push_back(i64());
            at = slot + 8;
        }
        if (at < bytes.size()) {
            runs.emplace_back(at, bytes.size());
            types.push_back(llvm::ArrayType::get(llvm::Type::getInt8Ty(ctx_), bytes.size() - at));
        }
        auto *type = llvm::StructType::get(ctx_, types, /*isPacked=*/true);
        auto *global = new llvm::GlobalVariable(module_, type, false, llvm::GlobalValue::InternalLinkage, nullptr,
                                                "image");
        global->setAlignment(llvm::Align(4096));
        image_global_ = {low, high - low, global};
        std::vector<llvm::Constant *> pieces;
        std::size_t run = 0, slot_index = 0;
        at = 0;
        while (at < bytes.size()) {
            if (slot_index < data_slots.size() && data_slots[slot_index].first == at) {
                std::uint64_t value = data_slots[slot_index].second;
                pieces.push_back(value & kNative
                                     ? llvm::ConstantExpr::getPtrToInt(natives_.at(value & ~kNative), i64())
                                     : image_address(value));
                at += 8;
                ++slot_index;
                continue;
            }
            auto [begin, end] = runs[run++];
            pieces.push_back(llvm::ConstantDataArray::get(
                ctx_, llvm::ArrayRef<std::uint8_t>(bytes.data() + begin, bytes.data() + end)));
            at = end;
        }
        global->setInitializer(llvm::ConstantStruct::get(type, pieces));
    }

    // `ptrtoint (gep @image, offset)`: the host address of an image offset.
    llvm::Constant *image_address(std::uint64_t offset) const {
        llvm::Constant *place = llvm::ConstantExpr::getGetElementPtr(
            llvm::Type::getInt8Ty(ctx_), image_global_.global, llvm::ConstantInt::get(i64(), offset));
        return llvm::ConstantExpr::getPtrToInt(place, i64());
    }

    // Image data addresses in code become host addresses, so memory and
    // parameters only ever hold host addresses and a loaded pointer needs
    // no mapping. Code addresses stay guest (the dispatch switches compare
    // them); so do the constants that compute a jump target (a switch
    // condition), and memory-access addresses (placed directly).
    void convert_data_constants() {
        std::set<const llvm::Use *> keep;
        std::function<void(llvm::Value *, int)> protect = [&](llvm::Value *v, int depth) {
            auto *inst = llvm::dyn_cast<llvm::Instruction>(v);
            if (inst == nullptr || depth > kMaxProvenanceDepth || llvm::isa<llvm::CallInst>(inst) ||
                llvm::isa<llvm::LoadInst>(inst))
                return;
            for (llvm::Use &use : inst->operands()) {
                if (llvm::isa<llvm::ConstantInt>(use.get()))
                    keep.insert(&use);
                else
                    protect(use.get(), depth + 1);
            }
        };
        for (llvm::Function &fn : module_)
            for (llvm::BasicBlock &block : fn)
                if (auto *sw = llvm::dyn_cast<llvm::SwitchInst>(block.getTerminator())) protect(sw->getCondition(), 0);

        for (llvm::Function &fn : module_) {
            if (fn.isDeclaration() || &fn == guest_) continue;
            for (llvm::BasicBlock &block : fn)
                for (llvm::Instruction &inst : block) {
                    // Switch cases compare guest addresses and must stay
                    // plain integers.
                    if (llvm::isa<llvm::SwitchInst>(inst)) continue;
                    auto *call = llvm::dyn_cast<llvm::CallInst>(&inst);
                    if (call && call->getCalledFunction() && call->getCalledFunction()->isIntrinsic()) continue;
                    bool access = call && call->getCalledFunction() &&
                                  call->getCalledFunction()->getName().starts_with("__taroo_");
                    for (llvm::Use &use : inst.operands()) {
                        auto *c = llvm::dyn_cast<llvm::ConstantInt>(use.get());
                        if (c == nullptr || c->getBitWidth() != 64 || keep.contains(&use)) continue;
                        if (access && use.getOperandNo() == 1) continue; // an access address: placed directly
                        std::uint64_t value = c->getZExtValue();
                        // A function's address taken (stored, passed on,
                        // returned): its native entry, callable from native
                        // code; the dispatch takes both forms.
                        if (auto native = natives_.find(value); native != natives_.end()) {
                            if (call && call->getCalledFunction() == icall_ && use.getOperandNo() == 0) continue;
                            use.set(llvm::ConstantExpr::getPtrToInt(native->second, i64()));
                            continue;
                        }
                        // `x - &global` reaches here folded to `x + -address`.
                        const bool negated = inst.getOpcode() == llvm::Instruction::Add &&
                                             image_containing(value) == nullptr &&
                                             image_containing(0 - value) != nullptr;
                        if (negated) value = 0 - value;
                        if (image_containing(value) == nullptr || image_.is_executable(value)) continue;
                        llvm::Constant *address = image_address(value - image_global_.address);
                        use.set(negated ? llvm::ConstantExpr::getNeg(address) : address);
                    }
                }
        }
    }

    // @image and the guest range it mirrors: guest address `address + k`
    // is byte k of `global`.
    struct ImageGlobal {
        std::uint64_t address = 0; // lowest segment's guest address
        std::uint64_t size = 0;
        llvm::GlobalVariable *global = nullptr; // null when there is no @image
    };
    // &image_global_ when `address` is a guest address inside @image.
    const ImageGlobal *image_containing(std::uint64_t address) const {
        if (image_global_.global != nullptr && address >= image_global_.address &&
            address - image_global_.address < image_global_.size)
            return &image_global_;
        return nullptr;
    }

    // Placeholder for guest values becoming pointers, resolved once the
    // State is promoted (see lower_memory): a pointer that came in as a
    // pointer stays that pointer.
    void make_placeholders() {
        to_ptr_ = llvm::Function::Create(llvm::FunctionType::get(ptr_type(), {i64()}, false),
                                         llvm::Function::ExternalLinkage, "taroo.ptr", module_);
        to_ptr_->setDoesNotAccessMemory();
        to_ptr_->setDoesNotThrow();
        to_ptr_->setWillReturn();
    }

    // `ptr @taroo.guest(i64 address)`: an image address's place in @image;
    // any other value is a host address.
    void make_guest_helper() {
        guest_ = llvm::Function::Create(llvm::FunctionType::get(ptr_type(), {i64()}, false),
                                        llvm::Function::InternalLinkage, "taroo.guest", module_);
        // Kept out of line: a dynamic address reads as one call, not a
        // chain of range checks (constant and stack addresses never get here).
        guest_->addFnAttr(llvm::Attribute::NoInline);
        guest_->addFnAttr(llvm::Attribute::WillReturn);
        guest_->addFnAttr(llvm::Attribute::NoUnwind);
        guest_->setDoesNotAccessMemory();
        llvm::IRBuilder<> b(llvm::BasicBlock::Create(ctx_, "entry", guest_));
        llvm::Value *address = guest_->getArg(0);
        if (const ImageGlobal &image = image_global_; image.global != nullptr) {
            llvm::Value *offset = b.CreateSub(address, b.getInt64(image.address));
            auto *hit = llvm::BasicBlock::Create(ctx_, "image", guest_);
            auto *other = llvm::BasicBlock::Create(ctx_, "host", guest_);
            b.CreateCondBr(b.CreateICmpULT(offset, b.getInt64(image.size)), hit, other);
            llvm::IRBuilder<> hb(hit);
            hb.CreateRet(hb.CreateGEP(hb.getInt8Ty(), image.global, offset));
            b.SetInsertPoint(other);
        }
        b.CreateRet(b.CreateIntToPtr(address, ptr_type()));
    }

    // ── native entries ──
    llvm::Function *declare_native(std::uint64_t entry, const FunctionFacts &f) {
        std::string name = f.name.empty() ? lift::function_name(entry) : f.name;
        if (module_.getFunction(name) != nullptr) name += std::format(".{:x}", entry);
        return llvm::Function::Create(native_type(native_sigs_.at(entry)), llvm::Function::ExternalLinkage, name,
                                      module_);
    }

    // A Win64 variadic function as the machine sees it: its fixed parameters,
    // then the remaining register positions (a variadic argument travels in
    // the integer register, a float in both it and the vector register), then
    // every stack slot up to the highest one a call site writes. The body's
    // own prologue spills the registers to the home area for va_arg.
    bool expand_variadic(Signature &sig) const {
        if (cc_ != CallingConv::Win64) return false;
        std::vector<Param> registers, stack;
        for (const Param &p : sig.params) (p.stack_offset ? stack : registers).push_back(p);
        for (std::size_t i = registers.size(); i < int_args_.size(); ++i) {
            Param p;
            p.reg = int_args_[i];
            p.bits = 64;
            registers.push_back(p);
        }
        // Stack slots are 8 bytes each.
        std::int64_t next = static_cast<std::int64_t>(kWin64FirstStackArg);
        for (const Param &p : stack) next = std::max(next, *p.stack_offset + 8);
        for (; next <= sig.variadic_stack_top; next += 8) {
            Param p;
            p.bits = 64;
            p.stack_offset = next;
            stack.push_back(p);
        }
        sig.params = std::move(registers);
        sig.params.insert(sig.params.end(), stack.begin(), stack.end());
        return true;
    }

    // Stack bytes a native entry reserves above its entry stack pointer:
    // the return address (x86-64), home space (Win64), stack parameters.
    std::uint64_t above_entry(const Signature &sig) const {
        std::uint64_t top = return_address_bytes();
        if (cc_ == CallingConv::Win64) top = kWin64FirstStackArg;
        for (const Param &p : sig.params)
            if (p.stack_offset) top = std::max<std::uint64_t>(top, static_cast<std::uint64_t>(*p.stack_offset) + 8);
        return top;
    }

    // Bytes a call pushes for the return address (0 when it goes in a register).
    std::uint64_t return_address_bytes() const { return x86_ ? kX86ReturnAddressBytes : 0; }
    // A function's frame below its entry stack pointer (FunctionFacts::frame_bytes, never negative).
    static std::uint64_t frame_of(const FunctionFacts &f) {
        return static_cast<std::uint64_t>(std::max<std::int64_t>(f.frame_bytes, 0));
    }

    // A call from a lifted body that rewrite_calls leaves state-passing: the
    // callee is a lifted body without a conforming native entry (and not a
    // stack probe or dispatch thunk, which are rewritten by their meaning).
    // It shares its caller's State, so its frame grows down the caller's
    // stack alloca; a call to a conforming native gets its own alloca.
    bool stays_state_passing(std::uint64_t callee) const {
        if (!bodies_.contains(callee)) return false;
        if (auto f = facts_.functions.find(callee); f != facts_.functions.end()) {
            using Helper = FunctionFacts::Helper;
            if (f->second.helper == Helper::StackProbe || f->second.helper == Helper::DispatchThunk) return false;
        }
        auto conforming = conforming_.find(callee);
        return !natives_.contains(callee) || conforming == conforming_.end() || !conforming->second;
    }

    // Stack bytes below `entry`'s own frame used by the state-passing
    // callees it reaches; see analysis::state_callee_stack.
    std::uint64_t state_callee_stack(std::uint64_t entry) {
        const std::uint64_t home = cc_ == CallingConv::Win64 ? kWin64HomeSpace : 0;
        return analysis::state_callee_stack(
            facts_, entry, [this](std::uint64_t callee) { return stays_state_passing(callee); },
            return_address_bytes() + home, callee_stack_);
    }

    // The native entry `native` of `entry`:
    //
    //   %state = alloca State (zeroed)        ; registers of this activation
    //   %stack = alloca [below + above x i8]  ; its guest stack
    //   SP     = %stack + below (- return address on x86-64)
    //   store the parameters into their registers / stack slots
    //   call @state.sub_<entry>(%state, null)
    //   ret the result register
    void define_native(std::uint64_t entry, llvm::Function *native) {
        const FunctionFacts &f = facts_.functions.at(entry);
        const Signature &sig = native_sigs_.at(entry);
        llvm::Function *body = bodies_.at(entry);
        llvm::IRBuilder<> b(llvm::BasicBlock::Create(ctx_, "entry", native));
        llvm::Value *state = b.CreateAlloca(layout_.type(), nullptr, "state");
        b.CreateMemSet(state, b.getInt8(0), layout_.size(), llvm::MaybeAlign(16));
        // Code run natively reaches thread-local data through the host thread's
        // segment base. A Win64 image's gs base is the TEB, whose self pointer
        // is gs:[0x30].
        if (x86_ && cc_ == CallingConv::Win64) {
            llvm::Value *self = llvm::ConstantExpr::getIntToPtr(b.getInt64(kTebSelfOffset),
                                                                llvm::PointerType::get(ctx_, kGsAddressSpace));
            b.CreateStore(b.CreateLoad(i64(), self, "teb"), layout_.pointer(b, state, *file_.find("gs_base")));
        }
        // The frame, what the state-passing callees it reaches use below it,
        // then the slack; at least the return-address slot, so the entry
        // stack pointer never lies below the alloca.
        const std::uint64_t used = frame_of(f) + state_callee_stack(entry);
        const std::uint64_t below =
            align_stack(used + std::max<std::uint64_t>(options_.stack_slack, return_address_bytes()));
        const std::uint64_t size = below + align_stack(above_entry(sig));
        llvm::Value *stack = b.CreateAlloca(llvm::ArrayType::get(b.getInt8Ty(), size), nullptr, "stack");
        llvm::cast<llvm::AllocaInst>(stack)->setAlignment(llvm::Align(kStackAlign));
        // x86-64 entry SP is 8 below a 16-byte boundary (the return address).
        llvm::Value *entry_sp = b.CreatePtrToInt(
            b.CreateConstGEP1_64(b.getInt8Ty(), stack, below - return_address_bytes()), i64());
        b.CreateStore(entry_sp, layout_.pointer(b, state, file_.stack_pointer()));
        if (x86_) guest_write(b, entry_sp, b.getInt64(0)); // return-address slot
        for (std::size_t i = 0; i < sig.params.size(); ++i)
            store_param(b, state, sig.params[i], native->getArg(static_cast<unsigned>(i)), entry_sp);
        b.CreateCall(body, {state, llvm::ConstantPointerNull::get(ptr_type())});
        if (!sig.ret) {
            b.CreateRetVoid();
            return;
        }
        b.CreateRet(load_param(b, state, *sig.ret, entry_sp));
    }

    // ── calls ──
    void collect_calls() {
        for (llvm::Function &fn : module_) {
            if (!body_entry_.contains(&fn)) continue;
            for (llvm::BasicBlock &block : fn)
                for (llvm::Instruction &inst : block)
                    if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) calls_.push_back(call);
        }
    }

    // The result of a native call into the State, the volatile registers
    // undefined (but for return registers the callee keeps), and the
    // callee's return popping its return address.
    void after_native_call(llvm::IRBuilderBase &b, llvm::Value *state, const Signature &sig, llvm::Value *result,
                           llvm::Value *sp) {
        const std::optional<Param> &ret = sig.ret;
        for (std::uint32_t reg : volatile_)
            if (!std::ranges::contains(sig.preserved_results, reg))
                b.CreateStore(llvm::PoisonValue::get(layout_.field_type(reg)), layout_.pointer(b, state, reg));
        if (ret && result != nullptr) {
            Param where = *ret;
            if (where.kind == ParamKind::Int) where.reg = ret_;
            else where.reg = fret_;
            store_param(b, state, where, result, sp);
        }
        pop_return_address(b, state, sp);
    }

    // SP = `sp` (the callee's entry SP) plus the return address its `ret`
    // pops (x86-64; AArch64 returns through x30 and leaves SP alone).
    void pop_return_address(llvm::IRBuilderBase &b, llvm::Value *state, llvm::Value *sp) {
        if (!x86_) return;
        b.CreateStore(b.CreateAdd(sp, b.getInt64(kX86ReturnAddressBytes)),
                      layout_.pointer(b, state, file_.stack_pointer()));
    }

    void rewrite_call(llvm::CallInst *call, const Signature &sig, llvm::FunctionCallee target) {
        llvm::IRBuilder<> b(call);
        llvm::Value *state = call->getArgOperand(0);
        llvm::Value *mem = call->getArgOperand(1);
        llvm::Value *sp = b.CreateLoad(i64(), layout_.pointer(b, state, file_.stack_pointer()));
        std::vector<llvm::Value *> args;
        for (const Param &p : sig.params) args.push_back(load_param(b, state, p, sp));
        llvm::Value *result = b.CreateCall(target, args);
        after_native_call(b, state, sig, sig.ret ? result : nullptr, sp);
        if (!call->getType()->isVoidTy()) call->replaceAllUsesWith(mem);
        call->eraseFromParent();
    }

    // A signature for a callee nothing is known about: every integer
    // argument register, an integer result.
    Signature default_signature() const {
        Signature sig;
        sig.cc = cc_;
        for (std::uint32_t reg : int_args_) {
            Param p;
            p.reg = reg;
            p.bits = 64;
            sig.params.push_back(p);
        }
        Param r;
        r.reg = ret_;
        r.bits = 64;
        sig.ret = r;
        return sig;
    }

    // A Win64 callee takes its first four arguments positionally (rcx/xmm0,
    // rdx/xmm1, ...) and reads only what its prototype has. Passing every
    // position costs nothing and keeps an argument the call-site evidence
    // missed (a register set before an earlier call, a merged store).
    void pad_register_params(Signature &sig) const {
        std::vector<Param> registers(int_args_.size());
        std::vector<Param> stack;
        std::vector<bool> taken(int_args_.size(), false);
        for (const Param &p : sig.params) {
            if (p.stack_offset) {
                stack.push_back(p);
                continue;
            }
            for (std::size_t i = 0; i < int_args_.size(); ++i)
                if (p.reg == int_args_[i] || (i < fp_args_.size() && p.reg == fp_args_[i])) {
                    registers[i] = p;
                    taken[i] = true;
                }
        }
        for (std::size_t i = 0; i < int_args_.size(); ++i)
            if (!taken[i]) {
                registers[i].reg = int_args_[i];
                registers[i].bits = 64;
            }
        sig.params = std::move(registers);
        sig.params.insert(sig.params.end(), stack.begin(), stack.end());
    }

    void rewrite_calls() {
        const std::string call_indirect(rt::kCallIndirect);
        for (llvm::CallInst *call : calls_) {
            llvm::Function *callee = call->getCalledFunction();
            if (callee == nullptr) continue;
            llvm::StringRef name = callee->getName();
            if (auto body = body_entry_.find(callee); body != body_entry_.end()) {
                std::uint64_t entry = body->second;
                // Runtime helpers, by their meaning.
                switch (facts_.functions.at(entry).helper) {
                case FunctionFacts::Helper::StackProbe: drop_probe(call); continue;
                case FunctionFacts::Helper::DispatchThunk:
                    rewrite_indirect(call, load_register(call, ret_));
                    continue;
                default: break;
                }
                auto native = natives_.find(entry);
                if (native == natives_.end() || !conforming_[entry]) continue; // stays state-passing
                rewrite_call(call, native_sigs_.at(entry), native->second);
            } else if (name.starts_with("import.")) {
                std::string import = name.drop_front(7).str();
                Signature sig = default_signature();
                if (auto it = facts_.import_signatures.find(name.str()); it != facts_.import_signatures.end())
                    sig = it->second;
                // An import leaves whatever it returns in the result register,
                // read or not (a tail call passes it on).
                if (!sig.ret) {
                    Param r;
                    r.reg = ret_;
                    r.bits = 64;
                    sig.ret = r;
                }
                if (cc_ == CallingConv::Win64 && !sig.variadic) pad_register_params(sig);
                llvm::FunctionType *type = native_type(sig);
                if (sig.variadic) type = llvm::FunctionType::get(type->getReturnType(), type->params(), true);
                llvm::FunctionCallee target = module_.getOrInsertFunction(import, type);
                rewrite_call(call, sig, target);
            } else if (name == call_indirect) {
                rewrite_indirect(call);
            }
        }
    }

    // ── indirect calls ──
    // `{i64, i64} @taroo.icall(i64 target, i64 sp, i64 <int args>..., i64 <fp args>..., i64 rax, i64 xmm0)`:
    // the argument registers' values; returns the integer and FP result
    // registers (low 64 bits).
    void make_icall() {
        // ..., then the result registers' values at the call: a callee that
        // keeps them (Signature::preserved_results) hands them back.
        std::vector<llvm::Type *> params{i64(), i64()};
        for (std::size_t i = 0; i < int_args_.size() + fp_args_.size() + 2; ++i) params.push_back(i64());
        auto *result = llvm::StructType::get(ctx_, {i64(), i64()});
        icall_ = llvm::Function::Create(llvm::FunctionType::get(result, params, false),
                                        llvm::Function::InternalLinkage, "taroo.icall", module_);
        llvm::IRBuilder<> b(llvm::BasicBlock::Create(ctx_, "entry", icall_));
        llvm::Value *target = icall_->getArg(0);
        llvm::Value *sp = icall_->getArg(1);
        auto reg_value = [&](std::uint32_t reg) -> llvm::Value * {
            for (std::size_t i = 0; i < int_args_.size(); ++i)
                if (int_args_[i] == reg) return icall_->getArg(static_cast<unsigned>(2 + i));
            for (std::size_t i = 0; i < fp_args_.size(); ++i)
                if (fp_args_[i] == reg) return icall_->getArg(static_cast<unsigned>(2 + int_args_.size() + i));
            return b.getInt64(0);
        };
        auto *other = llvm::BasicBlock::Create(ctx_, "other", icall_);
        auto *sw = b.CreateSwitch(target, other, static_cast<unsigned>(natives_.size()));
        std::vector<std::pair<llvm::Function *, llvm::BasicBlock *>> by_native;
        llvm::Value *ret_in = icall_->getArg(static_cast<unsigned>(2 + int_args_.size() + fp_args_.size()));
        llvm::Value *fret_in = icall_->getArg(static_cast<unsigned>(3 + int_args_.size() + fp_args_.size()));
        auto pack = [&](llvm::IRBuilderBase &cb, const Signature &sig, llvm::Value *value) {
            const std::optional<Param> &ret = sig.ret;
            llvm::Value *out = llvm::PoisonValue::get(result);
            llvm::Value *raw = ret && value ? to_raw(cb, value) : nullptr;
            bool fp = ret && ret->kind != ParamKind::Int;
            auto slot = [&](bool mine, std::uint32_t reg, llvm::Value *in) -> llvm::Value * {
                if (mine && raw) return raw;
                return std::ranges::contains(sig.preserved_results, reg) ? in : cb.getInt64(0);
            };
            out = cb.CreateInsertValue(out, slot(ret && !fp, ret_, ret_in), {0});
            out = cb.CreateInsertValue(out, slot(fp, fret_, fret_in), {1});
            return out;
        };
        for (const auto &[entry, native] : natives_) {
            const Signature &sig = native_sigs_.at(entry);
            auto *block = llvm::BasicBlock::Create(ctx_, std::format("fn_{:x}", entry), icall_);
            llvm::IRBuilder<> cb(block);
            std::vector<llvm::Value *> args;
            for (const Param &p : sig.params) {
                llvm::Value *raw = p.stack_offset ? guest_read(cb, 64, stack_slot(cb, sp, p)) : reg_value(p.reg);
                args.push_back(from_raw(cb, p, raw));
            }
            llvm::Value *value = cb.CreateCall(native, args);
            cb.CreateRet(pack(cb, sig, sig.ret ? value : nullptr));
            sw->addCase(llvm::ConstantInt::get(llvm::cast<llvm::IntegerType>(i64()), entry), block);
            by_native.emplace_back(native, block);
        }
        // A native function's own address (a callback that went through
        // native code or memory): the same typed call.
        if (host_domain_)
            for (const auto &[native, block] : by_native) {
                auto *next = llvm::BasicBlock::Create(ctx_, "other", icall_);
                llvm::IRBuilder<> tb(other);
                tb.CreateCondBr(tb.CreateICmpEQ(target, tb.CreatePtrToInt(native, i64())), block, next);
                other = next;
            }
        // Not a lifted function: native code (an import's callback, a
        // pointer from outside), called with every argument register.
        llvm::IRBuilder<> ob(other);
        llvm::Value *value = nullptr;
        llvm::Value *fvalue = ob.getInt64(0);
        if (options_.trap_foreign_calls) {
            llvm::FunctionCallee hook = module_.getOrInsertFunction(
                "__taroo_foreign_call", llvm::FunctionType::get(i64(), {i64()}, false));
            value = ob.CreateCall(hook, {target});
        } else if (x86_ && cc_ == CallingConv::Win64) {
            // Without the callee's prototype, set what any Win64 callee may
            // read: rcx/rdx/r8/r9, xmm0-3 and the stack arguments. The
            // icall's arguments after (target, sp) are exactly those eight
            // registers in the thunk's order (int_args_, then fp_args_).
            assert(int_args_.size() + fp_args_.size() == kForeignArgRegs);
            auto *regs = ob.CreateAlloca(llvm::ArrayType::get(i64(), kForeignArgRegs + 1), nullptr, "foreign.regs");
            for (std::size_t i = 0; i < kForeignArgRegs; ++i)
                ob.CreateStore(icall_->getArg(static_cast<unsigned>(2 + i)),
                               ob.CreateConstGEP2_64(regs->getAllocatedType(), regs, 0, i));
            llvm::Value *stack_args =
                ob.CreateIntToPtr(ob.CreateAdd(sp, ob.getInt64(kWin64FirstStackArg)), ptr_type());
            value = ob.CreateCall(foreign_call(), {ob.CreateIntToPtr(target, ptr_type()), regs, stack_args});
            fvalue = ob.CreateLoad(i64(), ob.CreateConstGEP2_64(regs->getAllocatedType(), regs, 0, kForeignArgRegs));
        } else {
            std::vector<llvm::Type *> native_params(int_args_.size(), i64());
            auto *native_type = llvm::FunctionType::get(i64(), native_params, false);
            std::vector<llvm::Value *> args;
            for (std::size_t i = 0; i < int_args_.size(); ++i)
                args.push_back(icall_->getArg(static_cast<unsigned>(2 + i)));
            value = ob.CreateCall(native_type, ob.CreateIntToPtr(target, ptr_type()), args);
        }
        llvm::Value *out = ob.CreateInsertValue(llvm::PoisonValue::get(result), value, {0});
        ob.CreateRet(ob.CreateInsertValue(out, fvalue, {1}));
    }

    // `i64 @taroo.call_foreign(ptr target, ptr regs, ptr stack_args)`: calls
    // `target` with rcx, rdx, r8, r9, xmm0-3 from regs[0..7] and the first
    // kForeignStackArgs stack arguments copied from stack_args; returns rax
    // and stores xmm0 to regs[8]. Win64 only. The thunk is module-level
    // inline assembly (with SEH unwind info) because LLVM IR cannot express
    // "call with these exact registers set" for an unknown prototype.
    static constexpr unsigned kForeignArgRegs = 8; // rcx, rdx, r8, r9, xmm0-3
    static constexpr unsigned kForeignStackArgs = 12;
    llvm::FunctionCallee foreign_call() {
        constexpr std::string_view name = "taroo.call_foreign";
        if (!module_.getFunction(name))
            module_.appendModuleInlineAsm(std::format(R"(.intel_syntax noprefix
.text
.def "{0}"; .scl 2; .type 32; .endef
.p2align 4
.seh_proc "{0}"
"{0}":
    push rbp
    .seh_pushreg rbp
    push rsi
    .seh_pushreg rsi
    push rdi
    .seh_pushreg rdi
    mov rbp, rsp
    .seh_setframe rbp, 0
    .seh_endprologue
    mov r10, rcx
    mov rsi, rdx
    mov r11, r8
    sub rsp, {1}
    xor eax, eax
1:
    mov rcx, qword ptr [r11 + 8*rax]
    mov qword ptr [rsp + 8*rax + 32], rcx
    inc eax
    cmp eax, {2}
    jb 1b
    mov rcx, qword ptr [rsi]
    mov rdx, qword ptr [rsi + 8]
    mov r8, qword ptr [rsi + 16]
    mov r9, qword ptr [rsi + 24]
    movq xmm0, qword ptr [rsi + 32]
    movq xmm1, qword ptr [rsi + 40]
    movq xmm2, qword ptr [rsi + 48]
    movq xmm3, qword ptr [rsi + 56]
    call r10
    movq qword ptr [rsi + 64], xmm0
    mov rsp, rbp
    pop rdi
    pop rsi
    pop rbp
    ret
.seh_endproc
.att_syntax)",
                                                      name, (32 + 8 * kForeignStackArgs + 15) & ~15u,
                                                      kForeignStackArgs));
        return module_.getOrInsertFunction(
            name, llvm::FunctionType::get(i64(), {ptr_type(), ptr_type(), ptr_type()}, false));
    }

    // A guest register's value in the State right before `call`.
    llvm::Value *load_register(llvm::CallInst *call, std::uint32_t reg) {
        llvm::IRBuilder<> b(call);
        return b.CreateLoad(i64(), layout_.pointer(b, call->getArgOperand(0), reg));
    }

    // A call to a stack probe (__chkstk): it only touches the guard pages
    // below the stack and preserves every register, so it goes; its return
    // pops the return address the call pushed.
    void drop_probe(llvm::CallInst *call) {
        llvm::IRBuilder<> b(call);
        llvm::Value *state = call->getArgOperand(0);
        llvm::Value *mem = call->getArgOperand(1);
        if (x86_) {
            llvm::Value *field = layout_.pointer(b, state, file_.stack_pointer());
            b.CreateStore(b.CreateAdd(b.CreateLoad(i64(), field), b.getInt64(kX86ReturnAddressBytes)), field);
        }
        if (!call->getType()->isVoidTy()) call->replaceAllUsesWith(mem);
        call->eraseFromParent();
    }

    void rewrite_indirect(llvm::CallInst *call) { rewrite_indirect(call, call->getArgOperand(2)); }

    // An indirect call to `target` (also a call through a CFG dispatch thunk:
    // the target is in rax).
    void rewrite_indirect(llvm::CallInst *call, llvm::Value *target) {
        llvm::IRBuilder<> b(call);
        llvm::Value *state = call->getArgOperand(0);
        llvm::Value *mem = call->getArgOperand(1);
        llvm::Value *sp = b.CreateLoad(i64(), layout_.pointer(b, state, file_.stack_pointer()));
        std::vector<llvm::Value *> args{target, sp};
        for (std::uint32_t reg : int_args_) args.push_back(b.CreateLoad(i64(), layout_.pointer(b, state, reg)));
        for (std::uint32_t reg : fp_args_) args.push_back(b.CreateLoad(i64(), layout_.pointer(b, state, reg)));
        args.push_back(b.CreateLoad(i64(), layout_.pointer(b, state, ret_)));
        args.push_back(b.CreateLoad(i64(), layout_.pointer(b, state, fret_)));
        llvm::Value *result = b.CreateCall(icall_, args);
        for (std::uint32_t reg : volatile_)
            b.CreateStore(llvm::PoisonValue::get(layout_.field_type(reg)), layout_.pointer(b, state, reg));
        b.CreateStore(b.CreateExtractValue(result, {0}), layout_.pointer(b, state, ret_));
        b.CreateStore(b.CreateExtractValue(result, {1}), layout_.pointer(b, state, fret_));
        pop_return_address(b, state, sp);
        if (!call->getType()->isVoidTy()) call->replaceAllUsesWith(mem);
        call->eraseFromParent();
    }

    // ── memory ──
    // `add`, or an `or` of operands with no common bits (an add LLVM
    // rewrote): adds its operands.
    static bool is_additive(const llvm::BinaryOperator *binary) {
        return binary->getOpcode() == llvm::Instruction::Add ||
               (binary->getOpcode() == llvm::Instruction::Or &&
                llvm::cast<llvm::PossiblyDisjointInst>(binary)->isDisjoint());
    }

    // `address` as a base pointer plus an i64 offset: the stack alloca or a
    // pointer parameter (through ptrtoint), @image (a constant image address
    // at top level, or inside arithmetic when host_domain_ keeps image
    // addresses separated from small field offsets); else the @taroo.guest
    // mapping. is_placeable answers whether the walk finds a base without
    // emitting anything.
    std::pair<llvm::Value *, llvm::Value *> place(llvm::IRBuilderBase &b, llvm::Value *address, int depth = 0) {
        if (depth < kMaxProvenanceDepth) {
            if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(address);
                c && c->getBitWidth() <= 64 && (depth == 0 || host_domain_))
                if (const ImageGlobal *s = image_containing(c->getZExtValue()))
                    return {s->global, b.getInt64(c->getZExtValue() - s->address)};
            if (auto *cast = llvm::dyn_cast<llvm::PtrToIntOperator>(address))
                return {cast->getPointerOperand(), b.getInt64(0)};
            if (auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(address)) {
                llvm::Value *lhs = binary->getOperand(0), *rhs = binary->getOperand(1);
                const bool add = is_additive(binary);
                if (add || binary->getOpcode() == llvm::Instruction::Sub) {
                    if (is_placeable(lhs, depth + 1)) {
                        auto [base, offset] = place(b, lhs, depth + 1);
                        return {base, add ? b.CreateAdd(offset, rhs) : b.CreateSub(offset, rhs)};
                    }
                    if (add && is_placeable(rhs, depth + 1)) {
                        auto [base, offset] = place(b, rhs, depth + 1);
                        return {base, b.CreateAdd(offset, lhs)};
                    }
                }
            }
        }
        // Host-domain data: every value is a host address.
        if (host_domain_) return {b.CreateIntToPtr(address, ptr_type()), b.getInt64(0)};
        return {b.CreateCall(guest_, {address}), b.getInt64(0)};
    }
    bool is_placeable(llvm::Value *address, int depth) const {
        if (depth >= kMaxProvenanceDepth) return false;
        if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(address);
            c && c->getBitWidth() <= 64 && (depth == 0 || host_domain_))
            return image_containing(c->getZExtValue()) != nullptr;
        if (llvm::isa<llvm::PtrToIntOperator>(address)) return true;
        if (auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(address)) {
            const bool add = is_additive(binary);
            if (add || binary->getOpcode() == llvm::Instruction::Sub)
                return is_placeable(binary->getOperand(0), depth + 1) ||
                       (add && is_placeable(binary->getOperand(1), depth + 1));
        }
        return false;
    }
    llvm::Value *host(llvm::IRBuilderBase &b, llvm::Value *address) {
        auto [base, offset] = place(b, address);
        return b.CreateGEP(b.getInt8Ty(), base, offset);
    }

    // Every direct call in the module whose callee's name starts with one of
    // `prefixes`, in module order.
    std::vector<llvm::CallInst *> calls_named(std::initializer_list<std::string_view> prefixes) {
        std::vector<llvm::CallInst *> out;
        for (llvm::Function &fn : module_)
            for (llvm::BasicBlock &block : fn)
                for (llvm::Instruction &inst : block)
                    if (auto *call = llvm::dyn_cast<llvm::CallInst>(&inst))
                        if (llvm::Function *callee = call->getCalledFunction())
                            if (std::ranges::any_of(prefixes, [&](std::string_view prefix) {
                                    return callee->getName().starts_with(prefix);
                                }))
                                out.push_back(call);
        return out;
    }

    // The guest memory accesses (__taroo_read_*/write_*, read/write_bytes)
    // become loads, stores and memcpys at host(address); the taroo.ptr
    // placeholders become the host pointer of their guest value.
    void lower_memory() {
        std::vector<llvm::CallInst *> accesses = calls_named({"__taroo_read", "__taroo_write"});
        if (to_ptr_ != nullptr) {
            std::vector<llvm::CallInst *> conversions;
            for (llvm::User *user : to_ptr_->users())
                if (auto *call = llvm::dyn_cast<llvm::CallInst>(user)) conversions.push_back(call);
            for (llvm::CallInst *call : conversions) {
                llvm::IRBuilder<> b(call);
                call->replaceAllUsesWith(host(b, call->getArgOperand(0)));
                call->eraseFromParent();
            }
            to_ptr_->eraseFromParent();
            to_ptr_ = nullptr;
        }
        const std::string read_bytes(rt::kReadBytes), write_bytes(rt::kWriteBytes);
        for (llvm::CallInst *call : accesses) {
            llvm::IRBuilder<> b(call);
            llvm::StringRef name = call->getCalledFunction()->getName();
            llvm::Value *address = call->getArgOperand(1);
            if (name == read_bytes) {
                // (mem, address, buffer, size): guest → buffer
                b.CreateMemCpy(call->getArgOperand(2), llvm::MaybeAlign(1), host(b, address), llvm::MaybeAlign(1),
                               call->getArgOperand(3));
            } else if (name == write_bytes) {
                b.CreateMemCpy(host(b, address), llvm::MaybeAlign(1), call->getArgOperand(2), llvm::MaybeAlign(1),
                               call->getArgOperand(3));
            } else if (name.starts_with("__taroo_read_")) {
                llvm::Value *value = b.CreateAlignedLoad(call->getType(), host(b, address), llvm::MaybeAlign(1));
                call->replaceAllUsesWith(value);
            } else {
                b.CreateAlignedStore(call->getArgOperand(2), host(b, address), llvm::MaybeAlign(1));
            }
            call->eraseFromParent();
        }
    }

    // The runtime calls left: faults trap, environment reads take their
    // fallback, nothing unwinds, the block budget never runs out.
    void lower_leftovers() {
        for (llvm::CallInst *call : calls_named({"__taroo_"})) {
            std::string_view name(call->getCalledFunction()->getName());
            llvm::IRBuilder<> b(call);
            if (name == rt::kFault || name == rt::kStop) {
                if (options_.report_stops) {
                    llvm::FunctionCallee hook = module_.getOrInsertFunction(
                        "__taroo_test_stop", llvm::FunctionType::get(b.getVoidTy(), {b.getInt64Ty()}, false));
                    b.CreateCall(hook, {call->getArgOperand(2)});
                }
                b.CreateIntrinsic(llvm::Intrinsic::trap, {}, llvm::ArrayRef<llvm::Value *>{});
            } else if (name == rt::kEnvironment) {
                call->replaceAllUsesWith(call->getArgOperand(3));
            } else if (name == rt::kUnwind) {
                call->replaceAllUsesWith(b.getInt64(0));
            } else if (name == rt::kTick) {
                call->replaceAllUsesWith(b.getTrue());
            } else {
                continue; // opaque intrinsics, monitors: kept as external calls
            }
            call->eraseFromParent();
        }
        if (llvm::Function *opaque = module_.getFunction(std::string(rt::kOpaque))) opaque->setName("taroo.opaque");
    }

    llvm::LLVMContext &ctx_;
    const image::BinaryImage &image_;
    const ProgramFacts &facts_;
    const CleanOptions &options_;
    llvm::Module &module_;
    const arch::RegisterFile &file_;
    lift::StateLayout layout_;
    CallingConv cc_;
    bool x86_;
    std::vector<std::uint32_t> int_args_, fp_args_, volatile_;
    std::uint32_t ret_ = 0, fret_ = 0;
    ImageGlobal image_global_;
    std::size_t folded_loads_ = 0;
    bool host_domain_ = false;
    llvm::Function *guest_ = nullptr;
    llvm::Function *to_ptr_ = nullptr;
    llvm::Function *icall_ = nullptr;
    std::map<std::uint64_t, llvm::Function *> natives_;
    std::map<std::uint64_t, llvm::Function *> bodies_;       // state-passing bodies
    std::map<const llvm::Function *, std::uint64_t> body_entry_;
    std::map<std::uint64_t, bool> conforming_;
    std::map<std::uint64_t, Signature> native_sigs_; // the native entry's parameters
    std::map<std::uint64_t, CalleeStack> callee_stack_; // memo of state_callee_stack's walk
    std::vector<llvm::CallInst *> calls_;
};

} // namespace

std::uint64_t state_callee_stack(const ProgramFacts &facts, std::uint64_t entry,
                                 const std::function<bool(std::uint64_t)> &stays_state_passing,
                                 std::uint64_t per_call_bytes, std::map<std::uint64_t, CalleeStack> &memo) {
    // A function reached again while its walk is in progress is recursion:
    // its in-progress entry says so, and the caller still counts the one
    // activation it makes (call bytes and frame). Recursion does not replace
    // the bounded need of the other callees; the budget is added to it.
    std::function<CalleeStack(std::uint64_t)> need = [&](std::uint64_t e) -> CalleeStack {
        if (auto known = memo.find(e); known != memo.end()) return known->second;
        auto f = facts.functions.find(e);
        if (f == facts.functions.end()) return {};
        memo[e] = CalleeStack{0, true}; // in progress
        CalleeStack out;
        for (std::uint64_t callee : f->second.callees) {
            if (!stays_state_passing(callee)) continue;
            auto callee_facts = facts.functions.find(callee);
            if (callee_facts == facts.functions.end()) {
                out.recursive = true; // no facts: no static bound
                continue;
            }
            const CalleeStack inner = need(callee);
            const auto frame = static_cast<std::uint64_t>(std::max<std::int64_t>(callee_facts->second.frame_bytes, 0));
            out.bounded = std::max(out.bounded, per_call_bytes + frame + inner.bounded);
            out.recursive = out.recursive || inner.recursive;
        }
        memo[e] = out;
        return out;
    };
    const CalleeStack total = need(entry);
    return total.bounded + (total.recursive ? kRecursionStackBytes : 0);
}

Result<CleanProgram> lift_clean(llvm::LLVMContext &context, const discover::Program &program,
                                const ProgramFacts &facts, const CleanOptions &options) {
    // The cleaner needs its own lift: unoptimized (it inlines and promotes the
    // State itself), without analysis markers, and with the dispatcher, so an
    // unresolved indirect jump still has a callee to lower. The analysis
    // module behind `facts` was lifted with different options and cannot be
    // reused.
    ProgramLiftOptions lift_options;
    lift_options.optimize = false;
    lift_options.abi_flags_dead = true;
    lift_options.dispatcher = true;
    auto lifted = lift_program(context, program, lift_options);
    if (!lifted) return std::unexpected(lifted.error());
    // Indirect calls become @taroo.icall calls, not the state dispatcher.
    if (llvm::Function *dispatch = lifted->module->getFunction(std::string(lift::runtime::kCallIndirect)))
        dispatch->deleteBody();
    Cleaner cleaner(context, program, facts, options, *lifted->module);
    auto out = cleaner.run();
    if (!out) return out;
    out->module = std::move(lifted->module);
    out->failed = std::move(lifted->failed);
    return out;
}

} // namespace taroo::analysis
