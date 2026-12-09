// The packed @image global, @taroo.guest address-mapping helper, host-domain
// data constant conversion, and alias-based image data naming for Cleaner
// (see clean_internal.hpp).

#include "clean_internal.hpp"

#include "taroo/lift/runtime.hpp"

#include <llvm/IR/Constants.h>
#include <llvm/IR/GlobalAlias.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <format>
#include <functional>
#include <set>
#include <string_view>

namespace taroo::analysis::detail {

namespace {

namespace rt = lift::runtime;

std::string sanitize(std::string_view text, std::size_t limit = 40) {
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

} // namespace

// ── naming the data the code refers to ──
// Each image address the code takes (`gep @image, C`) becomes a named
// alias into @image — the same address, so pointer identity and
// arithmetic are unchanged: a string literal by its text (str. / wstr.
// for UTF-16), a data export or symbol by its name, anything else by its
// address (data_ for writable memory, rdata_ for read-only).

// The bytes at `address` (the segment's file bytes, zeros past them).
std::vector<std::uint8_t> Cleaner::image_bytes(std::uint64_t address, std::size_t count) const {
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
std::optional<std::string> Cleaner::string_at(std::uint64_t address, bool wide) const {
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

std::string Cleaner::data_name(std::uint64_t address, const std::map<std::uint64_t, std::string> &symbols) const {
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

void Cleaner::name_data() {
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
            it->second = llvm::GlobalAlias::create(llvm::Type::getInt8Ty(ctx_), 0, llvm::GlobalValue::PrivateLinkage,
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

// ── the image ──
// @image: one packed global holding every segment at its offset from the
// lowest one, so addresses computed across sections (the image base plus
// an RVA) stay inside it. Leaves image_global_ empty when the segments
// span more than kMaxImageSpan.
void Cleaner::make_image_global() {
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
    auto *global = new llvm::GlobalVariable(module_, type, false, llvm::GlobalValue::InternalLinkage, nullptr, "image");
    global->setAlignment(llvm::Align(4096));
    image_global_ = {low, high - low, global};
    std::vector<llvm::Constant *> pieces;
    std::size_t run = 0, slot_index = 0;
    at = 0;
    while (at < bytes.size()) {
        if (slot_index < data_slots.size() && data_slots[slot_index].first == at) {
            std::uint64_t value = data_slots[slot_index].second;
            pieces.push_back(value & kNative ? llvm::ConstantExpr::getPtrToInt(natives_.at(value & ~kNative), i64())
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
llvm::Constant *Cleaner::image_address(std::uint64_t offset) const {
    llvm::Constant *place = llvm::ConstantExpr::getGetElementPtr(
        llvm::Type::getInt8Ty(ctx_), image_global_.global, llvm::ConstantInt::get(i64(), offset));
    return llvm::ConstantExpr::getPtrToInt(place, i64());
}

// Image data addresses in code become host addresses, so memory and
// parameters only ever hold host addresses and a loaded pointer needs
// no mapping. Code addresses stay guest (the dispatch switches compare
// them); so do the constants that compute a jump target (a switch
// condition), and memory-access addresses (placed directly).
void Cleaner::convert_data_constants() {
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
                bool access = rt::is_runtime_call(inst);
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

// `ptr @taroo.guest(i64 address)`: an image address's place in @image;
// any other value is a host address.
void Cleaner::make_guest_helper() {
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
        // Null stays null: an image based at 0 (an ELF shared object) would
        // otherwise turn a failed malloc's result into @image.
        llvm::Value *in_image = b.CreateICmpULT(offset, b.getInt64(image.size));
        if (image.address == 0) in_image = b.CreateAnd(in_image, b.CreateICmpNE(address, b.getInt64(0)));
        b.CreateCondBr(in_image, hit, other);
        llvm::IRBuilder<> hb(hit);
        hb.CreateRet(hb.CreateGEP(hb.getInt8Ty(), image.global, offset));
        b.SetInsertPoint(other);
    }
    b.CreateRet(b.CreateIntToPtr(address, ptr_type()));
}

} // namespace taroo::analysis::detail
