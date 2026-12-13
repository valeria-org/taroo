// LLVM IR to C23 (Clang dialect) backend; see emit_c.hpp for the contract.
//
// Layout of the output: a prelude (typedefs and the helper macros the module
// needs), struct and vector typedefs, declarations of every function, the
// module's globals as byte arrays (aliases into them as macros), then the
// function bodies.
//
// Bodies keep the recovered CFG: blocks in reverse post-order, a label per
// block something jumps to, phi nodes assigned on each incoming edge (as a
// parallel copy). A value used once, in the next statement that reads it,
// with nothing in between that could change what it reads, is folded into
// that statement as a subexpression; every other value gets a variable
// declared where it is defined.
//
// Integer semantics: iN is `unsigned _BitInt(N)` (u8, u16, u128, ...) or
// uint32_t / uint64_t, so arithmetic wraps at the IR width and no integer
// promotion applies. Signed operations cast to the matching signed type.
// Memory goes through LOAD / STORE (memcpy: any alignment, any aliasing).

#include "taroo/analysis/emit_c.hpp"

#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/SmallString.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/Analysis/LoopInfo.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/InlineAsm.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/Support/KnownBits.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <format>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace taroo::analysis {
namespace {

struct Unsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};

[[noreturn]] void refuse(const std::string &what) { throw Unsupported(what); }

std::string describe(const llvm::Value &value) {
    std::string text;
    llvm::raw_string_ostream os(text);
    value.print(os);
    if (text.size() > 160) text = text.substr(0, 157) + "...";
    return text;
}

// C keywords and the names the prelude defines.
bool is_reserved(std::string_view name) {
    static const std::set<std::string_view> kReserved = {
        "alignas", "alignof", "auto", "bool", "break", "case", "char", "const", "constexpr", "continue",
        "default", "do", "double", "else", "enum", "extern", "false", "float", "for", "goto", "if", "inline",
        "int", "long", "nullptr", "register", "restrict", "return", "short", "signed", "sizeof", "static",
        "static_assert", "struct", "switch", "thread_local", "true", "typedef", "typeof", "typeof_unqual",
        "union", "unsigned", "void", "volatile", "while", "asm", "main", "byte", "uptr", "sptr", "LOAD",
        "STORE", "BITCAST", "MIN", "MAX", "ABS", "UADDSAT", "USUBSAT", "FSHL", "FSHR", "defined"};
    static const std::set<std::string_view> kMacroLocals = {"taroo_v", "taroo_x", "taroo_r", "taroo_a",
                                                            "taroo_b", "taroo_n", "taroo_d", "taroo_o"};
    if (kReserved.contains(name) || kMacroLocals.contains(name) || name.starts_with("__")) return true;
    // Type names: uN, sN, aggN, arrN, vN... (vector typedefs start with "vec").
    auto digits_after = [&](std::string_view prefix) {
        if (!name.starts_with(prefix) || name.size() == prefix.size()) return false;
        for (char c : name.substr(prefix.size()))
            if (!std::isdigit(static_cast<unsigned char>(c))) return false;
        return true;
    };
    return digits_after("u") || digits_after("s") || digits_after("agg") || digits_after("arr") ||
           name.starts_with("vec") || name == "f16";
}

std::string sanitize(std::string_view raw) {
    std::string out;
    for (char ch : raw) {
        const unsigned char c = static_cast<unsigned char>(ch);
        out.push_back(std::isalnum(c) || c == '_' ? ch : '_');
    }
    if (out.empty() || std::isdigit(static_cast<unsigned char>(out.front()))) out.insert(out.begin(), '_');
    if (out.starts_with("__")) out = "x" + out;
    if (is_reserved(out)) out += "_";
    return out;
}

std::string hex(std::uint64_t value) { return std::format("0x{:x}", value); }

// Unsigned literal text for `value` (no suffix).
std::string number(const llvm::APInt &value) {
    if (value.getActiveBits() <= 64) {
        const std::uint64_t v = value.getZExtValue();
        return v <= 4096 ? std::to_string(v) : hex(v);
    }
    llvm::SmallString<64> digits;
    value.toString(digits, 16, false);
    return "0x" + std::string(digits.str());
}

// Shortest decimal text that reads back as `value`.
template <typename F> std::string fp_text(F value) {
    char buffer[64];
    for (int precision = 1; precision <= 17; ++precision) {
        std::snprintf(buffer, sizeof buffer, "%.*g", precision, static_cast<double>(value));
        F back{};
        if constexpr (std::is_same_v<F, float>)
            back = std::strtof(buffer, nullptr);
        else
            back = std::strtod(buffer, nullptr);
        if (back == value) break;
    }
    std::string text = buffer;
    if (text.find_first_of(".en") == std::string::npos) text += ".0";
    return text;
}

// How an emitted expression binds: 0 primary or postfix (a name, a literal,
// a call), 1 unary or cast, 2 anything looser.
struct Expr {
    std::string text;
    int level = 0;
    // The C value is the IR value as an unsigned number of the IR's own C
    // type (for i1: any integer 0 or 1). False for signed-typed results,
    // whose bits are right but which convert and shift as signed.
    bool exact = true;
    bool reads_memory = false;
};

class Emitter {
public:
    explicit Emitter(const llvm::Module &module) : module_(module), layout_(module.getDataLayout()) {}

    std::string emit() {
        name_globals();
        layout_globals();
        // Aliases are macros: defined first, they can appear in initializers.
        for (const llvm::GlobalAlias &alias : module_.aliases()) emit_alias(alias);
        for (const llvm::GlobalVariable &global : module_.globals()) emit_global(global);
        for (const llvm::Function &fn : module_) declare_function(fn);
        for (const llvm::Function &fn : module_)
            if (!fn.isDeclaration() && !fn.hasAvailableExternallyLinkage()) emit_function(fn);

        std::ostringstream out;
        out << "/* Generated by taroo from recovered LLVM IR (" << module_.getModuleIdentifier()
            << ").\n"
               " * Clang C23 with GNU extensions. Labels keep the recovered control flow;\n"
               " * names other than symbols are not source names. iN is unsigned _BitInt(N)\n"
               " * (u32/u64: the standard types), so arithmetic wraps at the IR width. */\n";
        out << prelude();
        if (!module_.getModuleInlineAsm().empty()) {
            out << "\n/* Module-level assembly, for the binary's own platform. */\n";
            llvm::StringRef rest = module_.getModuleInlineAsm();
            while (!rest.empty()) {
                auto [line, tail] = rest.split('\n');
                out << "__asm__(" << quote(line) << ");\n";
                rest = tail;
            }
        }
        if (!types_.str().empty()) out << "\n" << types_.str();
        if (!decls_.str().empty()) out << "\n" << decls_.str();
        if (!data_.str().empty()) out << "\n" << data_.str();
        out << code_.str();
        return out.str();
    }

private:
    const llvm::Module &module_;
    const llvm::DataLayout &layout_;
    std::ostringstream types_, decls_, data_, code_;
    std::set<std::string> helpers_; // prelude pieces in use
    std::set<std::string> globals_taken_;
    std::map<const llvm::GlobalValue *, std::string> global_names_;
    std::map<const llvm::Type *, std::string> type_names_;
    unsigned next_type_ = 0;
    std::set<unsigned> odd_widths_;

    // Per function.
    std::map<const llvm::Value *, std::string> names_;
    std::set<std::string> taken_;
    std::map<const llvm::BasicBlock *, std::string> labels_;
    std::map<const llvm::Value *, Expr> pending_;
    std::ostringstream body_;
    unsigned next_temp_ = 0;
    bool needs_fenv_ = false;

    // ---- prelude -------------------------------------------------------

    std::string prelude() const {
        std::ostringstream out;
        out << "\n#pragma clang diagnostic ignored \"-Wincompatible-library-redeclaration\"\n"
               "#pragma clang diagnostic ignored \"-Wunused\"\n"
               "typedef unsigned char byte;\n"
               "typedef __UINTPTR_TYPE__ uptr;\n"
               "typedef unsigned _BitInt(8) u8;\n"
               "typedef unsigned _BitInt(16) u16;\n"
               "typedef __UINT32_TYPE__ u32;\n"
               "typedef __UINT64_TYPE__ u64;\n"
               "typedef unsigned __int128 u128;\n"
               "typedef signed _BitInt(8) s8;\n"
               "typedef signed _BitInt(16) s16;\n"
               "typedef __INT32_TYPE__ s32;\n"
               "typedef __INT64_TYPE__ s64;\n"
               "typedef __int128 s128;\n";
        for (unsigned bits : odd_widths_)
            out << std::format("typedef unsigned _BitInt({0}) u{0};\ntypedef signed _BitInt({0}) s{0};\n", bits);
        if (helpers_.contains("f16")) out << "typedef _Float16 f16;\n";
        if (helpers_.contains("LOAD"))
            out << "/* Memory access at any alignment, under any aliasing. */\n"
                   "#define LOAD(T, p) __extension__({ T taroo_v; __builtin_memcpy(&taroo_v, (p), sizeof taroo_v); "
                   "taroo_v; })\n";
        if (helpers_.contains("STORE"))
            out << "#define STORE(T, p, v) __extension__({ T taroo_v = (v); __builtin_memcpy((p), &taroo_v, sizeof "
                   "taroo_v); (void)0; })\n";
        if (helpers_.contains("BITCAST"))
            out << "#define BITCAST(T, x) __extension__({ __auto_type taroo_x = (x); T taroo_r; "
                   "_Static_assert(sizeof taroo_r == sizeof taroo_x, \"bitcast size\"); "
                   "__builtin_memcpy(&taroo_r, &taroo_x, sizeof taroo_r); taroo_r; })\n";
        if (helpers_.contains("MIN"))
            out << "#define MIN(a, b) __extension__({ __auto_type taroo_a = (a); __auto_type taroo_b = (b); "
                   "taroo_a < taroo_b ? taroo_a : taroo_b; })\n";
        if (helpers_.contains("MAX"))
            out << "#define MAX(a, b) __extension__({ __auto_type taroo_a = (a); __auto_type taroo_b = (b); "
                   "taroo_a > taroo_b ? taroo_a : taroo_b; })\n";
        if (helpers_.contains("ABS"))
            out << "/* Wraps at the minimum, as llvm.abs does. */\n"
                   "#define ABS(a) __extension__({ __auto_type taroo_a = (a); __typeof__(taroo_a) taroo_r; "
                   "__builtin_sub_overflow((__typeof__(taroo_a))0, taroo_a, &taroo_r); "
                   "taroo_a < 0 ? taroo_r : taroo_a; })\n";
        if (helpers_.contains("UADDSAT"))
            out << "#define UADDSAT(a, b) __extension__({ __auto_type taroo_a = (a); __typeof__(taroo_a) taroo_r; "
                   "__builtin_add_overflow(taroo_a, (b), &taroo_r) ? (__typeof__(taroo_a))~(__typeof__(taroo_a))0 "
                   ": taroo_r; })\n";
        if (helpers_.contains("USUBSAT"))
            out << "#define USUBSAT(a, b) __extension__({ __auto_type taroo_a = (a); __auto_type taroo_b = (b); "
                   "taroo_a > taroo_b ? (__typeof__(taroo_a))(taroo_a - taroo_b) : (__typeof__(taroo_a))0; })\n";
        if (helpers_.contains("FSHL"))
            out << "/* Funnel shifts: the high (FSHL) or low (FSHR) half of a:b shifted by n mod w. */\n"
                   "#define FSHL(a, b, n, w) __extension__({ __auto_type taroo_a = (a); __auto_type taroo_b = (b); "
                   "unsigned taroo_n = (unsigned)((n) % (w)); "
                   "taroo_n ? (__typeof__(taroo_a))((taroo_a << taroo_n) | (taroo_b >> ((w) - taroo_n))) : taroo_a; "
                   "})\n";
        if (helpers_.contains("FSHR"))
            out << "#define FSHR(a, b, n, w) __extension__({ __auto_type taroo_a = (a); __auto_type taroo_b = (b); "
                   "unsigned taroo_n = (unsigned)((n) % (w)); "
                   "taroo_n ? (__typeof__(taroo_b))((taroo_a << ((w) - taroo_n)) | (taroo_b >> taroo_n)) : taroo_b; "
                   "})\n";
        return out.str();
    }

    static std::string quote(llvm::StringRef text) {
        std::string out = "\"";
        for (char ch : text) {
            const unsigned char c = static_cast<unsigned char>(ch);
            if (c == '"' || c == '\\')
                out += '\\', out += ch;
            else if (c == '\n')
                out += "\\n";
            else if (c == '\t')
                out += "\\t";
            else if (c < 0x20 || c >= 0x7f)
                out += std::format("\\{:03o}", c);
            else
                out += ch;
        }
        return out + "\"";
    }

    // ---- types ---------------------------------------------------------

    static bool memory_width_ok(unsigned bits) {
        return bits == 1 || bits == 8 || bits == 16 || bits == 32 || bits % 64 == 0;
    }

    std::string int_type(unsigned bits, bool sign = false) {
        if (bits == 1 && !sign) return "bool";
        if (bits == 1) refuse("signed i1 operation");
        if (bits != 8 && bits != 16 && bits != 32 && bits != 64 && bits != 128) odd_widths_.insert(bits);
        return std::string(sign ? "s" : "u") + std::to_string(bits);
    }

    std::string fp_type(llvm::Type *type) {
        switch (type->getTypeID()) {
        case llvm::Type::FloatTyID: return "float";
        case llvm::Type::DoubleTyID: return "double";
        case llvm::Type::X86_FP80TyID: return "long double";
        case llvm::Type::HalfTyID: helpers_.insert("f16"); return "f16";
        case llvm::Type::FP128TyID: return "__float128";
        default: refuse("floating-point type " + describe_type(type));
        }
    }

    static std::string describe_type(llvm::Type *type) {
        std::string text;
        llvm::raw_string_ostream os(text);
        type->print(os);
        return text;
    }

    // Element type of a vector: standard C types (vector_size takes no _BitInt).
    std::string vector_element(llvm::Type *type) {
        if (type->isFloatingPointTy()) return fp_type(type);
        if (auto *integer = llvm::dyn_cast<llvm::IntegerType>(type)) {
            switch (integer->getBitWidth()) {
            case 8: return "unsigned char";
            case 16: return "unsigned short";
            case 32: return "u32";
            case 64: return "u64";
            default: break;
            }
        }
        refuse("vector element type " + describe_type(type));
    }

    std::string type(llvm::Type *t) {
        if (t->isVoidTy()) return "void";
        if (auto *integer = llvm::dyn_cast<llvm::IntegerType>(t)) return int_type(integer->getBitWidth());
        if (t->isFloatingPointTy()) return fp_type(t);
        if (auto *pointer = llvm::dyn_cast<llvm::PointerType>(t)) {
            if (pointer->getAddressSpace() != 0) refuse("pointer in address space " +
                                                        std::to_string(pointer->getAddressSpace()));
            return "byte *";
        }
        if (auto it = type_names_.find(t); it != type_names_.end()) return it->second;
        std::string name;
        if (auto *vector = llvm::dyn_cast<llvm::FixedVectorType>(t)) {
            std::string element = vector_element(vector->getElementType());
            const char kind = vector->getElementType()->isFloatingPointTy() ? 'f' : 'u';
            name = std::format("vec{}{}{}", vector->getNumElements(), kind,
                               vector->getElementType()->getPrimitiveSizeInBits().getFixedValue());
            types_ << std::format("typedef {} {} __attribute__((vector_size({})));\n", element, name,
                                  layout_.getTypeAllocSize(vector).getFixedValue());
            // Signed twin, for signed element-wise operations.
            if (kind == 'u')
                types_ << std::format("typedef {} s{} __attribute__((vector_size({})));\n",
                                      vector_element_signed(vector->getElementType()), name,
                                      layout_.getTypeAllocSize(vector).getFixedValue());
        } else if (auto *structure = llvm::dyn_cast<llvm::StructType>(t)) {
            name = "agg" + std::to_string(next_type_++);
            std::ostringstream fields;
            for (unsigned i = 0; i < structure->getNumElements(); ++i)
                fields << " " << type(structure->getElementType(i)) << " f" << i << ";";
            types_ << "typedef struct {" << fields.str() << " } " << name << ";\n";
        } else if (auto *array = llvm::dyn_cast<llvm::ArrayType>(t)) {
            name = "arr" + std::to_string(next_type_++);
            std::string element = type(array->getElementType());
            types_ << "typedef struct { " << element << " e[" << array->getNumElements() << "]; } " << name
                   << ";\n";
        } else {
            refuse("type " + describe_type(t));
        }
        type_names_[t] = name;
        return name;
    }

    static std::string vector_element_signed(llvm::Type *type) {
        switch (type->getIntegerBitWidth()) {
        case 8: return "signed char";
        case 16: return "short";
        case 32: return "s32";
        default: return "s64";
        }
    }

    // ---- names ---------------------------------------------------------

    std::string claim_global(std::string_view raw) {
        std::string base = sanitize(raw), name = base;
        for (unsigned n = 1; globals_taken_.contains(name); ++n) name = base + "_" + std::to_string(n);
        globals_taken_.insert(name);
        return name;
    }

    void name_globals() {
        unsigned unnamed = 0;
        auto claim = [&](const llvm::GlobalValue &global) {
            if (global.hasName())
                global_names_[&global] = claim_global(global.getName());
            else
                global_names_[&global] = claim_global("g" + std::to_string(unnamed++));
        };
        // External symbols first, so that they keep their names when they can.
        for (const llvm::Function &fn : module_)
            if (!fn.isIntrinsic() && !fn.hasLocalLinkage()) claim(fn);
        for (const llvm::GlobalVariable &global : module_.globals())
            if (!global.hasLocalLinkage()) claim(global);
        for (const llvm::Function &fn : module_)
            if (!fn.isIntrinsic() && fn.hasLocalLinkage()) claim(fn);
        for (const llvm::GlobalVariable &global : module_.globals())
            if (global.hasLocalLinkage()) claim(global);
        for (const llvm::GlobalAlias &alias : module_.aliases()) claim(alias);
    }

    // `__asm__("name")` when the C name is not the symbol's own.
    std::string asm_label(const llvm::GlobalValue &global) const {
        const std::string &name = global_names_.at(&global);
        if (!global.hasName() || global.getName() == name) return "";
        llvm::StringRef symbol = global.getName();
        if (symbol.starts_with("\1")) symbol = symbol.drop_front();
        return " __asm__(" + quote(symbol) + ")";
    }

    std::string claim_local(std::string_view raw) {
        std::string base = sanitize(raw), name = base;
        for (unsigned n = 1; taken_.contains(name) || globals_taken_.contains(name); ++n)
            name = base + "_" + std::to_string(n);
        taken_.insert(name);
        return name;
    }

    std::string fresh(std::string_view prefix) {
        std::string name;
        do name = std::string(prefix) + std::to_string(next_temp_++);
        while (taken_.contains(name) || globals_taken_.contains(name));
        taken_.insert(name);
        return name;
    }

    // ---- globals -------------------------------------------------------

    // An address (or an expression over one) inside a global's initializer.
    struct Relocation {
        std::uint64_t offset;
        const llvm::Constant *value;
    };

    struct GlobalBytes {
        std::vector<std::uint8_t> bytes;
        std::vector<Relocation> relocations; // by offset
    };

    // Bytes of `constant` at `offset`; addresses become relocations.
    void serialize(const llvm::Constant *constant, GlobalBytes &out, std::uint64_t offset) {
        std::vector<std::uint8_t> &bytes = out.bytes;
        if (llvm::isa<llvm::ConstantAggregateZero, llvm::UndefValue, llvm::ConstantPointerNull>(constant) &&
            !llvm::isa<llvm::ConstantExpr>(constant))
            return;
        if (auto *integer = llvm::dyn_cast<llvm::ConstantInt>(constant)) {
            const llvm::APInt &value = integer->getValue();
            const std::uint64_t size = layout_.getTypeStoreSize(integer->getType());
            for (std::uint64_t i = 0; i < size && i * 8 < value.getBitWidth(); ++i)
                bytes[offset + i] = static_cast<std::uint8_t>(value.extractBitsAsZExtValue(
                    std::min<unsigned>(8, value.getBitWidth() - static_cast<unsigned>(i * 8)),
                    static_cast<unsigned>(i * 8)));
            return;
        }
        if (auto *fp = llvm::dyn_cast<llvm::ConstantFP>(constant)) {
            const llvm::APInt bits = fp->getValueAPF().bitcastToAPInt();
            const std::uint64_t size = layout_.getTypeStoreSize(fp->getType());
            for (std::uint64_t i = 0; i < size && i * 8 < bits.getBitWidth(); ++i)
                bytes[offset + i] =
                    static_cast<std::uint8_t>(bits.extractBitsAsZExtValue(8, static_cast<unsigned>(i * 8)));
            return;
        }
        if (auto *data = llvm::dyn_cast<llvm::ConstantDataSequential>(constant)) {
            llvm::StringRef raw = data->getRawDataValues();
            std::copy(raw.begin(), raw.end(), bytes.begin() + static_cast<std::ptrdiff_t>(offset));
            return;
        }
        if (auto *structure = llvm::dyn_cast<llvm::ConstantStruct>(constant)) {
            const llvm::StructLayout *layout = layout_.getStructLayout(structure->getType());
            for (unsigned i = 0; i < structure->getNumOperands(); ++i)
                serialize(structure->getOperand(i), out, offset + layout->getElementOffset(i));
            return;
        }
        if (llvm::isa<llvm::ConstantArray, llvm::ConstantVector>(constant)) {
            llvm::Type *element = constant->getType()->isArrayTy() ? constant->getType()->getArrayElementType()
                                                                   : constant->getType()->getScalarType();
            const std::uint64_t stride = layout_.getTypeAllocSize(element);
            for (unsigned i = 0; i < constant->getNumOperands(); ++i)
                serialize(llvm::cast<llvm::Constant>(constant->getOperand(i)), out, offset + i * stride);
            return;
        }
        llvm::Type *t = constant->getType();
        if ((t->isPointerTy() || t->isIntegerTy()) &&
            layout_.getTypeStoreSize(t) == layout_.getPointerSize() &&
            llvm::isa<llvm::GlobalValue, llvm::ConstantExpr>(constant)) {
            out.relocations.push_back({offset, constant});
            return;
        }
        refuse("global initializer: " + describe(*constant));
    }

    std::map<const llvm::GlobalVariable *, GlobalBytes> global_bytes_;
    std::set<const llvm::GlobalVariable *> struct_globals_; // emitted as a struct: refer to as &name

    void layout_globals() {
        for (const llvm::GlobalVariable &global : module_.globals()) {
            if (global.isDeclaration()) continue;
            GlobalBytes &out = global_bytes_[&global];
            out.bytes.assign(std::max<std::uint64_t>(layout_.getTypeAllocSize(global.getValueType()), 1), 0);
            if (global.hasInitializer()) serialize(global.getInitializer(), out, 0);
            std::ranges::sort(out.relocations, {}, &Relocation::offset);
            if (!out.relocations.empty()) struct_globals_.insert(&global);
        }
    }

    // A string literal for bytes [from, to): octal escapes, always three
    // digits, so that none can absorb the next byte; trailing zeros left to
    // the zero fill. "{0}" when all are zero.
    static std::string byte_literal(const std::vector<std::uint8_t> &bytes, std::size_t from, std::size_t to,
                                    std::string_view indent) {
        while (to > from && bytes[to - 1] == 0) --to;
        if (to == from) return "{0}";
        std::string out;
        constexpr std::size_t kLine = 32;
        for (std::size_t at = from; at < to; at += kLine) {
            out += at == from ? "\"" : "\n" + std::string(indent) + "\"";
            for (std::size_t i = at; i < std::min(to, at + kLine); ++i) {
                const std::uint8_t c = bytes[i];
                if (c == '"' || c == '\\' || c == '?' || c < 0x20 || c >= 0x7f)
                    out += std::format("\\{:03o}", c);
                else
                    out += static_cast<char>(c);
            }
            out += "\"";
        }
        return out;
    }

    void emit_global(const llvm::GlobalVariable &global) {
        const std::string &name = global_names_.at(&global);
        llvm::Type *value_type = global.getValueType();
        if (global.getAddressSpace() != 0) refuse("global in another address space: " + name);
        if (global.isDeclaration()) {
            data_ << "extern " << (global.isThreadLocal() ? "_Thread_local " : "")
                  << (global.isConstant() ? "const " : "") << "byte " << name << "[]" << asm_label(global) << ";\n";
            return;
        }
        const std::uint64_t align = global.getAlign() ? global.getAlign()->value()
                                                      : layout_.getPrefTypeAlign(value_type).value();
        std::string head;
        if (global.hasLocalLinkage()) head += "static ";
        if (global.isThreadLocal()) head += "_Thread_local ";
        if (global.isConstant()) head += "const ";
        std::string attributes = std::format(" __attribute__((aligned({})))", align);
        if (global.hasWeakLinkage() || global.hasLinkOnceLinkage() || global.hasCommonLinkage())
            attributes += " __attribute__((weak))";
        const GlobalBytes &layout = global_bytes_.at(&global);
        const std::vector<std::uint8_t> &bytes = layout.bytes;
        if (layout.relocations.empty()) {
            data_ << head << "byte " << name << "[" << bytes.size() << "]" << asm_label(global) << attributes;
            const std::string literal = byte_literal(bytes, 0, bytes.size(), "    ");
            if (literal == "{0}")
                data_ << (global.isConstant() || global.hasLocalLinkage() ? " = {0}" : "") << ";\n";
            else
                data_ << " =\n    " << literal << ";\n";
            return;
        }
        // Bytes with addresses among them: a packed struct of byte runs and
        // address-sized fields, which C can initialize with address constants.
        std::ostringstream fields, values;
        std::uint64_t at = 0;
        unsigned field = 0;
        const unsigned pointer_bits = layout_.getPointerSizeInBits();
        for (const Relocation &relocation : layout.relocations) {
            if (relocation.offset < at) refuse("overlapping relocations in " + name);
            if (relocation.offset > at) {
                fields << "    byte b" << field << "[" << relocation.offset - at << "];\n";
                values << "    " << byte_literal(bytes, at, relocation.offset, "    ") << ",\n";
                ++field;
            }
            const bool pointer = relocation.value->getType()->isPointerTy();
            fields << "    " << (pointer ? "byte *" : int_type(pointer_bits) + " ") << "r" << field << ";\n";
            names_.clear();
            values << "    " << constant(relocation.value).text << ",\n";
            ++field;
            at = relocation.offset + layout_.getPointerSize();
        }
        if (at < bytes.size()) {
            fields << "    byte b" << field << "[" << bytes.size() - at << "];\n";
            values << "    " << byte_literal(bytes, at, bytes.size(), "    ") << ",\n";
        }
        data_ << "/* " << name << ": " << bytes.size() << " bytes, " << layout.relocations.size()
              << " of its words addresses. */\n";
        data_ << head << "struct __attribute__((packed)) {\n" << fields.str() << "} " << name << asm_label(global)
              << attributes << " = {\n" << values.str() << "};\n";
    }

    void emit_alias(const llvm::GlobalAlias &alias) {
        if (!alias.hasLocalLinkage()) refuse("externally visible alias: " + alias.getName().str());
        names_.clear();
        Expr target = constant(alias.getAliasee());
        data_ << "#define " << global_names_.at(&alias) << " (" << target.text << ")\n";
    }

    // ---- functions -----------------------------------------------------

    std::string calling_convention(llvm::CallingConv::ID cc) {
        switch (cc) {
        case llvm::CallingConv::C:
        case llvm::CallingConv::Fast:
        case llvm::CallingConv::Cold:
        case llvm::CallingConv::PreserveMost: return "";
        case llvm::CallingConv::Win64: return "__attribute__((ms_abi)) ";
        case llvm::CallingConv::X86_64_SysV: return "__attribute__((sysv_abi)) ";
        default: refuse("calling convention " + std::to_string(cc));
        }
    }

    std::string prototype(const llvm::Function &fn, bool with_names) {
        std::string out = calling_convention(fn.getCallingConv());
        const std::string result = type(fn.getReturnType());
        out += result + (result.ends_with("*") ? "" : " ") + global_names_.at(&fn) + "(";
        unsigned index = 0;
        for (const llvm::Argument &arg : fn.args()) {
            if (arg.hasByValAttr() || arg.hasStructRetAttr() || arg.hasInAllocaAttr() || arg.hasPreallocatedAttr())
                refuse("by-value or sret parameter in " + fn.getName().str());
            if (index) out += ", ";
            std::string t = type(arg.getType());
            out += t;
            if (with_names) out += (t.ends_with("*") ? "" : " ") + names_.at(&arg);
            ++index;
        }
        if (fn.isVarArg()) out += index ? ", ..." : "...";
        else if (index == 0) out += "void";
        return out + ")";
    }

    void declare_function(const llvm::Function &fn) {
        if (fn.isIntrinsic()) return;
        if (fn.hasPersonalityFn()) refuse("exception handling in " + fn.getName().str());
        std::string head;
        if (fn.hasLocalLinkage()) head = "static ";
        else if (fn.isDeclaration() || fn.hasAvailableExternallyLinkage()) head = "extern ";
        std::string attributes;
        if (fn.hasWeakLinkage() || fn.hasLinkOnceLinkage()) attributes += " __attribute__((weak))";
        if (fn.doesNotReturn()) attributes += " __attribute__((noreturn))";
        if (fn.hasFnAttribute(llvm::Attribute::NoInline)) attributes += " __attribute__((noinline))";
        if (fn.hasFnAttribute(llvm::Attribute::Naked)) refuse("naked function " + fn.getName().str());
        decls_ << head << prototype(fn, false) << asm_label(fn) << attributes << ";\n";
    }

    static std::vector<const llvm::BasicBlock *> block_order(const llvm::Function &fn) {
        std::vector<const llvm::BasicBlock *> order;
        llvm::ReversePostOrderTraversal<const llvm::Function *> rpo(&fn);
        for (const llvm::BasicBlock *block : rpo) order.push_back(block);
        return order;
    }

    void emit_function(const llvm::Function &fn) {
        names_.clear();
        taken_.clear();
        labels_.clear();
        pending_.clear();
        body_.str("");
        next_temp_ = 0;
        needs_fenv_ = false;

        unsigned index = 0;
        for (const llvm::Argument &arg : fn.args())
            names_[&arg] = arg.hasName() ? claim_local(arg.getName()) : claim_local("a" + std::to_string(index++));
        const std::vector<const llvm::BasicBlock *> order = block_order(fn);
        const std::set<const llvm::BasicBlock *> reachable(order.begin(), order.end());
        unsigned unnamed_block = 0;
        std::set<std::string> label_names;
        for (const llvm::BasicBlock *block : order) {
            std::string base = block->hasName() ? sanitize(block->getName()) : "bb" + std::to_string(unnamed_block++);
            std::string label = base;
            for (unsigned n = 1; label_names.contains(label); ++n) label = base + "_" + std::to_string(n);
            label_names.insert(label);
            labels_[block] = label;
        }
        // Phis are assigned on edges, so they are declared up front.
        std::ostringstream phis;
        for (const llvm::BasicBlock *block : order)
            for (const llvm::PHINode &phi : block->phis()) {
                names_[&phi] = phi.hasName() ? claim_local(phi.getName()) : fresh("v");
                phis << "    " << declaration(phi.getType(), names_.at(&phi)) << ";\n";
            }

        // Each block starts with a placeholder line, kept as a label when a
        // goto names it.
        used_labels_.clear();
        hoisted_.clear();
        hoisted_decls_.str("");
        if (!emit_structured(fn, order)) {
            // Irreducible (or too deep to nest): the blocks in order, with gotos.
            body_.str("");
            used_labels_.clear();
            hoisted_.clear();
            hoisted_decls_.str("");
            for (std::size_t i = 0; i < order.size(); ++i) {
                const llvm::BasicBlock *block = order[i];
                const llvm::BasicBlock *next = i + 1 < order.size() ? order[i + 1] : nullptr;
                if (i != 0) body_ << '\1' << labels_.at(block) << "\n";
                emit_block(*block, next, reachable);
            }
        }
        std::string body;
        std::istringstream lines(body_.str());
        for (std::string text; std::getline(lines, text);) {
            if (text.starts_with('\1')) {
                if (used_labels_.contains(text.substr(1))) body += text.substr(1) + ":\n";
                continue;
            }
            body += text + "\n";
        }

        code_ << "\n" << (fn.hasLocalLinkage() ? "static " : "") << prototype(fn, true) << " {\n";
        if (needs_fenv_) code_ << "    #pragma STDC FENV_ACCESS ON\n";
        code_ << phis.str() << hoisted_decls_.str() << body << "}\n";
    }

    std::set<std::string> used_labels_;

    // ---- structured control flow -------------------------------------------
    //
    // Dominator-tree structuring (after Ramsey, "Beyond Relooper", 2022) for
    // reducible CFGs. A block is emitted where its immediate dominator is:
    // inline at the one edge into it when it has a single forward
    // predecessor; otherwise (a merge block) after the code of its dominator,
    // ordered by reverse post-order. Loop headers open `for (;;)`. Every path
    // ends in an explicit transfer: an edge to the block that follows
    // textually is left implicit; one back to the innermost loop's header is
    // `continue`; one to the block after the innermost loop or switch is
    // `break`; anything else is `goto`.

    struct Shape {
        std::map<const llvm::BasicBlock *, unsigned> rpo;
        std::set<const llvm::BasicBlock *> headers, merges;
        std::map<const llvm::BasicBlock *, std::vector<const llvm::BasicBlock *>> merge_children; // by rpo
        std::map<const llvm::BasicBlock *, std::set<const llvm::BasicBlock *>> loop_blocks;     // by header
    };
    Shape shape_;

    struct Flow {
        const llvm::BasicBlock *fallthrough = nullptr; // emitted right after the current statement
        const llvm::BasicBlock *loop = nullptr;        // innermost loop's header (`continue`)
        const llvm::BasicBlock *loop_follow = nullptr; // what `break` reaches out of that loop
        bool in_switch = false;                        // `break` belongs to a switch
        const llvm::BasicBlock *switch_follow = nullptr;
    };

    bool backward(const llvm::BasicBlock *from, const llvm::BasicBlock *to) const {
        return shape_.rpo.at(to) <= shape_.rpo.at(from);
    }

    // False for an irreducible CFG.
    bool build_shape(const llvm::Function &fn, const std::vector<const llvm::BasicBlock *> &order) {
        shape_ = {};
        for (unsigned i = 0; i < order.size(); ++i) shape_.rpo[order[i]] = i;
        llvm::DominatorTree dom(const_cast<llvm::Function &>(fn));
        for (const llvm::BasicBlock *block : order) {
            std::set<const llvm::BasicBlock *> forward;
            for (const llvm::BasicBlock *pred : llvm::predecessors(block)) {
                if (!shape_.rpo.contains(pred)) continue;
                if (backward(pred, block)) {
                    if (!dom.dominates(block, pred)) return false; // a loop entered other than at its header
                    shape_.headers.insert(block);
                } else {
                    forward.insert(pred);
                }
            }
            if (forward.size() >= 2) shape_.merges.insert(block);
        }
        // A merge block outside a loop its header dominates follows the
        // loop; values it uses from inside are declared up front.
        llvm::LoopInfo loops(dom);
        for (const llvm::BasicBlock *header : shape_.headers) {
            const llvm::Loop *loop = loops.getLoopFor(header);
            if (loop == nullptr || loop->getHeader() != header) return false;
            std::set<const llvm::BasicBlock *> &blocks = shape_.loop_blocks[header];
            blocks.insert(loop->block_begin(), loop->block_end());
            for (const llvm::BasicBlock *block : blocks)
                for (const llvm::Instruction &inst : *block)
                    for (const llvm::Use &use : inst.uses()) {
                        const auto *user = llvm::dyn_cast<llvm::Instruction>(use.getUser());
                        if (user == nullptr) continue;
                        // A phi reads its value at the end of the incoming block.
                        const auto *phi = llvm::dyn_cast<llvm::PHINode>(user);
                        const llvm::BasicBlock *at = phi ? phi->getIncomingBlock(use) : user->getParent();
                        if (!blocks.contains(at)) hoisted_.insert(&inst);
                    }
        }
        for (const llvm::BasicBlock *block : order) {
            const llvm::DomTreeNode *node = dom.getNode(block);
            std::vector<const llvm::BasicBlock *> &children = shape_.merge_children[block];
            for (const llvm::DomTreeNode *child : node->children())
                if (shape_.merges.contains(child->getBlock())) children.push_back(child->getBlock());
            std::ranges::sort(children, {}, [&](const llvm::BasicBlock *b) { return shape_.rpo.at(b); });
        }
        return true;
    }

    bool emit_structured(const llvm::Function &fn, const std::vector<const llvm::BasicBlock *> &order) {
        constexpr unsigned kMaxBlocks = 4000, kMaxDepth = 48;
        if (order.size() > kMaxBlocks || !build_shape(fn, order)) return false;
        // Values named or folded so far belong to this attempt only.
        const auto names = names_;
        const auto taken = taken_;
        const auto temp = next_temp_;
        depth_ = deepest_ = 0;
        tree(order.front(), {});
        if (deepest_ <= kMaxDepth) return true;
        names_ = names;
        taken_ = taken;
        next_temp_ = temp;
        pending_.clear();
        depth_ = 0;
        return false;
    }

    // Runs `emit` one level deeper and returns what it wrote.
    template <typename F> std::string nested(F &&emit) {
        std::ostringstream saved;
        saved.swap(body_);
        ++depth_;
        deepest_ = std::max(deepest_, depth_);
        emit();
        --depth_;
        saved.swap(body_);
        return saved.str();
    }

    void tree(const llvm::BasicBlock *block, const Flow &flow) {
        // Only merge blocks and loop headers can be goto targets.
        if (shape_.merges.contains(block) || shape_.headers.contains(block)) body_ << '\1' << labels_.at(block) << "\n";
        if (!shape_.headers.contains(block)) {
            within(block, shape_.merge_children.at(block), flow);
            return;
        }
        const std::set<const llvm::BasicBlock *> &blocks = shape_.loop_blocks.at(block);
        std::vector<const llvm::BasicBlock *> inside, after;
        for (const llvm::BasicBlock *merge : shape_.merge_children.at(block))
            (blocks.contains(merge) ? inside : after).push_back(merge);
        Flow loop{.fallthrough = block, .loop = block, .loop_follow = after.empty() ? flow.fallthrough : after.front()};
        line("for (;;) {");
        body_ << nested([&] { within(block, inside, loop); });
        line("}");
        for (std::size_t i = 0; i < after.size(); ++i) {
            Flow next = flow;
            if (i + 1 < after.size()) next.fallthrough = after[i + 1];
            tree(after[i], next);
        }
    }

    void within(const llvm::BasicBlock *block, std::span<const llvm::BasicBlock *const> merges, const Flow &flow) {
        if (merges.empty()) {
            for (const llvm::Instruction &inst : *block)
                if (!llvm::isa<llvm::PHINode>(inst) && !inst.isTerminator()) emit_instruction(inst);
            structured_terminator(*block, flow);
            return;
        }
        Flow inner = flow;
        inner.fallthrough = merges.back();
        within(block, merges.first(merges.size() - 1), inner);
        tree(merges.back(), flow);
    }

    void transfer(const llvm::BasicBlock &from, const llvm::BasicBlock *to, const Flow &flow) {
        for (const std::string &copy : edge_copies(from, to)) line(copy);
        if (to == flow.fallthrough) return;
        if (backward(&from, to)) {
            line(to == flow.loop ? "continue;" : go_to(to));
            return;
        }
        if (shape_.merges.contains(to)) {
            const bool breaks = flow.in_switch ? to == flow.switch_follow : flow.loop != nullptr && to == flow.loop_follow;
            line(breaks ? "break;" : go_to(to));
            return;
        }
        tree(to, flow);
    }

    // A statement that transfers control (whole tokens: `returned = 1;` is not
    // a return).
    static bool is_jump(std::string_view statement) {
        return statement == "return;" || statement.starts_with("return ") || statement.starts_with("goto ") ||
               statement == "continue;" || statement == "break;" || statement == "__builtin_unreachable();" ||
               statement == "__builtin_trap();" || statement.starts_with("__attribute__((musttail)) return ");
    }

    // Whether the statements in `text` cannot complete normally.
    static bool ends_in_jump(const std::string &text) {
        std::string_view rest(text);
        while (rest.ends_with('\n')) rest.remove_suffix(1);
        const std::size_t start = rest.find_last_of('\n');
        std::string_view last = start == std::string_view::npos ? rest : rest.substr(start + 1);
        while (last.starts_with(' ')) last.remove_prefix(1);
        return is_jump(last);
    }

    // A one-line branch body that may stand without braces.
    static bool simple_statement(const std::string &text) {
        std::string_view body(text);
        while (body.ends_with('\n')) body.remove_suffix(1);
        if (body.find('\n') != std::string_view::npos || body.find('\1') != std::string_view::npos) return false;
        while (body.starts_with(' ')) body.remove_prefix(1);
        return is_jump(body) && !body.starts_with("__");
    }

    static std::string trimmed(const std::string &text) {
        std::string_view body(text);
        while (body.ends_with('\n')) body.remove_suffix(1);
        while (body.starts_with(' ')) body.remove_prefix(1);
        return std::string(body);
    }

    void conditional(const std::string &condition, const std::string &body) {
        if (simple_statement(body)) {
            line("if (" + condition + ") " + trimmed(body));
            return;
        }
        line("if (" + condition + ") {");
        body_ << body;
        line("}");
    }

    // `text` (one level deeper than the current statement) without that
    // level, when it is a single if statement: an else branch to print as
    // `else if`. Empty otherwise.
    std::string else_if(const std::string &text) const {
        const std::string own(4 * (depth_ + 2), ' ');
        if (!text.starts_with(own + "if (")) return "";
        std::istringstream lines(text);
        std::string out, row, last;
        bool first = true;
        while (std::getline(lines, row)) {
            if (!first && row.starts_with(own) && row.size() > own.size() && row[own.size()] != ' ' &&
                !row.substr(own.size()).starts_with("}"))
                return ""; // a second statement at that level
            first = false;
            last = row;
            out += (row.starts_with(own) ? row.substr(own.size()) : row) + "\n";
        }
        if (last != own + "}") return "";
        // The chained if closes at the current level.
        std::string shifted;
        std::istringstream again(out);
        bool head = true;
        while (std::getline(again, row)) {
            shifted += head || row.starts_with('\1') ? row : std::string(4 * (depth_ + 1), ' ') + row;
            shifted += "\n";
            head = false;
        }
        return shifted;
    }

    void structured_terminator(const llvm::BasicBlock &block, const Flow &flow) {
        const llvm::Instruction &inst = *block.getTerminator();
        if (const auto *branch = llvm::dyn_cast<llvm::BranchInst>(&inst)) {
            if (branch->isUnconditional() || branch->getSuccessor(0) == branch->getSuccessor(1)) {
                transfer(block, branch->getSuccessor(0), flow);
                return;
            }
            const std::string condition = wrap(value(branch->getCondition()), branch->getCondition()->getType(), 2);
            const std::string negated = "!" + parenthesized(condition);
            const std::string yes = nested([&] { transfer(block, branch->getSuccessor(0), flow); });
            const std::string no = nested([&] { transfer(block, branch->getSuccessor(1), flow); });
            if (yes.empty() && no.empty()) return;
            if (yes.empty()) return conditional(negated, no);
            if (no.empty()) return conditional(condition, yes);
            // The branch that cannot complete goes under the if; the other
            // follows unindented.
            auto unnest = [](const std::string &text) {
                std::string out;
                std::istringstream lines(text);
                for (std::string row; std::getline(lines, row);)
                    out += (row.starts_with("    ") ? row.substr(4) : row) + "\n";
                return out;
            };
            if (ends_in_jump(yes)) {
                conditional(condition, yes);
                body_ << unnest(no);
            } else if (ends_in_jump(no)) {
                conditional(negated, no);
                body_ << unnest(yes);
            } else if (depth_ >= 3 && flow.fallthrough != nullptr) {
                // Deep already: the shorter branch jumps to where both meet,
                // and the longer one follows unindented.
                const std::string join =
                    flow.fallthrough == flow.loop ? std::string("continue;") : go_to(flow.fallthrough);
                const std::string indent(4 * (depth_ + 2), ' ');
                const bool yes_shorter = std::ranges::count(yes, '\n') <= std::ranges::count(no, '\n');
                conditional(yes_shorter ? condition : negated, (yes_shorter ? yes : no) + indent + join + "\n");
                body_ << unnest(yes_shorter ? no : yes);
            } else {
                line("if (" + condition + ") {");
                body_ << yes;
                if (const std::string chained = else_if(no); !chained.empty()) {
                    body_ << std::string(4 * (depth_ + 1), ' ') << "} else " << chained;
                    return;
                }
                line("} else {");
                body_ << no;
                line("}");
            }
            return;
        }
        if (const auto *sw = llvm::dyn_cast<llvm::SwitchInst>(&inst)) {
            Flow cases_flow = flow;
            cases_flow.fallthrough = nullptr;
            cases_flow.in_switch = true;
            cases_flow.switch_follow = flow.fallthrough;
            line("switch (" + assigned(sw->getCondition()) + ") {");
            std::map<const llvm::BasicBlock *, std::vector<std::string>> cases;
            std::vector<const llvm::BasicBlock *> case_order;
            for (const auto &c : sw->cases()) {
                if (!cases.contains(c.getCaseSuccessor())) case_order.push_back(c.getCaseSuccessor());
                cases[c.getCaseSuccessor()].push_back("case " + constant(c.getCaseValue()).text + ":");
            }
            const llvm::BasicBlock *fallback = sw->getDefaultDest();
            if (!cases.contains(fallback)) case_order.push_back(fallback);
            cases[fallback].push_back("default:");
            for (const llvm::BasicBlock *target : case_order) {
                std::string labels;
                for (const std::string &label : cases.at(target)) labels += (labels.empty() ? "" : " ") + label;
                line(labels);
                body_ << nested([&] { transfer(block, target, cases_flow); });
            }
            line("}");
            return;
        }
        emit_terminator(inst, nullptr, {});
    }

    std::string go_to(const llvm::BasicBlock *block) {
        used_labels_.insert(labels_.at(block));
        return "goto " + labels_.at(block) + ";";
    }

    // Values used past the end of the loop that defines them are declared
    // at the top of the function.
    std::set<const llvm::Instruction *> hoisted_;
    std::ostringstream hoisted_decls_;

    std::string local(const llvm::Instruction &inst, llvm::Type *t, const std::string &name) {
        if (!hoisted_.contains(&inst)) return declaration(t, name);
        hoisted_decls_ << "    " << declaration(t, name) << ";\n";
        return name;
    }

    std::string declaration(llvm::Type *t, const std::string &name) {
        std::string c = type(t);
        return c + (c.ends_with("*") ? "" : " ") + name;
    }

    // ---- inlining ------------------------------------------------------

    // A call of a function that touches no memory, returns and does not unwind.
    static bool pure_call(const llvm::CallBase &call) {
        const llvm::Function *callee = call.getCalledFunction();
        return callee != nullptr && !callee->isIntrinsic() && call.getFunctionType() == callee->getFunctionType() &&
               callee->doesNotAccessMemory() && callee->willReturn() && callee->doesNotThrow() &&
               !call.isMustTailCall();
    }

    static bool writes_or_effects(const llvm::Instruction &inst) {
        if (const auto *call = llvm::dyn_cast<llvm::CallBase>(&inst)) {
            if (const auto *intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(call))
                if (intrinsic->isAssumeLikeIntrinsic() || pure_intrinsic(intrinsic->getIntrinsicID())) return false;
            return !pure_call(*call);
        }
        return inst.mayWriteToMemory() || inst.mayHaveSideEffects() || llvm::isa<llvm::FenceInst>(inst);
    }

    static bool pure_intrinsic(llvm::Intrinsic::ID id) {
        switch (id) {
        case llvm::Intrinsic::fshl: case llvm::Intrinsic::fshr: case llvm::Intrinsic::ctpop:
        case llvm::Intrinsic::ctlz: case llvm::Intrinsic::cttz: case llvm::Intrinsic::bswap:
        case llvm::Intrinsic::bitreverse: case llvm::Intrinsic::abs: case llvm::Intrinsic::umin:
        case llvm::Intrinsic::umax: case llvm::Intrinsic::smin: case llvm::Intrinsic::smax:
        case llvm::Intrinsic::uadd_sat: case llvm::Intrinsic::usub_sat: case llvm::Intrinsic::fabs:
        case llvm::Intrinsic::sqrt: case llvm::Intrinsic::floor: case llvm::Intrinsic::ceil:
        case llvm::Intrinsic::trunc: case llvm::Intrinsic::round: case llvm::Intrinsic::rint:
        case llvm::Intrinsic::nearbyint: case llvm::Intrinsic::roundeven: case llvm::Intrinsic::copysign:
        case llvm::Intrinsic::minnum: case llvm::Intrinsic::maxnum: case llvm::Intrinsic::fma:
        case llvm::Intrinsic::fmuladd: case llvm::Intrinsic::fptosi_sat: case llvm::Intrinsic::fptoui_sat:
        case llvm::Intrinsic::expect:
            return true;
        default: return false;
        }
    }

    // Whether `inst` can be folded into its one user.
    bool foldable(const llvm::Instruction &inst, const Expr &expr) const {
        if (!inst.hasOneUse() || expr.text.size() > 100) return false;
        if (llvm::isa<llvm::PHINode, llvm::AllocaInst, llvm::InsertValueInst, llvm::InsertElementInst,
                      llvm::AtomicCmpXchgInst, llvm::AtomicRMWInst>(inst))
            return false;
        if (const auto *call = llvm::dyn_cast<llvm::CallBase>(&inst)) {
            const auto *intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(call);
            if (intrinsic ? !pure_intrinsic(intrinsic->getIntrinsicID()) : !pure_call(*call)) return false;
        }
        if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst); load && !load->isSimple()) return false;
        const auto *user = llvm::cast<llvm::Instruction>(*inst.user_begin());
        if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(user)) {
            // Into the copy on the edge out of this block, unless it reads a
            // phi that the same parallel copy assigns.
            if (phi->getIncomingBlock(*inst.use_begin()) != inst.getParent() ||
                reads_phi_of(inst, phi->getParent()))
                return false;
            user = inst.getParent()->getTerminator();
        } else if (user->getParent() != inst.getParent()) {
            return false;
        }
        if (expr.reads_memory)
            for (const llvm::Instruction *at = inst.getNextNode(); at != user; at = at->getNextNode())
                if (writes_or_effects(*at)) return false;
        return true;
    }

    // Whether `inst`, or a value folded into it, reads a phi of `block`.
    bool reads_phi_of(const llvm::Instruction &inst, const llvm::BasicBlock *block) const {
        for (const llvm::Value *operand : inst.operands()) {
            if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(operand); phi && phi->getParent() == block) return true;
            if (const auto *folded = llvm::dyn_cast<llvm::Instruction>(operand);
                folded && !llvm::isa<llvm::PHINode>(folded) && !names_.contains(folded) &&
                reads_phi_of(*folded, block))
                return true;
        }
        return false;
    }

    // ---- values --------------------------------------------------------

    Expr value(const llvm::Value *v) {
        if (auto it = pending_.find(v); it != pending_.end()) {
            Expr expr = it->second;
            pending_.erase(it);
            return expr;
        }
        if (auto it = names_.find(v); it != names_.end()) return {it->second, 0, true, false};
        if (const auto *c = llvm::dyn_cast<llvm::Constant>(v)) return constant(c);
        refuse("value with no definition in scope: " + describe(*v));
    }

    // `v` as an operand of an operator: parenthesized above `max_level`,
    // cast to its own C type when not exact.
    std::string operand(const llvm::Value *v, int max_level = 1) {
        Expr expr = value(v);
        return wrap(expr, v->getType(), max_level);
    }

    std::string wrap(const Expr &expr, llvm::Type *t, int max_level = 1) {
        if (!expr.exact && t->isIntegerTy() && t->getIntegerBitWidth() > 1) {
            std::string inner = expr.level > 1 ? "(" + expr.text + ")" : expr.text;
            std::string cast = "(" + type(t) + ")" + inner;
            return max_level >= 1 ? cast : "(" + cast + ")";
        }
        return expr.level > max_level ? "(" + expr.text + ")" : expr.text;
    }

    // `v` where it is converted as if by assignment (an initializer, an
    // argument, a return value): any type whose low bits are right will do.
    std::string assigned(const llvm::Value *v) {
        Expr expr = value(v);
        return expr.text;
    }

    // `v` as a signed operand.
    std::string signed_operand(const llvm::Value *v) {
        const unsigned bits = v->getType()->getIntegerBitWidth();
        if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(v); c && bits <= 64) {
            const std::int64_t s = c->getSExtValue();
            if (s >= 0) return "(" + int_type(bits, true) + ")" + std::to_string(s);
            if (s == std::numeric_limits<std::int64_t>::min()) return "(s64)(-0x7fffffffffffffff - 1)";
            return "(" + int_type(bits, true) + ")(" + std::to_string(s) + ")";
        }
        return "(" + int_type(bits, true) + ")" + operand(v);
    }

    Expr constant(const llvm::Constant *c) {
        llvm::Type *t = c->getType();
        if (const auto *integer = llvm::dyn_cast<llvm::ConstantInt>(c)) {
            const unsigned bits = integer->getBitWidth();
            if (bits == 1) return {integer->isOne() ? "true" : "false"};
            const llvm::APInt &v = integer->getValue();
            if (bits == 32) return {number(v) + "u"};
            if (bits == 64) return {number(v) + "ull"};
            std::string literal = number(v) + (v.getActiveBits() > 64 ? "uwb" : v.getActiveBits() > 32 ? "ull" : "u");
            return {"(" + int_type(bits) + ")" + literal, 1};
        }
        if (const auto *fp = llvm::dyn_cast<llvm::ConstantFP>(c)) return fp_constant(fp);
        if (llvm::isa<llvm::ConstantPointerNull>(c)) return {"(byte *)0", 1};
        if (llvm::isa<llvm::UndefValue, llvm::ConstantAggregateZero>(c) && !llvm::isa<llvm::ConstantExpr>(c))
            return zero(t);
        if (const auto *fn = llvm::dyn_cast<llvm::Function>(c)) return {"(byte *)&" + global_names_.at(fn), 1};
        if (const auto *global = llvm::dyn_cast<llvm::GlobalVariable>(c)) {
            if (struct_globals_.contains(global)) return {"(byte *)&" + global_names_.at(global), 1};
            if (global->isConstant()) return {"(byte *)" + global_names_.at(global), 1};
            return {global_names_.at(global)};
        }
        if (const auto *alias = llvm::dyn_cast<llvm::GlobalAlias>(c)) return {global_names_.at(alias)};
        if (llvm::isa<llvm::ConstantStruct, llvm::ConstantArray, llvm::ConstantVector, llvm::ConstantDataSequential>(c)) {
            std::string out = "(" + type(t) + "){";
            const bool array = t->isArrayTy();
            if (array) out += " {";
            for (unsigned i = 0; i < element_count(t); ++i)
                out += (i ? ", " : " ") + assigned(c->getAggregateElement(i));
            out += array ? " } }" : " }";
            return {"(" + out + ")"};
        }
        if (const auto *expression = llvm::dyn_cast<llvm::ConstantExpr>(c)) {
            std::unique_ptr<llvm::Instruction, void (*)(llvm::Instruction *)> inst(
                const_cast<llvm::ConstantExpr *>(expression)->getAsInstruction(),
                [](llvm::Instruction *i) { i->deleteValue(); });
            return instruction_expr(*inst);
        }
        refuse("constant " + describe(*c));
    }

    Expr zero(llvm::Type *t) {
        if (t->isIntegerTy()) return constant(llvm::ConstantInt::get(t, 0));
        if (t->isFloatingPointTy()) return fp_constant(llvm::cast<llvm::ConstantFP>(llvm::ConstantFP::get(t, 0.0)));
        if (t->isPointerTy()) return {"(byte *)0", 1};
        return {"((" + type(t) + "){0})"};
    }

    static unsigned element_count(llvm::Type *t) {
        if (auto *structure = llvm::dyn_cast<llvm::StructType>(t)) return structure->getNumElements();
        if (auto *array = llvm::dyn_cast<llvm::ArrayType>(t)) return static_cast<unsigned>(array->getNumElements());
        return llvm::cast<llvm::FixedVectorType>(t)->getNumElements();
    }

    Expr fp_constant(const llvm::ConstantFP *fp) {
        const llvm::APFloat &value = fp->getValueAPF();
        llvm::Type *t = fp->getType();
        if (value.isFinite() && (t->isDoubleTy() || t->isFloatTy())) {
            if (t->isDoubleTy()) {
                std::string text = fp_text(value.convertToDouble());
                return {text, text.starts_with("-") ? 1 : 0};
            }
            std::string text = fp_text(value.convertToFloat()) + "f";
            return {text, text.starts_with("-") ? 1 : 0};
        }
        helpers_.insert("BITCAST");
        const unsigned bits = static_cast<unsigned>(t->getPrimitiveSizeInBits().getFixedValue());
        Expr bits_expr = constant(llvm::ConstantInt::get(fp->getContext(), value.bitcastToAPInt()));
        (void)bits;
        return {"BITCAST(" + type(t) + ", " + bits_expr.text + ")"};
    }

    // ---- instructions --------------------------------------------------

    void emit_block(const llvm::BasicBlock &block, const llvm::BasicBlock *next,
                    const std::set<const llvm::BasicBlock *> &reachable) {
        for (const llvm::Instruction &inst : block) {
            if (llvm::isa<llvm::PHINode>(inst)) continue;
            if (inst.isTerminator()) {
                emit_terminator(inst, next, reachable);
                continue;
            }
            emit_instruction(inst);
        }
    }

    unsigned depth_ = 0; // statement nesting inside the function body
    unsigned deepest_ = 0;

    void line(const std::string &text) { body_ << std::string(4 * (depth_ + 1), ' ') << text << "\n"; }

    void define(const llvm::Instruction &inst, const Expr &expr) {
        if (foldable(inst, expr)) {
            pending_[&inst] = expr;
            return;
        }
        const std::string name = inst.hasName() ? claim_local(inst.getName()) : fresh("v");
        line(local(inst, inst.getType(), name) + " = " + expr.text + ";");
        names_[&inst] = name;
    }

    void emit_instruction(const llvm::Instruction &inst) {
        if (const auto *intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(&inst)) {
            switch (intrinsic->getIntrinsicID()) {
            case llvm::Intrinsic::lifetime_start:
            case llvm::Intrinsic::lifetime_end:
            case llvm::Intrinsic::experimental_noalias_scope_decl:
            case llvm::Intrinsic::dbg_declare:
            case llvm::Intrinsic::dbg_value:
            case llvm::Intrinsic::dbg_label:
            case llvm::Intrinsic::donothing:
            case llvm::Intrinsic::sideeffect:
            case llvm::Intrinsic::pseudoprobe:
            case llvm::Intrinsic::assume:
            case llvm::Intrinsic::invariant_start:
            case llvm::Intrinsic::invariant_end: return;
            case llvm::Intrinsic::trap:
            case llvm::Intrinsic::ubsantrap: line("__builtin_trap();"); return;
            case llvm::Intrinsic::debugtrap: line("__builtin_debugtrap();"); return;
            case llvm::Intrinsic::memcpy:
            case llvm::Intrinsic::memcpy_inline:
            case llvm::Intrinsic::memmove:
            case llvm::Intrinsic::memset:
            case llvm::Intrinsic::memset_inline: {
                const auto id = intrinsic->getIntrinsicID();
                const char *name = id == llvm::Intrinsic::memmove                                         ? "memmove"
                                   : id == llvm::Intrinsic::memset || id == llvm::Intrinsic::memset_inline ? "memset"
                                                                                                           : "memcpy";
                std::string first = assigned(intrinsic->getArgOperand(0));
                std::string second = name == std::string_view("memset")
                                         ? "(int)" + operand(intrinsic->getArgOperand(1))
                                         : assigned(intrinsic->getArgOperand(1));
                line(std::format("__builtin_{}({}, {}, {});", name, first, second,
                                 assigned(intrinsic->getArgOperand(2))));
                return;
            }
            default: break;
            }
        }
        if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
            emit_store(*store);
            return;
        }
        if (const auto *fence = llvm::dyn_cast<llvm::FenceInst>(&inst)) {
            line("__atomic_thread_fence(" + order(fence->getOrdering()) + ");");
            return;
        }
        if (const auto *alloca = llvm::dyn_cast<llvm::AllocaInst>(&inst)) {
            emit_alloca(*alloca);
            return;
        }
        // Clang's vector_size cannot represent a vector of pointers. When
        // only scalar lanes escape, capture the integer addresses once and
        // apply inttoptr at each extractelement (e.g. vectorized __chkstk).
        if (const auto *cast = llvm::dyn_cast<llvm::IntToPtrInst>(&inst);
            cast && llvm::isa<llvm::FixedVectorType>(cast->getType()) && cast->getAddressSpace() == 0 &&
            std::all_of(cast->user_begin(), cast->user_end(),
                        [](const llvm::User *user) { return llvm::isa<llvm::ExtractElementInst>(user); })) {
            const std::string name = inst.hasName() ? claim_local(inst.getName()) : fresh("v");
            line(local(inst, cast->getSrcTy(), name) + " = " + assigned(cast->getOperand(0)) + ";");
            names_[&inst] = name;
            return;
        }
        if (const auto *insert = llvm::dyn_cast<llvm::InsertValueInst>(&inst)) {
            const std::string base = assigned(insert->getAggregateOperand());
            const std::string name = inst.hasName() ? claim_local(inst.getName()) : fresh("v");
            line(local(inst, inst.getType(), name) + " = " + base + ";");
            line(name + member_path(insert->getAggregateOperand()->getType(), insert->getIndices()) + " = " +
                 assigned(insert->getInsertedValueOperand()) + ";");
            names_[&inst] = name;
            return;
        }
        if (const auto *insert = llvm::dyn_cast<llvm::InsertElementInst>(&inst)) {
            const std::string base = assigned(insert->getOperand(0));
            const std::string element = assigned(insert->getOperand(1));
            const std::string at = assigned(insert->getOperand(2));
            const std::string name = inst.hasName() ? claim_local(inst.getName()) : fresh("v");
            line(local(inst, inst.getType(), name) + " = " + base + ";");
            line(name + "[" + at + "] = " + element + ";");
            names_[&inst] = name;
            return;
        }
        if (const auto *cmpxchg = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&inst)) {
            llvm::Type *t = cmpxchg->getNewValOperand()->getType();
            if (!t->isIntegerTy() && !t->isPointerTy()) refuse("cmpxchg of " + describe_type(t));
            const std::string name = inst.hasName() ? claim_local(inst.getName()) : fresh("v");
            const std::string pointer = operand(cmpxchg->getPointerOperand(), 1);
            const std::string expected = assigned(cmpxchg->getCompareOperand());
            const std::string desired = assigned(cmpxchg->getNewValOperand());
            if (!hoisted_.contains(&inst)) line(declaration(inst.getType(), name) + ";");
            else local(inst, inst.getType(), name);
            line(name + ".f0 = " + expected + ";");
            line(std::format("{}.f1 = __atomic_compare_exchange_n(({} *){}, &{}.f0, {}, {}, {}, {});", name, type(t),
                             pointer, name, desired, cmpxchg->isWeak() ? "true" : "false",
                             order(cmpxchg->getSuccessOrdering()), order(cmpxchg->getFailureOrdering())));
            names_[&inst] = name;
            return;
        }
        if (const auto *rmw = llvm::dyn_cast<llvm::AtomicRMWInst>(&inst)) {
            emit_atomicrmw(*rmw);
            return;
        }
        if (const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
            emit_call(*call);
            return;
        }
        if (inst.getType()->isVoidTy()) refuse("instruction " + describe(inst));
        define(inst, instruction_expr(inst));
    }

    static std::string order(llvm::AtomicOrdering ordering) {
        switch (ordering) {
        case llvm::AtomicOrdering::Monotonic: return "__ATOMIC_RELAXED";
        case llvm::AtomicOrdering::Acquire: return "__ATOMIC_ACQUIRE";
        case llvm::AtomicOrdering::Release: return "__ATOMIC_RELEASE";
        case llvm::AtomicOrdering::AcquireRelease: return "__ATOMIC_ACQ_REL";
        case llvm::AtomicOrdering::SequentiallyConsistent: return "__ATOMIC_SEQ_CST";
        default: return "__ATOMIC_RELAXED";
        }
    }

    void emit_alloca(const llvm::AllocaInst &alloca) {
        const std::string name = alloca.hasName() ? claim_local(alloca.getName()) : fresh("frame");
        const std::uint64_t align = alloca.getAlign().value();
        const auto *count = llvm::dyn_cast<llvm::ConstantInt>(alloca.getArraySize());
        const bool fixed = count != nullptr && alloca.getParent()->isEntryBlock();
        if (fixed) {
            const std::uint64_t size =
                std::max<std::uint64_t>(layout_.getTypeAllocSize(alloca.getAllocatedType()) * count->getZExtValue(), 1);
            line(std::format("byte {}[{}] __attribute__((aligned({})));", name, size, align));
        } else {
            const std::uint64_t element = layout_.getTypeAllocSize(alloca.getAllocatedType());
            line(std::format("{} = __builtin_alloca_with_align({} * (uptr){}, {});", local(alloca, alloca.getType(), name), element,
                             operand(alloca.getArraySize()), align * 8));
        }
        names_[&alloca] = name;
    }

    void check_memory_type(llvm::Type *t) {
        if (auto *integer = llvm::dyn_cast<llvm::IntegerType>(t); integer && !memory_width_ok(integer->getBitWidth()))
            refuse("memory access of " + describe_type(t));
        if (t->isStructTy() || t->isArrayTy()) refuse("memory access of aggregate " + describe_type(t));
        if (t->isX86_FP80Ty() && layout_.getTypeStoreSize(t) != 16 && layout_.getTypeAllocSize(t) != 16)
            refuse("memory access of x86_fp80 at this data layout");
    }

    void emit_store(const llvm::StoreInst &store) {
        llvm::Type *t = store.getValueOperand()->getType();
        check_memory_type(t);
        const std::string v = assigned(store.getValueOperand());
        const std::string p = assigned(store.getPointerOperand());
        if (store.isAtomic()) {
            line(std::format("__atomic_store_n(({} *){}, {}, {});", type(t), parenthesize_cast_target(p), v,
                             order(store.getOrdering())));
        } else if (store.isVolatile()) {
            line(std::format("*(volatile {} *){} = {};", type(t), parenthesize_cast_target(p), v));
        } else {
            helpers_.insert("STORE");
            line(std::format("STORE({}, {}, {});", type(t), p, v));
        }
    }

    static std::string parenthesize_cast_target(const std::string &text) {
        for (char c : text)
            if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) return "(" + text + ")";
        return text;
    }

    void emit_atomicrmw(const llvm::AtomicRMWInst &rmw) {
        llvm::Type *t = rmw.getType();
        if (!t->isIntegerTy()) refuse("atomicrmw of " + describe_type(t));
        const char *op = nullptr;
        switch (rmw.getOperation()) {
        case llvm::AtomicRMWInst::Xchg: op = "exchange_n"; break;
        case llvm::AtomicRMWInst::Add: op = "fetch_add"; break;
        case llvm::AtomicRMWInst::Sub: op = "fetch_sub"; break;
        case llvm::AtomicRMWInst::And: op = "fetch_and"; break;
        case llvm::AtomicRMWInst::Or: op = "fetch_or"; break;
        case llvm::AtomicRMWInst::Xor: op = "fetch_xor"; break;
        case llvm::AtomicRMWInst::Nand: op = "fetch_nand"; break;
        default: refuse("atomicrmw " + llvm::AtomicRMWInst::getOperationName(rmw.getOperation()).str());
        }
        const std::string p = assigned(rmw.getPointerOperand());
        const std::string v = assigned(rmw.getValOperand());
        const std::string name = rmw.hasName() ? claim_local(rmw.getName()) : fresh("v");
        line(std::format("{} = __atomic_{}(({} *){}, {}, {});", local(rmw, t, name), op, type(t),
                         parenthesize_cast_target(p), v, order(rmw.getOrdering())));
        names_[&rmw] = name;
    }

    std::string member_path(llvm::Type *t, llvm::ArrayRef<unsigned> indices) {
        std::string out;
        for (unsigned index : indices) {
            if (auto *structure = llvm::dyn_cast<llvm::StructType>(t)) {
                out += ".f" + std::to_string(index);
                t = structure->getElementType(index);
            } else {
                out += ".e[" + std::to_string(index) + "]";
                t = t->getArrayElementType();
            }
        }
        return out;
    }

    // Calls ----------------------------------------------------------------

    void emit_call(const llvm::CallInst &call) {
        if (call.isInlineAsm()) refuse("inline asm call: " + describe(call));
        if (call.hasOperandBundles()) refuse("call with operand bundles: " + describe(call));
        if (const auto *intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(&call)) {
            Expr expr = intrinsic_expr(*intrinsic);
            if (call.getType()->isVoidTy())
                line(expr.text + ";");
            else
                define(call, expr);
            return;
        }
        std::string callee;
        const llvm::Function *direct = call.getCalledFunction();
        if (direct != nullptr && direct->getFunctionType() == call.getFunctionType()) {
            callee = global_names_.at(direct);
        } else {
            // Through a pointer (or a function of another type): cast to the call's type.
            std::string pointer_type = type(call.getType()) + " (" + calling_convention(call.getCallingConv()) + "*)(";
            unsigned index = 0;
            for (llvm::Type *param : call.getFunctionType()->params())
                pointer_type += (index++ ? ", " : "") + type(param);
            if (call.getFunctionType()->isVarArg()) pointer_type += index ? ", ..." : "...";
            else if (index == 0) pointer_type += "void";
            pointer_type += ")";
            callee = "((" + pointer_type + ")" + operand(call.getCalledOperand(), 1) + ")";
        }
        std::string text = callee + "(";
        for (unsigned i = 0; i < call.arg_size(); ++i) {
            const llvm::Value *arg = call.getArgOperand(i);
            if (call.paramHasAttr(i, llvm::Attribute::ByVal) || call.paramHasAttr(i, llvm::Attribute::StructRet))
                refuse("by-value or sret argument: " + describe(call));
            std::string a = assigned(arg);
            // Variadic arguments get no conversion from a prototype.
            if (i >= call.getFunctionType()->getNumParams()) a = "(" + type(arg->getType()) + ")" + operand(arg, 1);
            text += (i ? ", " : "") + a;
        }
        text += ")";
        if (call.isMustTailCall()) {
            line("__attribute__((musttail)) return " + text + ";");
            return;
        }
        if (call.getType()->isVoidTy()) {
            line(text + ";");
            return;
        }
        if (pure_call(call)) {
            define(call, {text});
            return;
        }
        const std::string name = call.hasName() ? claim_local(call.getName()) : fresh("v");
        line(local(call, call.getType(), name) + " = " + text + ";");
        names_[&call] = name;
    }

    Expr fp_builtin(const char *name, const llvm::CallBase &call, unsigned args) {
        llvm::Type *t = call.getType();
        if (t->isVectorTy()) refuse("vector " + std::string(name));
        std::string suffix = t->isFloatTy() ? "f" : t->isX86_FP80Ty() ? "l" : t->isDoubleTy() ? "" : "?";
        if (suffix == "?") refuse(std::string(name) + " on " + describe_type(t));
        std::string text = std::string("__builtin_") + name + suffix + "(";
        for (unsigned i = 0; i < args; ++i) text += (i ? ", " : "") + assigned(call.getArgOperand(i));
        return {text + ")"};
    }

    Expr intrinsic_expr(const llvm::IntrinsicInst &call) {
        const auto id = call.getIntrinsicID();
        llvm::Type *t = call.getType();
        auto arg = [&](unsigned i) { return call.getArgOperand(i); };
        auto width = [&]() { return t->getScalarSizeInBits(); };
        auto scalar_int = [&](const char *what) {
            if (!t->isIntegerTy() || t->getIntegerBitWidth() == 1) refuse(std::string(what) + " on " + describe_type(t));
        };
        switch (id) {
        case llvm::Intrinsic::expect: return value(arg(0));
        case llvm::Intrinsic::ctpop:
            scalar_int("ctpop");
            return {"(" + type(t) + ")__builtin_popcountg(" + operand(arg(0)) + ")", 1};
        case llvm::Intrinsic::ctlz:
            scalar_int("ctlz");
            return {std::format("({})__builtin_clzg({}, {})", type(t), operand(arg(0)), width()), 1};
        case llvm::Intrinsic::cttz:
            scalar_int("cttz");
            return {std::format("({})__builtin_ctzg({}, {})", type(t), operand(arg(0)), width()), 1};
        case llvm::Intrinsic::bswap:
            scalar_int("bswap");
            if (width() == 16 || width() == 32 || width() == 64)
                return {std::format("__builtin_bswap{}({})", width(), operand(arg(0)))};
            if (width() == 128) {
                const std::string x = operand(arg(0));
                return {std::format("(((u128)__builtin_bswap64((u64){0}) << 64) | __builtin_bswap64((u64)({0} >> 64)))", x),
                        0};
            }
            refuse("bswap of " + describe_type(t));
        case llvm::Intrinsic::bitreverse:
            scalar_int("bitreverse");
            if (width() == 8 || width() == 16 || width() == 32 || width() == 64)
                return {std::format("({})__builtin_bitreverse{}({})", type(t), width(), operand(arg(0))), 1};
            refuse("bitreverse of " + describe_type(t));
        case llvm::Intrinsic::abs:
            scalar_int("abs");
            helpers_.insert("ABS");
            return {"(" + type(t) + ")ABS(" + signed_operand(arg(0)) + ")", 1};
        case llvm::Intrinsic::umin:
        case llvm::Intrinsic::umax:
            scalar_int("umin/umax");
            helpers_.insert(id == llvm::Intrinsic::umin ? "MIN" : "MAX");
            return {std::format("{}({}, {})", id == llvm::Intrinsic::umin ? "MIN" : "MAX", operand(arg(0)),
                                operand(arg(1)))};
        case llvm::Intrinsic::smin:
        case llvm::Intrinsic::smax:
            scalar_int("smin/smax");
            helpers_.insert(id == llvm::Intrinsic::smin ? "MIN" : "MAX");
            return {std::format("({}){}({}, {})", type(t), id == llvm::Intrinsic::smin ? "MIN" : "MAX",
                                signed_operand(arg(0)), signed_operand(arg(1))),
                    1};
        case llvm::Intrinsic::uadd_sat:
        case llvm::Intrinsic::usub_sat: {
            scalar_int("saturating arithmetic");
            const char *name = id == llvm::Intrinsic::uadd_sat ? "UADDSAT" : "USUBSAT";
            helpers_.insert(name);
            return {std::format("{}({}, {})", name, operand(arg(0)), operand(arg(1)))};
        }
        case llvm::Intrinsic::fshl:
        case llvm::Intrinsic::fshr: {
            scalar_int("funnel shift");
            const char *name = id == llvm::Intrinsic::fshl ? "FSHL" : "FSHR";
            helpers_.insert(name);
            if (arg(0) == arg(1) && (width() == 8 || width() == 16 || width() == 32 || width() == 64)) {
                helpers_.erase(name);
                const std::string x = operand(arg(0));
                return {std::format("__builtin_rotate{}{}({}, {})", id == llvm::Intrinsic::fshl ? "left" : "right",
                                    width(), x, operand(arg(2)))};
            }
            return {std::format("{}({}, {}, {}, {})", name, operand(arg(0)), operand(arg(1)), operand(arg(2)),
                                width())};
        }
        case llvm::Intrinsic::uadd_with_overflow:
        case llvm::Intrinsic::sadd_with_overflow:
        case llvm::Intrinsic::usub_with_overflow:
        case llvm::Intrinsic::ssub_with_overflow:
        case llvm::Intrinsic::umul_with_overflow:
        case llvm::Intrinsic::smul_with_overflow: {
            llvm::Type *operand_type = arg(0)->getType();
            if (!operand_type->isIntegerTy() || operand_type->getIntegerBitWidth() == 1)
                refuse("overflow arithmetic on " + describe_type(operand_type));
            const bool sign = id == llvm::Intrinsic::sadd_with_overflow || id == llvm::Intrinsic::ssub_with_overflow ||
                              id == llvm::Intrinsic::smul_with_overflow;
            const char *op = id == llvm::Intrinsic::uadd_with_overflow || id == llvm::Intrinsic::sadd_with_overflow
                                 ? "add"
                             : id == llvm::Intrinsic::usub_with_overflow || id == llvm::Intrinsic::ssub_with_overflow
                                 ? "sub"
                                 : "mul";
            const unsigned bits = operand_type->getIntegerBitWidth();
            const std::string a = sign ? signed_operand(arg(0)) : operand(arg(0));
            const std::string b = sign ? signed_operand(arg(1)) : operand(arg(1));
            return {std::format("__extension__({{ {0} taroo_r; bool taroo_o = __builtin_{1}_overflow({2}, {3}, &taroo_r); "
                                "({4}){{ ({5})taroo_r, taroo_o }}; }})",
                                int_type(bits, sign), op, a, b, type(t), int_type(bits))};
        }
        case llvm::Intrinsic::fabs: return fp_builtin("fabs", call, 1);
        case llvm::Intrinsic::sqrt: return fp_builtin("sqrt", call, 1);
        case llvm::Intrinsic::floor: return fp_builtin("floor", call, 1);
        case llvm::Intrinsic::ceil: return fp_builtin("ceil", call, 1);
        case llvm::Intrinsic::trunc: return fp_builtin("trunc", call, 1);
        case llvm::Intrinsic::round: return fp_builtin("round", call, 1);
        case llvm::Intrinsic::rint: return fp_builtin("rint", call, 1);
        case llvm::Intrinsic::nearbyint: return fp_builtin("nearbyint", call, 1);
        case llvm::Intrinsic::roundeven: return fp_builtin("roundeven", call, 1);
        case llvm::Intrinsic::copysign: return fp_builtin("copysign", call, 2);
        case llvm::Intrinsic::minnum: return fp_builtin("fmin", call, 2);
        case llvm::Intrinsic::maxnum: return fp_builtin("fmax", call, 2);
        case llvm::Intrinsic::fma: return fp_builtin("fma", call, 3);
        case llvm::Intrinsic::fmuladd:
            if (t->isVectorTy()) refuse("vector fmuladd");
            return {operand(arg(0)) + " * " + operand(arg(1)) + " + " + operand(arg(2)), 2};
        case llvm::Intrinsic::fptosi_sat:
        case llvm::Intrinsic::fptoui_sat: return saturating_conversion(call, id == llvm::Intrinsic::fptosi_sat);
        case llvm::Intrinsic::returnaddress:
            return {"(byte *)__builtin_return_address(" + std::to_string(llvm::cast<llvm::ConstantInt>(arg(0))->getZExtValue()) +
                        ")",
                    1};
        case llvm::Intrinsic::frameaddress:
            return {"(byte *)__builtin_frame_address(" + std::to_string(llvm::cast<llvm::ConstantInt>(arg(0))->getZExtValue()) +
                        ")",
                    1};
        case llvm::Intrinsic::threadlocal_address: return value(arg(0));
        case llvm::Intrinsic::prefetch: return {"__builtin_prefetch(" + assigned(arg(0)) + ")"};
        default: break;
        }
        if (const auto *constrained = llvm::dyn_cast<llvm::ConstrainedFPIntrinsic>(&call))
            return constrained_expr(*constrained);
        refuse("intrinsic " + call.getCalledFunction()->getName().str());
    }

    Expr saturating_conversion(const llvm::IntrinsicInst &call, bool sign) {
        llvm::Type *t = call.getType();
        llvm::Type *from = call.getArgOperand(0)->getType();
        if (!t->isIntegerTy() || t->getIntegerBitWidth() < 8 || t->getIntegerBitWidth() > 64 || from->isVectorTy())
            refuse("saturating conversion to " + describe_type(t));
        const unsigned bits = t->getIntegerBitWidth();
        const std::string u = type(t);
        const std::string d = operand(call.getArgOperand(0));
        std::string ft = type(from);
        if (sign) {
            const std::uint64_t low = 1ull << (bits - 1), high = low - 1;
            return {std::format("__extension__({{ {0} taroo_d = {1}; taroo_d != taroo_d ? ({2})0 : taroo_d < -0x1p{3} ? "
                                "({2}){4} : taroo_d >= 0x1p{3} ? ({2}){5} : ({2})({6})taroo_d; }})",
                                ft, d, u, bits - 1, hex(low) + "ull", hex(high) + "ull", int_type(bits, true))};
        }
        const std::uint64_t high = bits == 64 ? ~0ull : (1ull << bits) - 1;
        return {std::format("__extension__({{ {0} taroo_d = {1}; !(taroo_d > -1.0) ? ({2})0 : taroo_d >= 0x1p{3} ? "
                            "({2}){4} : ({2})taroo_d; }})",
                            ft, d, u, bits, hex(high) + "ull")};
    }

    Expr constrained_expr(const llvm::ConstrainedFPIntrinsic &call) {
        if (auto rounding = call.getRoundingMode();
            rounding && *rounding != llvm::RoundingMode::Dynamic && *rounding != llvm::RoundingMode::NearestTiesToEven)
            refuse("constrained floating point with static rounding");
        needs_fenv_ = true;
        llvm::Type *t = call.getType();
        if (t->isVectorTy()) refuse("vector constrained floating point");
        auto arg = [&](unsigned i) { return call.getArgOperand(i); };
        auto binary = [&](const char *op) {
            return Expr{operand(arg(0)) + " " + op + " " + operand(arg(1)), 2};
        };
        switch (call.getIntrinsicID()) {
        case llvm::Intrinsic::experimental_constrained_fadd: return binary("+");
        case llvm::Intrinsic::experimental_constrained_fsub: return binary("-");
        case llvm::Intrinsic::experimental_constrained_fmul: return binary("*");
        case llvm::Intrinsic::experimental_constrained_fdiv: return binary("/");
        case llvm::Intrinsic::experimental_constrained_frem: return fp_builtin("fmod", call, 2);
        case llvm::Intrinsic::experimental_constrained_fma: return fp_builtin("fma", call, 3);
        case llvm::Intrinsic::experimental_constrained_fmuladd:
            return {operand(arg(0)) + " * " + operand(arg(1)) + " + " + operand(arg(2)), 2};
        case llvm::Intrinsic::experimental_constrained_sqrt: return fp_builtin("sqrt", call, 1);
        case llvm::Intrinsic::experimental_constrained_floor: return fp_builtin("floor", call, 1);
        case llvm::Intrinsic::experimental_constrained_ceil: return fp_builtin("ceil", call, 1);
        case llvm::Intrinsic::experimental_constrained_trunc: return fp_builtin("trunc", call, 1);
        case llvm::Intrinsic::experimental_constrained_round: return fp_builtin("round", call, 1);
        case llvm::Intrinsic::experimental_constrained_rint: return fp_builtin("rint", call, 1);
        case llvm::Intrinsic::experimental_constrained_nearbyint: return fp_builtin("nearbyint", call, 1);
        case llvm::Intrinsic::experimental_constrained_roundeven: return fp_builtin("roundeven", call, 1);
        case llvm::Intrinsic::experimental_constrained_minnum: return fp_builtin("fmin", call, 2);
        case llvm::Intrinsic::experimental_constrained_maxnum: return fp_builtin("fmax", call, 2);
        case llvm::Intrinsic::experimental_constrained_fptosi:
            return {"(" + type(t) + ")(" + int_type(t->getIntegerBitWidth(), true) + ")" + operand(arg(0)), 1};
        case llvm::Intrinsic::experimental_constrained_fptoui: return {"(" + type(t) + ")" + operand(arg(0)), 1};
        case llvm::Intrinsic::experimental_constrained_sitofp:
            return {"(" + type(t) + ")" + signed_operand(arg(0)), 1};
        case llvm::Intrinsic::experimental_constrained_uitofp:
        case llvm::Intrinsic::experimental_constrained_fptrunc:
        case llvm::Intrinsic::experimental_constrained_fpext: return {"(" + type(t) + ")" + operand(arg(0)), 1};
        case llvm::Intrinsic::experimental_constrained_fcmp:
        case llvm::Intrinsic::experimental_constrained_fcmps:
            return fcmp(llvm::cast<llvm::ConstrainedFPCmpIntrinsic>(call).getPredicate(), arg(0), arg(1),
                        call.getIntrinsicID() == llvm::Intrinsic::experimental_constrained_fcmp);
        default: refuse("intrinsic " + call.getCalledFunction()->getName().str());
        }
    }

    // `quiet`: no FE_INVALID for quiet NaNs (relational operators signal).
    Expr fcmp(llvm::CmpInst::Predicate predicate, const llvm::Value *lhs, const llvm::Value *rhs, bool quiet) {
        if (lhs->getType()->isVectorTy()) refuse("vector fcmp");
        const std::string a = operand(lhs), b = operand(rhs);
        auto call = [&](const char *name) { return Expr{std::format("__builtin_{}({}, {})", name, a, b)}; };
        auto negated = [&](const char *name) { return Expr{std::format("!__builtin_{}({}, {})", name, a, b), 1}; };
        auto infix = [&](const char *op) { return Expr{a + " " + op + " " + b, 2}; };
        auto not_infix = [&](const char *op) { return Expr{"!(" + a + " " + op + " " + b + ")", 1}; };
        using P = llvm::CmpInst::Predicate;
        switch (predicate) {
        case P::FCMP_FALSE: return {"false"};
        case P::FCMP_TRUE: return {"true"};
        case P::FCMP_OEQ: return infix("==");
        case P::FCMP_UNE: return infix("!=");
        case P::FCMP_OGT: return quiet ? call("isgreater") : infix(">");
        case P::FCMP_OGE: return quiet ? call("isgreaterequal") : infix(">=");
        case P::FCMP_OLT: return quiet ? call("isless") : infix("<");
        case P::FCMP_OLE: return quiet ? call("islessequal") : infix("<=");
        case P::FCMP_ONE: return call("islessgreater");
        case P::FCMP_UEQ: return negated("islessgreater");
        case P::FCMP_ORD: return negated("isunordered");
        case P::FCMP_UNO: return call("isunordered");
        case P::FCMP_UGT: return quiet ? negated("islessequal") : not_infix("<=");
        case P::FCMP_UGE: return quiet ? negated("isless") : not_infix("<");
        case P::FCMP_ULT: return quiet ? negated("isgreaterequal") : not_infix(">=");
        case P::FCMP_ULE: return quiet ? negated("isgreater") : not_infix(">");
        default: refuse("fcmp predicate");
        }
    }

    // Shift count `v` for a `bits`-wide shift: masked unless known in range
    // (an IR shift past the width is poison, a C one undefined).
    std::string shift_count(const llvm::Value *v, unsigned bits) {
        if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(v)) {
            if (c->getValue().ult(bits)) return std::to_string(c->getZExtValue());
            return std::to_string(c->getValue().urem(bits));
        }
        if (v->getType()->isIntegerTy()) {
            llvm::KnownBits known = llvm::computeKnownBits(v, layout_);
            if (known.getMaxValue().ult(bits)) return operand(v);
        }
        return "(" + operand(v) + " & " + std::to_string(bits - 1) + ")";
    }

    Expr instruction_expr(const llvm::Instruction &inst) {
        llvm::Type *t = inst.getType();
        if (t->isVectorTy() && !llvm::isa<llvm::ExtractElementInst, llvm::BitCastInst, llvm::LoadInst,
                                         llvm::ShuffleVectorInst, llvm::FreezeInst, llvm::SelectInst>(inst) &&
            !llvm::isa<llvm::BinaryOperator>(inst))
            refuse("vector instruction: " + describe(inst));
        if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(&inst)) return binary_expr(*binary);
        if (const auto *neg = llvm::dyn_cast<llvm::UnaryOperator>(&inst)) {
            if (neg->getOpcode() != llvm::Instruction::FNeg) refuse("unary " + describe(inst));
            return {"-" + operand(neg->getOperand(0), 1), 1};
        }
        if (const auto *compare = llvm::dyn_cast<llvm::ICmpInst>(&inst)) return icmp(*compare);
        if (const auto *compare = llvm::dyn_cast<llvm::FCmpInst>(&inst))
            return fcmp(compare->getPredicate(), compare->getOperand(0), compare->getOperand(1), false);
        if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(&inst)) {
            if (select->getCondition()->getType()->isVectorTy()) refuse("vector select");
            const std::string c = operand(select->getCondition(), 1);
            const std::string a = wrap(value(select->getTrueValue()), t, 1);
            const std::string b = wrap(value(select->getFalseValue()), t, 1);
            return {c + " ? " + a + " : " + b, 2};
        }
        if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(&inst)) return cast_expr(*cast);
        if (const auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&inst)) return gep_expr(*gep);
        if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
            check_memory_type(t);
            Expr pointer = value(load->getPointerOperand());
            std::string p = pointer.text;
            if (load->isAtomic())
                return {std::format("__atomic_load_n(({} *){}, {})", type(t), parenthesize_cast_target(p),
                                    order(load->getOrdering())),
                        0, true, true};
            if (load->isVolatile())
                return {std::format("*(volatile {} *){}", type(t), parenthesize_cast_target(p)), 1, true, true};
            helpers_.insert("LOAD");
            return {std::format("LOAD({}, {})", type(t), p), 0, true, true};
        }
        if (const auto *extract = llvm::dyn_cast<llvm::ExtractValueInst>(&inst)) {
            Expr base = value(extract->getAggregateOperand());
            return {wrap(base, extract->getAggregateOperand()->getType(), 0) +
                        member_path(extract->getAggregateOperand()->getType(), extract->getIndices()),
                    0, true, base.reads_memory};
        }
        if (const auto *extract = llvm::dyn_cast<llvm::ExtractElementInst>(&inst)) {
            Expr base = value(extract->getVectorOperand());
            std::string lane = wrap(base, extract->getVectorOperandType(), 0) +
                               "[" + assigned(extract->getIndexOperand()) + "]";
            if (llvm::isa<llvm::IntToPtrInst>(extract->getVectorOperand()))
                return {"(" + type(t) + ")(uptr)" + lane, 1, true, base.reads_memory};
            return {lane, 0, true, base.reads_memory};
        }
        if (const auto *shuffle = llvm::dyn_cast<llvm::ShuffleVectorInst>(&inst)) {
            std::string text = "__builtin_shufflevector(" + assigned(shuffle->getOperand(0)) + ", " +
                               assigned(shuffle->getOperand(1));
            for (int index : shuffle->getShuffleMask()) text += ", " + std::to_string(index);
            return {text + ")"};
        }
        if (llvm::isa<llvm::FreezeInst>(inst)) return value(inst.getOperand(0));
        refuse("instruction " + describe(inst));
    }

    Expr binary_expr(const llvm::BinaryOperator &binary) {
        llvm::Type *t = binary.getType();
        const auto opcode = binary.getOpcode();
        const llvm::Value *lhs = binary.getOperand(0), *rhs = binary.getOperand(1);
        const bool vector = t->isVectorTy();
        if (vector && t->getScalarType()->isIntegerTy(1)) refuse("i1 vector arithmetic");
        Expr result;
        result.level = 2;
        auto reads = [&](const Expr &a, const Expr &b) { result.reads_memory = a.reads_memory || b.reads_memory; };
        auto plain = [&](const char *op) {
            Expr a = value(lhs), b = value(rhs);
            reads(a, b);
            result.text = wrap(a, t) + " " + op + " " + wrap(b, t);
            return result;
        };
        if (t->isFPOrFPVectorTy()) {
            switch (opcode) {
            case llvm::Instruction::FAdd: return plain("+");
            case llvm::Instruction::FSub: return plain("-");
            case llvm::Instruction::FMul: return plain("*");
            case llvm::Instruction::FDiv: return plain("/");
            case llvm::Instruction::FRem: {
                if (vector || !(t->isFloatTy() || t->isDoubleTy() || t->isX86_FP80Ty())) refuse("frem on " + describe_type(t));
                const char *suffix = t->isFloatTy() ? "f" : t->isX86_FP80Ty() ? "l" : "";
                Expr a = value(lhs), b = value(rhs);
                return {std::format("__builtin_fmod{}({}, {})", suffix, a.text, b.text), 0, true,
                        a.reads_memory || b.reads_memory};
            }
            default: refuse("floating-point " + describe(binary));
            }
        }
        const unsigned bits = t->getScalarSizeInBits();
        if (bits == 1) {
            switch (opcode) {
            case llvm::Instruction::Add:
            case llvm::Instruction::Sub:
            case llvm::Instruction::Xor: return plain("^");
            case llvm::Instruction::Mul:
            case llvm::Instruction::And: return plain("&");
            case llvm::Instruction::Or: return plain("|");
            default: refuse("i1 " + describe(binary));
            }
        }
        auto signed_op = [&](const char *op) {
            if (vector) {
                const std::string vt = type(t);
                result.text = "(" + vt + ")((s" + vt + ")" + operand(lhs) + " " + op + " (s" + vt + ")" +
                              operand(rhs) + ")";
                result.level = 1;
                return result;
            }
            result.text = signed_operand(lhs) + " " + op + " " + signed_operand(rhs);
            result.exact = false;
            return result;
        };
        // x ^ -1 reads as ~x (!x for i1).
        if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(rhs); c && opcode == llvm::Instruction::Xor && c->isMinusOne()) {
            Expr a = value(lhs);
            return {(bits == 1 ? "!" : "~") + wrap(a, t, 1), 1, true, a.reads_memory};
        }
        // x + -c reads as x - c.
        if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(rhs);
            c && opcode == llvm::Instruction::Add && c->isNegative() && !c->getValue().isMinSignedValue()) {
            Expr a = value(lhs);
            result.reads_memory = a.reads_memory;
            result.text = wrap(a, t) + " - " + constant(llvm::ConstantInt::get(t, -c->getValue())).text;
            return result;
        }
        switch (opcode) {
        case llvm::Instruction::Add: return plain("+");
        case llvm::Instruction::Sub: return plain("-");
        case llvm::Instruction::Mul: return plain("*");
        case llvm::Instruction::And: return plain("&");
        case llvm::Instruction::Or: return plain("|");
        case llvm::Instruction::Xor: return plain("^");
        case llvm::Instruction::UDiv: return plain("/");
        case llvm::Instruction::URem: return plain("%");
        case llvm::Instruction::SDiv: return signed_op("/");
        case llvm::Instruction::SRem: return signed_op("%");
        case llvm::Instruction::Shl:
        case llvm::Instruction::LShr:
        case llvm::Instruction::AShr: {
            const char *op = opcode == llvm::Instruction::Shl ? "<<" : ">>";
            if (vector) {
                if (opcode == llvm::Instruction::AShr) return signed_op(">>");
                return plain(op);
            }
            Expr a = value(lhs);
            result.reads_memory = a.reads_memory;
            const std::string count = shift_count(rhs, bits);
            if (opcode == llvm::Instruction::AShr) {
                result.text = "(" + int_type(bits, true) + ")" + wrap(a, t) + " >> " + count;
                result.exact = false;
                return result;
            }
            result.text = wrap(a, t) + " " + op + " " + count;
            return result;
        }
        default: refuse("binary " + describe(binary));
        }
    }

    Expr icmp(const llvm::ICmpInst &compare) {
        llvm::Type *t = compare.getOperand(0)->getType();
        if (t->isVectorTy()) refuse("vector icmp: " + describe(compare));
        const char *relation = nullptr;
        switch (compare.getPredicate()) {
        case llvm::CmpInst::ICMP_EQ: relation = "=="; break;
        case llvm::CmpInst::ICMP_NE: relation = "!="; break;
        case llvm::CmpInst::ICMP_ULT: case llvm::CmpInst::ICMP_SLT: relation = "<"; break;
        case llvm::CmpInst::ICMP_ULE: case llvm::CmpInst::ICMP_SLE: relation = "<="; break;
        case llvm::CmpInst::ICMP_UGT: case llvm::CmpInst::ICMP_SGT: relation = ">"; break;
        case llvm::CmpInst::ICMP_UGE: case llvm::CmpInst::ICMP_SGE: relation = ">="; break;
        default: refuse("icmp predicate");
        }
        Expr result;
        result.level = 2;
        if (t->isPointerTy()) {
            Expr a = value(compare.getOperand(0)), b = value(compare.getOperand(1));
            result.reads_memory = a.reads_memory || b.reads_memory;
            if (compare.isEquality()) {
                result.text = wrap(a, t) + " " + relation + " " + wrap(b, t);
            } else {
                result.text = "(uptr)" + wrap(a, t) + " " + relation + " (uptr)" + wrap(b, t);
            }
            return result;
        }
        if (compare.isSigned()) {
            if (t->getIntegerBitWidth() == 1) {
                // i1 as signed: true is -1.
                result.text = "-(int)" + operand(compare.getOperand(0)) + " " + relation + " -(int)" +
                              operand(compare.getOperand(1));
                return result;
            }
            result.text = signed_operand(compare.getOperand(0)) + " " + relation + " " +
                          signed_operand(compare.getOperand(1));
            return result;
        }
        Expr a = value(compare.getOperand(0)), b = value(compare.getOperand(1));
        result.reads_memory = a.reads_memory || b.reads_memory;
        result.text = wrap(a, t) + " " + relation + " " + wrap(b, t);
        return result;
    }

    Expr cast_expr(const llvm::CastInst &cast) {
        llvm::Type *to = cast.getDestTy(), *from = cast.getSrcTy();
        const llvm::Value *source = cast.getOperand(0);
        if (to->isVectorTy() || from->isVectorTy()) {
            if (cast.getOpcode() != llvm::Instruction::BitCast) refuse("vector cast: " + describe(cast));
        }
        Expr in = value(source);
        auto cast_to = [&](const std::string &target, const std::string &text) {
            return Expr{"(" + target + ")" + text, 1, true, in.reads_memory};
        };
        switch (cast.getOpcode()) {
        case llvm::Instruction::Trunc:
            if (to->getIntegerBitWidth() == 1) return {"(bool)(" + wrap(in, from, 1) + " & 1)", 1, true, in.reads_memory};
            return cast_to(type(to), wrap(in, from, 1));
        case llvm::Instruction::ZExt: return cast_to(type(to), wrap(in, from, 1));
        case llvm::Instruction::SExt:
            if (from->getIntegerBitWidth() == 1)
                return cast_to(type(to), "-(" + int_type(to->getIntegerBitWidth(), true) + ")" + wrap(in, from, 1));
            return cast_to(type(to), "(" + int_type(from->getIntegerBitWidth(), true) + ")" + wrap(in, from, 1));
        case llvm::Instruction::FPToSI:
            return cast_to(type(to), "(" + int_type(to->getIntegerBitWidth(), true) + ")" + wrap(in, from, 1));
        case llvm::Instruction::FPToUI:
        case llvm::Instruction::UIToFP:
        case llvm::Instruction::FPTrunc:
        case llvm::Instruction::FPExt: return cast_to(type(to), wrap(in, from, 1));
        case llvm::Instruction::SIToFP: {
            const unsigned bits = from->getIntegerBitWidth();
            if (bits == 1) return cast_to(type(to), "-(int)" + wrap(in, from, 1));
            return cast_to(type(to), "(" + int_type(bits, true) + ")" + wrap(in, from, 1));
        }
        case llvm::Instruction::PtrToInt: return cast_to(type(to), "(uptr)" + wrap(in, from, 1));
        case llvm::Instruction::IntToPtr: return cast_to("byte *", "(uptr)" + wrap(in, from, 1));
        case llvm::Instruction::BitCast:
            if (to == from || (to->isPointerTy() && from->isPointerTy())) return in;
            helpers_.insert("BITCAST");
            return {"BITCAST(" + type(to) + ", " + wrap(in, from, 2) + ")", 0, true, in.reads_memory};
        default: refuse("cast " + describe(cast));
        }
    }

    Expr gep_expr(const llvm::GetElementPtrInst &gep) {
        if (gep.getType()->isVectorTy()) refuse("vector getelementptr");
        const unsigned index_bits = layout_.getIndexTypeSizeInBits(gep.getType());
        llvm::SmallMapVector<llvm::Value *, llvm::APInt, 4> variable;
        llvm::APInt offset(index_bits, 0);
        if (!llvm::cast<llvm::GEPOperator>(&gep)->collectOffset(layout_, index_bits, variable, offset))
            refuse("getelementptr offset: " + describe(gep));
        Expr base = value(gep.getPointerOperand());
        Expr result{"", 2, true, base.reads_memory};
        std::string terms;
        for (auto &[index, scale] : variable) {
            Expr i = value(index);
            result.reads_memory |= i.reads_memory;
            const unsigned bits = index->getType()->getIntegerBitWidth();
            // Indices are signed; a narrower one is sign-extended.
            std::string term = bits < index_bits ? "(s64)(" + int_type(bits, true) + ")" + wrap(i, index->getType(), 1)
                                                 : wrap(i, index->getType(), 1);
            const std::int64_t s = scale.getSExtValue();
            if (s == 1)
                terms += " + " + term;
            else if (s == -1)
                terms += " - " + term;
            else
                terms += " + " + term + " * " + (s < 0 ? "(" + std::to_string(s) + ")" : std::to_string(s));
        }
        const std::int64_t c = offset.getSExtValue();
        if (c > 0) terms += " + " + std::to_string(c);
        if (c < 0) terms += " - " + (c == std::numeric_limits<std::int64_t>::min() ? std::string("0x8000000000000000")
                                                                                   : std::to_string(-c));
        if (terms.empty()) return base;
        const std::string b = wrap(base, gep.getPointerOperandType(), 1);
        // Pointer arithmetic for inbounds; wrapping integer arithmetic otherwise.
        if (gep.isInBounds())
            result.text = b + terms;
        else {
            result.text = "(byte *)((uptr)" + b + terms + ")";
            result.level = 1;
        }
        return result;
    }

    // ---- terminators ---------------------------------------------------

    // The phi copies for the edge `from` -> `to`, as a parallel copy.
    std::vector<std::string> edge_copies(const llvm::BasicBlock &from, const llvm::BasicBlock *to) {
        struct Move {
            const llvm::PHINode *phi;
            const llvm::Value *source;
            std::string text;
        };
        std::vector<Move> moves;
        std::set<const llvm::PHINode *> seen;
        for (const llvm::PHINode &phi : to->phis()) {
            const llvm::Value *incoming = phi.getIncomingValueForBlock(&from);
            if (incoming == &phi || (llvm::isa<llvm::UndefValue>(incoming) && !llvm::isa<llvm::ConstantExpr>(incoming)))
                continue;
            moves.push_back({&phi, incoming, ""});
        }
        std::vector<std::string> out;
        std::map<const llvm::Value *, std::string> renamed; // phi saved in a temporary
        auto source_text = [&](const Move &move) {
            if (auto it = renamed.find(move.source); it != renamed.end()) return it->second;
            return assigned(move.source);
        };
        while (!moves.empty()) {
            bool progressed = false;
            for (std::size_t i = 0; i < moves.size(); ++i) {
                const llvm::PHINode *dest = moves[i].phi;
                const bool read_later = std::ranges::any_of(moves, [&](const Move &other) {
                    return &other != &moves[i] && other.source == dest && !renamed.contains(dest);
                });
                if (read_later) continue;
                out.push_back(names_.at(dest) + " = " + source_text(moves[i]) + ";");
                moves.erase(moves.begin() + static_cast<std::ptrdiff_t>(i));
                progressed = true;
                break;
            }
            if (progressed) continue;
            // A cycle: save one destination first.
            const llvm::PHINode *dest = moves.front().phi;
            const std::string temp = fresh("t");
            out.push_back(declaration(dest->getType(), temp) + " = " + names_.at(dest) + ";");
            renamed[dest] = temp;
        }
        return out;
    }

    void jump(const llvm::BasicBlock &from, const llvm::BasicBlock *to, const llvm::BasicBlock *next,
              const std::string &indent) {
        for (const std::string &copy : edge_copies(from, to)) body_ << indent << copy << "\n";
        if (to != next) body_ << indent << go_to(to) << "\n";
    }

    void emit_terminator(const llvm::Instruction &inst, const llvm::BasicBlock *next,
                         const std::set<const llvm::BasicBlock *> &reachable) {
        const llvm::BasicBlock &block = *inst.getParent();
        if (const auto *ret = llvm::dyn_cast<llvm::ReturnInst>(&inst)) {
            const llvm::Instruction *previous = ret->getPrevNode();
            if (const auto *call = llvm::dyn_cast_or_null<llvm::CallInst>(previous); call && call->isMustTailCall())
                return;
            if (ret->getReturnValue() == nullptr)
                line("return;");
            else
                line("return " + assigned(ret->getReturnValue()) + ";");
            return;
        }
        if (llvm::isa<llvm::UnreachableInst>(inst)) {
            line("__builtin_unreachable();");
            return;
        }
        if (const auto *branch = llvm::dyn_cast<llvm::BranchInst>(&inst)) {
            if (branch->isUnconditional() || branch->getSuccessor(0) == branch->getSuccessor(1)) {
                jump(block, branch->getSuccessor(0), next, "    ");
                return;
            }
            const std::string condition = wrap(value(branch->getCondition()), branch->getCondition()->getType(), 2);
            const llvm::BasicBlock *yes = branch->getSuccessor(0), *no = branch->getSuccessor(1);
            const bool yes_copies = !edge_copies_empty(block, yes), no_copies = !edge_copies_empty(block, no);
            if (yes == next && !no_copies) {
                line("if (!" + parenthesized(condition) + ") " + go_to(no));
                jump(block, yes, next, "    ");
                return;
            }
            if (!yes_copies) {
                line("if (" + condition + ") " + go_to(yes));
            } else {
                line("if (" + condition + ") {");
                jump(block, yes, nullptr, "        ");
                line("}");
            }
            jump(block, no, next, "    ");
            return;
        }
        if (const auto *sw = llvm::dyn_cast<llvm::SwitchInst>(&inst)) {
            line("switch (" + assigned(sw->getCondition()) + ") {");
            std::map<const llvm::BasicBlock *, std::vector<std::string>> cases;
            std::vector<const llvm::BasicBlock *> case_order;
            for (const auto &c : sw->cases()) {
                if (!cases.contains(c.getCaseSuccessor())) case_order.push_back(c.getCaseSuccessor());
                cases[c.getCaseSuccessor()].push_back(constant(c.getCaseValue()).text);
            }
            for (const llvm::BasicBlock *target : case_order) {
                std::string labels;
                for (const std::string &value : cases.at(target)) labels += "case " + value + ": ";
                body_ << "    " << labels << "\n";
                jump(block, target, nullptr, "        ");
            }
            body_ << "    default:\n";
            jump(block, sw->getDefaultDest(), nullptr, "        ");
            line("}");
            return;
        }
        (void)reachable;
        refuse("terminator " + describe(inst));
    }

    static bool edge_copies_empty(const llvm::BasicBlock &from, const llvm::BasicBlock *to) {
        for (const llvm::PHINode &phi : to->phis()) {
            const llvm::Value *incoming = phi.getIncomingValueForBlock(&from);
            if (incoming != &phi && !(llvm::isa<llvm::UndefValue>(incoming) && !llvm::isa<llvm::ConstantExpr>(incoming)))
                return false;
        }
        return true;
    }

    static std::string parenthesized(const std::string &text) {
        for (char c : text)
            if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_')) return "(" + text + ")";
        return text;
    }
};

} // namespace

Result<std::string> emit_c(const llvm::Module &module) {
    try {
        return Emitter(module).emit();
    } catch (const Unsupported &error) {
        return make_error(ErrorCode::Unsupported, error.what());
    } catch (const std::exception &error) {
        return make_error(ErrorCode::Internal, error.what());
    }
}

} // namespace taroo::analysis
