// ELF64 little-endian loader (ET_EXEC / ET_DYN). Maps the PT_LOAD segments,
// then collects symbols, dynamic-symbol exports, GOT / PLT imports (from the
// dynamic relocations, with stubs matched through LLVM's PLT decoder),
// RELATIVE / RELR pointer slots, DT_NEEDED libraries, DT_INIT / DT_FINI and
// the init/fini arrays, and .eh_frame seeds.

#include "loader_internal.hpp"

#include <llvm/BinaryFormat/ELF.h>
#include <llvm/MC/MCSubtargetInfo.h>
#include <llvm/MC/TargetRegistry.h>

#include <map>
#include <mutex>
#include <unordered_map>

extern "C" {
void LLVMInitializeX86TargetInfo();
void LLVMInitializeX86TargetMC();
void LLVMInitializeAArch64TargetInfo();
void LLVMInitializeAArch64TargetMC();
}

namespace taroo::image::detail {
namespace {

using namespace llvm::object;
namespace ELF = llvm::ELF;

// The image base is the lowest PT_LOAD address rounded down to a page.
constexpr std::uint64_t kPageSize = 0x1000;
// Longest DT_NEEDED library name read; anything longer is malformed.
constexpr std::size_t kMaxLibraryNameLength = 4096;
// ELF64_ST_VISIBILITY: the visibility is the low two bits of st_other.
constexpr std::uint8_t kVisibilityMask = 0x3;
// Size of an ELF64 pointer: a GOT slot or an init/fini array entry.
constexpr std::uint64_t kPointerSize = 8;

void init_mc_targets() {
    static std::once_flag once;
    std::call_once(once, [] {
        LLVMInitializeX86TargetInfo();
        LLVMInitializeX86TargetMC();
        LLVMInitializeAArch64TargetInfo();
        LLVMInitializeAArch64TargetMC();
    });
}

Perm segment_perms(std::uint32_t flags) {
    Perm perms = Perm::None;
    if (flags & ELF::PF_R) perms = perms | Perm::Read;
    if (flags & ELF::PF_W) perms = perms | Perm::Write;
    if (flags & ELF::PF_X) perms = perms | Perm::Execute;
    return perms;
}

struct RelocKinds {
    std::uint32_t relative, jump_slot, glob_dat, abs64;
};

RelocKinds reloc_kinds(Arch arch) {
    if (arch == Arch::X86_64)
        return {ELF::R_X86_64_RELATIVE, ELF::R_X86_64_JUMP_SLOT, ELF::R_X86_64_GLOB_DAT,
                ELF::R_X86_64_64};
    return {ELF::R_AARCH64_RELATIVE, ELF::R_AARCH64_JUMP_SLOT, ELF::R_AARCH64_GLOB_DAT,
            ELF::R_AARCH64_ABS64};
}

struct DynamicInfo {
    std::uint64_t strtab = 0;
    std::vector<std::uint64_t> needed; // string table offsets
    std::optional<std::uint64_t> init, fini;
    std::uint64_t init_array = 0, init_array_size = 0;
    std::uint64_t fini_array = 0, fini_array_size = 0;
};

DynamicInfo read_dynamic(const ELF64LEObjectFile &obj) {
    DynamicInfo info;
    auto entries = obj.getELFFile().dynamicEntries();
    if (!ok(entries)) return info;
    for (const auto &entry : *entries) {
        std::uint64_t value = entry.getVal();
        switch (entry.getTag()) {
        case ELF::DT_STRTAB: info.strtab = value; break;
        case ELF::DT_NEEDED: info.needed.push_back(value); break;
        case ELF::DT_INIT: info.init = value; break;
        case ELF::DT_FINI: info.fini = value; break;
        case ELF::DT_INIT_ARRAY: info.init_array = value; break;
        case ELF::DT_INIT_ARRAYSZ: info.init_array_size = value; break;
        case ELF::DT_FINI_ARRAY: info.fini_array = value; break;
        case ELF::DT_FINI_ARRAYSZ: info.fini_array_size = value; break;
        default: break;
        }
    }
    return info;
}

std::string read_cstring(const BinaryImage &image, std::uint64_t address) {
    std::string out;
    for (std::size_t i = 0; i < kMaxLibraryNameLength; ++i) {
        auto c = image.read_value<char>(address + i);
        if (!c || *c == '\0') break;
        out += *c;
    }
    return out;
}

// Assigns PLT stub addresses to imports by symbol name.
void add_plt_stubs(const ELF64LEObjectFile &obj, std::vector<Import> &imports) {
    init_mc_targets();
    llvm::Triple triple = obj.makeTriple();
    std::string error;
    const llvm::Target *target = llvm::TargetRegistry::lookupTarget(triple, error);
    if (target == nullptr) return;
    std::unique_ptr<llvm::MCSubtargetInfo> sti(
        target->createMCSubtargetInfo(triple.str(), "", ""));
    if (!sti) return;

    ImportsByName by_name;
    for (std::size_t i = 0; i < imports.size(); ++i) by_name.emplace(imports[i].name, i);

    for (const ELFPltEntry &entry : obj.getPltEntries(*sti)) {
        if (!entry.Symbol) continue;
        auto name = SymbolRef(*entry.Symbol, &obj).getName();
        if (!ok(name)) continue;
        bool assigned = attach_stub(imports, by_name, name->str(), entry.Address);
        // A PLT entry for a symbol this object defines (a preemptible
        // export) is not an import: leave it to discovery (its GOT slot
        // holds the definition).
        auto flags = SymbolRef(*entry.Symbol, &obj).getFlags();
        if (!assigned && ok(flags) && (*flags & SymbolRef::SF_Undefined)) {
            Import import;
            import.name = name->str();
            import.stub = entry.Address;
            imports.push_back(std::move(import));
        }
    }
}

// Maps every PT_LOAD segment and sets the image base. False when the
// program headers do not parse.
bool map_load_segments(const ELF64LEObjectFile &obj, std::span<const std::uint8_t> file, ImageBuilder &builder) {
    auto phdrs = obj.getELFFile().program_headers();
    if (!ok(phdrs)) return false;
    std::optional<std::uint64_t> base;
    unsigned index = 0;
    for (const auto &phdr : *phdrs) {
        if (phdr.p_type != ELF::PT_LOAD) continue;
        std::uint64_t vaddr = phdr.p_vaddr;
        builder.add_segment({std::format("LOAD{}", index++), vaddr, phdr.p_memsz, segment_perms(phdr.p_flags),
                             file_range(file, phdr.p_offset, phdr.p_filesz)});
        std::uint64_t page = vaddr & ~(kPageSize - 1);
        if (!base || page < *base) base = page;
    }
    builder.set_image_base(base.value_or(0));
    return true;
}

// SHF_ALLOC sections, for display.
void add_alloc_sections(const ELF64LEObjectFile &obj, ImageBuilder &builder) {
    for (const SectionRef &ref : obj.sections()) {
        ELFSectionRef section(ref);
        std::uint64_t flags = section.getFlags();
        if ((flags & ELF::SHF_ALLOC) == 0) continue;
        auto name = ref.getName();
        Perm perms = Perm::Read;
        if (flags & ELF::SHF_WRITE) perms = perms | Perm::Write;
        if (flags & ELF::SHF_EXECINSTR) perms = perms | Perm::Execute;
        builder.add_section({ok(name) ? name->str() : std::string(), ref.getAddress(), ref.getSize(), perms});
    }
}

// Dynamic symbols that this object defines and exports with default
// visibility: symbols, exports, and Export seeds for the functions.
void add_dynamic_exports(const ELF64LEObjectFile &obj, ImageBuilder &builder) {
    for (const ELFSymbolRef &sym : obj.getDynamicSymbolIterators()) {
        auto flags = sym.getFlags();
        auto name = sym.getName();
        auto address = sym.getAddress();
        if (!ok(flags) || !ok(name) || !ok(address) || name->empty()) continue;
        if ((*flags & SymbolRef::SF_Undefined) || *address == 0) continue;
        std::uint8_t binding = sym.getBinding();
        if (binding != ELF::STB_GLOBAL && binding != ELF::STB_WEAK) continue;
        if ((sym.getOther() & kVisibilityMask) != ELF::STV_DEFAULT) continue;

        auto type = sym.getType();
        bool function = ok(type) && *type == SymbolRef::ST_Function;
        builder.add_symbol({name->str(), *address, sym.getSize(), function ? SymbolKind::Function : SymbolKind::Data});
        builder.add_export({name->str(), std::nullopt, *address, {}});
        if (function) builder.add_seed(*address, SeedSource::Export);
    }
}

// What the dynamic relocations tell us beyond the pointers they add to the
// builder directly.
struct DynamicRelocations {
    // RELATIVE / RELR slot -> link-time target. The builder records these as
    // pointers too, but only build() indexes them; the init/fini array walk
    // needs them before that, because RELA slots are zero on disk.
    std::map<std::uint64_t, std::uint64_t> relative;
    // GOT / PLT slots bound to undefined symbols.
    std::vector<Import> imports;
};

// SHT_RELR (-z pack-relative-relocs): RELATIVE relocations packed as a bitmap
// of slots. RELR has no explicit addend: the slot holds the link-time target.
void add_relr_pointers(const ELF64LEObjectFile &obj, const SectionRef &ref, ImageBuilder &builder,
                       DynamicRelocations &out) {
    const auto &file = obj.getELFFile();
    const BinaryImage &partial = builder.partial();
    auto relrs = file.relrs(*obj.getSection(ref.getRawDataRefImpl()));
    if (!ok(relrs)) return;
    for (const auto &rel : file.decode_relrs(*relrs)) {
        std::uint64_t slot = rel.r_offset;
        if (auto value = partial.read_pointer(slot); value && *value != 0) {
            out.relative[slot] = *value;
            builder.add_pointer(slot, *value);
        } else {
            builder.add_pointer_slot(slot);
        }
    }
}

// One REL / RELA relocation: RELATIVE slots become pointers; GLOB_DAT,
// JUMP_SLOT and ABS64 slots become pointers (defined symbol) or imports
// (undefined symbol). Other types are ignored.
void classify_relocation(const ELF64LEObjectFile &obj, const RelocationRef &reloc, const RelocKinds &kinds,
                         ImageBuilder &builder, DynamicRelocations &out) {
    std::uint64_t type = reloc.getType();
    std::uint64_t slot = reloc.getOffset();
    if (type == kinds.relative) {
        auto addend = ELFRelocationRef(reloc).getAddend();
        if (ok(addend)) {
            out.relative[slot] = static_cast<std::uint64_t>(*addend);
            builder.add_pointer(slot, static_cast<std::uint64_t>(*addend));
        } else {
            builder.add_pointer_slot(slot);
        }
        return;
    }
    if (type != kinds.jump_slot && type != kinds.glob_dat && type != kinds.abs64) return;
    symbol_iterator sym = reloc.getSymbol();
    if (sym == obj.symbol_end()) return;
    auto flags = sym->getFlags();
    auto name = sym->getName();
    if (!ok(flags) || !ok(name)) return;
    if ((*flags & SymbolRef::SF_Undefined) == 0) {
        // A defined symbol: the slot holds its address (+ addend).
        auto address = sym->getAddress();
        auto addend = ELFRelocationRef(reloc).getAddend();
        // ABS64 adds the addend; GOT / PLT slots hold the address.
        if (type == kinds.abs64 && ok(address))
            builder.add_pointer(slot, *address + (ok(addend) ? *addend : 0));
        else if ((type == kinds.jump_slot || type == kinds.glob_dat) && ok(address) && *address != 0)
            builder.add_pointer(slot, *address);
        else
            builder.add_pointer_slot(slot);
        return;
    }
    builder.add_pointer_slot(slot);
    if (name->empty()) return;
    Import import;
    import.name = name->str();
    import.slot = slot;
    out.imports.push_back(std::move(import));
}

// Walks the relocation sections (SHT_REL, SHT_RELA, SHT_RELR). Relocations
// are found through the section headers only, so a binary whose section
// headers were stripped yields none.
DynamicRelocations classify_dynamic_relocations(const ELF64LEObjectFile &obj, Arch arch, ImageBuilder &builder) {
    const RelocKinds kinds = reloc_kinds(arch);
    DynamicRelocations out;
    for (const SectionRef &ref : obj.sections()) {
        const std::uint32_t type = ELFSectionRef(ref).getType();
        if (type == ELF::SHT_RELR || type == ELF::SHT_ANDROID_RELR) {
            add_relr_pointers(obj, ref, builder, out);
        } else if (type == ELF::SHT_RELA || type == ELF::SHT_REL) {
            for (const RelocationRef &reloc : ref.relocations()) classify_relocation(obj, reloc, kinds, builder, out);
        }
    }
    return out;
}

// DT_NEEDED libraries, plus InitArray seeds for DT_INIT / DT_FINI and every
// entry of the init/fini arrays. Array slots in PIEs are zero on disk and
// filled by RELATIVE relocations, hence `relative`.
void add_dynamic_info(const ELF64LEObjectFile &obj, const std::map<std::uint64_t, std::uint64_t> &relative,
                      ImageBuilder &builder) {
    DynamicInfo dynamic = read_dynamic(obj);
    const BinaryImage &partial = builder.partial();
    for (std::uint64_t offset : dynamic.needed)
        if (dynamic.strtab) builder.add_needed(read_cstring(partial, dynamic.strtab + offset));
    if (dynamic.init) builder.add_seed(*dynamic.init, SeedSource::InitArray);
    if (dynamic.fini) builder.add_seed(*dynamic.fini, SeedSource::InitArray);
    auto add_array = [&](std::uint64_t array, std::uint64_t size) {
        // The size comes straight from the file: clamp the walk to the segment
        // holding the array, and iterate by offset so nothing can overflow.
        const Segment *segment = array != 0 ? partial.segment_at(array) : nullptr;
        if (segment == nullptr) return;
        size = std::min(size, segment->end() - array);
        for (std::uint64_t offset = 0; offset + kPointerSize <= size; offset += kPointerSize) {
            std::uint64_t slot = array + offset;
            std::optional<std::uint64_t> target;
            if (auto it = relative.find(slot); it != relative.end())
                target = it->second;
            else
                target = partial.read_pointer(slot);
            if (target && *target != 0 && *target != ~std::uint64_t{0})
                builder.add_seed(*target, SeedSource::InitArray);
        }
    };
    add_array(dynamic.init_array, dynamic.init_array_size);
    add_array(dynamic.fini_array, dynamic.fini_array_size);
}

} // namespace

Result<BinaryImage> load_elf(const ELF64LEObjectFile &obj, const LoadInput &in) {
    const auto &header = obj.getELFFile().getHeader();

    Arch arch;
    switch (header.e_machine) {
    case ELF::EM_X86_64: arch = Arch::X86_64; break;
    case ELF::EM_AARCH64: arch = Arch::AArch64; break;
    default:
        return make_error(ErrorCode::Unsupported,
                          std::format("{}: unsupported ELF machine {}", in.name,
                                      static_cast<unsigned>(header.e_machine)));
    }
    if (auto checked = check_arch(arch, in.options); !checked) return std::unexpected(checked.error());
    if (header.e_type != ELF::ET_EXEC && header.e_type != ELF::ET_DYN)
        return make_error(ErrorCode::Unsupported,
                          std::format("{}: only ELF executables and shared objects are supported",
                                      in.name));

    ImageBuilder builder(Format::ELF, arch, in.name);
    builder.keep_alive(in.storage);

    if (!map_load_segments(obj, in.file, builder))
        return make_error(ErrorCode::DecodeFailed, std::format("{}: bad program headers", in.name));
    add_alloc_sections(obj, builder);

    if (header.e_entry != 0) {
        builder.set_entry(header.e_entry);
        builder.add_seed(header.e_entry, SeedSource::Entry);
    }

    add_object_symbols(obj, builder);
    add_dynamic_exports(obj, builder);

    DynamicRelocations relocations = classify_dynamic_relocations(obj, arch, builder);
    add_plt_stubs(obj, relocations.imports);
    for (Import &import : relocations.imports) builder.add_import(std::move(import));

    add_dynamic_info(obj, relocations.relative, builder);

    if (in.options.unwind_seeds) add_unwind_seeds(obj, builder);

    return std::move(builder).build();
}

} // namespace taroo::image::detail
