// ELF64 little-endian loader (ET_EXEC / ET_DYN). Maps the PT_LOAD segments,
// then collects symbols, dynamic-symbol exports, GOT / PLT imports (from the
// dynamic relocations, with stubs matched through LLVM's PLT decoder),
// RELATIVE / RELR pointer slots (from the relocation sections, or from the
// dynamic table when there are none), DT_NEEDED libraries, DT_INIT / DT_FINI and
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

// A table the dynamic section points at: its address and size in bytes.
struct DynamicTable {
    std::uint64_t address = 0, size = 0;
};

struct DynamicInfo {
    std::uint64_t strtab = 0, strsz = 0, symtab = 0;
    // Relocation tables, for files without section headers. JMPREL holds
    // REL or RELA entries, as DT_PLTREL says.
    DynamicTable rela, rel, relr, jmprel;
    std::uint64_t pltrel = 0;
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
        case ELF::DT_STRSZ: info.strsz = value; break;
        case ELF::DT_SYMTAB: info.symtab = value; break;
        case ELF::DT_RELA: info.rela.address = value; break;
        case ELF::DT_RELASZ: info.rela.size = value; break;
        case ELF::DT_REL: info.rel.address = value; break;
        case ELF::DT_RELSZ: info.rel.size = value; break;
        case ELF::DT_RELR: info.relr.address = value; break;
        case ELF::DT_RELRSZ: info.relr.size = value; break;
        case ELF::DT_JMPREL: info.jmprel.address = value; break;
        case ELF::DT_PLTRELSZ: info.jmprel.size = value; break;
        case ELF::DT_PLTREL: info.pltrel = value; break;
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

// A slot whose link-time target is the value stored in it (RELR, and
// RELATIVE without an explicit addend).
void add_implicit_pointer(std::uint64_t slot, ImageBuilder &builder, DynamicRelocations &out) {
    if (auto value = builder.partial().read_pointer(slot); value && *value != 0) {
        out.relative[slot] = *value;
        builder.add_pointer(slot, *value);
    } else {
        builder.add_pointer_slot(slot);
    }
}

// SHT_RELR (-z pack-relative-relocs): RELATIVE relocations packed as a bitmap
// of slots. RELR has no explicit addend: the slot holds the link-time target.
void add_relr_pointers(const ELF64LEObjectFile &obj, const SectionRef &ref, ImageBuilder &builder,
                       DynamicRelocations &out) {
    const auto &file = obj.getELFFile();
    auto relrs = file.relrs(*obj.getSection(ref.getRawDataRefImpl()));
    if (!ok(relrs)) return;
    for (const auto &rel : file.decode_relrs(*relrs)) add_implicit_pointer(rel.r_offset, builder, out);
}

// One dynamic relocation, read either through a relocation section or
// straight from a table the dynamic section names.
struct Relocation {
    std::uint64_t type = 0, slot = 0;
    // RELA carries it; for REL it is whatever the slot holds on disk.
    std::optional<std::int64_t> addend;
    // The referenced symbol, when the relocation has one.
    struct Symbol {
        std::string name;
        bool defined = false;
        std::optional<std::uint64_t> address; // defined symbols only
    };
    std::optional<Symbol> symbol;
};

// RELATIVE slots become pointers; GLOB_DAT, JUMP_SLOT and ABS64 slots become
// pointers (defined symbol) or imports (undefined symbol). Other types are
// ignored.
void classify_relocation(const Relocation &reloc, const RelocKinds &kinds, ImageBuilder &builder,
                         DynamicRelocations &out) {
    const std::uint64_t slot = reloc.slot;
    if (reloc.type == kinds.relative) {
        if (reloc.addend) {
            out.relative[slot] = static_cast<std::uint64_t>(*reloc.addend);
            builder.add_pointer(slot, static_cast<std::uint64_t>(*reloc.addend));
        } else {
            add_implicit_pointer(slot, builder, out); // REL: the addend is in the slot
        }
        return;
    }
    if (reloc.type != kinds.jump_slot && reloc.type != kinds.glob_dat && reloc.type != kinds.abs64) return;
    if (!reloc.symbol) return;
    const Relocation::Symbol &sym = *reloc.symbol;
    if (sym.defined) {
        // A defined symbol: the slot holds its address (+ addend).
        // ABS64 adds the addend; GOT / PLT slots hold the address.
        if (reloc.type == kinds.abs64 && sym.address)
            builder.add_pointer(slot, *sym.address + static_cast<std::uint64_t>(reloc.addend.value_or(0)));
        else if (reloc.type != kinds.abs64 && sym.address.value_or(0) != 0)
            builder.add_pointer(slot, *sym.address);
        else
            builder.add_pointer_slot(slot);
        return;
    }
    builder.add_pointer_slot(slot);
    if (sym.name.empty()) return;
    Import import;
    import.name = sym.name;
    import.slot = slot;
    out.imports.push_back(std::move(import));
}

// A relocation from a SHT_REL / SHT_RELA section. A symbol whose flags or
// name do not parse is left out, so only a RELATIVE relocation survives it.
Relocation section_relocation(const ELF64LEObjectFile &obj, const RelocationRef &ref) {
    Relocation reloc;
    reloc.type = ref.getType();
    reloc.slot = ref.getOffset();
    if (auto addend = ELFRelocationRef(ref).getAddend(); ok(addend)) reloc.addend = *addend;
    symbol_iterator sym = ref.getSymbol();
    if (sym == obj.symbol_end()) return reloc;
    auto flags = sym->getFlags();
    auto name = sym->getName();
    if (!ok(flags) || !ok(name)) return reloc;
    Relocation::Symbol symbol{name->str(), (*flags & SymbolRef::SF_Undefined) == 0, std::nullopt};
    if (auto address = sym->getAddress(); symbol.defined && ok(address)) symbol.address = *address;
    reloc.symbol = std::move(symbol);
    return reloc;
}

// Sizes of the ELF64 records read straight from memory below.
constexpr std::uint64_t kRelSize = 16;  // Elf64_Rel: r_offset, r_info
constexpr std::uint64_t kRelaSize = 24; // Elf64_Rela: r_offset, r_info, r_addend
constexpr std::uint64_t kSymSize = 24;  // Elf64_Sym
constexpr std::uint64_t kRelrSize = 8;
// RELR: a bitmap entry describes this many slots after the base.
constexpr unsigned kRelrBitmapSlots = 63;

// Clamps a table the dynamic section names to the segment holding it; the
// size comes straight from the file.
std::optional<DynamicTable> mapped_table(const BinaryImage &image, DynamicTable table) {
    const Segment *segment = table.address != 0 ? image.segment_at(table.address) : nullptr;
    if (segment == nullptr || table.size == 0) return std::nullopt;
    table.size = std::min(table.size, segment->end() - table.address);
    return table;
}

// The symbol a dynamic-table relocation names: entry `index` of DT_SYMTAB.
std::optional<Relocation::Symbol> dynamic_symbol(const BinaryImage &image, const DynamicInfo &dynamic,
                                                 std::uint64_t index) {
    if (index == 0 || dynamic.symtab == 0) return std::nullopt;
    const std::uint64_t at = dynamic.symtab + index * kSymSize;
    auto name = image.read_value<std::uint32_t>(at);                        // st_name
    auto shndx = image.read_value<std::uint16_t>(at + 6);                   // st_shndx
    auto value = image.read_value<std::uint64_t>(at + 8);                   // st_value
    if (!name || !shndx || !value || dynamic.strtab == 0) return std::nullopt;
    if (dynamic.strsz != 0 && *name >= dynamic.strsz) return std::nullopt;
    Relocation::Symbol symbol;
    symbol.name = read_cstring(image, dynamic.strtab + *name);
    symbol.defined = *shndx != ELF::SHN_UNDEF;
    if (symbol.defined) symbol.address = *value;
    return symbol;
}

// The REL or RELA entries of one table the dynamic section names.
void classify_table(const BinaryImage &image, const DynamicInfo &dynamic, DynamicTable table, bool rela,
                    const RelocKinds &kinds, ImageBuilder &builder, DynamicRelocations &out) {
    const auto mapped = mapped_table(image, table);
    if (!mapped) return;
    const std::uint64_t entry = rela ? kRelaSize : kRelSize;
    for (std::uint64_t offset = 0; offset + entry <= mapped->size; offset += entry) {
        const std::uint64_t at = mapped->address + offset;
        auto slot = image.read_value<std::uint64_t>(at);
        auto info = image.read_value<std::uint64_t>(at + 8);
        if (!slot || !info) return;
        Relocation reloc;
        reloc.slot = *slot;
        reloc.type = *info & 0xffffffffu; // ELF64_R_TYPE
        if (rela)
            if (auto addend = image.read_value<std::int64_t>(at + 16)) reloc.addend = *addend;
        reloc.symbol = dynamic_symbol(image, dynamic, *info >> 32); // ELF64_R_SYM
        classify_relocation(reloc, kinds, builder, out);
    }
}

// DT_RELR: even entries are addresses, odd ones bitmaps of the 63 slots that
// follow the last address (or the previous bitmap's slots).
void classify_relr_table(const BinaryImage &image, DynamicTable table, ImageBuilder &builder,
                         DynamicRelocations &out) {
    const auto mapped = mapped_table(image, table);
    if (!mapped) return;
    std::uint64_t base = 0;
    for (std::uint64_t offset = 0; offset + kRelrSize <= mapped->size; offset += kRelrSize) {
        auto entry = image.read_value<std::uint64_t>(mapped->address + offset);
        if (!entry) return;
        if ((*entry & 1) == 0) {
            add_implicit_pointer(*entry, builder, out);
            base = *entry + kPointerSize;
            continue;
        }
        for (unsigned bit = 1; bit <= kRelrBitmapSlots; ++bit)
            if ((*entry >> bit) & 1) add_implicit_pointer(base + (bit - 1) * kPointerSize, builder, out);
        base += kRelrBitmapSlots * kPointerSize;
    }
}

// Walks the relocation sections (SHT_REL, SHT_RELA, SHT_RELR). A file with
// none of them (section headers stripped, or never written) has its
// relocations read from the tables the dynamic section names instead:
// DT_RELA, DT_REL, DT_RELR and DT_JMPREL, with symbols from DT_SYMTAB.
DynamicRelocations classify_dynamic_relocations(const ELF64LEObjectFile &obj, Arch arch, ImageBuilder &builder) {
    const RelocKinds kinds = reloc_kinds(arch);
    DynamicRelocations out;
    bool found_sections = false;
    for (const SectionRef &ref : obj.sections()) {
        const std::uint32_t type = ELFSectionRef(ref).getType();
        if (type == ELF::SHT_RELR || type == ELF::SHT_ANDROID_RELR) {
            found_sections = true;
            add_relr_pointers(obj, ref, builder, out);
        } else if (type == ELF::SHT_RELA || type == ELF::SHT_REL) {
            found_sections = true;
            for (const RelocationRef &reloc : ref.relocations())
                classify_relocation(section_relocation(obj, reloc), kinds, builder, out);
        }
    }
    if (found_sections) return out;

    DynamicInfo dynamic = read_dynamic(obj);
    const BinaryImage &image = builder.partial();
    // Some linkers count the PLT relocations in DT_RELASZ / DT_RELSZ too
    // (glibc's loader allows it); read them once, as DT_JMPREL.
    for (DynamicTable *table : {&dynamic.rela, &dynamic.rel})
        if (dynamic.jmprel.address > table->address && dynamic.jmprel.address < table->address + table->size)
            table->size = dynamic.jmprel.address - table->address;
        else if (dynamic.jmprel.address == table->address && dynamic.jmprel.size != 0)
            table->size = 0;
    classify_table(image, dynamic, dynamic.rela, true, kinds, builder, out);
    classify_table(image, dynamic, dynamic.rel, false, kinds, builder, out);
    classify_table(image, dynamic, dynamic.jmprel, dynamic.pltrel != ELF::DT_REL, kinds, builder, out);
    classify_relr_table(image, dynamic.relr, builder, out);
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
