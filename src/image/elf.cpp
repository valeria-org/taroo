// ELF64 little-endian loader (ET_EXEC / ET_DYN): PT_LOAD segments, symbols,
// dynamic exports, GOT/PLT imports, RELATIVE pointer slots, init/fini arrays
// and .eh_frame seeds.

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
    for (std::size_t i = 0; i < 4096; ++i) {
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

    std::unordered_multimap<std::string, std::size_t> by_name;
    for (std::size_t i = 0; i < imports.size(); ++i) by_name.emplace(imports[i].name, i);

    for (const ELFPltEntry &entry : obj.getPltEntries(*sti)) {
        if (!entry.Symbol) continue;
        auto name = SymbolRef(*entry.Symbol, &obj).getName();
        if (!ok(name)) continue;
        auto [first, last] = by_name.equal_range(name->str());
        bool assigned = false;
        for (auto it = first; it != last && !assigned; ++it) {
            Import &import = imports[it->second];
            if (!import.stub) {
                import.stub = entry.Address;
                assigned = true;
            }
        }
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

} // namespace

Result<BinaryImage> load_elf(const ELF64LEObjectFile &obj, const LoadInput &in) {
    const auto &file = obj.getELFFile();
    const auto &header = file.getHeader();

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

    auto phdrs = file.program_headers();
    if (!ok(phdrs))
        return make_error(ErrorCode::DecodeFailed, std::format("{}: bad program headers", in.name));
    std::optional<std::uint64_t> base;
    unsigned index = 0;
    for (const auto &phdr : *phdrs) {
        if (phdr.p_type != ELF::PT_LOAD) continue;
        std::uint64_t vaddr = phdr.p_vaddr;
        builder.add_segment({std::format("LOAD{}", index++), vaddr, phdr.p_memsz,
                             segment_perms(phdr.p_flags),
                             file_range(in.file, phdr.p_offset, phdr.p_filesz)});
        std::uint64_t page = vaddr & ~std::uint64_t{0xfff};
        if (!base || page < *base) base = page;
    }
    builder.set_image_base(base.value_or(0));

    for (const SectionRef &ref : obj.sections()) {
        ELFSectionRef section(ref);
        std::uint64_t flags = section.getFlags();
        if ((flags & ELF::SHF_ALLOC) == 0) continue;
        auto name = ref.getName();
        Perm perms = Perm::Read;
        if (flags & ELF::SHF_WRITE) perms = perms | Perm::Write;
        if (flags & ELF::SHF_EXECINSTR) perms = perms | Perm::Execute;
        builder.add_section({ok(name) ? name->str() : std::string(), ref.getAddress(),
                             ref.getSize(), perms});
    }

    if (header.e_entry != 0) {
        builder.set_entry(header.e_entry);
        builder.add_seed(header.e_entry, SeedSource::Entry);
    }

    add_object_symbols(obj, builder);

    // Dynamic symbols: exported definitions.
    for (const ELFSymbolRef &sym : obj.getDynamicSymbolIterators()) {
        auto flags = sym.getFlags();
        auto name = sym.getName();
        auto address = sym.getAddress();
        if (!ok(flags) || !ok(name) || !ok(address) || name->empty()) continue;
        if ((*flags & SymbolRef::SF_Undefined) || *address == 0) continue;
        std::uint8_t binding = sym.getBinding();
        if (binding != ELF::STB_GLOBAL && binding != ELF::STB_WEAK) continue;
        if ((sym.getOther() & 0x3) != ELF::STV_DEFAULT) continue;

        auto type = sym.getType();
        bool function = ok(type) && *type == SymbolRef::ST_Function;
        builder.add_symbol({name->str(), *address, sym.getSize(),
                            function ? SymbolKind::Function : SymbolKind::Data,
                            SymbolSource::DynamicSymbol});
        builder.add_export({name->str(), std::nullopt, *address, {}});
        if (function) builder.add_seed(*address, SeedSource::Export);
    }

    // Dynamic relocations.
    RelocKinds kinds = reloc_kinds(arch);
    std::map<std::uint64_t, std::uint64_t> relative; // slot -> target
    std::vector<Import> imports;
    for (const SectionRef &ref : obj.sections()) {
        ELFSectionRef section(ref);
        if (section.getType() == ELF::SHT_RELR || section.getType() == ELF::SHT_ANDROID_RELR) {
            // Packed RELATIVE relocations (-z pack-relative-relocs). RELR has
            // no explicit addend: the slot holds the link-time target.
            const BinaryImage &partial = builder.partial();
            auto relrs = file.relrs(*obj.getSection(ref.getRawDataRefImpl()));
            if (!ok(relrs)) continue;
            for (const auto &rel : file.decode_relrs(*relrs)) {
                std::uint64_t slot = rel.r_offset;
                if (auto value = partial.read_pointer(slot); value && *value != 0) {
                    relative[slot] = *value;
                    builder.add_pointer(slot, *value);
                } else {
                    builder.add_pointer_slot(slot);
                }
            }
            continue;
        }
        if (section.getType() != ELF::SHT_RELA && section.getType() != ELF::SHT_REL) continue;
        for (const RelocationRef &reloc : ref.relocations()) {
            std::uint64_t type = reloc.getType();
            std::uint64_t slot = reloc.getOffset();
            if (type == kinds.relative) {
                auto addend = ELFRelocationRef(reloc).getAddend();
                if (ok(addend)) {
                    relative[slot] = static_cast<std::uint64_t>(*addend);
                    builder.add_pointer(slot, static_cast<std::uint64_t>(*addend));
                } else {
                    builder.add_pointer_slot(slot);
                }
                continue;
            }
            if (type != kinds.jump_slot && type != kinds.glob_dat && type != kinds.abs64) continue;
            symbol_iterator sym = reloc.getSymbol();
            if (sym == obj.symbol_end()) continue;
            auto flags = sym->getFlags();
            auto name = sym->getName();
            if (!ok(flags) || !ok(name)) continue;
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
                continue;
            }
            builder.add_pointer_slot(slot);
            if (name->empty()) continue;
            Import import;
            import.name = name->str();
            import.slot = slot;
            imports.push_back(std::move(import));
        }
    }
    add_plt_stubs(obj, imports);
    for (Import &import : imports) builder.add_import(std::move(import));

    // DT_NEEDED, DT_INIT/FINI and the init/fini arrays. Array slots in PIEs
    // are zero on disk and filled by RELATIVE relocations.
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
        for (std::uint64_t offset = 0; offset + 8 <= size; offset += 8) {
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

    if (in.options.unwind_seeds) add_unwind_seeds(obj, builder);

    return std::move(builder).build();
}

} // namespace taroo::image::detail
