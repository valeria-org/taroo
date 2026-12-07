// PE/COFF (PE32+) loader: sections, exports, imports (incl. delay-load),
// base relocations, .pdata, TLS callbacks and the CFG function table.

#include "loader_internal.hpp"

#include <llvm/BinaryFormat/COFF.h>
#include <llvm/Support/MathExtras.h>

namespace taroo::image::detail {
namespace {

using namespace llvm::object;
namespace COFF = llvm::COFF;

constexpr std::uint8_t kUnwindFlagExceptionHandler = 0x1;
constexpr std::uint8_t kUnwindFlagTerminationHandler = 0x2;
constexpr std::uint8_t kUnwindFlagChainInfo = 0x4;

// Smallest FileAlignment of a normal (not low-alignment) image, and the
// granularity the Windows loader rounds PointerToRawData down to.
constexpr std::uint32_t kMinStandardFileAlignment = 0x200;

Perm section_perms(std::uint32_t characteristics) {
    Perm perms = Perm::None;
    if (characteristics & COFF::IMAGE_SCN_MEM_READ) perms = perms | Perm::Read;
    if (characteristics & COFF::IMAGE_SCN_MEM_WRITE) perms = perms | Perm::Write;
    if (characteristics & COFF::IMAGE_SCN_MEM_EXECUTE) perms = perms | Perm::Execute;
    return perms;
}

std::span<const std::uint8_t> directory_bytes(const COFFObjectFile &obj, std::uint32_t index) {
    const data_directory *dir = obj.getDataDirectory(index);
    if (dir == nullptr || dir->RelativeVirtualAddress == 0 || dir->Size == 0) return {};
    llvm::ArrayRef<std::uint8_t> bytes;
    if (!ok(obj.getRvaAndSizeAsBytes(dir->RelativeVirtualAddress, dir->Size, bytes))) return {};
    return {bytes.data(), bytes.size()};
}

std::uint32_t le32(std::span<const std::uint8_t> bytes, std::size_t offset) {
    std::uint32_t value;
    std::memcpy(&value, bytes.data() + offset, 4);
    return value;
}

void add_exports(const COFFObjectFile &obj, std::uint64_t base, ImageBuilder &builder) {
    for (const ExportDirectoryEntryRef &entry : obj.export_directories()) {
        Export exp;
        llvm::StringRef name;
        if (ok(entry.getSymbolName(name))) exp.name = name.str();
        std::uint32_t ordinal = 0;
        if (ok(entry.getOrdinal(ordinal))) exp.ordinal = ordinal;
        bool forwarder = false;
        if (!ok(entry.isForwarder(forwarder))) continue;
        if (forwarder) {
            llvm::StringRef target;
            if (ok(entry.getForwardTo(target))) exp.forwarder = target.str();
        } else {
            std::uint32_t rva = 0;
            if (!ok(entry.getExportRVA(rva)) || rva == 0) continue;
            exp.address = base + rva;
            builder.add_seed(exp.address, SeedSource::Export);
        }
        builder.add_export(std::move(exp));
    }
}

void add_imports(const COFFObjectFile &obj, std::uint64_t base, ImageBuilder &builder) {
    for (const ImportDirectoryEntryRef &dir : obj.import_directories()) {
        llvm::StringRef module;
        std::uint32_t iat = 0;
        if (!ok(dir.getName(module)) || !ok(dir.getImportAddressTableRVA(iat))) continue;
        builder.add_needed(module.str());
        std::uint64_t index = 0;
        for (const ImportedSymbolRef &sym : dir.imported_symbols()) {
            Import import;
            import.module = module.str();
            import.slot = base + iat + index++ * 8;
            bool by_ordinal = false;
            if (ok(sym.isOrdinal(by_ordinal)) && by_ordinal) {
                std::uint16_t ordinal = 0;
                if (ok(sym.getOrdinal(ordinal))) import.ordinal = ordinal;
            } else {
                llvm::StringRef name;
                if (ok(sym.getSymbolName(name))) import.name = name.str();
            }
            builder.add_import(std::move(import));
        }
    }

    for (const DelayImportDirectoryEntryRef &dir : obj.delay_import_directories()) {
        llvm::StringRef module;
        const delay_import_directory_table_entry *table = nullptr;
        if (!ok(dir.getName(module)) || !ok(dir.getDelayImportTable(table)) || !table) continue;
        builder.add_needed(module.str());
        std::uint64_t index = 0;
        for (const ImportedSymbolRef &sym : dir.imported_symbols()) {
            Import import;
            import.module = module.str();
            import.delay_loaded = true;
            import.slot = base + table->DelayImportAddressTable + index++ * 8;
            bool by_ordinal = false;
            if (ok(sym.isOrdinal(by_ordinal)) && by_ordinal) {
                std::uint16_t ordinal = 0;
                if (ok(sym.getOrdinal(ordinal))) import.ordinal = ordinal;
            } else {
                llvm::StringRef name;
                if (ok(sym.getSymbolName(name))) import.name = name.str();
            }
            builder.add_import(std::move(import));
        }
    }
}

void add_base_relocs(const COFFObjectFile &obj, std::uint64_t base, ImageBuilder &builder) {
    const BinaryImage &partial = builder.partial();
    for (const BaseRelocRef &reloc : obj.base_relocs()) {
        std::uint8_t type = 0;
        std::uint32_t rva = 0;
        if (!ok(reloc.getType(type)) || !ok(reloc.getRVA(rva))) continue;
        if (type != COFF::IMAGE_REL_BASED_DIR64) continue;
        // The file holds the pointer as linked at the preferred base.
        if (auto value = partial.read_pointer(base + rva))
            builder.add_pointer(base + rva, *value);
        else
            builder.add_pointer_slot(base + rva);
    }
}

// For a chained x64 unwind reference, the begin address of the primary
// RUNTIME_FUNCTION it belongs to; nullopt when `unwind` is not chained.
std::optional<std::uint64_t> chain_root(const BinaryImage &image, std::uint64_t base,
                                        std::uint32_t unwind) {
    std::optional<std::uint64_t> root;
    for (int depth = 0; depth < 16; ++depth) {
        std::uint64_t parent = 0; // address of the parent RUNTIME_FUNCTION
        if (unwind & 1) {
            parent = base + (unwind & ~1u);
        } else {
            auto header = image.read_value<std::uint8_t>(base + unwind);
            auto codes = image.read_value<std::uint8_t>(base + unwind + 2);
            if (!header || !codes || !((*header >> 3) & kUnwindFlagChainInfo)) return root;
            parent = base + unwind + 4 + ((*codes + 1u) & ~1u) * 2u;
        }
        auto begin = image.read_value<std::uint32_t>(parent);
        auto next = image.read_value<std::uint32_t>(parent + 8);
        if (!begin || !next) return root;
        root = base + *begin;
        unwind = *next;
    }
    return root;
}

// Parses the ARM64 .xdata record at `base + xdata` for the function at
// `base + begin`: records its exception handler, if any, and returns the
// function length (nullopt when the record is unreadable).
//
// Header word: FunctionLength (bits 0..17, 4-byte units), Vers (18..19),
// X (20: a handler follows), E (21: the single epilog is packed into the
// header), EpilogCount (22..26) and CodeWords (27..31). When EpilogCount and
// CodeWords are both zero, an extension word holds the real counts (16 and 8
// bits). Then come the epilog scopes (4 bytes each, none when E is set), the
// unwind codes (CodeWords 4-byte words), and, when X is set, the handler RVA
// followed by its language-specific data.
std::optional<std::uint64_t> add_arm64_xdata_handler(const BinaryImage &image, std::uint64_t base,
                                                     std::uint32_t begin, std::uint32_t xdata,
                                                     ImageBuilder &builder) {
    auto header = image.read_value<std::uint32_t>(base + xdata);
    if (!header) {
        builder.set_exception_table_reliable(false);
        return std::nullopt;
    }
    const std::uint64_t length = static_cast<std::uint64_t>(*header & 0x3ffff) * 4;
    const bool has_handler = (*header >> 20) & 1;
    if (!has_handler) return length;

    const bool single_epilog = (*header >> 21) & 1;
    std::uint32_t epilogs = (*header >> 22) & 0x1f;
    std::uint32_t code_words = (*header >> 27) & 0x1f;
    std::uint64_t at = base + xdata + 4;
    if (epilogs == 0 && code_words == 0) {
        auto extension = image.read_value<std::uint32_t>(at);
        if (!extension) {
            builder.set_exception_table_reliable(false);
            return length;
        }
        epilogs = *extension & 0xffff;
        code_words = (*extension >> 16) & 0xff;
        at += 4;
    }
    if (!single_epilog) at += std::uint64_t{epilogs} * 4;
    at += std::uint64_t{code_words} * 4;

    auto routine = image.read_value<std::uint32_t>(at);
    if (!routine) {
        builder.set_exception_table_reliable(false);
        return length;
    }
    // ARM64 has no separate exception / termination flags: the handler is
    // called for both.
    builder.add_unwind_handler({.begin = base + begin,
                                .end = base + begin + length,
                                .routine = base + *routine,
                                .data = at + 4,
                                .exception = true,
                                .termination = true});
    return length;
}

// .pdata: x64 RUNTIME_FUNCTION {begin, end, unwind} (12 bytes);
// ARM64 {begin, unwind-or-packed} (8 bytes).
void add_exception_table(const COFFObjectFile &obj, Arch arch, std::uint64_t base,
                         ImageBuilder &builder) {
    std::span<const std::uint8_t> table = directory_bytes(obj, COFF::EXCEPTION_TABLE);
    const BinaryImage &partial = builder.partial();

    if (arch == Arch::X86_64) {
        // RUNTIME_FUNCTION entries are sorted, nonempty and inside the image;
        // a table that is not cannot be trusted to list every handler.
        std::uint64_t image_size = 0;
        for (const auto &segment : partial.segments())
            image_size = std::max(image_size, segment.address + segment.size - base);
        std::uint32_t previous_end = 0;
        bool reliable = table.size() % 12 == 0;
        for (std::size_t off = 0; reliable && off + 12 <= table.size(); off += 12) {
            const std::uint32_t begin = le32(table, off), end = le32(table, off + 4), unwind = le32(table, off + 8);
            if (begin == 0 && end == 0 && unwind == 0) continue;  // padding
            reliable = begin < end && begin >= previous_end && end <= image_size && (unwind & ~1u) < image_size;
            previous_end = end;
        }
        builder.set_exception_table_reliable(reliable);
        if (!reliable) return;
        for (std::size_t off = 0; off + 12 <= table.size(); off += 12) {
            std::uint32_t begin = le32(table, off);
            std::uint32_t end = le32(table, off + 4);
            std::uint32_t unwind = le32(table, off + 8);
            if (begin == 0 || end <= begin) continue;
            // A chained entry is a piece of another function: its unwind
            // RVA has the low bit set and names that RUNTIME_FUNCTION, or
            // its UNWIND_INFO has CHAININFO and ends with it. Follow the
            // chain to the primary entry.
            if (auto owner = chain_root(partial, base, unwind)) {
                if (*owner != base + begin)
                    builder.add_function_chunk({.begin = base + begin, .end = base + end, .function = *owner});
                continue;
            }
            auto header = partial.read_value<std::uint8_t>(base + unwind);
            std::uint8_t flags = header ? *header >> 3 : 0;
            builder.add_seed(base + begin, SeedSource::ExceptionTable, end - begin);
            // UNWIND_INFO {version:3 flags:5, prolog, code count, frame};
            // codes (2 bytes each, padded to an even count); then the
            // handler RVA and its language-specific data.
            if (!(flags & (kUnwindFlagExceptionHandler | kUnwindFlagTerminationHandler))) continue;
            auto codes = partial.read_value<std::uint8_t>(base + unwind + 2);
            if (!codes) continue;
            std::uint64_t at = base + unwind + 4 + ((*codes + 1u) & ~1u) * 2u;
            auto routine = partial.read_value<std::uint32_t>(at);
            if (!routine) continue;
            builder.add_unwind_handler({.begin = base + begin,
                                        .end = base + end,
                                        .routine = base + *routine,
                                        .data = at + 4,
                                        .exception = (flags & kUnwindFlagExceptionHandler) != 0,
                                        .termination = (flags & kUnwindFlagTerminationHandler) != 0});
        }
        return;
    }

    // An ARM64 table that is not a whole number of entries cannot be trusted
    // to list every handler.
    if (table.size() % 8 != 0) builder.set_exception_table_reliable(false);
    for (std::size_t off = 0; off + 8 <= table.size(); off += 8) {
        std::uint32_t begin = le32(table, off);
        std::uint32_t unwind = le32(table, off + 4);
        if (begin == 0) continue;
        std::uint32_t flag = unwind & 3;
        std::optional<std::uint64_t> length;
        if (flag == 0) {
            length = add_arm64_xdata_handler(partial, base, begin, unwind, builder);
        } else if (flag == 1) {
            // Packed unwind data (never has a handler): FunctionLength in
            // bits 2..12, in 4-byte units.
            length = static_cast<std::uint64_t>((unwind >> 2) & 0x7ff) * 4;
        } else {
            // 2: packed fragment without a prologue; 3: reserved.
            continue;
        }
        builder.add_seed(base + begin, SeedSource::ExceptionTable, length);
    }
}

void add_tls_callbacks(const COFFObjectFile &obj, std::uint64_t base, ImageBuilder &builder) {
    const data_directory *dir = obj.getDataDirectory(COFF::TLS_TABLE);
    if (dir == nullptr || dir->RelativeVirtualAddress == 0) return;
    const BinaryImage &partial = builder.partial();
    auto callbacks = partial.read_pointer(base + dir->RelativeVirtualAddress +
                                          offsetof(coff_tls_directory64, AddressOfCallBacks));
    if (!callbacks || *callbacks == 0) return;
    for (unsigned i = 0; i < 1024; ++i) {
        auto callback = partial.read_pointer(*callbacks + i * 8);
        if (!callback || *callback == 0) break;
        builder.add_seed(*callback, SeedSource::TlsCallback);
    }
}

void add_guard_cf_table(const COFFObjectFile &obj, std::uint64_t base, ImageBuilder &builder) {
    // Read the load config through the mapped image rather than through
    // LLVM's raw pointer: its in-file Size field is untrusted, and the
    // bounds-checked reads keep a truncated directory from reading past the
    // file.
    const data_directory *dir = obj.getDataDirectory(COFF::LOAD_CONFIG_TABLE);
    if (dir == nullptr || dir->RelativeVirtualAddress == 0) return;
    using LoadConfig = coff_load_configuration64;
    const BinaryImage &partial = builder.partial();
    const std::uint64_t config = base + dir->RelativeVirtualAddress;
    auto size = partial.read_value<std::uint32_t>(config + offsetof(LoadConfig, Size));
    if (!size || *size < offsetof(LoadConfig, GuardFlags) + sizeof(LoadConfig::GuardFlags)) return;
    auto table = partial.read_value<std::uint64_t>(config + offsetof(LoadConfig, GuardCFFunctionTable));
    auto count = partial.read_value<std::uint64_t>(config + offsetof(LoadConfig, GuardCFFunctionCount));
    auto guard_flags = partial.read_value<std::uint32_t>(config + offsetof(LoadConfig, GuardFlags));
    if (!table || !count || !guard_flags || *table == 0 || *count == 0) return;
    // IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_MASK: extra metadata bytes per entry.
    std::uint64_t stride = 4 + ((*guard_flags >> 28) & 0xf);
    for (std::uint64_t i = 0; i < *count && i < (1u << 24); ++i) {
        auto rva = partial.read_value<std::uint32_t>(*table + i * stride);
        if (!rva) break;
        builder.add_seed(base + *rva, SeedSource::ControlFlowGuard);
    }
}

} // namespace

Result<BinaryImage> load_coff(const COFFObjectFile &obj, const LoadInput &in) {
    Arch arch;
    switch (obj.getMachine()) {
    case COFF::IMAGE_FILE_MACHINE_AMD64: arch = Arch::X86_64; break;
    case COFF::IMAGE_FILE_MACHINE_ARM64:
    case COFF::IMAGE_FILE_MACHINE_ARM64EC:
    case COFF::IMAGE_FILE_MACHINE_ARM64X: arch = Arch::AArch64; break;
    default:
        return make_error(ErrorCode::Unsupported,
                          std::format("{}: unsupported PE machine 0x{:04x}", in.name,
                                      obj.getMachine()));
    }
    if (auto checked = check_arch(arch, in.options); !checked) return std::unexpected(checked.error());

    const pe32plus_header *pe = obj.getPE32PlusHeader();
    if (pe == nullptr)
        return make_error(ErrorCode::Unsupported,
                          std::format("{}: not a PE32+ image (object files and PE32 are "
                                      "unsupported)",
                                      in.name));

    ImageBuilder builder(Format::PE, arch, in.name);
    builder.keep_alive(in.storage);
    std::uint64_t base = obj.getImageBase();
    builder.set_image_base(base);

    // The headers mapping must not overlap the sections (the Windows loader
    // lets a section overwrite it), so end it at the lowest section RVA.
    std::uint64_t headers_size = pe->SizeOfHeaders;
    for (const SectionRef &ref : obj.sections()) {
        const coff_section *section = obj.getCOFFSection(ref);
        if (section->VirtualSize != 0 || section->SizeOfRawData != 0)
            headers_size = std::min<std::uint64_t>(headers_size, section->VirtualAddress);
    }
    builder.add_segment({"HEADERS", base, headers_size, Perm::Read, file_range(in.file, 0, headers_size)});
    for (const SectionRef &ref : obj.sections()) {
        const coff_section *section = obj.getCOFFSection(ref);
        auto name = obj.getSectionName(section);
        std::string section_name = ok(name) ? name->str() : std::string();
        std::uint64_t size = section->VirtualSize ? section->VirtualSize : section->SizeOfRawData;
        Perm perms = section_perms(section->Characteristics);
        std::uint64_t address = base + section->VirtualAddress;
        std::uint64_t raw_offset = section->PointerToRawData;
        std::uint64_t raw_size = section->SizeOfRawData;
        if (pe->FileAlignment >= kMinStandardFileAlignment && llvm::isPowerOf2_32(pe->FileAlignment)) {
            // Like the Windows image loader (outside low-alignment mode): the
            // raw offset rounds down to 512 bytes and the raw size up to
            // FileAlignment. Packers rely on this.
            raw_offset &= ~std::uint64_t{kMinStandardFileAlignment - 1};
            raw_size = llvm::alignTo(raw_size, pe->FileAlignment);
        }
        builder.add_segment({section_name, address, size, perms,
                             file_range(in.file, raw_offset, std::min<std::uint64_t>(raw_size, size))});
        builder.add_section({section_name, address, size, perms});
    }

    if (pe->AddressOfEntryPoint != 0) {
        builder.set_entry(base + pe->AddressOfEntryPoint);
        builder.add_seed(base + pe->AddressOfEntryPoint, SeedSource::Entry);
    }

    add_exports(obj, base, builder);
    add_imports(obj, base, builder);
    add_base_relocs(obj, base, builder);
    add_exception_table(obj, arch, base, builder);
    add_tls_callbacks(obj, base, builder);
    add_guard_cf_table(obj, base, builder);
    add_object_symbols(obj, builder);

    return std::move(builder).build();
}

} // namespace taroo::image::detail
