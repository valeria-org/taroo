// PE/COFF (PE32+) loader. Maps the headers and sections, then mines every
// table that names code or pointers: exports, imports (including
// delay-load), DIR64 base relocations, the .pdata exception table (x64 and
// ARM64, with unwind handlers and chained chunks), TLS callbacks and the
// Control Flow Guard function table.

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

// Size of a .pdata RUNTIME_FUNCTION entry.
constexpr std::size_t kX64RuntimeFunctionSize = 12;  // {begin, end, unwind info} RVAs
constexpr std::size_t kArm64RuntimeFunctionSize = 8; // {begin RVA, unwind word}

// Size of a PE32+ pointer: an IAT slot or a TLS callback array entry.
constexpr std::uint64_t kPointerSize = 8;

// Bounds on loops driven by untrusted data; real binaries stay far below.
constexpr unsigned kMaxUnwindChainDepth = 16;            // chained UNWIND_INFO links followed
constexpr unsigned kMaxTlsCallbacks = 1024;              // entries read from the TLS callback array
constexpr std::uint64_t kMaxGuardCfFunctions = 1u << 24; // GuardCFFunctionTable entries read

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

// One Import per entry of an import (or delay-import) lookup table, whose
// IAT slots are consecutive pointers starting at `iat`.
template <class Symbols>
void add_import_symbols(const Symbols &symbols, const std::string &module, std::uint64_t iat, bool delay_loaded,
                        ImageBuilder &builder) {
    std::uint64_t index = 0;
    for (const ImportedSymbolRef &sym : symbols) {
        Import import;
        import.module = module;
        import.delay_loaded = delay_loaded;
        import.slot = iat + index++ * kPointerSize;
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

void add_imports(const COFFObjectFile &obj, std::uint64_t base, ImageBuilder &builder) {
    for (const ImportDirectoryEntryRef &dir : obj.import_directories()) {
        llvm::StringRef module;
        std::uint32_t iat = 0;
        if (!ok(dir.getName(module)) || !ok(dir.getImportAddressTableRVA(iat))) continue;
        builder.add_needed(module.str());
        add_import_symbols(dir.imported_symbols(), module.str(), base + iat, /*delay_loaded=*/false, builder);
    }

    for (const DelayImportDirectoryEntryRef &dir : obj.delay_import_directories()) {
        llvm::StringRef module;
        const delay_import_directory_table_entry *table = nullptr;
        if (!ok(dir.getName(module)) || !ok(dir.getDelayImportTable(table)) || !table) continue;
        builder.add_needed(module.str());
        add_import_symbols(dir.imported_symbols(), module.str(), base + table->DelayImportAddressTable,
                           /*delay_loaded=*/true, builder);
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

// x64 UNWIND_INFO: byte 0 holds Version (bits 0..2) and Flags (bits 3..7),
// byte 2 CountOfCodes; the 2-byte unwind codes start at byte 4, padded to an
// even count. Right after them comes the "tail": the handler RVA and its
// language-specific data (EHANDLER / UHANDLER), or the parent
// RUNTIME_FUNCTION (CHAININFO).
struct UnwindInfo {
    std::uint8_t flags = 0; // kUnwindFlag* bits
    std::uint64_t tail = 0; // address just past the unwind codes
};

std::optional<UnwindInfo> read_unwind_info(const BinaryImage &image, std::uint64_t info) {
    auto header = image.read_value<std::uint8_t>(info);
    auto codes = image.read_value<std::uint8_t>(info + 2);
    if (!header || !codes) return std::nullopt;
    return UnwindInfo{.flags = static_cast<std::uint8_t>(*header >> 3),
                      .tail = info + 4 + ((*codes + 1u) & ~1u) * 2u};
}

// For a chained x64 unwind reference, the begin address of the primary
// RUNTIME_FUNCTION it belongs to; nullopt when `unwind` is not chained.
std::optional<std::uint64_t> chain_root(const BinaryImage &image, std::uint64_t base,
                                        std::uint32_t unwind) {
    std::optional<std::uint64_t> root;
    for (unsigned depth = 0; depth < kMaxUnwindChainDepth; ++depth) {
        std::uint64_t parent = 0; // address of the parent RUNTIME_FUNCTION
        if (unwind & 1) {
            parent = base + (unwind & ~1u);
        } else {
            auto info = read_unwind_info(image, base + unwind);
            if (!info || !(info->flags & kUnwindFlagChainInfo)) return root;
            parent = info->tail;
        }
        auto begin = image.read_value<std::uint32_t>(parent);
        auto next = image.read_value<std::uint32_t>(parent + 8);
        if (!begin || !next) return root;
        root = base + *begin;
        unwind = *next;
    }
    return root;
}

// Whether an x64 .pdata table looks genuine: whole RUNTIME_FUNCTION entries,
// sorted, nonempty and inside the image. A table that is not (for example
// encrypted by a protector) cannot be trusted to list every handler.
bool x64_exception_table_reliable(std::span<const std::uint8_t> table, std::uint64_t image_size) {
    std::uint32_t previous_end = 0;
    bool reliable = table.size() % kX64RuntimeFunctionSize == 0;
    for (std::size_t off = 0; reliable && off + kX64RuntimeFunctionSize <= table.size();
         off += kX64RuntimeFunctionSize) {
        const std::uint32_t begin = le32(table, off), end = le32(table, off + 4), unwind = le32(table, off + 8);
        if (begin == 0 && end == 0 && unwind == 0) continue; // padding
        reliable = begin < end && begin >= previous_end && end <= image_size && (unwind & ~1u) < image_size;
        previous_end = end;
    }
    return reliable;
}

// x64 .pdata: RUNTIME_FUNCTION {begin, end, unwind} RVAs. Primary entries
// become seeds (and unwind handlers when they name one); chained entries
// become chunks of the function they continue.
void add_x64_exception_table(std::span<const std::uint8_t> table, std::uint64_t base, ImageBuilder &builder) {
    const BinaryImage &partial = builder.partial();
    // Extent of what is mapped so far, relative to the image base.
    std::uint64_t image_size = 0;
    for (const auto &segment : partial.segments())
        image_size = std::max(image_size, segment.address + segment.size - base);
    const bool reliable = x64_exception_table_reliable(table, image_size);
    builder.set_exception_table_reliable(reliable);
    if (!reliable) return;

    for (std::size_t off = 0; off + kX64RuntimeFunctionSize <= table.size(); off += kX64RuntimeFunctionSize) {
        std::uint32_t begin = le32(table, off);
        std::uint32_t end = le32(table, off + 4);
        std::uint32_t unwind = le32(table, off + 8);
        if (begin == 0 || end <= begin) continue;
        // A chained entry is a piece of another function: its unwind RVA
        // has the low bit set and names that RUNTIME_FUNCTION, or its
        // UNWIND_INFO has CHAININFO and ends with it. Follow the chain to the
        // primary entry.
        if (auto owner = chain_root(partial, base, unwind)) {
            if (*owner != base + begin)
                builder.add_function_chunk({.begin = base + begin, .end = base + end, .function = *owner});
            continue;
        }
        builder.add_seed(base + begin, SeedSource::ExceptionTable, end - begin);
        auto info = read_unwind_info(partial, base + unwind);
        if (!info || !(info->flags & (kUnwindFlagExceptionHandler | kUnwindFlagTerminationHandler))) continue;
        auto routine = partial.read_value<std::uint32_t>(info->tail);
        if (!routine) continue;
        builder.add_unwind_handler({.begin = base + begin,
                                    .end = base + end,
                                    .routine = base + *routine,
                                    .data = info->tail + 4,
                                    .exception = (info->flags & kUnwindFlagExceptionHandler) != 0,
                                    .termination = (info->flags & kUnwindFlagTerminationHandler) != 0});
    }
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

// ARM64 .pdata: {begin RVA, unwind word}. The low two bits of the unwind
// word say what the rest is: 0 an .xdata RVA, 1 packed unwind data, 2 a
// packed fragment without a prologue, 3 reserved.
void add_arm64_exception_table(std::span<const std::uint8_t> table, std::uint64_t base, ImageBuilder &builder) {
    const BinaryImage &partial = builder.partial();
    // A table that is not a whole number of entries cannot be trusted to
    // list every handler.
    if (table.size() % kArm64RuntimeFunctionSize != 0) builder.set_exception_table_reliable(false);
    for (std::size_t off = 0; off + kArm64RuntimeFunctionSize <= table.size(); off += kArm64RuntimeFunctionSize) {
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
            continue;
        }
        builder.add_seed(base + begin, SeedSource::ExceptionTable, length);
    }
}

// The .pdata exception table: function seeds, unwind handlers and chunks.
void add_exception_table(const COFFObjectFile &obj, Arch arch, std::uint64_t base, ImageBuilder &builder) {
    std::span<const std::uint8_t> table = directory_bytes(obj, COFF::EXCEPTION_TABLE);
    if (arch == Arch::X86_64)
        add_x64_exception_table(table, base, builder);
    else
        add_arm64_exception_table(table, base, builder);
}

void add_tls_callbacks(const COFFObjectFile &obj, std::uint64_t base, ImageBuilder &builder) {
    const data_directory *dir = obj.getDataDirectory(COFF::TLS_TABLE);
    if (dir == nullptr || dir->RelativeVirtualAddress == 0) return;
    const BinaryImage &partial = builder.partial();
    auto callbacks = partial.read_pointer(base + dir->RelativeVirtualAddress +
                                          offsetof(coff_tls_directory64, AddressOfCallBacks));
    if (!callbacks || *callbacks == 0) return;
    for (unsigned i = 0; i < kMaxTlsCallbacks; ++i) {
        auto callback = partial.read_pointer(*callbacks + i * kPointerSize);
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
    for (std::uint64_t i = 0; i < *count && i < kMaxGuardCfFunctions; ++i) {
        auto rva = partial.read_value<std::uint32_t>(*table + i * stride);
        if (!rva) break;
        builder.add_seed(base + *rva, SeedSource::ControlFlowGuard);
    }
}

// Maps the PE headers and every section the way the Windows loader does.
void map_headers_and_sections(const COFFObjectFile &obj, const pe32plus_header &pe,
                              std::span<const std::uint8_t> file, std::uint64_t base, ImageBuilder &builder) {
    // The headers mapping must not overlap the sections (the Windows loader
    // lets a section overwrite it), so end it at the lowest section RVA.
    std::uint64_t headers_size = pe.SizeOfHeaders;
    for (const SectionRef &ref : obj.sections()) {
        const coff_section *section = obj.getCOFFSection(ref);
        if (section->VirtualSize != 0 || section->SizeOfRawData != 0)
            headers_size = std::min<std::uint64_t>(headers_size, section->VirtualAddress);
    }
    builder.add_segment({"HEADERS", base, headers_size, Perm::Read, file_range(file, 0, headers_size)});
    for (const SectionRef &ref : obj.sections()) {
        const coff_section *section = obj.getCOFFSection(ref);
        auto name = obj.getSectionName(section);
        std::string section_name = ok(name) ? name->str() : std::string();
        std::uint64_t size = section->VirtualSize ? section->VirtualSize : section->SizeOfRawData;
        Perm perms = section_perms(section->Characteristics);
        std::uint64_t address = base + section->VirtualAddress;
        std::uint64_t raw_offset = section->PointerToRawData;
        std::uint64_t raw_size = section->SizeOfRawData;
        if (pe.FileAlignment >= kMinStandardFileAlignment && llvm::isPowerOf2_32(pe.FileAlignment)) {
            // Like the Windows image loader (outside low-alignment mode): the
            // raw offset rounds down to 512 bytes and the raw size up to
            // FileAlignment. Packers rely on this.
            raw_offset &= ~std::uint64_t{kMinStandardFileAlignment - 1};
            raw_size = llvm::alignTo(raw_size, pe.FileAlignment);
        }
        builder.add_segment({section_name, address, size, perms,
                             file_range(file, raw_offset, std::min<std::uint64_t>(raw_size, size))});
        builder.add_section({section_name, address, size, perms});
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

    map_headers_and_sections(obj, *pe, in.file, base, builder);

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
