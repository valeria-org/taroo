// Self-contained PE/COFF (PE32+) loader. Parses the DOS/COFF/PE32+ headers,
// maps the headers and sections, and mines every table that names code or
// pointers: exports, imports (including delay-load), DIR64 base relocations,
// the .pdata exception table (x64 and ARM64, with unwind handlers and chained
// chunks), TLS callbacks, the Control Flow Guard function table, and optional
// COFF symbols (MinGW). Every byte access is bounds-checked against the file
// buffer or mapped BinaryImage.

#include "loader_internal.hpp"

#include <llvm/BinaryFormat/COFF.h>
#include <llvm/Support/MathExtras.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>
#include <map>

namespace taroo::image::detail {
namespace {

namespace COFF = llvm::COFF;

constexpr std::uint8_t kUnwindFlagExceptionHandler = 0x1;
constexpr std::uint8_t kUnwindFlagTerminationHandler = 0x2;
constexpr std::uint8_t kUnwindFlagChainInfo = 0x4;

// Size of a .pdata RUNTIME_FUNCTION entry.
constexpr std::size_t kX64RuntimeFunctionSize = 12;  // {begin, end, unwind info} RVAs
constexpr std::size_t kArm64RuntimeFunctionSize = 8; // {begin RVA, unwind word}

// Size of a PE32+ pointer: an IAT slot or a TLS callback array entry.
constexpr std::uint64_t kPointerSize = 8;
constexpr std::size_t kCoffHeaderSize = 20;
constexpr std::size_t kPe32PlusMinOptHeaderSize = 112;
constexpr std::size_t kSectionHeaderSize = 40;
constexpr std::size_t kCoffSymbolSize = 18;
constexpr std::uint16_t kPe32PlusMagic = 0x20b;

// Bounds on loops driven by untrusted data; real binaries stay far below.
constexpr unsigned kMaxUnwindChainDepth = 16;            // chained UNWIND_INFO links followed
constexpr unsigned kMaxTlsCallbacks = 1024;              // entries read from the TLS callback array
constexpr std::uint64_t kMaxGuardCfFunctions = 1u << 20; // GuardCFFunctionTable entries read
constexpr std::size_t kMaxExports = 1u << 18;            // PE export address/name entries read
constexpr std::size_t kMaxImportModules = 4096;          // PE import / delay-import directories read
constexpr std::size_t kMaxImportsPerModule = 1u << 16;   // symbols read per PE import directory
constexpr std::size_t kMaxCoffSymbols = 1u << 20;
constexpr std::size_t kMaxExportNameLength = 4096;

// Offsets inside PE32+ IMAGE_TLS_DIRECTORY64 and IMAGE_LOAD_CONFIG_DIRECTORY64.
constexpr std::uint64_t kTlsAddressOfCallBacksOffset = 24;
constexpr std::uint64_t kLoadConfigSizeOffset = 0;
constexpr std::uint64_t kLoadConfigGuardTableOffset = 128;
constexpr std::uint64_t kLoadConfigGuardCountOffset = 136;
constexpr std::uint64_t kLoadConfigGuardFlagsOffset = 144;

// Smallest FileAlignment of a normal (not low-alignment) image, and the
// granularity the Windows loader rounds PointerToRawData down to.
constexpr std::uint32_t kMinStandardFileAlignment = 0x200;

struct DataDir {
    std::uint32_t rva = 0;
    std::uint32_t size = 0;
};

using DataDirs = std::array<DataDir, 16>;

struct PeSection {
    std::string name;
    std::uint32_t virtual_size = 0;
    std::uint32_t virtual_address = 0;
    std::uint32_t raw_size = 0;
    std::uint32_t raw_offset = 0;
    std::uint32_t characteristics = 0;
};

std::uint16_t le16(std::span<const std::uint8_t> bytes, std::size_t offset) {
    std::uint16_t value = 0;
    std::memcpy(&value, bytes.data() + offset, 2);
    return value;
}

std::uint32_t le32(std::span<const std::uint8_t> bytes, std::size_t offset) {
    std::uint32_t value = 0;
    std::memcpy(&value, bytes.data() + offset, 4);
    return value;
}

std::uint64_t le64(std::span<const std::uint8_t> bytes, std::size_t offset) {
    std::uint64_t value = 0;
    std::memcpy(&value, bytes.data() + offset, 8);
    return value;
}

Perm section_perms(std::uint32_t characteristics) {
    Perm perms = Perm::None;
    if (characteristics & COFF::IMAGE_SCN_MEM_READ) perms = perms | Perm::Read;
    if (characteristics & COFF::IMAGE_SCN_MEM_WRITE) perms = perms | Perm::Write;
    if (characteristics & COFF::IMAGE_SCN_MEM_EXECUTE) perms = perms | Perm::Execute;
    return perms;
}

std::string read_strtab_cstring(std::span<const std::uint8_t> strtab, std::size_t offset) {
    if (offset >= strtab.size()) return {};
    const std::uint8_t *start = strtab.data() + offset;
    const std::size_t limit = std::min(strtab.size() - offset, kMaxExportNameLength);
    const void *nul = std::memchr(start, '\0', limit);
    const std::size_t len = nul != nullptr ? static_cast<const std::uint8_t *>(nul) - start : limit;
    return std::string(reinterpret_cast<const char *>(start), len);
}

std::string decode_section_name(std::span<const std::uint8_t> raw8, std::span<const std::uint8_t> strtab) {
    const void *nul = std::memchr(raw8.data(), '\0', 8);
    const std::size_t len = nul != nullptr ? static_cast<const std::uint8_t *>(nul) - raw8.data() : 8;
    std::string_view text(reinterpret_cast<const char *>(raw8.data()), len);
    if (text.size() > 1 && text[0] == '/' && !strtab.empty()) {
        std::size_t off = 0;
        auto [ptr, ec] = std::from_chars(text.data() + 1, text.data() + text.size(), off);
        if (ec == std::errc() && ptr == text.data() + text.size() && off < strtab.size())
            return read_strtab_cstring(strtab, off);
    }
    return std::string(text);
}

std::span<const std::uint8_t> directory_bytes(const DataDirs &dirs, std::uint64_t base,
                                              const BinaryImage &partial, std::uint32_t index) {
    if (index >= dirs.size()) return {};
    const DataDir &dir = dirs[index];
    if (dir.rva == 0 || dir.size == 0) return {};
    const std::span<const std::uint8_t> bytes = partial.bytes_at(base + dir.rva);
    return bytes.first(std::min<std::size_t>(bytes.size(), dir.size));
}

std::string read_pe_cstring(const BinaryImage &image, std::uint64_t address) {
    const std::span<const std::uint8_t> chunk = image.bytes_at(address);
    if (!chunk.empty()) {
        const std::size_t limit = std::min(chunk.size(), kMaxExportNameLength);
        const void *nul = std::memchr(chunk.data(), '\0', limit);
        if (nul != nullptr) {
            const std::size_t len = static_cast<const std::uint8_t *>(nul) - chunk.data();
            return std::string(reinterpret_cast<const char *>(chunk.data()), len);
        }
        // If the segment has a zero-filled BSS tail right after `chunk`, the
        // next byte is NUL; otherwise fall through to cross-segment reads.
        const Segment *seg = image.segment_at(address);
        if (seg != nullptr && seg->data.size() < seg->size)
            return std::string(reinterpret_cast<const char *>(chunk.data()), limit);
    }
    std::string out;
    for (std::size_t i = 0; i < kMaxExportNameLength; ++i) {
        auto c = image.read_value<char>(address + i);
        if (!c || *c == '\0') break;
        out += *c;
    }
    return out;
}

// Maximum number of `entry_size`-byte records backed by file bytes starting at
// `address` inside its segment. Keeps untrusted counts pointing into giant
// zero-filled BSS regions from spinning over millions of empty entries.
std::size_t file_backed_entries(const BinaryImage &image, std::uint64_t address, std::size_t entry_size) {
    if (entry_size == 0) return 0;
    return image.bytes_at(address).size() / entry_size;
}

void add_exports(const DataDirs &dirs, std::uint64_t base, ImageBuilder &builder) {
    const DataDir &dir = dirs[COFF::EXPORT_TABLE];
    if (dir.rva == 0 || dir.size < 40) return;
    const BinaryImage &partial = builder.partial();
    const std::uint64_t dir_va = base + dir.rva;

    auto ord_base = partial.read_value<std::uint32_t>(dir_va + 16);
    auto num_funcs = partial.read_value<std::uint32_t>(dir_va + 20);
    auto num_names = partial.read_value<std::uint32_t>(dir_va + 24);
    auto funcs_rva = partial.read_value<std::uint32_t>(dir_va + 28);
    auto names_rva = partial.read_value<std::uint32_t>(dir_va + 32);
    auto ords_rva = partial.read_value<std::uint32_t>(dir_va + 36);
    if (!ord_base || !num_funcs || !num_names || !funcs_rva || !names_rva || !ords_rva || *num_funcs == 0) return;

    const std::size_t func_count =
        std::min<std::size_t>({*num_funcs, kMaxExports, file_backed_entries(partial, base + *funcs_rva, 4)});
    const std::size_t name_count =
        std::min<std::size_t>({*num_names, kMaxExports, file_backed_entries(partial, base + *names_rva, 4),
                               file_backed_entries(partial, base + *ords_rva, 2)});

    // Map ordinal-table index (0-based into EAT) -> first exported symbol name.
    std::unordered_map<std::uint32_t, std::string> names_by_index;
    for (std::size_t i = 0; i < name_count; ++i) {
        auto name_rva = partial.read_value<std::uint32_t>(base + *names_rva + i * 4);
        auto ord_index = partial.read_value<std::uint16_t>(base + *ords_rva + i * 2);
        if (!name_rva || !ord_index) break;
        if (*name_rva != 0 && *ord_index < func_count)
            names_by_index.try_emplace(*ord_index, read_pe_cstring(partial, base + *name_rva));
    }

    for (std::size_t i = 0; i < func_count; ++i) {
        auto rva = partial.read_value<std::uint32_t>(base + *funcs_rva + i * 4);
        if (!rva) break;
        if (*rva == 0) continue;
        Export exp;
        exp.ordinal = static_cast<std::uint32_t>(*ord_base + i);
        if (auto it = names_by_index.find(static_cast<std::uint32_t>(i)); it != names_by_index.end())
            exp.name = it->second;
        const bool is_forwarder = *rva >= dir.rva && (*rva - dir.rva) < dir.size;
        if (is_forwarder) {
            exp.forwarder = read_pe_cstring(partial, base + *rva);
        } else {
            exp.address = base + *rva;
            builder.add_seed(exp.address, SeedSource::Export);
        }
        builder.add_export(std::move(exp));
    }
}

// Import thunks (`jmp qword [rip + disp32]` straight at an IAT slot: what
// MinGW emits per import, and MSVC for incremental linking) become their
// import's stub, so calls to them are import calls, as through an ELF PLT.
// The jump must land exactly on a slot; one stub per import (the first).
void add_import_thunks(std::uint64_t base, ImageBuilder &builder) {
    std::map<std::uint64_t, std::size_t> by_slot;
    std::span<Import> imports = builder.imports();
    for (std::size_t i = 0; i < imports.size(); ++i) by_slot.emplace(imports[i].slot, i);
    if (by_slot.empty()) return;
    for (const Segment &segment : builder.partial().segments()) {
        if (!has(segment.perms, Perm::Execute) || segment.address < base) continue;
        const std::span<const std::uint8_t> bytes = segment.data;
        for (std::size_t at = 0; at + 6 <= bytes.size(); ++at) {
            if (bytes[at] != 0xff || bytes[at + 1] != 0x25) continue;
            const auto disp = static_cast<std::int32_t>(static_cast<std::uint32_t>(bytes[at + 2]) |
                                                        static_cast<std::uint32_t>(bytes[at + 3]) << 8 |
                                                        static_cast<std::uint32_t>(bytes[at + 4]) << 16 |
                                                        static_cast<std::uint32_t>(bytes[at + 5]) << 24);
            const std::uint64_t thunk = segment.address + at;
            const std::uint64_t slot = thunk + 6 + static_cast<std::uint64_t>(static_cast<std::int64_t>(disp));
            auto it = by_slot.find(slot);
            if (it == by_slot.end()) continue;
            Import &import = imports[it->second];
            if (!import.stub) import.stub = thunk;
            at += 5;
        }
    }
}

// Walks a PE32+ import lookup table (64-bit thunks terminated by a zero entry)
// and emits one Import per entry with consecutive IAT slots starting at `iat`.
void add_pe32plus_import_thunks(const BinaryImage &partial, std::uint64_t base, std::uint64_t lookup_va,
                                const std::string &module, std::uint64_t iat, bool delay_loaded,
                                ImageBuilder &builder) {
    constexpr std::uint64_t kOrdinalFlag64 = std::uint64_t{1} << 63;
    const std::size_t max_entries =
        std::min<std::size_t>(kMaxImportsPerModule, file_backed_entries(partial, lookup_va, kPointerSize));
    for (std::size_t index = 0; index < max_entries; ++index) {
        auto entry = partial.read_value<std::uint64_t>(lookup_va + index * kPointerSize);
        if (!entry || *entry == 0) break;
        Import import;
        import.module = module;
        import.delay_loaded = delay_loaded;
        import.slot = iat + index * kPointerSize;
        if ((*entry & kOrdinalFlag64) != 0) {
            import.ordinal = static_cast<std::uint16_t>(*entry & 0xffffu);
        } else {
            // PE32+ Hint/Name entry: 2-byte hint followed by NUL-terminated ASCII name.
            const std::uint64_t hint_name_rva = *entry & 0x7fffffffu;
            if (hint_name_rva != 0) import.name = read_pe_cstring(partial, base + hint_name_rva + 2);
        }
        builder.add_import(std::move(import));
    }
}

void add_imports(const DataDirs &dirs, std::uint64_t base, ImageBuilder &builder) {
    const BinaryImage &partial = builder.partial();

    if (const DataDir &dir = dirs[COFF::IMPORT_TABLE]; dir.rva != 0 && dir.size >= 20) {
        const std::uint64_t table_va = base + dir.rva;
        const std::size_t max_modules =
            std::min<std::size_t>(kMaxImportModules, file_backed_entries(partial, table_va, 20));
        for (std::size_t m = 0; m < max_modules; ++m) {
            const std::uint64_t desc = table_va + m * 20;
            auto ilt_rva = partial.read_value<std::uint32_t>(desc + 0);
            auto name_rva = partial.read_value<std::uint32_t>(desc + 12);
            auto iat_rva = partial.read_value<std::uint32_t>(desc + 16);
            if (!ilt_rva || !name_rva || !iat_rva) break;
            if (*ilt_rva == 0 && *name_rva == 0 && *iat_rva == 0) break;
            if (*name_rva == 0 || *iat_rva == 0) continue;
            std::string module = read_pe_cstring(partial, base + *name_rva);
            if (module.empty()) continue;
            builder.add_needed(module);
            const std::uint32_t lookup_rva = *ilt_rva != 0 ? *ilt_rva : *iat_rva;
            add_pe32plus_import_thunks(partial, base, base + lookup_rva, module, base + *iat_rva,
                                       /*delay_loaded=*/false, builder);
        }
    }

    if (const DataDir &dir = dirs[COFF::DELAY_IMPORT_DESCRIPTOR]; dir.rva != 0 && dir.size >= 32) {
        const std::uint64_t table_va = base + dir.rva;
        const std::size_t max_modules =
            std::min<std::size_t>(kMaxImportModules, file_backed_entries(partial, table_va, 32));
        for (std::size_t m = 0; m < max_modules; ++m) {
            const std::uint64_t desc = table_va + m * 32;
            auto name_rva = partial.read_value<std::uint32_t>(desc + 4);
            auto iat_rva = partial.read_value<std::uint32_t>(desc + 12);
            auto int_rva = partial.read_value<std::uint32_t>(desc + 16);
            if (!name_rva || !iat_rva || !int_rva) break;
            if (*name_rva == 0 && *iat_rva == 0 && *int_rva == 0) break;
            if (*name_rva == 0 || *iat_rva == 0) continue;
            std::string module = read_pe_cstring(partial, base + *name_rva);
            if (module.empty()) continue;
            builder.add_needed(module);
            const std::uint32_t lookup_rva = *int_rva != 0 ? *int_rva : *iat_rva;
            add_pe32plus_import_thunks(partial, base, base + lookup_rva, module, base + *iat_rva,
                                       /*delay_loaded=*/true, builder);
        }
    }
}

void add_base_relocs(const DataDirs &dirs, std::uint64_t base, ImageBuilder &builder) {
    const BinaryImage &partial = builder.partial();
    const std::span<const std::uint8_t> table = directory_bytes(dirs, base, partial, COFF::BASE_RELOCATION_TABLE);
    std::size_t off = 0;
    while (off + 8 <= table.size()) {
        const std::uint32_t page_rva = le32(table, off);
        const std::uint32_t block_size = le32(table, off + 4);
        if (block_size < 8 || block_size > table.size() - off) break;
        const std::size_t end = off + block_size;
        for (std::size_t p = off + 8; p + 2 <= end; p += 2) {
            const std::uint16_t entry = le16(table, p);
            if ((entry >> 12) != COFF::IMAGE_REL_BASED_DIR64) continue;
            const std::uint64_t slot = base + page_rva + (entry & 0x0fffu);
            // The file holds the pointer as linked at the preferred base.
            if (auto value = partial.read_pointer(slot))
                builder.add_pointer(slot, *value);
            else
                builder.add_pointer_slot(slot);
        }
        off = end;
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
std::optional<std::uint64_t> chain_root(const BinaryImage &image, std::uint64_t base, std::uint32_t unwind) {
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
        if (segment.end() > base) image_size = std::max(image_size, segment.end() - base);
    const bool reliable = x64_exception_table_reliable(table, image_size);
    builder.set_exception_table_reliable(reliable);
    if (!reliable) return;

    for (std::size_t off = 0; off + kX64RuntimeFunctionSize <= table.size(); off += kX64RuntimeFunctionSize) {
        const std::uint32_t begin = le32(table, off);
        const std::uint32_t end = le32(table, off + 4);
        const std::uint32_t unwind = le32(table, off + 8);
        if (begin == 0 || end <= begin) continue;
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
    if (table.size() % kArm64RuntimeFunctionSize != 0) builder.set_exception_table_reliable(false);
    for (std::size_t off = 0; off + kArm64RuntimeFunctionSize <= table.size(); off += kArm64RuntimeFunctionSize) {
        const std::uint32_t begin = le32(table, off);
        const std::uint32_t unwind = le32(table, off + 4);
        if (begin == 0) continue;
        const std::uint32_t flag = unwind & 3;
        std::optional<std::uint64_t> length;
        if (flag == 0) {
            length = add_arm64_xdata_handler(partial, base, begin, unwind, builder);
        } else if (flag == 1) {
            length = static_cast<std::uint64_t>((unwind >> 2) & 0x7ff) * 4;
        } else {
            continue;
        }
        builder.add_seed(base + begin, SeedSource::ExceptionTable, length);
    }
}

void add_exception_table(const DataDirs &dirs, Arch arch, std::uint64_t base, ImageBuilder &builder) {
    std::span<const std::uint8_t> table = directory_bytes(dirs, base, builder.partial(), COFF::EXCEPTION_TABLE);
    if (arch == Arch::X86_64)
        add_x64_exception_table(table, base, builder);
    else
        add_arm64_exception_table(table, base, builder);
}

void add_tls_callbacks(const DataDirs &dirs, std::uint64_t base, ImageBuilder &builder) {
    const DataDir &dir = dirs[COFF::TLS_TABLE];
    if (dir.rva == 0) return;
    const BinaryImage &partial = builder.partial();
    auto callbacks = partial.read_pointer(base + dir.rva + kTlsAddressOfCallBacksOffset);
    if (!callbacks || *callbacks == 0) return;
    for (unsigned i = 0; i < kMaxTlsCallbacks; ++i) {
        auto callback = partial.read_pointer(*callbacks + i * kPointerSize);
        if (!callback || *callback == 0) break;
        builder.add_seed(*callback, SeedSource::TlsCallback);
    }
}

void add_guard_cf_table(const DataDirs &dirs, std::uint64_t base, ImageBuilder &builder) {
    const DataDir &dir = dirs[COFF::LOAD_CONFIG_TABLE];
    if (dir.rva == 0) return;
    const BinaryImage &partial = builder.partial();
    const std::uint64_t config = base + dir.rva;
    auto size = partial.read_value<std::uint32_t>(config + kLoadConfigSizeOffset);
    if (!size || *size < kLoadConfigGuardFlagsOffset + 4) return;
    auto table = partial.read_value<std::uint64_t>(config + kLoadConfigGuardTableOffset);
    auto count = partial.read_value<std::uint64_t>(config + kLoadConfigGuardCountOffset);
    auto guard_flags = partial.read_value<std::uint32_t>(config + kLoadConfigGuardFlagsOffset);
    if (!table || !count || !guard_flags || *table == 0 || *count == 0) return;
    // IMAGE_GUARD_CF_FUNCTION_TABLE_SIZE_MASK: extra metadata bytes per entry.
    const std::uint64_t stride = 4 + ((*guard_flags >> 28) & 0xf);
    const std::uint64_t max_entries =
        std::min<std::uint64_t>({*count, kMaxGuardCfFunctions, file_backed_entries(partial, *table, stride)});
    for (std::uint64_t i = 0; i < max_entries; ++i) {
        auto rva = partial.read_value<std::uint32_t>(*table + i * stride);
        if (!rva) break;
        if (*rva != 0) builder.add_seed(base + *rva, SeedSource::ControlFlowGuard);
    }
}

// Optional COFF symbol table (present in MinGW-linked PE images, absent in MSVC).
void add_coff_symbols(std::span<const std::uint8_t> file, std::uint32_t symtab_off, std::uint32_t num_symbols,
                      std::span<const std::uint8_t> strtab, std::span<const PeSection> sections, std::uint64_t base,
                      ImageBuilder &builder) {
    if (symtab_off == 0 || num_symbols == 0 || symtab_off > file.size()) return;
    const std::size_t valid_syms =
        std::min<std::size_t>({num_symbols, kMaxCoffSymbols, (file.size() - symtab_off) / kCoffSymbolSize});
    for (std::size_t i = 0; i < valid_syms; ++i) {
        const std::size_t off = symtab_off + i * kCoffSymbolSize;
        const std::uint32_t value = le32(file, off + 8);
        const std::int16_t sec_num = static_cast<std::int16_t>(le16(file, off + 12));
        const std::uint16_t type = le16(file, off + 14);
        const std::uint8_t storage_class = file[off + 16];
        const std::uint8_t num_aux = file[off + 17];
        // Advance past auxiliary symbol records at the end of this iteration.
        const std::size_t aux_skip = num_aux;

        if (sec_num >= 1 && static_cast<std::size_t>(sec_num) <= sections.size() &&
            (storage_class == COFF::IMAGE_SYM_CLASS_EXTERNAL || storage_class == COFF::IMAGE_SYM_CLASS_STATIC)) {
            const bool is_func = (type >> 4) == COFF::IMAGE_SYM_DTYPE_FUNCTION;
            // Skip section-definition records (STATIC, non-function, with aux).
            if (is_func || storage_class != COFF::IMAGE_SYM_CLASS_STATIC || num_aux == 0 || value != 0) {
                std::string name;
                if (le32(file, off) == 0) {
                    name = read_strtab_cstring(strtab, le32(file, off + 4));
                } else {
                    const void *nul = std::memchr(file.data() + off, '\0', 8);
                    const std::size_t len = nul != nullptr ? static_cast<const std::uint8_t *>(nul) - (file.data() + off) : 8;
                    name.assign(reinterpret_cast<const char *>(file.data() + off), len);
                }
                if (!name.empty()) {
                    const PeSection &sec = sections[static_cast<std::size_t>(sec_num - 1)];
                    Symbol symbol;
                    symbol.name = std::move(name);
                    symbol.address = base + sec.virtual_address + value;
                    symbol.kind = is_func ? SymbolKind::Function : SymbolKind::Unknown;
                    if (is_func) builder.add_seed(symbol.address, SeedSource::Symbol);
                    builder.add_symbol(std::move(symbol));
                }
            }
        }
        if (aux_skip >= valid_syms - i) break;
        i += aux_skip;
    }
}

// Maps the PE headers and every section the way the Windows loader does.
void map_headers_and_sections(std::span<const PeSection> sections, std::uint32_t size_of_headers,
                              std::uint32_t file_alignment, std::span<const std::uint8_t> file, std::uint64_t base,
                              ImageBuilder &builder) {
    // The headers mapping must not overlap the sections (the Windows loader
    // lets a section overwrite it), so end it at the lowest section RVA.
    std::uint64_t headers_size = size_of_headers;
    for (const PeSection &section : sections)
        if (section.virtual_size != 0 || section.raw_size != 0)
            headers_size = std::min<std::uint64_t>(headers_size, section.virtual_address);
    builder.add_segment({"HEADERS", base, headers_size, Perm::Read, file_range(file, 0, headers_size)});

    const bool align_raw = file_alignment >= kMinStandardFileAlignment && llvm::isPowerOf2_32(file_alignment);
    for (const PeSection &section : sections) {
        const std::uint64_t size = section.virtual_size ? section.virtual_size : section.raw_size;
        const Perm perms = section_perms(section.characteristics);
        const std::uint64_t address = base + section.virtual_address;
        std::uint64_t raw_offset = section.raw_offset;
        std::uint64_t raw_size = section.raw_size;
        if (align_raw) {
            // Like the Windows image loader (outside low-alignment mode): the
            // raw offset rounds down to 512 bytes and the raw size up to
            // FileAlignment. Packers rely on this.
            raw_offset &= ~std::uint64_t{kMinStandardFileAlignment - 1};
            raw_size = llvm::alignTo(raw_size, file_alignment);
        }
        builder.add_segment({section.name, address, size, perms,
                             file_range(file, raw_offset, std::min<std::uint64_t>(raw_size, size))});
        builder.add_section({section.name, address, size, perms});
    }
}

} // namespace

Result<BinaryImage> load_pe(const LoadInput &in) {
    const std::span<const std::uint8_t> file = in.file;
    if (file.size() < 0x40 || file[0] != 'M' || file[1] != 'Z')
        return make_error(ErrorCode::DecodeFailed, std::format("{}: truncated DOS header", in.name));

    const std::uint32_t pe_off = le32(file, 0x3c);
    if (pe_off > file.size() || file.size() - pe_off < 4 + kCoffHeaderSize ||
        std::memcmp(file.data() + pe_off, "PE\0\0", 4) != 0)
        return make_error(ErrorCode::DecodeFailed, std::format("{}: invalid PE signature", in.name));

    const std::size_t coff_off = pe_off + 4;
    const std::uint16_t machine = le16(file, coff_off + 0);
    const std::uint16_t num_sections = le16(file, coff_off + 2);
    const std::uint32_t symtab_off = le32(file, coff_off + 8);
    const std::uint32_t num_symbols = le32(file, coff_off + 12);
    const std::uint16_t opt_size = le16(file, coff_off + 16);

    Arch arch;
    switch (machine) {
    case COFF::IMAGE_FILE_MACHINE_AMD64: arch = Arch::X86_64; break;
    case COFF::IMAGE_FILE_MACHINE_ARM64:
    case COFF::IMAGE_FILE_MACHINE_ARM64EC:
    case COFF::IMAGE_FILE_MACHINE_ARM64X: arch = Arch::AArch64; break;
    default:
        return make_error(ErrorCode::Unsupported,
                          std::format("{}: unsupported PE machine 0x{:04x}", in.name, machine));
    }
    if (auto checked = check_arch(arch, in.options); !checked) return std::unexpected(checked.error());

    const std::size_t opt_off = coff_off + kCoffHeaderSize;
    if (opt_size < kPe32PlusMinOptHeaderSize || opt_off > file.size() || opt_size > file.size() - opt_off)
        return make_error(ErrorCode::Unsupported,
                          std::format("{}: not a PE32+ image (object files and PE32 are unsupported)", in.name));
    if (le16(file, opt_off) != kPe32PlusMagic)
        return make_error(ErrorCode::Unsupported,
                          std::format("{}: not a PE32+ image (object files and PE32 are unsupported)", in.name));

    const std::uint32_t entry_rva = le32(file, opt_off + 16);
    const std::uint64_t base = le64(file, opt_off + 24);
    const std::uint32_t file_alignment = le32(file, opt_off + 36);
    const std::uint32_t size_of_headers = le32(file, opt_off + 60);
    const std::uint32_t num_rva_and_sizes = le32(file, opt_off + 108);

    DataDirs dirs{};
    const std::size_t max_dirs =
        std::min<std::size_t>({dirs.size(), num_rva_and_sizes, (opt_size - kPe32PlusMinOptHeaderSize) / 8});
    for (std::size_t i = 0; i < max_dirs; ++i) {
        const std::size_t dir_off = opt_off + kPe32PlusMinOptHeaderSize + i * 8;
        dirs[i] = {le32(file, dir_off), le32(file, dir_off + 4)};
    }

    const std::size_t sec_off = opt_off + opt_size;
    if (sec_off > file.size() || static_cast<std::size_t>(num_sections) > (file.size() - sec_off) / kSectionHeaderSize)
        return make_error(ErrorCode::DecodeFailed, std::format("{}: truncated PE section headers", in.name));

    // Optional COFF string table (follows the COFF symbol table when present).
    std::span<const std::uint8_t> strtab;
    if (symtab_off != 0 && num_symbols != 0 && symtab_off <= file.size() &&
        num_symbols <= (file.size() - symtab_off) / kCoffSymbolSize) {
        const std::size_t strtab_off = symtab_off + static_cast<std::size_t>(num_symbols) * kCoffSymbolSize;
        if (strtab_off + 4 <= file.size()) {
            const std::uint32_t strtab_size = le32(file, strtab_off);
            strtab = file.subspan(strtab_off, std::min<std::size_t>(strtab_size, file.size() - strtab_off));
        }
    }

    std::vector<PeSection> sections;
    sections.reserve(num_sections);
    for (std::uint16_t i = 0; i < num_sections; ++i) {
        const std::size_t off = sec_off + static_cast<std::size_t>(i) * kSectionHeaderSize;
        PeSection sec;
        sec.name = decode_section_name(file.subspan(off, 8), strtab);
        sec.virtual_size = le32(file, off + 8);
        sec.virtual_address = le32(file, off + 12);
        sec.raw_size = le32(file, off + 16);
        sec.raw_offset = le32(file, off + 20);
        sec.characteristics = le32(file, off + 36);
        sections.push_back(std::move(sec));
    }

    ImageBuilder builder(Format::PE, arch, in.name);
    builder.keep_alive(in.storage);
    builder.set_image_base(base);

    map_headers_and_sections(sections, size_of_headers, file_alignment, file, base, builder);

    if (entry_rva != 0) {
        builder.set_entry(base + entry_rva);
        builder.add_seed(base + entry_rva, SeedSource::Entry);
    }

    add_exports(dirs, base, builder);
    add_imports(dirs, base, builder);
    add_base_relocs(dirs, base, builder);
    add_exception_table(dirs, arch, base, builder);
    add_tls_callbacks(dirs, base, builder);
    add_guard_cf_table(dirs, base, builder);
    add_coff_symbols(file, symtab_off, num_symbols, strtab, sections, base, builder);
    if (arch == Arch::X86_64) add_import_thunks(base, builder);

    return std::move(builder).build();
}

} // namespace taroo::image::detail
