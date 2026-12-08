// The loader front end: reads the file, lets LLVM identify the container
// (picking a slice of a universal Mach-O), and dispatches to the PE, ELF or
// Mach-O loader. Also holds the helpers the format loaders share: symbol
// tables, .eh_frame seeds, import stubs and architecture mapping.

#include "loader_internal.hpp"

#include <llvm/BinaryFormat/Dwarf.h>
#include <llvm/BinaryFormat/ELF.h>
#include <llvm/BinaryFormat/MachO.h>
#include <llvm/Object/Binary.h>
#include <llvm/Object/ELFObjectFile.h>
#include <llvm/Object/MachO.h>
#include <llvm/Object/MachOUniversal.h>
#include <llvm/Object/ObjectFile.h>
#include <llvm/Support/MemoryBuffer.h>

#include <cstring>
#include <limits>
#include <unordered_map>

namespace taroo::image {
namespace detail {

Result<void> check_arch(Arch actual, const LoadOptions &options) {
    if (options.arch && *options.arch != actual)
        return make_error(ErrorCode::InvalidArgument,
                          std::format("file is {}, but {} was requested", to_string(actual),
                                      to_string(*options.arch)));
    return {};
}

namespace {

bool elf_section_in_file(const llvm::object::ELF64LE::Shdr *shdr, std::size_t file_size) {
    if (shdr == nullptr || shdr->sh_type == llvm::ELF::SHT_NOBITS) return false;
    return shdr->sh_offset <= file_size && shdr->sh_size <= file_size - shdr->sh_offset;
}

bool symbol_table_in_bounds(const llvm::object::ObjectFile &obj, std::span<const std::uint8_t> file) {
    const std::size_t file_size = file.size();
    if (auto *elf = llvm::dyn_cast<llvm::object::ELF64LEObjectFile>(&obj)) {
        auto sections = elf->getELFFile().sections();
        if (!ok(sections)) return false;
        for (const auto &shdr : *sections) {
            if (shdr.sh_type != llvm::ELF::SHT_SYMTAB) continue;
            constexpr std::size_t kSymSize = sizeof(llvm::object::ELF64LE::Sym);
            if (!elf_section_in_file(&shdr, file_size) || shdr.sh_entsize != kSymSize ||
                (shdr.sh_size % kSymSize) != 0)
                return false;
            if (shdr.sh_link >= sections->size()) return false;
            const auto &str = (*sections)[shdr.sh_link];
            if (!elf_section_in_file(&str, file_size) || str.sh_size == 0 ||
                file[static_cast<std::size_t>(str.sh_offset + str.sh_size - 1)] != 0)
                return false;
        }
        return true;
    }
    if (auto *macho = llvm::dyn_cast<llvm::object::MachOObjectFile>(&obj)) {
        const auto symtab = macho->getSymtabLoadCommand();
        if (symtab.nsyms == 0) return true;
        if (symtab.symoff > file_size || symtab.nsyms > (file_size - symtab.symoff) / sizeof(llvm::MachO::nlist_64))
            return false;
        if (symtab.stroff > file_size || symtab.strsize > file_size - symtab.stroff) return false;
        return true;
    }
    return true;
}

} // namespace

void add_object_symbols(const llvm::object::ObjectFile &obj, std::span<const std::uint8_t> file,
                        ImageBuilder &builder) {
    if (!symbol_table_in_bounds(obj, file)) return;
    using llvm::object::SymbolRef;
    constexpr std::size_t kMaxSymbols = 1u << 20;
    std::size_t count = 0;
    for (const SymbolRef &sym : obj.symbols()) {
        if (++count > kMaxSymbols) break;
        auto flags = sym.getFlags();
        if (!ok(flags) || (*flags & SymbolRef::SF_Undefined)) continue;
        auto name = sym.getName();
        auto address = sym.getAddress();
        auto type = sym.getType();
        if (!ok(name) || !ok(address) || !ok(type) || name->empty()) continue;
        // SF_FormatSpecific marks symbols that do not name program entities:
        // the ELF null symbol, STT_FILE / STT_SECTION, AArch64 '$x' / '$d'
        // mapping symbols, Mach-O stabs.
        if (*flags & SymbolRef::SF_FormatSpecific) continue;

        Symbol symbol;
        symbol.name = name->str();
        symbol.address = *address;
        switch (*type) {
        case SymbolRef::ST_Function: symbol.kind = SymbolKind::Function; break;
        case SymbolRef::ST_Data: symbol.kind = SymbolKind::Data; break;
        case SymbolRef::ST_File:
        case SymbolRef::ST_Debug: continue;
        default: break;
        }
        if (llvm::isa<llvm::object::ELFObjectFileBase>(obj))
            symbol.size = llvm::object::ELFSymbolRef(sym).getSize();
        if (symbol.kind == SymbolKind::Function)
            builder.add_seed(symbol.address, SeedSource::Symbol,
                             symbol.size ? std::optional(symbol.size) : std::nullopt);
        builder.add_symbol(std::move(symbol));
    }
}

namespace {

// Self-contained, bounds-checked DWARF .eh_frame / __eh_frame cursor.
// Replaces llvm::DWARFContext::getEHFrame(), whose DWARFDebugFrame::parse()
// crashes on crafted CIE/FDE records (upstream LLVM 21 segfault).
struct EhCursor {
    std::span<const std::uint8_t> bytes;
    std::size_t pos = 0;

    std::size_t remaining() const noexcept { return bytes.size() - pos; }

    template <class T>
    std::optional<T> read() noexcept {
        if (remaining() < sizeof(T)) return std::nullopt;
        T value{};
        std::memcpy(&value, bytes.data() + pos, sizeof(T));
        pos += sizeof(T);
        return value;
    }

    std::optional<std::uint64_t> uleb128() noexcept {
        std::uint64_t result = 0;
        unsigned shift = 0;
        for (unsigned i = 0; i < 10 && pos < bytes.size(); ++i) {
            const std::uint8_t byte = bytes[pos++];
            result |= static_cast<std::uint64_t>(byte & 0x7fu) << shift;
            if ((byte & 0x80u) == 0) return result;
            shift += 7;
        }
        return std::nullopt;
    }

    std::optional<std::int64_t> sleb128() noexcept {
        std::uint64_t result = 0;
        unsigned shift = 0;
        for (unsigned i = 0; i < 10 && pos < bytes.size(); ++i) {
            const std::uint8_t byte = bytes[pos++];
            result |= static_cast<std::uint64_t>(byte & 0x7fu) << shift;
            shift += 7;
            if ((byte & 0x80u) == 0) {
                if (shift < 64 && (byte & 0x40u) != 0) result |= (~std::uint64_t{0} << shift);
                return static_cast<std::int64_t>(result);
            }
        }
        return std::nullopt;
    }

    std::optional<std::string_view> cstring() noexcept {
        const std::size_t start = pos;
        while (pos < bytes.size() && bytes[pos] != 0) ++pos;
        if (pos >= bytes.size()) return std::nullopt;
        const std::string_view text(reinterpret_cast<const char *>(bytes.data() + start), pos - start);
        ++pos; // consume NUL
        return text;
    }

    std::optional<std::uint64_t> encoded_pointer(std::uint8_t encoding, std::uint64_t section_vaddr,
                                                 bool apply_base = true) noexcept {
        using namespace llvm::dwarf;
        if (encoding == DW_EH_PE_omit) return std::nullopt;
        const std::uint64_t field_addr = section_vaddr + pos;
        std::uint64_t raw = 0;
        switch (encoding & 0x0fu) {
        case DW_EH_PE_absptr:
        case DW_EH_PE_udata8: {
            auto v = read<std::uint64_t>();
            if (!v) return std::nullopt;
            raw = *v;
            break;
        }
        case DW_EH_PE_sdata8: {
            auto v = read<std::int64_t>();
            if (!v) return std::nullopt;
            raw = static_cast<std::uint64_t>(*v);
            break;
        }
        case DW_EH_PE_udata2: {
            auto v = read<std::uint16_t>();
            if (!v) return std::nullopt;
            raw = *v;
            break;
        }
        case DW_EH_PE_sdata2: {
            auto v = read<std::int16_t>();
            if (!v) return std::nullopt;
            raw = static_cast<std::uint64_t>(static_cast<std::int64_t>(*v));
            break;
        }
        case DW_EH_PE_udata4: {
            auto v = read<std::uint32_t>();
            if (!v) return std::nullopt;
            raw = *v;
            break;
        }
        case DW_EH_PE_sdata4: {
            auto v = read<std::int32_t>();
            if (!v) return std::nullopt;
            raw = static_cast<std::uint64_t>(static_cast<std::int64_t>(*v));
            break;
        }
        case DW_EH_PE_uleb128: {
            auto v = uleb128();
            if (!v) return std::nullopt;
            raw = *v;
            break;
        }
        case DW_EH_PE_sleb128: {
            auto v = sleb128();
            if (!v) return std::nullopt;
            raw = static_cast<std::uint64_t>(*v);
            break;
        }
        default: return std::nullopt;
        }
        if (!apply_base) return raw;
        switch (encoding & 0x70u) {
        case DW_EH_PE_absptr: return raw;
        case DW_EH_PE_pcrel: return raw == 0 ? 0 : field_addr + raw;
        case DW_EH_PE_datarel: return raw == 0 ? 0 : section_vaddr + raw;
        default: return std::nullopt;
        }
    }
};

struct CieRecord {
    bool has_z = false;
    std::uint8_t fde_encoding = llvm::dwarf::DW_EH_PE_absptr;
    std::uint8_t lsda_encoding = llvm::dwarf::DW_EH_PE_omit;
    std::uint64_t personality = 0;
};

void parse_eh_frame_section(std::span<const std::uint8_t> bytes, std::uint64_t section_vaddr,
                            ImageBuilder &builder) {
    std::unordered_map<std::size_t, CieRecord> cies;
    std::size_t pos = 0;
    constexpr std::size_t kMaxRecords = 1u << 20;
    for (std::size_t count = 0; count < kMaxRecords && pos + 4 <= bytes.size(); ++count) {
        const std::size_t record_start = pos;
        std::uint32_t len32 = 0;
        std::memcpy(&len32, bytes.data() + pos, 4);
        pos += 4;
        if (len32 == 0) break; // zero-length terminator
        std::uint64_t length = len32;
        if (len32 == 0xffffffffu) {
            if (pos + 8 > bytes.size()) break;
            std::memcpy(&length, bytes.data() + pos, 8);
            pos += 8;
        }
        if (length < 4 || length > bytes.size() - pos) break;
        const std::size_t record_end = pos + static_cast<std::size_t>(length);
        const std::size_t cie_id_offset = pos;
        std::uint32_t cie_id = 0;
        std::memcpy(&cie_id, bytes.data() + pos, 4);
        pos += 4;

        EhCursor cur{bytes.first(record_end), pos};
        if (cie_id == 0) {
            // CIE record.
            auto version = cur.read<std::uint8_t>();
            auto aug = cur.cstring();
            if (version && aug && (*version == 1 || *version == 3 || *version == 4)) {
                bool ok_cie = true;
                if (*version == 4) ok_cie = cur.read<std::uint8_t>() && cur.read<std::uint8_t>();
                if (ok_cie) ok_cie = cur.uleb128().has_value() && cur.sleb128().has_value();
                if (ok_cie)
                    ok_cie = (*version == 1) ? cur.read<std::uint8_t>().has_value() : cur.uleb128().has_value();
                CieRecord cie;
                if (ok_cie && aug->starts_with('z')) {
                    cie.has_z = true;
                    auto aug_len = cur.uleb128();
                    if (aug_len && *aug_len <= cur.remaining()) {
                        EhCursor aug_cur{bytes.first(cur.pos + static_cast<std::size_t>(*aug_len)), cur.pos};
                        for (char ch : aug->substr(1)) {
                            if (ch == 'R') {
                                if (auto enc = aug_cur.read<std::uint8_t>()) cie.fde_encoding = *enc;
                                else break;
                            } else if (ch == 'L') {
                                if (auto enc = aug_cur.read<std::uint8_t>()) cie.lsda_encoding = *enc;
                                else break;
                            } else if (ch == 'P') {
                                auto enc = aug_cur.read<std::uint8_t>();
                                if (!enc) break;
                                if (auto ptr = aug_cur.encoded_pointer(*enc, section_vaddr))
                                    cie.personality = *ptr;
                                else
                                    break;
                            } else if (ch == 'S' || ch == 'B' || ch == 'G') {
                                continue;
                            } else {
                                break;
                            }
                        }
                    }
                }
                if (ok_cie) cies.emplace(record_start, cie);
            }
        } else if (cie_id <= cie_id_offset) {
            // FDE record: cie_id is the positive distance back to its CIE.
            auto it = cies.find(cie_id_offset - cie_id);
            if (it != cies.end()) {
                const CieRecord &cie = it->second;
                auto init_loc = cur.encoded_pointer(cie.fde_encoding, section_vaddr, /*apply_base=*/true);
                auto range = cur.encoded_pointer(cie.fde_encoding & 0x0fu, section_vaddr, /*apply_base=*/false);
                if (init_loc && range && *init_loc != 0) {
                    builder.add_seed(*init_loc, SeedSource::UnwindTable, *range);
                    if (cie.has_z && cie.lsda_encoding != llvm::dwarf::DW_EH_PE_omit) {
                        auto aug_len = cur.uleb128();
                        if (aug_len && *aug_len > 0 && *aug_len <= cur.remaining()) {
                            EhCursor aug_cur{bytes.first(cur.pos + static_cast<std::size_t>(*aug_len)), cur.pos};
                            if (auto lsda = aug_cur.encoded_pointer(cie.lsda_encoding, section_vaddr);
                                lsda && *lsda != 0 && *range <= std::numeric_limits<std::uint64_t>::max() - *init_loc) {
                                builder.add_unwind_handler({.begin = *init_loc,
                                                            .end = *init_loc + *range,
                                                            .routine = cie.personality,
                                                            .data = *lsda});
                            }
                        }
                    }
                }
            }
        }
        pos = record_end;
    }
}

} // namespace

void add_unwind_seeds(const llvm::object::ObjectFile &obj, std::span<const std::uint8_t> file,
                      ImageBuilder &builder) {
    const auto *elf = llvm::dyn_cast<llvm::object::ELF64LEObjectFile>(&obj);
    for (const llvm::object::SectionRef &sec : obj.sections()) {
        if (elf != nullptr) {
            const auto *shdr = elf->getSection(sec.getRawDataRefImpl());
            if (!elf_section_in_file(shdr, file.size())) continue;
        }
        auto name = sec.getName();
        if (!ok(name) || (*name != ".eh_frame" && *name != "__eh_frame")) continue;
        auto contents = sec.getContents();
        if (!ok(contents) || contents->empty() || contents->size() > file.size()) continue;
        std::span<const std::uint8_t> bytes(reinterpret_cast<const std::uint8_t *>(contents->data()),
                                            contents->size());
        parse_eh_frame_section(bytes, sec.getAddress(), builder);
        break;
    }
}

std::optional<Arch> arch_from_triple(llvm::Triple::ArchType arch) {
    switch (arch) {
    case llvm::Triple::x86_64: return Arch::X86_64;
    case llvm::Triple::aarch64: return Arch::AArch64;
    default: return std::nullopt;
    }
}

bool attach_stub(std::vector<Import> &imports, const ImportsByName &by_name, const std::string &name,
                 std::uint64_t stub) {
    auto [first, last] = by_name.equal_range(name);
    for (auto it = first; it != last; ++it) {
        Import &import = imports[it->second];
        if (!import.stub) {
            import.stub = stub;
            return true;
        }
    }
    return false;
}

} // namespace detail

namespace {

Result<BinaryImage> load_object(const llvm::object::ObjectFile &obj, const detail::LoadInput &in) {
    if (auto *elf = llvm::dyn_cast<llvm::object::ELF64LEObjectFile>(&obj))
        return detail::load_elf(*elf, in);
    if (auto *macho = llvm::dyn_cast<llvm::object::MachOObjectFile>(&obj))
        return detail::load_macho(*macho, in);
    return make_error(ErrorCode::Unsupported,
                      std::format("{}: unsupported object format '{}'", in.name,
                                  obj.getFileFormatName().str()));
}

Result<BinaryImage> load_buffer(std::shared_ptr<const void> storage,
                                std::span<const std::uint8_t> bytes, std::string name,
                                const LoadOptions &options) {
    detail::LoadInput in{bytes, std::move(storage), name, options};
    // Parse PE/MZ images directly without llvm::object::COFFObjectFile: LLVM
    // 21's COFFObjectFile::initDynamicRelocPtr() can read out of bounds during
    // createBinary() on crafted load-config directories.
    if (bytes.size() >= 2 && bytes[0] == 'M' && bytes[1] == 'Z') return detail::load_pe(in);

    llvm::MemoryBufferRef ref(
        llvm::StringRef(reinterpret_cast<const char *>(bytes.data()), bytes.size()), name);
    auto binary = llvm::object::createBinary(ref);
    if (!binary)
        return make_error(ErrorCode::DecodeFailed,
                          std::format("{}: {}", name, detail::message(binary.takeError())));

    if (auto *fat = llvm::dyn_cast<llvm::object::MachOUniversalBinary>(binary->get())) {
        std::string seen;
        for (const auto &slice : fat->objects()) {
            auto object = slice.getAsObjectFile();
            if (!detail::ok(object)) continue;
            std::optional<Arch> mapped = detail::arch_from_triple((*object)->getArch());
            seen += std::string(seen.empty() ? "" : ", ") + slice.getArchFlagName();
            if (!mapped || (options.arch && *options.arch != *mapped)) continue;
            return detail::load_macho(**object, in);
        }
        return make_error(ErrorCode::Unsupported,
                          std::format("{}: no usable slice in universal binary ({})", name, seen));
    }

    if (auto *obj = llvm::dyn_cast<llvm::object::ObjectFile>(binary->get()))
        return load_object(*obj, in);
    return make_error(ErrorCode::Unsupported, std::format("{}: not an object file", name));
}

} // namespace

Result<BinaryImage> load_file(const std::filesystem::path &path, const LoadOptions &options) {
    std::u8string utf8 = path.u8string();
    std::string file(reinterpret_cast<const char *>(utf8.data()), utf8.size());
    auto buffer = llvm::MemoryBuffer::getFile(file, /*IsText=*/false,
                                              /*RequiresNullTerminator=*/false);
    if (!buffer)
        return make_error(ErrorCode::Io, std::format("{}: {}", file, buffer.getError().message()));
    std::shared_ptr<llvm::MemoryBuffer> owned = std::move(*buffer);
    std::span<const std::uint8_t> bytes(
        reinterpret_cast<const std::uint8_t *>(owned->getBufferStart()), owned->getBufferSize());
    return load_buffer(owned, bytes, path.filename().string(), options);
}

Result<BinaryImage> load_memory(std::vector<std::uint8_t> bytes, std::string name,
                                const LoadOptions &options) {
    auto owned = std::make_shared<const std::vector<std::uint8_t>>(std::move(bytes));
    std::span<const std::uint8_t> view(*owned);
    return load_buffer(owned, view, std::move(name), options);
}

BinaryImage load_raw(std::vector<std::uint8_t> bytes, Arch arch, std::uint64_t base,
                     std::optional<std::uint64_t> entry) {
    auto owned = std::make_shared<const std::vector<std::uint8_t>>(std::move(bytes));
    ImageBuilder builder(Format::Raw, arch, "raw");
    builder.set_image_base(base);
    builder.add_segment({"RAW", base, owned->size(), Perm::Read | Perm::Write | Perm::Execute,
                         std::span<const std::uint8_t>(*owned)});
    if (entry) {
        builder.set_entry(*entry);
        builder.add_seed(*entry, SeedSource::Entry);
    }
    builder.keep_alive(std::move(owned));
    return std::move(builder).build();
}

} // namespace taroo::image
