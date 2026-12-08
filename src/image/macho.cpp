// Mach-O (64-bit) loader. Walks the load commands to map segments and find
// the entry point and dependent dylibs, then collects symbols, the exports
// trie, LC_FUNCTION_STARTS, rebase / chained-fixup pointer slots, and imports
// recovered from the indirect symbol table (symbol stubs and lazy /
// non-lazy pointer sections).

#include "loader_internal.hpp"

#include <llvm/BinaryFormat/MachO.h>

namespace taroo::image::detail {
namespace {

using namespace llvm::object;
namespace MachO = llvm::MachO;

// Size of a Mach-O 64 pointer: an entry of a lazy / non-lazy pointer section.
constexpr std::uint32_t kPointerSize = 8;
// Bounds on loops driven by untrusted load-command tables.
constexpr std::size_t kMaxExportNodes = 1u << 17;
constexpr std::size_t kMaxTrieDepth = 128;
constexpr std::size_t kMaxExportNameLength = 4096;
constexpr std::size_t kMaxFunctionStarts = 1u << 20;
constexpr std::size_t kMaxRebases = 1u << 18;

Perm vm_perms(std::uint32_t prot) {
    Perm perms = Perm::None;
    if (prot & MachO::VM_PROT_READ) perms = perms | Perm::Read;
    if (prot & MachO::VM_PROT_WRITE) perms = perms | Perm::Write;
    if (prot & MachO::VM_PROT_EXECUTE) perms = perms | Perm::Execute;
    return perms;
}

// Segment and section names are fixed 16-byte fields, NUL-padded but not
// necessarily NUL-terminated.
std::string fixed_name(const char (&name)[16]) { return std::string(name, strnlen(name, 16)); }

// A section whose entries name their targets through the indirect symbol
// table: entry i belongs to indirect symbol `first_index + i`.
struct IndirectSection {
    std::uint64_t address, size;
    std::uint32_t first_index; // reserved1
    std::uint32_t entry_size;  // reserved2 for stubs, kPointerSize for pointers
    bool stubs;
};

// What the load-command walk finds besides the segments it maps.
struct LoadCommands {
    std::uint64_t base = 0; // __TEXT vmaddr: exports, entry and function starts are relative to it
    std::optional<std::uint64_t> entry_offset;
    std::vector<IndirectSection> indirect;
    std::vector<std::string> needed; // dylibs in load order; library ordinal N is needed[N - 1]
    std::span<const std::uint8_t> export_trie;
    std::span<const std::uint8_t> function_starts;
    bool rebase_in_bounds = false;
    bool chained_fixups_in_bounds = false;
};

// Maps each LC_SEGMENT_64 (except __PAGEZERO) and records its sections,
// noting the indirect-symbol sections, the entry point and the dylibs.
LoadCommands walk_load_commands(const MachOObjectFile &obj, std::span<const std::uint8_t> file,
                                ImageBuilder &builder) {
    LoadCommands info;
    const auto *file_begin = reinterpret_cast<const char *>(file.data());
    const auto *file_end = file_begin + file.size();
    for (const auto &command : obj.load_commands()) {
        if (command.Ptr < file_begin || command.Ptr >= file_end ||
            command.C.cmdsize > static_cast<std::size_t>(file_end - command.Ptr))
            break;
        switch (command.C.cmd) {
        case MachO::LC_SEGMENT_64: {
            if (command.C.cmdsize < sizeof(MachO::segment_command_64)) break;
            MachO::segment_command_64 segment = obj.getSegment64LoadCommand(command);
            std::string name = fixed_name(segment.segname);
            if (name == "__TEXT") info.base = segment.vmaddr;
            if (segment.initprot == 0) break; // __PAGEZERO
            Perm perms = vm_perms(segment.initprot);
            builder.add_segment({name, segment.vmaddr, segment.vmsize, perms,
                                 file_range(file, segment.fileoff, segment.filesize)});
            const std::size_t max_sects =
                (command.C.cmdsize - sizeof(MachO::segment_command_64)) / sizeof(MachO::section_64);
            const std::size_t nsects = std::min<std::size_t>(segment.nsects, max_sects);
            for (std::size_t i = 0; i < nsects; ++i) {
                MachO::section_64 section = obj.getSection64(command, static_cast<unsigned>(i));
                builder.add_section({name + "," + fixed_name(section.sectname), section.addr,
                                     section.size, perms});
                std::uint32_t type = section.flags & MachO::SECTION_TYPE;
                if (type == MachO::S_SYMBOL_STUBS && section.reserved2 != 0)
                    info.indirect.push_back({section.addr, section.size, section.reserved1,
                                             section.reserved2, true});
                else if (type == MachO::S_LAZY_SYMBOL_POINTERS ||
                         type == MachO::S_NON_LAZY_SYMBOL_POINTERS)
                    info.indirect.push_back({section.addr, section.size, section.reserved1, kPointerSize, false});
            }
            break;
        }
        case MachO::LC_MAIN:
            if (command.C.cmdsize >= sizeof(MachO::entry_point_command))
                info.entry_offset = obj.getEntryPointCommand(command).entryoff;
            break;
        case MachO::LC_LOAD_DYLIB:
        case MachO::LC_LOAD_WEAK_DYLIB:
        case MachO::LC_REEXPORT_DYLIB:
        case MachO::LC_LAZY_LOAD_DYLIB:
        case MachO::LC_LOAD_UPWARD_DYLIB: {
            if (command.C.cmdsize < sizeof(MachO::dylib_command)) break;
            MachO::dylib_command dylib = obj.getDylibIDLoadCommand(command);
            if (dylib.dylib.name < command.C.cmdsize)
                info.needed.emplace_back(
                    command.Ptr + dylib.dylib.name,
                    strnlen(command.Ptr + dylib.dylib.name, command.C.cmdsize - dylib.dylib.name));
            break;
        }
        case MachO::LC_DYLD_INFO:
        case MachO::LC_DYLD_INFO_ONLY:
            if (command.C.cmdsize >= sizeof(MachO::dyld_info_command)) {
                MachO::dyld_info_command dyld = obj.getDyldInfoLoadCommand(command);
                if (dyld.export_size != 0 && dyld.export_off <= file.size())
                    info.export_trie = file_range(file, dyld.export_off, dyld.export_size);
                if (dyld.rebase_size != 0 && dyld.rebase_off <= file.size() &&
                    dyld.rebase_size <= file.size() - dyld.rebase_off)
                    info.rebase_in_bounds = true;
            }
            break;
        case MachO::LC_DYLD_EXPORTS_TRIE:
            if (command.C.cmdsize >= sizeof(MachO::linkedit_data_command)) {
                MachO::linkedit_data_command data = obj.getLinkeditDataLoadCommand(command);
                if (data.datasize != 0 && data.dataoff <= file.size())
                    info.export_trie = file_range(file, data.dataoff, data.datasize);
            }
            break;
        case MachO::LC_FUNCTION_STARTS:
            if (command.C.cmdsize >= sizeof(MachO::linkedit_data_command)) {
                MachO::linkedit_data_command data = obj.getLinkeditDataLoadCommand(command);
                if (data.datasize != 0 && data.dataoff <= file.size())
                    info.function_starts = file_range(file, data.dataoff, data.datasize);
            }
            break;
        case MachO::LC_DYLD_CHAINED_FIXUPS:
            if (command.C.cmdsize >= sizeof(MachO::linkedit_data_command)) {
                MachO::linkedit_data_command data = obj.getLinkeditDataLoadCommand(command);
                if (data.datasize != 0 && data.dataoff <= file.size() &&
                    data.datasize <= file.size() - data.dataoff)
                    info.chained_fixups_in_bounds = true;
            }
            break;
        default: break;
        }
    }
    return info;
}

std::optional<std::uint64_t> read_uleb128(std::span<const std::uint8_t> bytes, std::size_t &pos) {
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

std::optional<std::string_view> read_trie_cstring(std::span<const std::uint8_t> bytes, std::size_t &pos) {
    const std::size_t start = pos;
    while (pos < bytes.size() && bytes[pos] != 0) ++pos;
    if (pos >= bytes.size()) return std::nullopt;
    std::string_view text(reinterpret_cast<const char *>(bytes.data() + start), pos - start);
    ++pos;
    return text;
}

// Walks the Mach-O exports trie directly over bounded file bytes: LLVM's
// ExportEntry::readULEB128() can read past the buffer on malformed trie
// offsets or truncated ULEB128 encodings.
void add_exports(std::span<const std::uint8_t> trie, std::uint64_t base, ImageBuilder &builder) {
    if (trie.empty()) return;
    struct Frame {
        std::size_t offset = 0;
        std::size_t depth = 0;
        std::string prefix;
    };
    std::vector<bool> seen(trie.size(), false);
    seen[0] = true;
    std::vector<Frame> stack;
    stack.push_back({0, 0, {}});
    std::size_t visited = 0;
    while (!stack.empty() && visited < kMaxExportNodes) {
        Frame frame = std::move(stack.back());
        stack.pop_back();
        if (frame.offset >= trie.size() || frame.depth > kMaxTrieDepth) continue;
        ++visited;

        std::size_t pos = frame.offset;
        auto terminal_size = read_uleb128(trie, pos);
        if (!terminal_size || *terminal_size > trie.size() - pos) continue;
        const std::size_t after_terminal = pos + static_cast<std::size_t>(*terminal_size);

        if (*terminal_size != 0) {
            const std::span<const std::uint8_t> term = trie.first(after_terminal);
            auto flags = read_uleb128(term, pos);
            if (flags) {
                Export exp;
                exp.name = frame.prefix;
                if (*flags & MachO::EXPORT_SYMBOL_FLAGS_REEXPORT) {
                    if (read_uleb128(term, pos)) { // dylib ordinal
                        if (auto other = read_trie_cstring(term, pos)) exp.forwarder = std::string(*other);
                        builder.add_export(std::move(exp));
                    }
                } else if (auto addr = read_uleb128(term, pos)) {
                    // Absolute exports hold the address itself; every other kind is
                    // an offset from the mach header (the __TEXT base).
                    const std::uint64_t kind = *flags & MachO::EXPORT_SYMBOL_FLAGS_KIND_MASK;
                    exp.address = kind == MachO::EXPORT_SYMBOL_FLAGS_KIND_ABSOLUTE ? *addr : base + *addr;
                    if (kind == MachO::EXPORT_SYMBOL_FLAGS_KIND_REGULAR)
                        builder.add_seed(exp.address, SeedSource::Export);
                    builder.add_export(std::move(exp));
                }
            }
        }

        pos = after_terminal;
        if (pos >= trie.size()) continue;
        const std::uint8_t child_count = trie[pos++];
        std::vector<Frame> children;
        children.reserve(child_count);
        for (std::uint8_t i = 0; i < child_count; ++i) {
            auto edge = read_trie_cstring(trie, pos);
            auto child_off = read_uleb128(trie, pos);
            if (!edge || !child_off || *child_off >= trie.size()) break;
            if (seen[static_cast<std::size_t>(*child_off)]) continue;
            if (frame.prefix.size() + edge->size() > kMaxExportNameLength) continue;
            seen[static_cast<std::size_t>(*child_off)] = true;
            children.push_back({static_cast<std::size_t>(*child_off), frame.depth + 1,
                                frame.prefix + std::string(*edge)});
        }
        for (auto it = children.rbegin(); it != children.rend(); ++it) stack.push_back(std::move(*it));
    }
}

// LC_FUNCTION_STARTS: ULEB128 delta-encoded offsets from __TEXT.
void add_function_starts(std::span<const std::uint8_t> data, std::uint64_t base, ImageBuilder &builder) {
    std::size_t pos = 0;
    std::uint64_t offset = 0;
    for (std::size_t count = 0; count < kMaxFunctionStarts && pos < data.size(); ++count) {
        auto delta = read_uleb128(data, pos);
        if (!delta || *delta == 0) break;
        offset += *delta;
        builder.add_seed(base + offset, SeedSource::FunctionStarts);
    }
}

// Pointer slots: classic dyld rebase opcodes and chained-fixup rebases.
void add_rebases(const MachOObjectFile &obj, const LoadCommands &commands, ImageBuilder &builder) {
    // The iterators are non-const in LLVM but do not modify the object.
    auto &mutable_obj = const_cast<MachOObjectFile &>(obj);
    const BinaryImage &partial = builder.partial();
    if (commands.rebase_in_bounds) {
        llvm::Error rebase_error = llvm::Error::success();
        std::size_t count = 0;
        for (const MachORebaseEntry &entry : mutable_obj.rebaseTable(rebase_error)) {
            if (++count > kMaxRebases) break;
            // Classic rebases leave the unslid pointer in the file.
            if (auto value = partial.read_pointer(entry.address()))
                builder.add_pointer(entry.address(), *value);
            else
                builder.add_pointer_slot(entry.address());
        }
        ok(std::move(rebase_error));
    }
    // Chained-fixup slots hold an encoded fixup, not a pointer, so only the
    // slot is recorded.
    if (commands.chained_fixups_in_bounds) {
        llvm::Error fixup_error = llvm::Error::success();
        std::size_t count = 0;
        for (const MachOChainedFixupEntry &entry : mutable_obj.fixupTable(fixup_error)) {
            if (++count > kMaxRebases) break;
            if (entry.isRebase()) builder.add_pointer_slot(entry.address());
        }
        ok(std::move(fixup_error));
    }
}

// The import named by indirect symbol `indirect_index` (name, and module from
// the symbol's library ordinal); nullopt for local / absolute entries and
// anything malformed.
std::optional<Import> resolve_indirect(const MachOObjectFile &obj, const MachO::dysymtab_command &dysymtab,
                                       std::uint32_t valid_indirect, std::uint32_t valid_syms,
                                       std::span<const std::string> needed, std::uint32_t indirect_index) {
    if (indirect_index >= valid_indirect) return std::nullopt;
    std::uint32_t symbol_index = obj.getIndirectSymbolTableEntry(dysymtab, indirect_index);
    if (symbol_index & (MachO::INDIRECT_SYMBOL_LOCAL | MachO::INDIRECT_SYMBOL_ABS)) return std::nullopt;
    // MachOObjectFile::getSymbolByIndex calls report_fatal_error when out of range.
    if (symbol_index >= valid_syms) return std::nullopt;
    symbol_iterator symbol = obj.getSymbolByIndex(symbol_index);
    if (symbol == obj.symbol_end()) return std::nullopt;
    auto name = symbol->getName();
    if (!ok(name)) return std::nullopt;
    Import import;
    import.name = name->str();
    MachO::nlist_64 nlist = obj.getSymbol64TableEntry(symbol->getRawDataRefImpl());
    unsigned ordinal = MachO::GET_LIBRARY_ORDINAL(nlist.n_desc);
    if (ordinal >= 1 && ordinal <= needed.size()) import.module = needed[ordinal - 1];
    return import;
}

// Entries in `section` that have an indirect symbol table index. Bounding by
// `valid_indirect` (in 64-bit arithmetic) keeps a malformed size, stride or
// reserved1 from looping for ages or wrapping the uint32 index.
std::uint64_t indirect_entry_count(const IndirectSection &section, std::uint32_t valid_indirect) {
    if (section.first_index >= valid_indirect) return 0;
    // A trailing partial entry still counts, as it always has.
    std::uint64_t entries = section.size / section.entry_size + (section.size % section.entry_size != 0);
    return std::min<std::uint64_t>(entries, valid_indirect - section.first_index);
}

// Imports: every pointer slot becomes an import; then every stub is attached
// to the first stub-less import of the same name, or becomes an import of its
// own when there is none.
void add_indirect_imports(const MachOObjectFile &obj, std::span<const std::uint8_t> file,
                          std::span<const IndirectSection> indirect, std::span<const std::string> needed,
                          ImageBuilder &builder) {
    MachO::dysymtab_command dysymtab = obj.getDysymtabLoadCommand();
    MachO::symtab_command symtab = obj.getSymtabLoadCommand();
    const std::uint32_t valid_indirect =
        dysymtab.indirectsymoff <= file.size()
            ? static_cast<std::uint32_t>(
                  std::min<std::uint64_t>(dysymtab.nindirectsyms, (file.size() - dysymtab.indirectsymoff) / 4))
            : 0u;
    const std::uint32_t valid_syms =
        symtab.symoff <= file.size()
            ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                  symtab.nsyms, (file.size() - symtab.symoff) / sizeof(MachO::nlist_64)))
            : 0u;
    if (valid_indirect == 0 || valid_syms == 0) return;
    std::vector<Import> imports;
    ImportsByName by_name;

    for (const IndirectSection &section : indirect) {
        if (section.stubs) continue;
        for (std::uint64_t i = 0, count = indirect_entry_count(section, valid_indirect); i < count; ++i) {
            auto import = resolve_indirect(obj, dysymtab, valid_indirect, valid_syms, needed,
                                           static_cast<std::uint32_t>(section.first_index + i));
            if (!import) continue;
            import->slot = section.address + i * kPointerSize;
            by_name.emplace(import->name, imports.size());
            imports.push_back(std::move(*import));
        }
    }
    for (const IndirectSection &section : indirect) {
        if (!section.stubs) continue;
        for (std::uint64_t i = 0, count = indirect_entry_count(section, valid_indirect); i < count; ++i) {
            auto import = resolve_indirect(obj, dysymtab, valid_indirect, valid_syms, needed,
                                           static_cast<std::uint32_t>(section.first_index + i));
            if (!import) continue;
            std::uint64_t stub = section.address + i * section.entry_size;
            if (!attach_stub(imports, by_name, import->name, stub)) {
                import->stub = stub;
                imports.push_back(std::move(*import));
            }
        }
    }
    for (Import &import : imports) builder.add_import(std::move(import));
}

} // namespace

Result<BinaryImage> load_macho(const MachOObjectFile &obj, const LoadInput &in) {
    if (!obj.is64Bit())
        return make_error(ErrorCode::Unsupported,
                          std::format("{}: 32-bit Mach-O is unsupported", in.name));
    std::optional<Arch> arch = arch_from_triple(obj.getArch());
    if (!arch)
        return make_error(ErrorCode::Unsupported,
                          std::format("{}: unsupported Mach-O CPU type", in.name));
    if (auto checked = check_arch(*arch, in.options); !checked) return std::unexpected(checked.error());

    // For a universal slice, file offsets are relative to the slice.
    llvm::StringRef slice = obj.getData();
    std::span<const std::uint8_t> file(reinterpret_cast<const std::uint8_t *>(slice.data()),
                                       slice.size());

    ImageBuilder builder(Format::MachO, *arch, in.name);
    builder.keep_alive(in.storage);

    LoadCommands commands = walk_load_commands(obj, file, builder);
    for (const std::string &library : commands.needed) builder.add_needed(library);
    builder.set_image_base(commands.base);
    if (commands.entry_offset) {
        builder.set_entry(commands.base + *commands.entry_offset);
        builder.add_seed(commands.base + *commands.entry_offset, SeedSource::Entry);
    }

    add_object_symbols(obj, file, builder);
    add_exports(commands.export_trie, commands.base, builder);
    add_function_starts(commands.function_starts, commands.base, builder);
    add_rebases(obj, commands, builder);
    add_indirect_imports(obj, file, commands.indirect, commands.needed, builder);

    if (in.options.unwind_seeds) add_unwind_seeds(obj, file, builder);

    return std::move(builder).build();
}

} // namespace taroo::image::detail
