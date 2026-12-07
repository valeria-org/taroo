// Mach-O (64-bit) loader: segments, sections, symbols, the exports trie,
// LC_FUNCTION_STARTS, and imports recovered from the indirect symbol table
// (symbol stubs and lazy / non-lazy pointer sections).

#include "loader_internal.hpp"

#include <llvm/BinaryFormat/MachO.h>

#include <unordered_map>

namespace taroo::image::detail {
namespace {

using namespace llvm::object;
namespace MachO = llvm::MachO;

Perm vm_perms(std::uint32_t prot) {
    Perm perms = Perm::None;
    if (prot & MachO::VM_PROT_READ) perms = perms | Perm::Read;
    if (prot & MachO::VM_PROT_WRITE) perms = perms | Perm::Write;
    if (prot & MachO::VM_PROT_EXECUTE) perms = perms | Perm::Execute;
    return perms;
}

std::string fixed_name(const char (&name)[16]) { return std::string(name, strnlen(name, 16)); }

struct IndirectSection {
    std::uint64_t address, size;
    std::uint32_t first_index; // reserved1
    std::uint32_t entry_size;  // reserved2 for stubs, 8 for pointers
    bool stubs;
};

} // namespace

Result<BinaryImage> load_macho(const MachOObjectFile &obj, const LoadInput &in) {
    if (!obj.is64Bit())
        return make_error(ErrorCode::Unsupported,
                          std::format("{}: 32-bit Mach-O is unsupported", in.name));
    Arch arch;
    switch (obj.getArch()) {
    case llvm::Triple::x86_64: arch = Arch::X86_64; break;
    case llvm::Triple::aarch64: arch = Arch::AArch64; break;
    default:
        return make_error(ErrorCode::Unsupported,
                          std::format("{}: unsupported Mach-O CPU type", in.name));
    }
    if (auto checked = check_arch(arch, in.options); !checked) return std::unexpected(checked.error());

    // For a universal slice, file offsets are relative to the slice.
    llvm::StringRef slice = obj.getData();
    std::span<const std::uint8_t> file(reinterpret_cast<const std::uint8_t *>(slice.data()),
                                       slice.size());

    ImageBuilder builder(Format::MachO, arch, in.name);
    builder.keep_alive(in.storage);

    std::uint64_t base = 0;
    std::optional<std::uint64_t> entry_offset;
    std::vector<IndirectSection> indirect;

    for (const auto &command : obj.load_commands()) {
        switch (command.C.cmd) {
        case MachO::LC_SEGMENT_64: {
            MachO::segment_command_64 segment = obj.getSegment64LoadCommand(command);
            std::string name = fixed_name(segment.segname);
            if (name == "__TEXT") base = segment.vmaddr;
            if (segment.initprot == 0) break; // __PAGEZERO
            Perm perms = vm_perms(segment.initprot);
            builder.add_segment({name, segment.vmaddr, segment.vmsize, perms,
                                 file_range(file, segment.fileoff, segment.filesize)});
            for (unsigned i = 0; i < segment.nsects; ++i) {
                MachO::section_64 section = obj.getSection64(command, i);
                builder.add_section({name + "," + fixed_name(section.sectname), section.addr,
                                     section.size, perms});
                std::uint32_t type = section.flags & MachO::SECTION_TYPE;
                if (type == MachO::S_SYMBOL_STUBS && section.reserved2 != 0)
                    indirect.push_back({section.addr, section.size, section.reserved1,
                                        section.reserved2, true});
                else if (type == MachO::S_LAZY_SYMBOL_POINTERS ||
                         type == MachO::S_NON_LAZY_SYMBOL_POINTERS)
                    indirect.push_back({section.addr, section.size, section.reserved1, 8, false});
            }
            break;
        }
        case MachO::LC_MAIN: entry_offset = obj.getEntryPointCommand(command).entryoff; break;
        case MachO::LC_LOAD_DYLIB:
        case MachO::LC_LOAD_WEAK_DYLIB:
        case MachO::LC_REEXPORT_DYLIB:
        case MachO::LC_LAZY_LOAD_DYLIB:
        case MachO::LC_LOAD_UPWARD_DYLIB: {
            MachO::dylib_command dylib = obj.getDylibIDLoadCommand(command);
            if (dylib.dylib.name < command.C.cmdsize)
                builder.add_needed(std::string(
                    command.Ptr + dylib.dylib.name,
                    strnlen(command.Ptr + dylib.dylib.name, command.C.cmdsize - dylib.dylib.name)));
            break;
        }
        default: break;
        }
    }
    builder.set_image_base(base);
    if (entry_offset) {
        builder.set_entry(base + *entry_offset);
        builder.add_seed(base + *entry_offset, SeedSource::Entry);
    }

    add_object_symbols(obj, builder);

    llvm::Error error = llvm::Error::success();
    for (const ExportEntry &entry : obj.exports(error)) {
        Export exp;
        exp.name = entry.name().str();
        if (entry.flags() & MachO::EXPORT_SYMBOL_FLAGS_REEXPORT) {
            exp.forwarder = entry.otherName().str();
        } else {
            // Absolute exports hold the address itself; every other kind is
            // an offset from the mach header (the __TEXT base).
            std::uint64_t kind = entry.flags() & MachO::EXPORT_SYMBOL_FLAGS_KIND_MASK;
            exp.address = kind == MachO::EXPORT_SYMBOL_FLAGS_KIND_ABSOLUTE ? entry.address() : base + entry.address();
            if (kind == MachO::EXPORT_SYMBOL_FLAGS_KIND_REGULAR)
                builder.add_seed(exp.address, SeedSource::Export);
        }
        builder.add_export(std::move(exp));
    }
    ok(std::move(error));

    for (std::uint64_t start : obj.getFunctionStarts())
        builder.add_seed(base + start, SeedSource::FunctionStarts);

    // Pointer slots: classic dyld rebase opcodes and chained-fixup rebases.
    // (The iterators are non-const in LLVM but do not modify the object.)
    auto &mutable_obj = const_cast<MachOObjectFile &>(obj);
    llvm::Error rebase_error = llvm::Error::success();
    const BinaryImage &mapped = builder.partial();
    for (const MachORebaseEntry &entry : mutable_obj.rebaseTable(rebase_error)) {
        // Classic rebases leave the unslid pointer in the file.
        if (auto value = mapped.read_pointer(entry.address()))
            builder.add_pointer(entry.address(), *value);
        else
            builder.add_pointer_slot(entry.address());
    }
    ok(std::move(rebase_error));
    llvm::Error fixup_error = llvm::Error::success();
    for (const MachOChainedFixupEntry &entry : mutable_obj.fixupTable(fixup_error))
        if (entry.isRebase()) builder.add_pointer_slot(entry.address());
    ok(std::move(fixup_error));

    // Imports: each stub / pointer slot names its target through the
    // indirect symbol table.
    const BinaryImage &partial = builder.partial();
    std::vector<std::string> needed(partial.needed_libraries().begin(),
                                    partial.needed_libraries().end());
    MachO::dysymtab_command dysymtab = obj.getDysymtabLoadCommand();
    std::vector<Import> imports;
    std::unordered_multimap<std::string, std::size_t> by_name;
    auto resolve = [&](std::uint32_t indirect_index) -> std::optional<Import> {
        if (indirect_index >= dysymtab.nindirectsyms) return std::nullopt;
        std::uint32_t symbol_index = obj.getIndirectSymbolTableEntry(dysymtab, indirect_index);
        if (symbol_index & (MachO::INDIRECT_SYMBOL_LOCAL | MachO::INDIRECT_SYMBOL_ABS))
            return std::nullopt;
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
    };

    // Entries in `section` that have an indirect symbol table index. Bounding
    // by nindirectsyms (in 64-bit arithmetic) keeps a malformed size, stride
    // or reserved1 from looping for ages or wrapping the uint32 index.
    auto entry_count = [&](const IndirectSection &section) -> std::uint64_t {
        if (section.first_index >= dysymtab.nindirectsyms) return 0;
        // A trailing partial entry still counts, as it always has.
        std::uint64_t entries = section.size / section.entry_size + (section.size % section.entry_size != 0);
        return std::min<std::uint64_t>(entries, dysymtab.nindirectsyms - section.first_index);
    };

    for (const IndirectSection &section : indirect) {
        if (section.stubs) continue;
        for (std::uint64_t i = 0, count = entry_count(section); i < count; ++i) {
            auto import = resolve(static_cast<std::uint32_t>(section.first_index + i));
            if (!import) continue;
            import->slot = section.address + i * 8;
            by_name.emplace(import->name, imports.size());
            imports.push_back(std::move(*import));
        }
    }
    for (const IndirectSection &section : indirect) {
        if (!section.stubs) continue;
        for (std::uint64_t i = 0, count = entry_count(section); i < count; ++i) {
            auto import = resolve(static_cast<std::uint32_t>(section.first_index + i));
            if (!import) continue;
            std::uint64_t stub = section.address + i * section.entry_size;
            bool assigned = false;
            auto [first, last] = by_name.equal_range(import->name);
            for (auto it = first; it != last && !assigned; ++it) {
                if (!imports[it->second].stub) {
                    imports[it->second].stub = stub;
                    assigned = true;
                }
            }
            if (!assigned) {
                import->stub = stub;
                imports.push_back(std::move(*import));
            }
        }
    }
    for (Import &import : imports) builder.add_import(std::move(import));

    if (in.options.unwind_seeds) add_unwind_seeds(obj, builder);

    return std::move(builder).build();
}

} // namespace taroo::image::detail
