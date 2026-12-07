// The loader front end: reads the file, lets LLVM identify the container
// (picking a slice of a universal Mach-O), and dispatches to the PE, ELF or
// Mach-O loader. Also holds the helpers the format loaders share: symbol
// tables, .eh_frame seeds, import stubs and architecture mapping.

#include "loader_internal.hpp"

#include <llvm/DebugInfo/DWARF/DWARFContext.h>
#include <llvm/DebugInfo/DWARF/DWARFDebugFrame.h>
#include <llvm/Object/Binary.h>
#include <llvm/Object/COFF.h>
#include <llvm/Object/MachOUniversal.h>
#include <llvm/Object/ObjectFile.h>
#include <llvm/Support/MemoryBuffer.h>

namespace taroo::image {
namespace detail {

Result<void> check_arch(Arch actual, const LoadOptions &options) {
    if (options.arch && *options.arch != actual)
        return make_error(ErrorCode::InvalidArgument,
                          std::format("file is {}, but {} was requested", to_string(actual),
                                      to_string(*options.arch)));
    return {};
}

void add_object_symbols(const llvm::object::ObjectFile &obj, ImageBuilder &builder) {
    using llvm::object::SymbolRef;
    for (const SymbolRef &sym : obj.symbols()) {
        auto flags = sym.getFlags();
        if (!ok(flags) || (*flags & SymbolRef::SF_Undefined)) continue;
        auto name = sym.getName();
        auto address = sym.getAddress();
        auto type = sym.getType();
        if (!ok(name) || !ok(address) || !ok(type) || name->empty()) continue;
        // SF_FormatSpecific marks symbols that do not name program entities:
        // the ELF null symbol, STT_FILE / STT_SECTION, AArch64 '$x' / '$d'
        // mapping symbols, Mach-O stabs. On COFF it marks every symbol with
        // a section-definition aux record, which includes each static
        // function GNU as emits (storage class STATIC, function type), so
        // keep functions there; COFF section records are ST_Debug, below.
        if ((*flags & SymbolRef::SF_FormatSpecific) &&
            !(llvm::isa<llvm::object::COFFObjectFile>(obj) && *type == SymbolRef::ST_Function))
            continue;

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

void add_unwind_seeds(const llvm::object::ObjectFile &obj, ImageBuilder &builder) {
    auto context = llvm::DWARFContext::create(
        obj, llvm::DWARFContext::ProcessDebugRelocations::Ignore, nullptr, "",
        [](llvm::Error error) { llvm::consumeError(std::move(error)); },
        [](llvm::Error error) { llvm::consumeError(std::move(error)); });
    auto frame = context->getEHFrame();
    if (!ok(frame) || *frame == nullptr) return;
    for (const llvm::dwarf::FrameEntry &entry : (*frame)->entries()) {
        const auto *fde = llvm::dyn_cast<llvm::dwarf::FDE>(&entry);
        if (fde == nullptr || fde->getInitialLocation() == 0) continue;
        builder.add_seed(fde->getInitialLocation(), SeedSource::UnwindTable,
                         fde->getAddressRange());
        if (std::optional<std::uint64_t> lsda = fde->getLSDAAddress(); lsda && *lsda != 0) {
            std::uint64_t personality = 0;
            if (const llvm::dwarf::CIE *cie = fde->getLinkedCIE())
                personality = cie->getPersonalityAddress().value_or(0);
            builder.add_unwind_handler({.begin = fde->getInitialLocation(),
                                        .end = fde->getInitialLocation() + fde->getAddressRange(),
                                        .routine = personality,
                                        .data = *lsda});
        }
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
    if (auto *coff = llvm::dyn_cast<llvm::object::COFFObjectFile>(&obj))
        return detail::load_coff(*coff, in);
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
    llvm::MemoryBufferRef ref(
        llvm::StringRef(reinterpret_cast<const char *>(bytes.data()), bytes.size()), name);
    auto binary = llvm::object::createBinary(ref);
    if (!binary)
        return make_error(ErrorCode::DecodeFailed,
                          std::format("{}: {}", name, detail::message(binary.takeError())));

    detail::LoadInput in{bytes, std::move(storage), name, options};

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
