#pragma once

// Shared plumbing for the format loaders (coff.cpp, elf.cpp, macho.cpp) and
// the dispatcher in loader.cpp. Unlike the public headers, this one exposes
// LLVM's object-file types.

#include "taroo/image/loader.hpp"

#include <llvm/Object/ELFObjectFile.h>
#include <llvm/Object/MachO.h>
#include <llvm/Support/Error.h>

#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace taroo::image::detail {

// What a format loader receives besides the parsed object: its file bytes,
// an owner that keeps those bytes alive for the lifetime of the image, the
// display name and the caller's options.
struct LoadInput {
    std::span<const std::uint8_t> file;
    std::shared_ptr<const void> storage;
    std::string name;
    const LoadOptions &options;
};

Result<BinaryImage> load_pe(const LoadInput &in);
Result<BinaryImage> load_elf(const llvm::object::ELF64LEObjectFile &obj, const LoadInput &in);
Result<BinaryImage> load_macho(const llvm::object::MachOObjectFile &obj, const LoadInput &in);

// Symbol-table symbols (defined, named, not format-specific) plus function
// seeds for the functions among them. `file` is used to pre-validate untrusted
// table headers against the buffer size before iterating LLVM's object view.
void add_object_symbols(const llvm::object::ObjectFile &obj, std::span<const std::uint8_t> file,
                        ImageBuilder &builder);

// Function seeds and LSDA unwind handlers from .eh_frame / __eh_frame FDEs.
void add_unwind_seeds(const llvm::object::ObjectFile &obj, std::span<const std::uint8_t> file,
                      ImageBuilder &builder);

// The taroo architecture for an LLVM triple architecture, if supported.
std::optional<Arch> arch_from_triple(llvm::Triple::ArchType arch);

// Imports indexed by name: name -> index into the vector of imports.
using ImportsByName = std::unordered_multimap<std::string, std::size_t>;

// Gives `stub` to the first import named `name` that has no stub yet.
// Returns false (changing nothing) when there is none. ELF and Mach-O stubs
// name only a symbol, so they are matched to slot imports by name.
bool attach_stub(std::vector<Import> &imports, const ImportsByName &by_name, const std::string &name,
                 std::uint64_t stub);

// Loaders are deliberately lenient: a table that does not parse is skipped
// rather than failing the whole load. ok() implements that policy. It
// returns whether `error` / `value` is a success and DISCARDS any error
// (LLVM requires every Error to be consumed), so `if (!ok(x)) continue;`
// reads as "skip this item if it is malformed".
inline bool ok(llvm::Error error) {
    if (!error) return true;
    llvm::consumeError(std::move(error));
    return false;
}

template <class T>
bool ok(llvm::Expected<T> &value) {
    if (value) return true;
    llvm::consumeError(value.takeError());
    return false;
}

// The text of an llvm::Error, consuming it.
inline std::string message(llvm::Error error) { return llvm::toString(std::move(error)); }

// Bytes [offset, offset + size) of `file`, clamped to the end of the file
// (empty when `offset` is past it).
inline std::span<const std::uint8_t> file_range(std::span<const std::uint8_t> file,
                                                std::uint64_t offset, std::uint64_t size) {
    if (offset >= file.size()) return {};
    size = std::min<std::uint64_t>(size, file.size() - offset);
    return file.subspan(static_cast<std::size_t>(offset), static_cast<std::size_t>(size));
}

// An InvalidArgument error when `options.arch` is set and differs from `actual`.
Result<void> check_arch(Arch actual, const LoadOptions &options);

} // namespace taroo::image::detail
