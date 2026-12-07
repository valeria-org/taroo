#include "taroo/image/image.hpp"

#include <algorithm>
#include <array>
#include <ranges>

namespace taroo::image {

std::string_view to_string(Format format) noexcept {
    switch (format) {
    case Format::Raw: return "raw";
    case Format::PE: return "pe";
    case Format::ELF: return "elf";
    case Format::MachO: return "macho";
    }
    return "unknown";
}

std::string perm_string(Perm perms) {
    std::string out = "---";
    if (has(perms, Perm::Read)) out[0] = 'r';
    if (has(perms, Perm::Write)) out[1] = 'w';
    if (has(perms, Perm::Execute)) out[2] = 'x';
    return out;
}

std::string seed_sources_string(std::uint32_t sources) {
    static constexpr std::array<std::pair<SeedSource, std::string_view>, 10> names{{
        {SeedSource::Entry, "entry"},
        {SeedSource::Export, "export"},
        {SeedSource::Symbol, "symbol"},
        {SeedSource::ExceptionTable, "pdata"},
        {SeedSource::UnwindTable, "eh_frame"},
        {SeedSource::TlsCallback, "tls"},
        {SeedSource::InitArray, "init"},
        {SeedSource::FunctionStarts, "fstarts"},
        {SeedSource::ControlFlowGuard, "cfg"},
        {SeedSource::User, "user"},
    }};
    std::string out;
    for (auto [bit, name] : names) {
        if ((sources & static_cast<std::uint32_t>(bit)) == 0) continue;
        if (!out.empty()) out += '|';
        out += name;
    }
    return out;
}

// ─── BinaryImage ────────────────────────────────────────────────────────────

const FunctionChunk *BinaryImage::chunk_at(std::uint64_t address) const noexcept {
    auto it = std::ranges::upper_bound(chunks_, address, {}, &FunctionChunk::begin);
    if (it == chunks_.begin()) return nullptr;
    --it;
    return address < it->end ? &*it : nullptr;
}

const Segment *BinaryImage::segment_at(std::uint64_t address) const noexcept {
    auto it = std::ranges::upper_bound(segments_, address, {}, &Segment::address);
    if (it == segments_.begin()) return nullptr;
    --it;
    return it->contains(address) ? &*it : nullptr;
}

const Section *BinaryImage::section_at(std::uint64_t address) const noexcept {
    for (const Section &section : sections_)
        if (address >= section.address && address - section.address < section.size)
            return &section;
    return nullptr;
}

bool BinaryImage::is_executable(std::uint64_t address) const noexcept {
    const Segment *segment = segment_at(address);
    return segment != nullptr && has(segment->perms, Perm::Execute);
}

bool BinaryImage::read(std::uint64_t address, std::span<std::uint8_t> out) const noexcept {
    while (!out.empty()) {
        const Segment *segment = segment_at(address);
        if (segment == nullptr) return false;
        std::uint64_t offset = address - segment->address;
        std::size_t chunk =
            static_cast<std::size_t>(std::min<std::uint64_t>(out.size(), segment->size - offset));
        std::size_t from_file = 0;
        if (offset < segment->data.size())
            from_file = static_cast<std::size_t>(
                std::min<std::uint64_t>(chunk, segment->data.size() - offset));
        if (from_file != 0) std::memcpy(out.data(), segment->data.data() + offset, from_file);
        std::fill(out.begin() + from_file, out.begin() + chunk, std::uint8_t{0});
        out = out.subspan(chunk);
        address += chunk;
    }
    return true;
}

std::span<const std::uint8_t> BinaryImage::bytes_at(std::uint64_t address) const noexcept {
    const Segment *segment = segment_at(address);
    if (segment == nullptr) return {};
    std::uint64_t offset = address - segment->address;
    if (offset >= segment->data.size()) return {};
    return segment->data.subspan(static_cast<std::size_t>(offset));
}

const Symbol *BinaryImage::symbol_at(std::uint64_t address) const noexcept {
    auto it = std::ranges::lower_bound(symbols_, address, {}, &Symbol::address);
    // Prefer a function symbol among aliases at the same address.
    const Symbol *best = nullptr;
    for (; it != symbols_.end() && it->address == address; ++it)
        if (best == nullptr || (best->kind != SymbolKind::Function &&
                                it->kind == SymbolKind::Function))
            best = &*it;
    return best;
}

namespace {

const Import *find_import(const std::vector<Import> &imports,
                          const std::vector<std::uint32_t> &index, std::uint64_t key,
                          auto project) {
    auto it = std::ranges::lower_bound(index, key, {},
                                       [&](std::uint32_t i) { return project(imports[i]); });
    if (it == index.end() || project(imports[*it]) != key) return nullptr;
    return &imports[*it];
}

} // namespace

const Import *BinaryImage::import_at_slot(std::uint64_t slot) const noexcept {
    return find_import(imports_, imports_by_slot_, slot,
                       [](const Import &i) { return i.slot; });
}

const Import *BinaryImage::import_at_stub(std::uint64_t stub) const noexcept {
    return find_import(imports_, imports_by_stub_, stub,
                       [](const Import &i) { return i.stub.value_or(0); });
}

const Export *BinaryImage::export_named(std::string_view name) const noexcept {
    for (const Export &exp : exports_)
        if (exp.name == name) return &exp;
    return nullptr;
}

std::optional<std::string> BinaryImage::name_for(std::uint64_t address) const {
    if (const Symbol *symbol = symbol_at(address)) return symbol->name;
    for (const Export &exp : exports_)
        if (exp.address == address && !exp.name.empty()) return exp.name;
    if (const Import *import = import_at_stub(address)) {
        if (!import->name.empty()) return import->name;
        if (import->ordinal) return import->module + "#" + std::to_string(*import->ordinal);
    }
    return std::nullopt;
}

// ─── ImageBuilder ───────────────────────────────────────────────────────────

ImageBuilder::ImageBuilder(Format format, Arch arch, std::string name) {
    image_.format_ = format;
    image_.arch_ = arch;
    image_.name_ = std::move(name);
}

void ImageBuilder::keep_alive(std::shared_ptr<const void> storage) {
    if (!image_.storage_) {
        image_.storage_ = std::move(storage);
        return;
    }
    // Chain multiple owners.
    auto pair = std::make_shared<std::pair<std::shared_ptr<const void>, std::shared_ptr<const void>>>(
        std::move(image_.storage_), std::move(storage));
    image_.storage_ = std::move(pair);
}

void ImageBuilder::add_segment(Segment segment) {
    if (segment.size == 0) return;
    // Keep end() from wrapping past 2^64 (malformed headers): the top byte of
    // the address space is never mapped.
    if (segment.size > ~std::uint64_t{0} - segment.address) segment.size = ~std::uint64_t{0} - segment.address;
    if (segment.size == 0) return;
    if (segment.data.size() > segment.size) segment.data = segment.data.first(segment.size);
    image_.segments_.push_back(std::move(segment));
    dirty_ = true;
}

void ImageBuilder::add_seed(std::uint64_t address, SeedSource source,
                            std::optional<std::uint64_t> size) {
    image_.seeds_.push_back({address, size, static_cast<std::uint32_t>(source)});
}

const BinaryImage &ImageBuilder::partial() {
    if (dirty_) {
        std::ranges::stable_sort(image_.segments_, {}, &Segment::address);
        dirty_ = false;
    }
    return image_;
}

void ImageBuilder::index() {
    BinaryImage &img = image_;
    // Stable, so segments at the same address keep their insertion order.
    std::ranges::stable_sort(img.segments_, {}, &Segment::address);

    // Overlaps only come from malformed files. The earlier segment wins: a
    // later one loses the overlapping front part, or all of it when it lies
    // entirely inside the earlier one.
    std::vector<Segment> segments;
    for (Segment &segment : img.segments_) {
        if (!segments.empty() && segment.address < segments.back().end()) {
            const std::uint64_t previous_end = segments.back().end();
            if (segment.end() <= previous_end) continue;
            const std::uint64_t cut = previous_end - segment.address;
            segment.data = cut < segment.data.size() ? segment.data.subspan(static_cast<std::size_t>(cut))
                                                     : std::span<const std::uint8_t>{};
            segment.address = previous_end;
            segment.size -= cut;
        }
        segments.push_back(std::move(segment));
    }
    img.segments_ = std::move(segments);

    std::ranges::sort(img.sections_, {}, &Section::address);
    std::ranges::stable_sort(img.symbols_, {}, &Symbol::address);

    // Seeds: only mapped executable addresses; merge duplicates.
    std::erase_if(img.seeds_, [&](const FunctionSeed &s) { return !img.is_executable(s.address); });
    std::ranges::sort(img.seeds_, {}, &FunctionSeed::address);
    std::ranges::sort(img.unwind_handlers_, {}, &UnwindHandler::begin);
    std::ranges::sort(img.chunks_, {}, &FunctionChunk::begin);
    std::vector<FunctionSeed> merged;
    for (const FunctionSeed &seed : img.seeds_) {
        if (!merged.empty() && merged.back().address == seed.address) {
            merged.back().sources |= seed.sources;
            if (!merged.back().size) merged.back().size = seed.size;
            continue;
        }
        merged.push_back(seed);
    }
    img.seeds_ = std::move(merged);

    std::ranges::sort(img.pointers_);
    auto [pfirst, plast] = std::ranges::unique(img.pointers_, {}, &std::pair<std::uint64_t, std::uint64_t>::first);
    img.pointers_.erase(pfirst, plast);
    std::ranges::sort(img.pointer_slots_);
    auto [first, last] = std::ranges::unique(img.pointer_slots_);
    img.pointer_slots_.erase(first, last);

    img.imports_by_slot_.clear();
    img.imports_by_stub_.clear();
    for (std::uint32_t i = 0; i < img.imports_.size(); ++i) {
        if (img.imports_[i].slot != 0) img.imports_by_slot_.push_back(i);
        if (img.imports_[i].stub) img.imports_by_stub_.push_back(i);
    }
    std::ranges::sort(img.imports_by_slot_, {},
                      [&](std::uint32_t i) { return img.imports_[i].slot; });
    std::ranges::sort(img.imports_by_stub_, {},
                      [&](std::uint32_t i) { return *img.imports_[i].stub; });
}

BinaryImage ImageBuilder::build() && {
    index();
    return std::move(image_);
}

} // namespace taroo::image
