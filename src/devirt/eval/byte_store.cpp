// ByteStore layered guest-memory / CPU-State tables, unknown-byte provenance
// interning, symbolic input materialization, block-entry rebasing, and basic
// evaluation status helpers (see taroo/devirt/eval.hpp).

#include "taroo/devirt/eval.hpp"
#include "taroo/image/image.hpp"
#include "../symbolic.hpp"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <format>
#include <mutex>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace taroo::devirt {

bool symbolic_evaluation_available() noexcept { return TAROO_HAS_BITWRIGHT != 0; }

void set_symbolic_arena_capacity(std::uint32_t nodes) noexcept {
#if TAROO_HAS_BITWRIGHT
    SymbolicArena::capacity = nodes;
#else
    (void)nodes;
#endif
}

std::string_view to_string(EvalStop stop) noexcept {
    switch (stop) {
    case EvalStop::Dispatch: return "dispatch";
    case EvalStop::Import: return "import";
    case EvalStop::Returned: return "returned";
    case EvalStop::DataBranch: return "data branch";
    case EvalStop::Fault: return "fault";
    case EvalStop::Unknown: return "unknown";
    case EvalStop::Unsupported: return "unsupported";
    case EvalStop::Budget: return "budget";
    }
    return "?";
}

struct ByteStore::SourcePool {
    std::uint32_t intern(std::string_view source) {
        std::lock_guard lock(mutex);
        if (auto found = indices.find(source); found != indices.end()) return found->second;
        if (strings.size() == UINT32_MAX) throw std::length_error("byte provenance index exhausted");
        strings.emplace_back(source);
        const auto index = static_cast<std::uint32_t>(strings.size());
        // deque appends never move the immutable string or its character data.
        indices.emplace(std::string_view(strings.back()), index);
        return index;
    }

    std::string_view lookup(std::uint32_t index) const {
        std::lock_guard lock(mutex);
        return strings[index - 1];
    }

    mutable std::mutex mutex;
    std::deque<std::string> strings;
    std::unordered_map<std::string_view, std::uint32_t> indices;
};

ByteStore::ByteStore(const image::BinaryImage *image) : image_(image) {
    if (!image_) return;
    for (const auto &import : image_->imports()) {
        if (!import.slot || !image_->is_mapped(import.slot)) continue;
        forget(import.slot, image_->pointer_bytes(),
               std::format("loader-resolved import {}!{}", import.module, import.name));
        loader_imports_.insert(import.slot);
        (void)semantic_value(import.slot, image_->pointer_bytes(), false);
    }
}

void ByteStore::invalidate_imports(std::uint64_t at, unsigned bytes) {
    if (!bytes || loader_imports_.empty()) return;
    const auto overlap = image_->pointer_bytes() - 1;
    auto it = loader_imports_.lower_bound(at >= overlap ? at - overlap : 0);
    while (it != loader_imports_.end() && (*it <= at || *it - at < bytes))
        it = loader_imports_.erase(it);
}

void ByteStore::ensure_semantic_inputs(std::uint64_t at, unsigned bytes) {
#if TAROO_HAS_BITWRIGHT
    if (!bytes || bytes > 64) return;
    if (at <= UINT64_MAX - (bytes - 1)) {
        // One page-index search, then a read-only sorted scan. Mutate only
        // after the scan has ended; materialization can invalidate iterators.
        auto next = symbolic_bytes_.lower_bound(at);
        for (unsigned i = 0; i < bytes; ++i, ++next) {
            if (next == symbolic_bytes_.end() || next->first != at + i) {
                (void)semantic_value(at, bytes, false);
                return;
            }
        }
        return;
    }
    // semantic_value retains the existing modular byte-address behavior.
    for (unsigned i = 0; i < bytes; ++i) {
        if (!symbolic_bytes_.contains(at + i)) {
            (void)semantic_value(at, bytes, false);
            return;
        }
    }
#else
    (void)at;
    (void)bytes;
#endif
}

SemanticExpression ByteStore::semantic_value(std::uint64_t at, unsigned bytes, bool specialize) {
#if TAROO_HAS_BITWRIGHT
    if (!bytes || bytes > 64) return {};
    if (!symbolic_arena_) symbolic_arena_ = std::make_shared<SymbolicArena>();
    auto &arena = *symbolic_arena_;
    bw::Expr result;
    bool unseen = true;
    for (unsigned i = 0; i < bytes; ++i) unseen &= !symbolic_bytes_.contains(at + i);
    if (unseen) {
        const auto known = read_bits(at, bytes);
        result = known.isConstant() ? arena.constant(known.getConstant()) : arena.fresh(known);
        if (!known.isConstant()) {
            arena.input_addresses[result.raw()] = at;
            if (loader_imports_.contains(at) && bytes == image_->pointer_bytes())
                arena.import_slots[result.raw()] = at;
        }
        symbolic_bytes_.assign_range(at, bytes, [&](unsigned i) {
            return SymbolicByte{result.raw(), i * 8};
        });
    } else for (unsigned i = 0; i < bytes;) {
        auto found = symbolic_bytes_.find(at + i);
        if (found == symbolic_bytes_.end()) {
            auto byte = arena.context.wrap(semantic_value(at + i, 1).id_);
            result = result ? byte.concat(result) : byte;
            ++i;
            continue;
        }
        const auto part = found->second;
        unsigned size = 1;
        while (i + size < bytes) {
            auto next = symbolic_bytes_.find(at + i + size);
            if (next == symbolic_bytes_.end() || next->second.expression != part.expression ||
                next->second.offset != part.offset + size * 8) break;
            ++size;
        }
        auto slice = arena.context.wrap(part.expression).extract(
            static_cast<std::uint16_t>(part.offset), static_cast<std::uint16_t>(size * 8));
        result = result ? slice.concat(result) : slice;
        i += size;
    }
    if (specialize) result = arena.specialize(result, symbolic_bindings_, symbolic_masks_);
    return SemanticExpression(symbolic_arena_, result.raw());
#else
    (void)at;
    (void)bytes;
    (void)specialize;
    return {};
#endif
}

std::vector<SemanticExpression> ByteStore::begin_semantic_block(bool retain_finite_domains,
                                                                unsigned finite_word_values) {
    if (!finite_word_values || finite_word_values > 256)
        throw std::invalid_argument("finite word value limit must be in 1..256");
    std::set<std::uint64_t> words;
    for (const auto &[at, source] : unknown_) words.insert(at & ~7ull);
    for (const auto &[at, source] : symbolic_bytes_) words.insert(at & ~7ull);
#if TAROO_HAS_BITWRIGHT
    std::map<std::uint64_t, std::vector<std::uint64_t>> entry_domains;
    if (retain_finite_domains) {
        for (const auto &[at, values] : joined_words_) {
            if (entry_domains.size() == 256) break;
            if (!values.empty() && values.size() <= finite_word_values && !read(at, 8))
                entry_domains.emplace(at, values);
        }
        // Writes invalidate joined_words_, but a current stored expression can
        // still have a certified finite image (including a path-selected value).
        // Enumerate the live word, never reinterpret a historical input origin
        // as a current alias. Its fresh entry input gets the same explicit guard.
        unsigned inspected = 0;
        for (auto at : words) {
            if (entry_domains.size() == 256 || inspected == 256) break;
            if (entry_domains.contains(at) || read(at, 8)) continue;
            ++inspected;
            const auto current = semantic_value(at, 8);
            const auto values = symbolic_arena_->finite(symbolic_arena_->context.wrap(current.id_), finite_word_values);
            if (values && !values->empty()) entry_domains.emplace(at, *values);
        }
    }
#else
    (void)retain_finite_domains;
#endif
    symbolic_bindings_.clear();
    symbolic_checked_predicates_.clear();
    symbolic_masks_.clear();
    symbolic_indices_.clear();
    joined_words_.clear();
    symbolic_bytes_.clear();
    symbolic_arena_.reset();
    for (auto slot : loader_imports_) (void)semantic_value(slot, image_->pointer_bytes(), false);
    for (auto at : words) (void)semantic_value(at, 8, false);
    std::vector<SemanticExpression> guards;
#if TAROO_HAS_BITWRIGHT
    for (const auto &[at, values] : entry_domains) {
        auto &arena = *symbolic_arena_;
        const auto input = arena.context.wrap(semantic_value(at, 8).id_);
        auto selected = input.constant(values.front());
        auto member = input.eq(selected);
        for (std::size_t i = 1; i < values.size(); ++i) {
            const auto value = input.constant(values[i]);
            const auto equal = input.eq(value);
            member = member | equal;
            selected = equal.select(value, selected);
        }
        // Under membership this is exactly the fresh located input. The
        // constant leaves let address enumeration retain the sparse domain;
        // the guard rejects the fallback value for every out-of-domain input.
        guards.push_back(SemanticExpression(symbolic_arena_, member.raw()));
        symbolic_bytes_.assign_range(at, 8, [&](unsigned i) {
            return SymbolicByte{selected.raw(), i * 8};
        });
    }
#endif
    return guards;
}

std::optional<std::uint64_t> ByteStore::read(std::uint64_t address, unsigned bytes) const {
    if (bytes == 0 || bytes > 8) return std::nullopt;
    // Most reads are short contiguous words. Locate each ordered table once,
    // rather than repeating two binary/tree searches for every byte.
    if (address <= UINT64_MAX - (bytes - 1)) {
        const auto last = address + bytes - 1;
        const auto unknown = unknown_.lower_bound(address);
        if (unknown != unknown_.end() && unknown->first <= last) return std::nullopt;
        auto written = written_.lower_bound(address);
        std::uint64_t value = 0;
        for (unsigned i = 0; i < bytes; ++i) {
            const auto at = address + i;
            std::uint8_t byte = 0;
            if (written != written_.end() && written->first == at) {
                byte = written->second;
                ++written;
            } else if (image_ == nullptr || !image_->read(at, {&byte, 1})) return std::nullopt;
            value |= std::uint64_t{byte} << (8 * i);
        }
        return value;
    }
    std::uint64_t value = 0;
    for (unsigned i = 0; i < bytes; ++i) {
        const std::uint64_t at = address + i;
        if (unknown_.contains(at)) return std::nullopt;
        std::uint8_t byte = 0;
        if (auto it = written_.find(at); it != written_.end()) {
            byte = it->second;
        } else if (image_ == nullptr || !image_->read(at, {&byte, 1})) {
            return std::nullopt;
        }
        value |= std::uint64_t{byte} << (8 * i);
    }
    return value;
}

void ByteStore::drop_symbolic_facts(std::uint64_t address, unsigned bytes) {
    symbolic_bytes_.erase_range(address, bytes);
    // A joined finite domain describes a whole aligned word; any write into
    // the word ends it.
    for (unsigned i = 0; i < bytes;) {
        const auto at = address + i;
        joined_words_.erase(at & ~7ull);
        i += std::min(bytes - i, 8u - static_cast<unsigned>(at & 7));
    }
}

void ByteStore::write(std::uint64_t address, unsigned bytes, std::uint64_t value) {
    invalidate_imports(address, bytes);
    written_.assign_range(address, bytes, [&](unsigned i) {
        return static_cast<std::uint8_t>(value >> (8 * i));
    });
    unknown_.erase_range(address, bytes);
    partial_.erase_range(address, bytes);
    drop_symbolic_facts(address, bytes);
}

void ByteStore::forget(std::uint64_t address, unsigned bytes, std::string_view source) {
    invalidate_imports(address, bytes);
    std::uint32_t index = 0;
    if (!source.empty()) {
        if (!sources_) sources_ = std::make_shared<SourcePool>();
        index = sources_->intern(source);
    }
    written_.erase_range(address, bytes);
    unknown_.assign_range(address, bytes, [&](unsigned) { return index; });
    partial_.erase_range(address, bytes);
    drop_symbolic_facts(address, bytes);
}

llvm::KnownBits ByteStore::read_bits(std::uint64_t address, unsigned bytes) const {
    if (bytes <= 8)
        if (auto value = read(address, bytes))
            return llvm::KnownBits::makeConstant(llvm::APInt(bytes * 8, *value));
    llvm::KnownBits result(bytes * 8);
    for (unsigned i = 0; i < bytes; ++i) {
        llvm::KnownBits byte(8);
        if (auto value = read(address + i, 1))
            byte = llvm::KnownBits::makeConstant(llvm::APInt(8, *value));
        else if (auto it = partial_.find(address + i); it != partial_.end()) {
            byte.Zero = llvm::APInt(8, it->second.first);
            byte.One = llvm::APInt(8, it->second.second);
        }
        result.insertBits(byte, i * 8);
    }
    return result;
}

void ByteStore::write_bits(std::uint64_t address, const llvm::KnownBits &value,
                           std::string_view source) {
    const unsigned bytes = (value.getBitWidth() + 7) / 8;
    const auto padded = value.zextOrTrunc(bytes * 8);
    // A fully known word needs no intermediate unknown byte/provenance state.
    // The word write performs the same import, expression and domain kills.
    if (bytes && bytes <= 8 && padded.isConstant()) {
        write(address, bytes, padded.getConstant().getZExtValue());
        return;
    }
    forget(address, bytes, source);
    for (unsigned i = 0; i < bytes; ++i) {
        const auto byte = padded.extractBits(8, i * 8);
        if (byte.isConstant()) write(address + i, 1, byte.getConstant().getZExtValue());
        else if (!byte.isUnknown())
            partial_.insert_or_assign(address + i, {static_cast<std::uint8_t>(byte.Zero.getZExtValue()),
                                                    static_cast<std::uint8_t>(byte.One.getZExtValue())});
    }
}

std::string_view ByteStore::source(std::uint64_t address) const {
    auto it = unknown_.find(address);
    if (it == unknown_.end() || it->second == 0) return {};
    return sources_->lookup(it->second);
}

std::uint64_t ByteStore::symbolic_node_count() const noexcept {
#if TAROO_HAS_BITWRIGHT
    return symbolic_arena_ ? symbolic_arena_->context.size() : 0;
#else
    return 0;
#endif
}

std::optional<std::vector<std::uint64_t>> ByteStore::finite_word_values(std::uint64_t address) const {
    if (auto found = joined_words_.find(address & ~7ull); found != joined_words_.end())
        return found->second;
    return std::nullopt;
}

} // namespace taroo::devirt
