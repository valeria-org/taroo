#pragma once

// The per-byte table behind every layer of a ByteStore (concrete bytes,
// unknown-byte provenance, known bits, symbolic slices). The evaluator copies
// a whole guest memory snapshot at every fork and join, so the table must be
// cheap to copy: it is a sorted index of shared, copy-on-write 64-key pages,
// and a copy duplicates only that index.

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <compare>
#include <flat_map>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace taroo::devirt::detail {

// Sparse byte-addressed storage with immutable shared 64-byte pages. Snapshots
// copy only the page index; writes clone a touched page, never sibling state.
// Iterators expose read-only values and are invalidated by any map mutation.
// Assignment proxies retain a key rather than exposing a mutable page reference.
// Thus even a proxy retained across a snapshot performs a proper COW write.
template<class T>
class PagedByteMap {
    // A page holds the keys sharing all but their low `page_shift` bits. The
    // presence mask is one 64-bit word, so a page cannot hold more keys.
    static constexpr unsigned page_shift = 6;
    static constexpr unsigned page_keys = 1u << page_shift;
    static constexpr std::uint64_t slot_mask = page_keys - 1;
    static_assert(page_keys == 64, "a page's presence mask is one std::uint64_t");
    struct Page {
        std::uint64_t present = 0; // bit i: values[i] holds a key
        std::array<T, page_keys> values{};
    };
    // Page number (key >> page_shift) to the page. Every indexed page has at
    // least one present key.
    using Index = std::flat_map<std::uint64_t, std::shared_ptr<Page>>;
public:
    using key_type = std::uint64_t;
    using mapped_type = T;
    using value_type = std::pair<const key_type, T>;
    using size_type = std::size_t;

    class const_iterator {
    public:
        using iterator_category = std::forward_iterator_tag;
        using value_type = PagedByteMap::value_type;
        using difference_type = std::ptrdiff_t;
        using reference = std::pair<const key_type, const T &>;
        struct Arrow {
            reference value;
            const reference *operator->() const noexcept { return &value; }
        };
        using pointer = Arrow;
        const_iterator() = default;
        reference operator*() const {
            const auto page = owner_->pages_.begin() + page_;
            return {(page->first << page_shift) | slot_, page->second->values[slot_]};
        }
        Arrow operator->() const { return {operator*()}; }
        const_iterator &operator++() {
            const auto &page = (owner_->pages_.begin() + page_)->second;
            // Avoid shifting by 64 for the last slot of the last address page.
            const auto remaining = slot_ == slot_mask ? 0 : page->present & (~std::uint64_t{0} << (slot_ + 1));
            if (remaining) slot_ = std::countr_zero(remaining);
            else {
                ++page_;
                slot_ = page_ == owner_->pages_.size() ? 0 :
                    std::countr_zero((owner_->pages_.begin() + page_)->second->present);
            }
            return *this;
        }
        const_iterator operator++(int) { auto before = *this; ++*this; return before; }
        bool operator==(const const_iterator &) const = default;
    private:
        friend class PagedByteMap;
        const_iterator(const PagedByteMap *owner, std::size_t page, unsigned slot)
            : owner_(owner), page_(page), slot_(slot) {}
        const PagedByteMap *owner_ = nullptr;
        std::size_t page_ = 0;
        unsigned slot_ = 0;
    };
    using iterator = const_iterator;

    class Assignment {
    public:
        Assignment &operator=(T value) { owner_->insert_or_assign(key_, std::move(value)); return *this; }
        Assignment &operator=(const Assignment &other) { return *this = static_cast<T>(other); }
        operator T() const { return owner_->find(key_)->second; }
    private:
        friend class PagedByteMap;
        Assignment(PagedByteMap *owner, key_type key) : owner_(owner), key_(key) {}
        PagedByteMap *owner_;
        key_type key_;
    };

    PagedByteMap() = default;
    PagedByteMap(std::initializer_list<value_type> values) {
        for (const auto &value : values) insert_or_assign(value.first, value.second);
    }
    // Copies share every page; the first write to a shared page clones it.
    PagedByteMap(const PagedByteMap &) = default;
    PagedByteMap &operator=(const PagedByteMap &) = default;
    // Reset the moved-from count alongside the moved page index.
    PagedByteMap(PagedByteMap &&other) noexcept(std::is_nothrow_move_constructible_v<Index>)
        : pages_(std::move(other.pages_)), size_(std::exchange(other.size_, 0)) { other.pages_.clear(); }
    PagedByteMap &operator=(PagedByteMap &&other) noexcept(std::is_nothrow_move_assignable_v<Index>) {
        if (this != &other) {
            pages_ = std::move(other.pages_);
            size_ = std::exchange(other.size_, 0);
            other.pages_.clear();
        }
        return *this;
    }

    size_type size() const noexcept { return size_; }
    bool empty() const noexcept { return !size_; }
    void clear() noexcept { pages_.clear(); size_ = 0; }
    // Calls f(first key of the page) for each page whose contents may
    // differ from `other`'s: present in only one map, or held by different
    // page objects. Copies share pages until written, so a shared page is
    // identical by construction and is skipped without comparing it.
    template<class F> void for_each_unshared_page(const PagedByteMap &other, F &&f) const {
        auto a = pages_.begin(), b = other.pages_.begin();
        while (a != pages_.end() || b != other.pages_.end()) {
            if (b == other.pages_.end() || (a != pages_.end() && a->first < b->first)) { f(a->first << page_shift); ++a; }
            else if (a == pages_.end() || b->first < a->first) { f(b->first << page_shift); ++b; }
            else {
                if (a->second != b->second) f(a->first << page_shift);
                ++a; ++b;
            }
        }
    }
    const_iterator begin() const noexcept {
        return pages_.empty() ? end() : const_iterator(this, 0, std::countr_zero(pages_.begin()->second->present));
    }
    const_iterator end() const noexcept { return const_iterator(this, pages_.size(), 0); }
    const_iterator cbegin() const noexcept { return begin(); }
    const_iterator cend() const noexcept { return end(); }
    const_iterator lower_bound(key_type key) const noexcept {
        const auto page = pages_.lower_bound(key >> page_shift);
        if (page == pages_.end()) return end();
        auto position = static_cast<std::size_t>(page - pages_.begin());
        const auto available = page->second->present &
            (page->first == (key >> page_shift) ? (~std::uint64_t{0} << (key & slot_mask)) : ~std::uint64_t{0});
        if (available) return const_iterator(this, position, std::countr_zero(available));
        if (++position == pages_.size()) return end();
        return const_iterator(this, position, std::countr_zero((pages_.begin() + position)->second->present));
    }
    const_iterator find(key_type key) const noexcept {
        const auto page = pages_.find(key >> page_shift);
        if (page == pages_.end() || !(page->second->present & (std::uint64_t{1} << (key & slot_mask)))) return end();
        return const_iterator(this, static_cast<std::size_t>(page - pages_.begin()), key & slot_mask);
    }
    bool contains(key_type key) const noexcept { return find(key) != end(); }
    const T &at(key_type key) const {
        const auto found = find(key);
        if (found == end()) throw std::out_of_range("PagedByteMap::at");
        return found->second;
    }

    Assignment operator[](key_type key) {
        if (!contains(key)) insert_or_assign(key, T{});
        return Assignment(this, key);
    }
    std::pair<const_iterator, bool> insert_or_assign(key_type key, T value) {
        const auto slot = key & slot_mask;
        const auto bit = std::uint64_t{1} << slot;
        auto page = pages_.find(key >> page_shift);
        bool inserted = true;
        if (page == pages_.end()) {
            auto owner = std::make_shared<Page>();
            owner->values[slot] = std::move(value);
            owner->present = bit;
            pages_.emplace(key >> page_shift, std::move(owner));
        } else {
            auto &owner = page->second;
            inserted = !(owner->present & bit);
            if (owner.use_count() != 1) owner = std::make_shared<Page>(*owner);
            owner->values[slot] = std::move(value);
            owner->present |= bit;
        }
        size_ += inserted;
        return {find(key), inserted};
    }
    size_type erase(key_type key) {
        auto page = pages_.find(key >> page_shift);
        const auto bit = std::uint64_t{1} << (key & slot_mask);
        if (page == pages_.end() || !(page->second->present & bit)) return 0;
        if (page->second->present == bit) pages_.erase(key >> page_shift);
        else {
            auto &owner = page->second;
            if (owner.use_count() != 1) owner = std::make_shared<Page>(*owner);
            owner->values[key & slot_mask] = T{};
            owner->present &= ~bit;
        }
        --size_;
        return 1;
    }
    // Assign in increasing offset order, with uint64 address wraparound.
    // The producer receives offsets [0,count) and must not mutate this map.
    // Each page is found and cloned at most once per contiguous page chunk.
    // If producing a value throws, preceding assignments remain committed.
    template<class Producer>
    void assign_range(key_type address, unsigned count, Producer &&producer) {
        unsigned offset = 0;
        while (offset < count) {
            const auto slot = static_cast<unsigned>(address & slot_mask);
            const auto chunk = std::min(count - offset, page_keys - slot);
            const auto key = address >> page_shift;
            auto page = pages_.find(key);
            unsigned first = 0;
            if (page == pages_.end()) {
                // Do not install an empty page: begin()/lower_bound() assume
                // every indexed page has at least one present slot.
                T value = producer(offset);
                auto owner = std::make_shared<Page>();
                owner->values[slot] = std::move(value);
                owner->present = std::uint64_t{1} << slot;
                page = pages_.emplace(key, std::move(owner)).first;
                ++size_;
                first = 1;
            } else if (page->second.use_count() != 1) {
                page->second = std::make_shared<Page>(*page->second);
            }
            auto &owner = page->second;
            for (unsigned i = first; i < chunk; ++i) {
                T value = producer(offset + i);
                const auto bit = std::uint64_t{1} << (slot + i);
                owner->values[slot + i] = std::move(value);
                size_ += !(owner->present & bit);
                owner->present |= bit;
            }
            address += chunk;
            offset += chunk;
        }
    }
    size_type erase_range(key_type address, unsigned count) {
        size_type removed = 0;
        while (count) {
            const auto slot = static_cast<unsigned>(address & slot_mask);
            const auto chunk = std::min(count, page_keys - slot);
            const auto mask = chunk == page_keys ? ~std::uint64_t{0} :
                ((std::uint64_t{1} << chunk) - 1) << slot;
            auto page = pages_.find(address >> page_shift);
            if (page != pages_.end()) {
                auto &owner = page->second;
                const auto erased = owner->present & mask;
                const auto erased_count = std::popcount(erased);
                if (erased) {
                    if (erased == owner->present) {
                        pages_.erase(address >> page_shift);
                    } else {
                        if (owner.use_count() != 1) owner = std::make_shared<Page>(*owner);
                        for (auto bits = erased; bits; bits &= bits - 1)
                            owner->values[std::countr_zero(bits)] = T{};
                        owner->present &= ~erased;
                    }
                    size_ -= erased_count;
                    removed += erased_count;
                }
            }
            address += chunk;
            count -= chunk;
        }
        return removed;
    }
    bool operator==(const PagedByteMap &other) const {
        if (size_ != other.size_) return false;
        auto a = begin(), b = other.begin();
        for (; a != end(); ++a, ++b)
            if (a->first != b->first || !(a->second == b->second)) return false;
        return true;
    }
    auto operator<=>(const PagedByteMap &other) const requires std::three_way_comparable<T> {
        using Order = std::common_comparison_category_t<std::strong_ordering, std::compare_three_way_result_t<T>>;
        auto a = begin(), b = other.begin();
        while (a != end() && b != other.end()) {
            if (const auto key = a->first <=> b->first; key != 0) return Order(key);
            if (const auto value = a->second <=> b->second; value != 0) return Order(value);
            ++a; ++b;
        }
        return Order(size_ <=> other.size_);
    }
private:
    Index pages_;
    size_type size_ = 0;
};
} // namespace taroo::devirt::detail
