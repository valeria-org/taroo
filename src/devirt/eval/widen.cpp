// Monotone CFG widening for ByteStore (ByteStore::widen_with).
//
// Joins two incoming ByteStore snapshots at a revisited program point while
// preserving sound bit facts, bounded whole-word finite domains (for pointers
// and small control counters), proven functional relations between words, and
// per-byte symbolic slices, while dropping path-local constraints that do not
// hold on both predecessors.

#include "taroo/devirt/eval.hpp"
#include "taroo/image/image.hpp"
#include "../symbolic.hpp"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <ranges>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace taroo::devirt {
namespace {

// Read-only view of one ByteStore's layered byte tables for widening helpers.
template <class SymbolicBytes>
struct StoreLayers {
    const ByteStore &store;
    const ByteStore::ConcreteBytes &written;
    const detail::PagedByteMap<std::uint32_t> &unknown;
    const detail::PagedByteMap<std::pair<std::uint8_t, std::uint8_t>> &partial;
    const SymbolicBytes &symbolic_bytes;
    const std::map<std::uint64_t, std::vector<std::uint64_t>> &joined_words;
    const std::vector<std::pair<std::uint64_t, std::uint64_t>> &symbolic_bindings;
    const std::map<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>> &symbolic_masks;
    const std::shared_ptr<SymbolicArena> &symbolic_arena;
};

// Mutable view of the destination ByteStore's tables during widening.
template <class SymbolicBytes>
struct MutableStoreLayers {
    ByteStore &store;
    const ByteStore::ConcreteBytes &written;
    const detail::PagedByteMap<std::uint32_t> &unknown;
    const detail::PagedByteMap<std::pair<std::uint8_t, std::uint8_t>> &partial;
    SymbolicBytes &symbolic_bytes;
    std::map<std::uint64_t, std::vector<std::uint64_t>> &joined_words;
    const std::vector<std::pair<std::uint64_t, std::uint64_t>> &symbolic_bindings;
    const std::map<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>> &symbolic_masks;
    const std::shared_ptr<SymbolicArena> &symbolic_arena;
    const std::set<std::uint64_t> &loader_imports;

    StoreLayers<SymbolicBytes> view() const {
        return {store, written, unknown, partial, symbolic_bytes, joined_words,
                symbolic_bindings, symbolic_masks, symbolic_arena};
    }
};

// Gathers all byte addresses present in a store's written, unknown, or symbolic layers.
template <class SymbolicBytes>
void gather_store_addresses(const StoreLayers<SymbolicBytes> &layers, std::set<std::uint64_t> &addresses) {
    for (const auto &[at, unused] : layers.written) addresses.insert(at);
    for (const auto &[at, unused] : layers.unknown) addresses.insert(at);
    for (const auto &[at, unused] : layers.symbolic_bytes) addresses.insert(at);
}

// Collects candidate addresses that may differ between the two stores.
// With bitwright, pages shared by copy-on-write maps are skipped unless arenas
// differ or bindings/masks will be dropped (forcing re-specialization).
template <class SymbolicBytes>
std::set<std::uint64_t> collect_candidate_addresses(const StoreLayers<SymbolicBytes> &left,
                                                    const StoreLayers<SymbolicBytes> &right,
                                                    bool full_scan) {
    std::set<std::uint64_t> addresses;
#if TAROO_HAS_BITWRIGHT
    if (full_scan) {
        gather_store_addresses(left, addresses);
        gather_store_addresses(right, addresses);
    } else {
        auto unshared = [&](const auto &mine, const auto &theirs) {
            mine.for_each_unshared_page(theirs, [&](std::uint64_t page) {
                for (unsigned word = 0; word < 64; word += 8) addresses.insert(page + word);
            });
        };
        unshared(left.written, right.written);
        unshared(left.unknown, right.unknown);
        unshared(left.partial, right.partial);
        unshared(left.symbolic_bytes, right.symbolic_bytes);
    }
#else
    (void)full_scan;
    gather_store_addresses(left, addresses);
    gather_store_addresses(right, addresses);
#endif
    return addresses;
}

#if TAROO_HAS_BITWRIGHT

// Collects every Symbol leaf reachable from `root` under a 256-node visit cap;
// returns nullopt if the cap is hit so callers fall back conservatively.
std::optional<std::vector<bw::Expr>> scan_input_symbols(bw::Expr root) {
    std::vector<bw::Expr> work{root}, inputs;
    std::set<std::uint64_t> seen;
    while (!work.empty()) {
        if (seen.size() == 256) return {};
        const auto current = work.back();
        work.pop_back();
        if (!seen.insert(current.raw()).second) continue;
        if (current.kind() == bw::Kind::Symbol) inputs.push_back(current);
        for (auto child : current.children()) work.push_back(child);
    }
    return inputs;
}

// Enumerates a bounded finite value set for one 64-bit word: delegates to the
// symbolic arena when an expression is present, otherwise expands free bits of
// `known` if at most `limit` values exist.
std::optional<std::vector<std::uint64_t>> finite_word_domain(SymbolicArena &arena, bw::Expr expression,
                                                             const llvm::KnownBits &known, unsigned limit) {
    if (expression) return arena.finite(expression, limit);
    const auto unknown = ~(known.Zero | known.One);
    const auto count = unknown.popcount();
    if (count >= 32 || (std::uint64_t{1} << count) > limit) return std::nullopt;
    std::vector<std::uint64_t> values{known.One.getZExtValue()};
    for (unsigned bit = 0; bit < 64; ++bit) if (unknown[bit]) {
        const auto size = values.size();
        for (std::size_t i = 0; i < size; ++i) values.push_back(values[i] | (1ull << bit));
    }
    std::ranges::sort(values);
    return values;
}

// Builds a balanced binary select tree over `values` using one fresh 1-bit
// selector per tree level. An odd final element passes through unchanged so
// every assignment yields a domain member and every member stays reachable.
bw::Expr synthesize_balanced_choice(SymbolicArena &arena, const std::vector<std::uint64_t> &values) {
    std::vector<bw::Expr> level;
    level.reserve(values.size());
    for (auto value : values) level.push_back(arena.context.constant(64, value));
    while (level.size() > 1) {
        const auto selector = arena.context.fresh_symbol(1);
        std::vector<bw::Expr> next;
        next.reserve((level.size() + 1) / 2);
        for (std::size_t i = 0; i < level.size(); i += 2)
            next.push_back(i + 1 < level.size() ? selector.select(level[i + 1], level[i]) : level[i]);
        level = std::move(next);
    }
    return level.front();
}

// Intersects all sound finite over-approximations of one specialized word
// (simplified expression, pre-simplification raw expression, and live
// joined_words_ certificate) and drops empty or over-limit results.
std::optional<std::vector<std::uint64_t>> effective_finite_domain(
    std::optional<std::vector<std::uint64_t>> normalized,
    const std::optional<std::vector<std::uint64_t>> &raw,
    const std::optional<std::vector<std::uint64_t>> &stored,
    unsigned limit) {
    // Both expressions denote the same specialized word. Their finite sets
    // over-approximate it, so intersection retains every value. Simplification
    // can obscure a structural remainder certificate; keep the raw bound when
    // normalized inference has no result.
    auto intersect = [&](const auto &bound) {
        if (!bound) return;
        if (!normalized) normalized = bound;
        else std::erase_if(*normalized, [&](auto value) {
            return !std::ranges::binary_search(*bound, value);
        });
    };
    intersect(raw);
    // Reconstructing separate slices can hide their shared selector from finite
    // analysis. The live whole-word certificate still bounds those bytes,
    // including across different arenas. Writes invalidate it; path
    // specialization can only restrict its image.
    intersect(stored);
    // There is no whole-state infeasibility representation here. Avoid passing
    // an empty set to synthesize_balanced_choice or discarding a predecessor.
    if (normalized && (normalized->empty() || normalized->size() > limit)) normalized.reset();
    return normalized;
}

// Word-level symbolic join state and algorithms shared across one widen_with call.
// Joins aligned 64-bit words as units so byte correlations in saved VIPs, stack
// pointers, and duplicated VM operands are preserved without inventing relations.
template <class SymbolicBytes>
class WordJoiner {
public:
    using SymbolicByte = typename SymbolicBytes::mapped_type;

    WordJoiner(MutableStoreLayers<SymbolicBytes> left, const StoreLayers<SymbolicBytes> &right,
               SymbolicArena &arena, unsigned finite_word_values,
               const std::function<bool(std::uint64_t)> *pointer_like,
               unsigned data_word_values, bool drop_bindings, bool full_scan)
        : left_(left), right_(right), arena_(arena), finite_word_values_(finite_word_values),
          pointer_like_(pointer_like), data_word_values_(data_word_values),
          drop_bindings_(drop_bindings), full_scan_(full_scan) {}

    // Runs the full aligned-word join over `addresses` and returns whether `left_` changed.
    bool run(const std::set<std::uint64_t> &addresses) {
        seed_stable_bases();
        std::set<std::uint64_t> words;
        for (auto at : addresses) words.insert(at & ~7ull);
        prepare_base_candidates(words);
        bool changed = false;
        for (auto at : words) changed |= join_word(at);
        return changed;
    }

private:
    struct SharedChoice {
        bw::Expr expression;
        std::vector<std::uint64_t> values;
        std::uint64_t zero;
        std::uint64_t one;
    };

    struct FunctionalBase {
        std::uint64_t address;
        bw::Expr left;
        bw::Expr right;
        bw::Expr merged;
        std::vector<std::uint64_t> values;
    };

    // Reconstructs the 64-bit specialized and simplified expression for aligned
    // word `at`, preferring a concrete read or intact whole-word symbolic root.
    bw::Expr word_expr(const StoreLayers<SymbolicBytes> &layers, std::uint64_t at, bw::Expr *raw) {
        bool concrete = false;
        auto result = [&]() -> bw::Expr {
            if (auto value = layers.store.read(at, 8)) {
                concrete = true;
                return arena_.context.constant(64, *value);
            }
            if (layers.symbolic_arena != left_.symbolic_arena) return {};
            // Known concrete bytes can coexist with the symbolic root written
            // for this entire word. Reuse that root only when every byte still
            // belongs to it; partial writes/forgets invalidate this ownership.
            if (auto first = layers.symbolic_bytes.find(at); first != layers.symbolic_bytes.end() &&
                first->second.offset == 0) {
                const auto root = arena_.context.wrap(first->second.expression);
                bool owns_word = root.width() == 64;
                for (unsigned i = 1; owns_word && i < 8; ++i) {
                    const auto next = layers.symbolic_bytes.find(at + i);
                    owns_word = next != layers.symbolic_bytes.end() &&
                        next->second.expression == first->second.expression && next->second.offset == i * 8;
                }
                if (owns_word) return root;
            }
            bw::Expr combined;
            for (unsigned i = 0; i < 8;) {
                bw::Expr part;
                unsigned bytes = 1;
                if (auto value = layers.store.read(at + i, 1)) part = arena_.context.constant(8, *value);
                else if (auto found = layers.symbolic_bytes.find(at + i); found != layers.symbolic_bytes.end()) {
                    const auto first = found->second;
                    while (i + bytes < 8 && !layers.store.read(at + i + bytes, 1)) {
                        const auto next = layers.symbolic_bytes.find(at + i + bytes);
                        if (next == layers.symbolic_bytes.end() || next->second.expression != first.expression ||
                            next->second.offset != first.offset + bytes * 8) break;
                        ++bytes;
                    }
                    part = arena_.context.wrap(first.expression).extract(
                        static_cast<std::uint16_t>(first.offset), static_cast<std::uint16_t>(bytes * 8));
                } else return {};
                combined = combined ? part.concat(combined) : part;
                i += bytes;
            }
            return combined;
        }();
        // Concrete words formerly returned before specialization/simplification.
        if (!result || concrete) {
            if (raw) *raw = result;
            return result;
        }
        result = arena_.specialize(result, layers.symbolic_bindings, layers.symbolic_masks);
        if (raw) *raw = result;
        return arena_.simplify(result);
    }

    // Reconstructs a `bytes`-wide span's specialized and simplified expression
    // for shared-input dependency and per-byte fallback checks.
    bw::Expr span_expr(const StoreLayers<SymbolicBytes> &layers, std::uint64_t at, unsigned bytes) {
        if (auto concrete = layers.store.read(at, bytes)) return arena_.context.constant(bytes * 8, *concrete);
        if (layers.symbolic_arena != left_.symbolic_arena) return {};
        bw::Expr result;
        for (unsigned i = 0; i < bytes; ++i) {
            bw::Expr part;
            if (auto concrete = layers.store.read(at + i, 1)) part = arena_.context.constant(8, *concrete);
            else if (auto found = layers.symbolic_bytes.find(at + i); found != layers.symbolic_bytes.end())
                part = arena_.context.wrap(found->second.expression).extract(
                    static_cast<std::uint16_t>(found->second.offset), 8);
            else return {};
            result = result ? part.concat(result) : part;
        }
        return arena_.simplify(arena_.specialize(result, layers.symbolic_bindings, layers.symbolic_masks));
    }

    // Join-local memoization of scan_input_symbols (capped at 256 roots so
    // failed bounded traversals do not grow across recovered states).
    const std::optional<std::vector<bw::Expr>> &input_symbols(bw::Expr root) {
        if (auto found = input_symbol_cache_.find(root.raw()); found != input_symbol_cache_.end())
            return found->second;
        if (input_symbol_cache_.size() == 256) input_symbol_cache_.clear();
        return input_symbol_cache_.emplace(root.raw(), scan_input_symbols(root)).first->second;
    }

    // Records up to 16 small-cardinality (2..16) finite words as functional
    // anchors, preferring small counters (max <= 256) over large-prefix words.
    void remember_base(std::uint64_t at, bw::Expr a, bw::Expr b, bw::Expr merged,
                       const std::vector<std::uint64_t> &values) {
        // Packed operands may have a large fixed prefix and just one varying
        // bit. Bound cardinality, not magnitude; keep small counters first.
        if (!a || !b || !merged || values.size() < 2 || values.size() > 16) return;
        const auto found = std::ranges::find_if(functional_bases_, [&](const auto &base) {
            return base.left == a && base.right == b;
        });
        if (found != functional_bases_.end()) {
            *found = {at, a, b, merged, values};
            return;
        }
        if (functional_bases_.size() == 16) {
            if (values.back() > 256) return;
            const auto large = std::ranges::find_if(functional_bases_, [](const auto &base) {
                return base.values.back() > 256;
            });
            if (large == functional_bases_.end()) return;
            functional_bases_.erase(large);
        }
        functional_bases_.push_back({at, a, b, merged, values});
    }

    // Searches recorded functional bases (newest first) for one that proves
    // this word is the same deterministic function of the base on both paths,
    // returning a select chain over `base.merged`.
    bw::Expr functional_choice(std::uint64_t at, bw::Expr a, bw::Expr b,
                               const std::vector<std::uint64_t> &domain) {
        if (functional_bases_.empty()) return {};
        for (const auto &base : functional_bases_ | std::views::reverse) {
            if (base.address == at || base.values.size() < domain.size()) continue;
            const auto av = arena_.finite_function(base.left, a), bv = arena_.finite_function(base.right, b);
            if (!av || !bv) continue;
            auto function = *av;
            bool compatible = true;
            for (auto [x, y] : *bv) {
                auto [found, inserted] = function.emplace(x, y);
                if (!inserted && found->second != y) {
                    compatible = false;
                    break;
                }
            }
            if (!compatible || !std::ranges::all_of(base.values, [&](auto x) {
                return function.contains(x) && std::ranges::binary_search(domain, function.at(x));
            })) continue;
            auto result = arena_.context.constant(64, function.at(base.values.back()));
            for (std::size_t i = base.values.size() - 1; i-- > 0;)
                result = base.merged.eq(base.merged.constant(base.values[i])).select(
                    arena_.context.constant(64, function.at(base.values[i])), result);
            return result;
        }
        return {};
    }

    // Seeds functional anchors from up to 16 already-joined words whose
    // expression is identical in both predecessors (e.g. a stable VM register
    // while a derived temporary is rejoined).
    void seed_stable_bases() {
        unsigned stable_base_work = 16;
        std::vector<std::pair<bool, std::uint64_t>> stable_candidates;
        for (const auto &[at, values] : left_.joined_words) {
            if (values.size() < 2 || values.size() > 16) continue;
            stable_candidates.emplace_back(values.back() > 256, at);
        }
        std::ranges::sort(stable_candidates);
        const auto left_view = left_.view();
        for (const auto &[large, at] : stable_candidates) {
            if (!stable_base_work--) break;
            const auto &values = left_.joined_words.at(at);
            const auto a = word_expr(left_view, at, nullptr);
            const auto b = word_expr(right_, at, nullptr);
            if (!a || a != b) continue;
            const auto complete = arena_.finite(a, finite_word_values_);
            if (complete && std::ranges::includes(values, *complete)) remember_base(at, a, b, a, values);
        }
    }

    // Bounded memoized DAG reachability check testing whether `root` may
    // depend on `input` (exploiting monotonic node IDs in the immutable DAG).
    bool may_depend(std::uint64_t root, bw::Expr input) {
        const auto key = std::pair{root, input.raw()};
        if (auto found = dependency_checks_.find(key); found != dependency_checks_.end()) return found->second;
        std::vector<std::uint64_t> work{root};
        std::set<std::uint64_t> seen;
        bool result = false;
        while (!work.empty()) {
            const auto at = work.back();
            work.pop_back();
            if (at < input.raw()) continue;
            if (at == input.raw() || seen.size() == 256) {
                result = true;
                break;
            }
            if (!seen.insert(at).second) continue;
            for (auto child : arena_.context.wrap(at).children()) work.push_back(child.raw());
        }
        dependency_checks_.emplace(key, result);
        return result;
    }

    // Decides whether retaining `before` when `incoming`'s domain is a subset
    // is sound: lazily collects (word, root) pairs of `left_.symbolic_bytes`
    // and returns true if any other stored byte shares an input symbol whose
    // functional relationship to this word/bit is not proved preserved.
    bool forget_shared_inputs(std::uint64_t address, bw::Expr before, bw::Expr incoming,
                              unsigned subject_bit = UINT_MAX) {
        // Domain inclusion alone does not cover a predecessor that changes a
        // relation to another word. Inspect immutable symbolic dependencies;
        // only a complete proof of no shared input permits the scalar shortcut.
        std::vector<bw::Expr> work{before}, inputs;
        std::set<std::uint64_t> seen;
        while (!work.empty()) {
            if (seen.size() == 256) return true;
            const auto current = work.back();
            work.pop_back();
            if (!seen.insert(current.raw()).second) continue;
            if (current.kind() == bw::Kind::Symbol) inputs.push_back(current);
            for (auto child : current.children()) work.push_back(child);
        }
        if (!stored_word_roots_) {
            stored_word_roots_.emplace();
            for (auto [byte_address, byte] : left_.symbolic_bytes) {
                const auto entry = std::pair{byte_address & ~7ull, byte.expression};
                if (stored_word_roots_->empty() || stored_word_roots_->back() != entry)
                    stored_word_roots_->push_back(entry);
            }
            std::ranges::sort(*stored_word_roots_);
            stored_word_roots_->erase(std::unique(stored_word_roots_->begin(), stored_word_roots_->end()),
                                      stored_word_roots_->end());
        }
        for (auto [at, root] : *stored_word_roots_) {
            if (subject_bit == UINT_MAX && at == address) continue;
            bool shared = root == before.raw();
            for (auto input : inputs) {
                // An immutable DAG can only depend on previously created nodes.
                if (root < input.raw()) continue;
                if (may_depend(root, input)) {
                    shared = true;
                    break;
                }
            }
            if (!shared) continue;
            const auto expression = arena_.context.wrap(root);
            if (expression.width() > 64 || expression.width() % 8) return true;
            llvm::APInt affected(expression.width(), 0), stored(expression.width(), 0);
            std::optional<std::uint64_t> start;
            for (unsigned i = 0; i < 8; ++i) {
                const auto part = left_.symbolic_bytes.find(at + i);
                if (part == left_.symbolic_bytes.end() || part->second.expression != root) continue;
                const auto offset = part->second.offset;
                if (offset % 8 || offset + 8 > expression.width() || at + i < offset / 8) return true;
                stored |= llvm::APInt::getBitsSet(expression.width(), offset, offset + 8);
                start = at + i - offset / 8;
                if (subject_bit != UINT_MAX && at + i == address) stored.clearBit(offset + subject_bit);
            }
            for (auto input : inputs) {
                const auto mask = arena_.dependent_bits(expression, input);
                if (!mask) return true;
                affected |= *mask;
            }
            affected &= stored;
            if (affected.isZero()) continue;
            if (!start || affected.popcount() > 16 || !incoming) return true;
            const unsigned bytes = expression.width() / 8;
            for (unsigned i = 0; i < bytes; ++i) {
                const auto part = left_.symbolic_bytes.find(*start + i);
                if (part == left_.symbolic_bytes.end() || part->second.expression != root ||
                    part->second.offset != i * 8) return true;
            }
            const auto old_value = arena_.simplify(arena_.specialize(
                expression, left_.symbolic_bindings, left_.symbolic_masks));
            const auto new_value = span_expr(right_, *start, bytes);
            if (!new_value) return true;
            if (old_value == before && new_value == incoming && subject_bit == UINT_MAX) continue;
            for (unsigned bit = 0; bit < expression.width(); ++bit) if (affected[bit]) {
                const auto old_bit = arena_.simplify(old_value.extract(static_cast<std::uint16_t>(bit), 1));
                const auto new_bit = arena_.simplify(new_value.extract(static_cast<std::uint16_t>(bit), 1));
                const auto old_function = arena_.finite_function(before, old_bit);
                const auto new_function = arena_.finite_function(incoming, new_bit);
                if (!old_function || !new_function || !std::ranges::includes(*old_function, *new_function))
                    return true;
            }
        }
        return false;
    }

    // Pre-builds merged choices for up to 32 small-domain candidate words before
    // mutating any word, so flags appearing earlier in address order can still
    // link functionally to counters/indices appearing later.
    void prepare_base_candidates(const std::set<std::uint64_t> &words) {
        unsigned differing_words = 0;
        for (auto at : words) {
            bool different = left_.store.read_bits(at, 8) != right_.store.read_bits(at, 8);
            for (unsigned i = 0; i < 8 && !different; ++i) {
                const auto a = left_.symbolic_bytes.find(at + i), b = right_.symbolic_bytes.find(at + i);
                different = (a == left_.symbolic_bytes.end()) != (b == right_.symbolic_bytes.end()) ||
                    (a != left_.symbolic_bytes.end() && b != right_.symbolic_bytes.end() &&
                        (a->second.expression != b->second.expression || a->second.offset != b->second.offset));
            }
            differing_words += different;
        }
        // Candidate words one join analyses as functional bases; bounds the
        // finite-function work below.
        constexpr unsigned max_base_words = 32;
        // A word whose known bits leave at most this many bits free has at most
        // 2^4 = 16 values, so enumerating it as a base is cheap.
        constexpr unsigned max_cheap_free_bits = 4;
        unsigned base_work = max_base_words;
        std::vector<std::pair<bool, std::uint64_t>> base_candidates;
        for (auto at : words) {
            if (differing_words < 2 && !drop_bindings_) break;
            const auto left_bits = left_.store.read_bits(at, 8), right_bits = right_.store.read_bits(at, 8);
            const auto cheap_finite = [](const auto &bits) {
                return (~(bits.Zero | bits.One)).popcount() <= max_cheap_free_bits;
            };
            if ((!cheap_finite(left_bits) && !left_.joined_words.contains(at)) ||
                (!cheap_finite(right_bits) && !right_.joined_words.contains(at))) continue;
            auto small = [at](const auto &joined_words, const auto &bits) {
                if (auto bound = joined_words.find(at); bound != joined_words.end())
                    return bound->second.back() <= 256;
                return (~bits.Zero).ule(256);
            };
            base_candidates.emplace_back(
                !small(left_.joined_words, left_bits) || !small(right_.joined_words, right_bits), at);
        }
        std::ranges::sort(base_candidates);
        const auto left_view = left_.view();
        for (const auto &[large, at] : base_candidates) {
            auto a = word_expr(left_view, at, nullptr);
            auto b = word_expr(right_, at, nullptr);
            if (!a || !b) continue;
            const auto av = arena_.finite(a, finite_word_values_);
            const auto bv = arena_.finite(b, finite_word_values_);
            if (!av || !bv) continue;
            std::set<std::uint64_t> values(av->begin(), av->end());
            values.insert(bv->begin(), bv->end());
            if (values.size() < 2 ||
                values.size() > std::min(16u, pointer_like_ ? data_word_values_ : finite_word_values_)) continue;
            if (!base_work--) break;
            const std::vector<std::uint64_t> domain(values.begin(), values.end());
            const auto left = left_.store.read_bits(at, 8), joined = left.intersectWith(right_.store.read_bits(at, 8));
            auto merged = a;
            if (drop_bindings_ || joined != left || !std::ranges::includes(*av, *bv) ||
                forget_shared_inputs(at, a, b)) {
                merged = functional_choice(at, a, b, domain);
                if (!merged) merged = synthesize_balanced_choice(arena_, domain);
            }
            const auto key = std::pair{a.raw(), b.raw()};
            if (auto found = shared_choices_.find(key); found != shared_choices_.end() &&
                found->second.values == domain && found->second.zero == joined.Zero.getZExtValue() &&
                found->second.one == joined.One.getZExtValue()) merged = found->second.expression;
            else shared_choices_[key] = {merged, domain, joined.Zero.getZExtValue(), joined.One.getZExtValue()};
            remember_base(at, a, b, merged, domain);
        }
    }

    // Byte-by-byte equality check across all four storage layers so words on an
    // unshared page that happen to match in both stores are skipped as no-ops.
    bool word_bytes_identical(std::uint64_t at) const {
        for (unsigned i = 0; i < 8; ++i) {
            const auto byte = at + i;
            const auto w = left_.written.find(byte), ow = right_.written.find(byte);
            if ((w == left_.written.end()) != (ow == right_.written.end()) ||
                (w != left_.written.end() && w->second != ow->second)) return false;
            if (left_.unknown.contains(byte) != right_.unknown.contains(byte)) return false;
            const auto p = left_.partial.find(byte), op = right_.partial.find(byte);
            if ((p == left_.partial.end()) != (op == right_.partial.end()) ||
                (p != left_.partial.end() && p->second != op->second)) return false;
            const auto s = left_.symbolic_bytes.find(byte), os = right_.symbolic_bytes.find(byte);
            if ((s == left_.symbolic_bytes.end()) != (os == right_.symbolic_bytes.end())) return false;
            if (s != left_.symbolic_bytes.end() &&
                (s->second.expression != os->second.expression || s->second.offset != os->second.offset)) return false;
        }
        return true;
    }

    // Per-byte and per-bit fallback join when a word has no whole-word finite
    // or identical merge: preserves stable bytes, links up to 16 changing bits
    // to functional bases, batch-simplifies packed bytes, and checks whether the
    // resulting byte state differs from `left_`.
    void join_partial_bytes(std::uint64_t at, const llvm::KnownBits &left, const llvm::KnownBits &right,
                            bw::Expr a, bw::Expr b, llvm::KnownBits &joined,
                            std::array<bw::Expr, 8> &byte_results, bool &partial, bool &partial_unchanged) {
        const auto left_view = left_.view();
        // No store writes occur during this word's partial merge. Cache each
        // side separately and discard the spans before write_bits.
        std::array<std::array<bw::Expr, 8>, 2> spans{};
        std::array<std::array<bool, 8>, 2> span_seen{};
        auto byte_span = [&](unsigned side, unsigned byte) {
            if (!span_seen[side][byte]) {
                spans[side][byte] = span_expr(side == 0 ? left_view : right_, at + byte, 1);
                span_seen[side][byte] = true;
            }
            return spans[side][byte];
        };
        llvm::APInt affected = functional_bases_.empty() ? llvm::APInt(64, 0) :
            (left.Zero & right.One) | (left.One & right.Zero);
        for (const auto &base : functional_bases_) {
            for (const auto &[side, source] : {std::pair{0u, base.left}, std::pair{1u, base.right}}) {
                const auto &inputs = input_symbols(source);
                if (!inputs) {
                    affected.setAllBits();
                    break;
                }
                const auto value = side == 0 ? a : b;
                for (auto input : *inputs) {
                    if (value) {
                        const auto mask = arena_.dependent_bits(value, input);
                        if (!mask) {
                            affected.setAllBits();
                            break;
                        }
                        affected |= *mask;
                    } else for (unsigned byte = 0; byte < 8; ++byte) {
                        const auto part = byte_span(side, byte);
                        if (!part) continue;
                        const auto mask = arena_.dependent_bits(part, input);
                        if (!mask) {
                            affected.setAllBits();
                            break;
                        }
                        affected |= mask->zext(64).shl(byte * 8);
                    }
                }
            }
        }
        // The budget counts only bits that can require a merge. Stable
        // neighboring bytes may depend on a wide input also used by a finite
        // anchor, but they are kept verbatim below. Including them can discard
        // an unrelated finite field in an unaligned store.
        llvm::APInt changing(64, 0);
        for (unsigned byte = 0; byte < 8; ++byte) {
            const auto old_byte = byte_span(0, byte);
            const auto new_byte = byte_span(1, byte);
            if (old_byte && new_byte && old_byte != new_byte)
                changing |= llvm::APInt(64, 255).shl(byte * 8);
        }
        affected &= changing & ~(joined.Zero | joined.One);
        const bool bounded = affected.popcount() <= 16;
        std::vector<unsigned> packed_bytes;
        std::vector<bw::Expr> packed_values;
        for (unsigned byte = 0; byte < 8; ++byte) {
            const auto old_byte = byte_span(0, byte);
            const auto new_byte = byte_span(1, byte);
            const auto definition = left_.symbolic_bytes.find(at + byte);
            const bool residual = definition != left_.symbolic_bytes.end() &&
                arena_.context.wrap(definition->second.expression).width() == 8 &&
                arena_.context.wrap(definition->second.expression).kind() != bw::Kind::Symbol;
            if (old_byte && old_byte == new_byte) {
                byte_results[byte] = old_byte;
            } else if (bounded && (residual || !affected.extractBits(8, byte * 8).isZero()) && old_byte && new_byte) {
                bw::Expr result;
                for (unsigned bit = 0; bit < 8; ++bit) {
                    const auto old_bit = arena_.simplify(old_byte.extract(static_cast<std::uint16_t>(bit), 1));
                    const auto new_bit = arena_.simplify(new_byte.extract(static_cast<std::uint16_t>(bit), 1));
                    bw::Expr value;
                    if (old_bit == new_bit) value = old_bit;
                    else for (const auto &base : functional_bases_ | std::views::reverse) {
                        const auto old_function = arena_.finite_function(base.left, old_bit);
                        const auto new_function = arena_.finite_function(base.right, new_bit);
                        if (!old_function || !new_function) continue;
                        auto function = *old_function;
                        bool compatible = true;
                        for (auto [x, y] : *new_function) {
                            auto [found, inserted] = function.emplace(x, y);
                            if (!inserted && found->second != y) {
                                compatible = false;
                                break;
                            }
                        }
                        if (!compatible || !std::ranges::all_of(base.values, [&](auto x) {
                            return function.contains(x);
                        })) continue;
                        value = arena_.context.constant(1, function.at(base.values.back()));
                        for (std::size_t i = base.values.size() - 1; i-- > 0;)
                            value = base.merged.eq(base.merged.constant(base.values[i])).select(
                                arena_.context.constant(1, function.at(base.values[i])), value);
                        value = arena_.simplify(value);
                        break;
                    }
                    if (!value) {
                        const auto av = arena_.finite(old_bit, 2), bv = arena_.finite(new_bit, 2);
                        if (av && bv && std::ranges::includes(*av, *bv) &&
                            !forget_shared_inputs(at + byte, old_bit, new_bit, bit)) value = old_bit;
                        else if (joined.Zero[byte * 8 + bit] || joined.One[byte * 8 + bit])
                            value = arena_.context.constant(1, joined.One[byte * 8 + bit] ? 1 : 0);
                        else value = arena_.context.fresh_symbol(1);
                    }
                    // Concatenation keeps each bit directly projectable.
                    // Shift/OR packing can become additions during
                    // simplification and obscure the original bit inputs.
                    result = result ? value.concat(result) : value;
                }
                packed_bytes.push_back(byte);
                packed_values.push_back(result);
            }
        }
        const auto normalized = arena_.simplify_many(packed_values);
        for (unsigned i = 0; i < packed_bytes.size(); ++i) byte_results[packed_bytes[i]] = normalized[i];
        for (unsigned byte = 0; byte < 8; ++byte) {
            if (byte_results[byte]) {
                const auto facts = arena_.known(byte_results[byte]);
                joined.Zero |= facts.Zero.zext(64).shl(byte * 8);
                joined.One |= facts.One.zext(64).shl(byte * 8);
                partial |= !byte_results[byte].value();
            }
        }
        if (joined == left) {
            bool same = true;
            for (unsigned byte = 0; byte < 8 && same; ++byte) {
                const auto old = left_.symbolic_bytes.find(at + byte);
                if (byte_results[byte] && !byte_results[byte].value())
                    same = old != left_.symbolic_bytes.end() &&
                        old->second.expression == byte_results[byte].raw() && old->second.offset == 0;
                // Reads cache constant expressions too. They do not make a byte
                // with unchanged concrete facts a changed state.
                else same = old == left_.symbolic_bytes.end() || left_.store.read_bits(at + byte, 1).isConstant();
            }
            partial_unchanged = same;
        }
    }

    // Joins one aligned 8-byte word at `at`, returning true iff `left_` changed.
    bool join_word(std::uint64_t at) {
        if (!full_scan_ && word_bytes_identical(at)) return false;
        // A slot neither path has written still holds the loader's value in
        // both: rejoining it would only drop its import identity.
        if (left_.loader_imports.contains(at) && left_.store.image() &&
            left_.store.image()->pointer_bytes() == 8) return false;
        const auto left = left_.store.read_bits(at, 8), right = right_.store.read_bits(at, 8);
        auto joined = left.intersectWith(right);
        if (left.isConstant() && joined == left) return false;
        bool has_expression = false;
        for (unsigned i = 0; i < 8; ++i) has_expression |= left_.symbolic_bytes.contains(at + i);
        // A bit-fact-only word already covers the incoming state; constructing
        // and simplifying expressions cannot affect this existing join result.
        if (!drop_bindings_ && joined == left && !has_expression) return false;
        const auto left_view = left_.view();
        bw::Expr raw_a, raw_b;
        auto a = word_expr(left_view, at, &raw_a),
             b = word_expr(right_, at, &raw_b);
        if (!drop_bindings_ && joined == left && a && b && a == b) return false;
        auto normalized_av = finite_word_domain(arena_, a, left, finite_word_values_);
        auto normalized_bv = finite_word_domain(arena_, b, right, finite_word_values_);
        std::optional<std::vector<std::uint64_t>> raw_av, raw_bv;
        if (raw_a && a && raw_a != a) raw_av = arena_.finite(raw_a, finite_word_values_);
        if (raw_b && b && raw_b != b) raw_bv = arena_.finite(raw_b, finite_word_values_);
        auto stored_domain = [at](const std::map<std::uint64_t, std::vector<std::uint64_t>> &joined_words)
            -> std::optional<std::vector<std::uint64_t>> {
            if (auto found = joined_words.find(at); found != joined_words.end()) return found->second;
            return std::nullopt;
        };
        const auto stored_av = stored_domain(left_.joined_words), stored_bv = stored_domain(right_.joined_words);
        auto av = effective_finite_domain(std::move(normalized_av), raw_av, stored_av, finite_word_values_);
        auto bv = effective_finite_domain(std::move(normalized_bv), raw_bv, stored_bv, finite_word_values_);
        if (!drop_bindings_ && left_.joined_words.contains(at) && bv && joined == left &&
            std::ranges::includes(left_.joined_words.at(at), *bv) &&
            (!a || a == b || ((!shared_choices_.contains({a.raw(), b ? b.raw() : 0}) ||
                shared_choices_.at({a.raw(), b ? b.raw() : 0}).expression == a) && !forget_shared_inputs(at, a, b)))) {
            remember_base(at, a, b, a, left_.joined_words.at(at));
            return false;
        }
        bw::Expr merged;
        std::vector<std::uint64_t> finite_domain;
        if (av && bv) {
            std::set<std::uint64_t> values(av->begin(), av->end());
            values.insert(bv->begin(), bv->end());
            // Loop data (counters, accumulators) gains nothing from a finite
            // union but one more unrolled iteration; pointers keep theirs.
            const bool pointers = !pointer_like_ || std::ranges::all_of(values, *pointer_like_);
            if (values.size() <= (pointers ? finite_word_values_ : data_word_values_)) {
                finite_domain.assign(values.begin(), values.end());
                const auto key = std::pair{a ? a.raw() : 0, b ? b.raw() : 0};
                if (a && b) if (auto found = shared_choices_.find(key); found != shared_choices_.end()) {
                    const auto &choice = found->second;
                    if (choice.values == finite_domain && choice.zero == joined.Zero.getZExtValue() &&
                        choice.one == joined.One.getZExtValue()) merged = choice.expression;
                }
                if (!merged) {
                    // Retain a relation only after exhaustive joint evaluation
                    // proves the same function in both predecessor states.
                    // The marginal sets alone never justify pairing values.
                    merged = functional_choice(at, a, b, finite_domain);
                    if (!merged) merged = synthesize_balanced_choice(arena_, finite_domain);
                    if (a && b) shared_choices_.try_emplace(key, SharedChoice{merged, finite_domain,
                        joined.Zero.getZExtValue(), joined.One.getZExtValue()});
                }
                remember_base(at, a, b, merged, finite_domain);
            }
        }
        if (!merged && a && b && a == b) merged = a;
        std::array<bw::Expr, 8> byte_results{};
        bool partial = false, partial_unchanged = false;
        if (!merged)
            join_partial_bytes(at, left, right, a, b, joined, byte_results, partial, partial_unchanged);
        if (partial_unchanged) return false;
        // Unknown symbolic data widens to bit facts; finite pointer alternatives
        // retain whole-word expressions until their finite-set bound is exceeded.
        left_.store.write_bits(at, joined, "guest CFG join");
        if (merged && !joined.isConstant())
            left_.symbolic_bytes.assign_range(at, 8, [&](unsigned i) {
                return SymbolicByte{merged.raw(), i * 8};
            });
        else if (partial) for (unsigned byte = 0; byte < 8; ++byte)
            if (byte_results[byte] && !byte_results[byte].value())
                left_.symbolic_bytes[at + byte] = {byte_results[byte].raw(), 0};
        if (!finite_domain.empty() && !joined.isConstant()) left_.joined_words[at] = std::move(finite_domain);
        return true;
    }

    MutableStoreLayers<SymbolicBytes> left_;
    const StoreLayers<SymbolicBytes> &right_;
    SymbolicArena &arena_;
    unsigned finite_word_values_;
    const std::function<bool(std::uint64_t)> *pointer_like_;
    unsigned data_word_values_;
    bool drop_bindings_;
    bool full_scan_;
    // Roots are immutable, including failed bounded traversals. Kept local to
    // the join so it cannot grow across recovered states.
    std::map<std::uint64_t, std::optional<std::vector<bw::Expr>>> input_symbol_cache_;
    // Both operand IDs identify the original path values, not just their finite
    // images. Reused only within this join and with identical bounds.
    std::map<std::pair<std::uint64_t, std::uint64_t>, SharedChoice> shared_choices_;
    std::vector<FunctionalBase> functional_bases_;
    // (aligned word, root expression) pairs of left_'s symbolic bytes,
    // collected on the first forget_shared_inputs query. That query can come
    // from join_word, so words joined before it already show their joined roots.
    std::optional<std::vector<std::pair<std::uint64_t, std::uint64_t>>> stored_word_roots_;
    std::map<std::pair<std::uint64_t, std::uint64_t>, bool> dependency_checks_;
};

#else

// Byte-level concrete and known-bit widening used in builds without bitwright:
// intersects each differing byte's known bits and drops unmatched symbolic slices.
template <class SymbolicBytes>
bool widen_bytes_without_symbolic(MutableStoreLayers<SymbolicBytes> &left,
                                  const StoreLayers<SymbolicBytes> &right,
                                  const std::set<std::uint64_t> &addresses) {
    bool changed = false;
    for (auto at : addresses) {
        const auto left_bits = left.store.read_bits(at, 1), right_bits = right.store.read_bits(at, 1);
        const auto joined = left_bits.intersectWith(right_bits);
        const auto a = left.symbolic_bytes.find(at);
        const auto b = right.symbolic_bytes.find(at);
        const bool same_expression = a != left.symbolic_bytes.end() && b != right.symbolic_bytes.end() &&
            left.symbolic_arena == right.symbolic_arena && a->second.expression == b->second.expression &&
            a->second.offset == b->second.offset;
        if (joined == left_bits && (left_bits.isConstant() || a == left.symbolic_bytes.end() || same_expression))
            continue;
        left.store.write_bits(at, joined, "guest CFG join");
        changed = true;
    }
    return changed;
}

#endif

// Drops any path-local fact table (checked predicates, bindings, bit masks, or
// read-index domains) on which the two predecessors disagree so one-sided path
// constraints never leak into the joined state.
template <class Table>
bool drop_if_disagree(Table &mine, const Table &theirs) {
    if (mine != theirs && !mine.empty()) {
        mine.clear();
        return true;
    }
    return false;
}

} // namespace

bool ByteStore::widen_with(const ByteStore &other, unsigned finite_word_values,
                           const std::function<bool(std::uint64_t)> *pointer_like,
                           unsigned data_word_values) {
    if (!finite_word_values || finite_word_values > 256)
        throw std::invalid_argument("finite word value limit must be in 1..256");
    if (!data_word_values || data_word_values > finite_word_values)
        throw std::invalid_argument("data word value limit must be in 1..finite word value limit");
    // Past both incoming paths' time-stamp reads, so a later read on the
    // joined path is new to both. This is not a loss of precision.
    timestamp_reads_ = std::max(timestamp_reads_, other.timestamp_reads_);

    using SymbolicBytes = decltype(symbolic_bytes_);
    MutableStoreLayers<SymbolicBytes> left_layers{
        *this, written_, unknown_, partial_, symbolic_bytes_, joined_words_,
        symbolic_bindings_, symbolic_masks_, symbolic_arena_, loader_imports_};
    const StoreLayers<SymbolicBytes> right_layers{
        other, other.written_, other.unknown_, other.partial_, other.symbolic_bytes_, other.joined_words_,
        other.symbolic_bindings_, other.symbolic_masks_, other.symbolic_arena_};

    const bool drop_bindings = (symbolic_bindings_ != other.symbolic_bindings_ && !symbolic_bindings_.empty()) ||
        (symbolic_masks_ != other.symbolic_masks_ && !symbolic_masks_.empty());
    // Must be computed before initializing symbolic_arena_ from other: a null
    // left arena paired with a non-null right arena requires a full scan.
    const bool full_scan = symbolic_arena_ != other.symbolic_arena_ || drop_bindings;
    const auto addresses = collect_candidate_addresses(left_layers.view(), right_layers, full_scan);

    bool changed = false;
    changed |= std::erase_if(loader_imports_, [&](auto slot) {
        return !other.loader_imports_.contains(slot);
    }) != 0;

#if TAROO_HAS_BITWRIGHT
    if (!symbolic_arena_) symbolic_arena_ = other.symbolic_arena_;
    if (!symbolic_arena_) symbolic_arena_ = std::make_shared<SymbolicArena>();
    WordJoiner<SymbolicBytes> joiner(left_layers, right_layers, *symbolic_arena_, finite_word_values,
                                     pointer_like, data_word_values, drop_bindings, full_scan);
    changed |= joiner.run(addresses);
#else
    (void)pointer_like;
    changed |= widen_bytes_without_symbolic(left_layers, right_layers, addresses);
#endif

    changed |= drop_if_disagree(symbolic_checked_predicates_, other.symbolic_checked_predicates_);
    changed |= drop_if_disagree(symbolic_bindings_, other.symbolic_bindings_);
    changed |= drop_if_disagree(symbolic_masks_, other.symbolic_masks_);
    changed |= drop_if_disagree(symbolic_indices_, other.symbolic_indices_);
    return changed;
}

} // namespace taroo::devirt
