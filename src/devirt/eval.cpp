// The partial evaluator behind taroo::devirt::evaluate (see eval.hpp).
//
// The file has two halves:
//   - ByteStore: guest memory and the CPU State as layered per-byte tables
//     (concrete bytes, unknown bytes with provenance, known bits, symbolic
//     slices) over the read-only image, plus the path's facts. widen_with is
//     the monotone join the guest-CFG walk uses at control-flow merges;
//     begin_semantic_block restarts a store as a block's entry state.
//   - Evaluator: one run over one lifted region (`i64 @(ptr state, ptr mem)`).
//     It walks the unoptimized IR block by block and gives every SSA value a
//     concrete APInt, LLVM known bits, or (with bitwright) an expression.
//     __taroo_read_N/__taroo_write_N calls are guest memory accesses; plain
//     loads and stores are State (register) or compiler-local traffic. What it
//     cannot decide (a branch on guest data, a symbolic address or target) ends
//     the run with a fork the caller replays with EvalOptions choices.

#include "taroo/devirt/eval.hpp"
#include "provenance.hpp"
#include "native_entry.hpp"

#include "taroo/arch/register_file.hpp"
#include "symbolic.hpp"

#include <llvm/IR/Constants.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/ADT/MapVector.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Operator.h>

#include <algorithm>
#include <ranges>
#include <format>
#include <set>
#include <stdexcept>
#include <chrono>
#include <exception>
#include <deque>
#include <mutex>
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
    (void)at; (void)bytes;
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
    std::map<std::uint64_t, std::vector<std::uint64_t>> entry_domains;
    if (retain_finite_domains) {
        for (const auto &[at, values] : joined_words_) {
            if (entry_domains.size() == 256) break;
            if (!values.empty() && values.size() <= finite_word_values && !read(at, 8))
                entry_domains.emplace(at, values);
        }
#if TAROO_HAS_BITWRIGHT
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
#endif
    }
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

bool ByteStore::widen_with(const ByteStore &other, const ByteStoreJoinWatch *watch,
                          ByteStoreAllocationDiagnostic *allocations, unsigned finite_word_values,
                          const std::function<bool(std::uint64_t)> *pointer_like,
                          unsigned data_word_values) {
    if (!finite_word_values || finite_word_values > 256)
        throw std::invalid_argument("finite word value limit must be in 1..256");
    if (!data_word_values || data_word_values > finite_word_values)
        throw std::invalid_argument("data word value limit must be in 1..finite word value limit");
    if (allocations) *allocations = {};
    // Past both incoming paths' time-stamp reads, so a later read on the
    // joined path is new to both. This is not a loss of precision.
    timestamp_reads_ = std::max(timestamp_reads_, other.timestamp_reads_);
    std::set<std::uint64_t> addresses;
    auto gather = [&](const ByteStore &store) {
        for (const auto &[at, unused] : store.written_) addresses.insert(at);
        for (const auto &[at, unused] : store.unknown_) addresses.insert(at);
        for (const auto &[at, unused] : store.symbolic_bytes_) addresses.insert(at);
    };
#if TAROO_HAS_BITWRIGHT
    // Joins dominate long loops, and most of a revisited state is unchanged.
    // Copies share pages until written: a word whose bytes lie on pages both
    // stores share is identical in both, and the word join below leaves an
    // identical word unchanged unless bindings or masks re-specialize every
    // expression, or the arenas differ (equal IDs, different expressions).
    const bool full_scan = symbolic_arena_ != other.symbolic_arena_ ||
        (symbolic_bindings_ != other.symbolic_bindings_ && !symbolic_bindings_.empty()) ||
        (symbolic_masks_ != other.symbolic_masks_ && !symbolic_masks_.empty());
    if (full_scan) {
        gather(*this);
        gather(other);
    } else {
        auto unshared = [&](const auto &mine, const auto &theirs) {
            mine.for_each_unshared_page(theirs, [&](std::uint64_t page) {
                for (unsigned word = 0; word < 64; word += 8) addresses.insert(page + word);
            });
        };
        unshared(written_, other.written_);
        unshared(unknown_, other.unknown_);
        unshared(partial_, other.partial_);
        unshared(symbolic_bytes_, other.symbolic_bytes_);
    }
#else
    gather(*this);
    gather(other);
#endif
    bool changed = false;
    changed |= std::erase_if(loader_imports_, [&](auto slot) {
        return !other.loader_imports_.contains(slot);
    }) != 0;
#if TAROO_HAS_BITWRIGHT
    // Join aligned words as a unit. Independent byte masks lose correlations
    // between the bytes of a saved VIP or stack pointer and invent addresses.
    // Different words retain independent domains unless both predecessor
    // expressions prove they are equal. Equal value sets alone prove no
    // correlation, but duplicated VM operands must remain duplicated.
    if (!symbolic_arena_) symbolic_arena_ = other.symbolic_arena_;
    if (!symbolic_arena_) symbolic_arena_ = std::make_shared<SymbolicArena>();
    auto &arena = *symbolic_arena_;
    if (allocations) allocations->nodes_before = allocations->nodes_after = arena.context.size();
    auto measured = [&](ByteStoreAllocationDiagnostic::Stage stage, auto &&operation) {
        if (!allocations) return operation();
        return allocations->measure(stage, [&] { return arena.context.size(); }, operation);
    };
    using Allocation = ByteStoreAllocationDiagnostic;
    auto word_expr = [&](const ByteStore &store, std::uint64_t at, bw::Expr *raw,
                         Allocation::Operand operand) -> bw::Expr {
        if (allocations) allocations->last_operand = operand;
        bool concrete = false;
        auto result = measured(Allocation::Reconstruct, [&]() -> bw::Expr {
            if (auto value = store.read(at, 8)) {
                concrete = true;
                return arena.context.constant(64, *value);
            }
            if (store.symbolic_arena_ != symbolic_arena_) return {};
            // Known concrete bytes can coexist with the symbolic root written
            // for this entire word. Reuse that root only when every byte still
            // belongs to it; partial writes/forgets invalidate this ownership.
            if (auto first = store.symbolic_bytes_.find(at); first != store.symbolic_bytes_.end() &&
                first->second.offset == 0) {
                const auto root = arena.context.wrap(first->second.expression);
                bool owns_word = root.width() == 64;
                for (unsigned i = 1; owns_word && i < 8; ++i) {
                    const auto next = store.symbolic_bytes_.find(at + i);
                    owns_word = next != store.symbolic_bytes_.end() &&
                        next->second.expression == first->second.expression && next->second.offset == i * 8;
                }
                if (owns_word) return root;
            }
            bw::Expr result;
            for (unsigned i = 0; i < 8;) {
                bw::Expr part;
                unsigned bytes = 1;
                if (auto value = store.read(at + i, 1)) part = arena.context.constant(8, *value);
                else if (auto found = store.symbolic_bytes_.find(at + i); found != store.symbolic_bytes_.end()) {
                    const auto first = found->second;
                    while (i + bytes < 8 && !store.read(at + i + bytes, 1)) {
                        const auto next = store.symbolic_bytes_.find(at + i + bytes);
                        if (next == store.symbolic_bytes_.end() || next->second.expression != first.expression ||
                            next->second.offset != first.offset + bytes * 8) break;
                        ++bytes;
                    }
                    part = arena.context.wrap(first.expression).extract(first.offset, bytes * 8);
                } else return {};
                result = result ? part.concat(result) : part;
                i += bytes;
            }
            return result;
        });
        // Concrete words formerly returned before specialization/simplification.
        if (!result || concrete) { if (raw) *raw = result; return result; }
        result = measured(Allocation::Specialize, [&] {
            return arena.specialize(result, store.symbolic_bindings_, store.symbolic_masks_);
        });
        if (raw) *raw = result;
        return measured(Allocation::Simplify, [&] { return arena.simplify(result); });
    };
    auto span_expr = [&](const ByteStore &store, std::uint64_t at, unsigned bytes) -> bw::Expr {
        if (auto concrete = store.read(at, bytes)) return arena.context.constant(bytes * 8, *concrete);
        if (store.symbolic_arena_ != symbolic_arena_) return {};
        bw::Expr result;
        for (unsigned i = 0; i < bytes; ++i) {
            bw::Expr part;
            if (auto concrete = store.read(at + i, 1)) part = arena.context.constant(8, *concrete);
            else if (auto found = store.symbolic_bytes_.find(at + i); found != store.symbolic_bytes_.end())
                part = arena.context.wrap(found->second.expression).extract(found->second.offset, 8);
            else return {};
            result = result ? part.concat(result) : part;
        }
        return arena.simplify(arena.specialize(result, store.symbolic_bindings_, store.symbolic_masks_));
    };
    auto scan_input_symbols = [&](bw::Expr root) -> std::optional<std::vector<bw::Expr>> {
        std::vector<bw::Expr> work{root}, inputs;
        std::set<std::uint64_t> seen;
        while (!work.empty()) {
            if (seen.size() == 256) return {};
            const auto current = work.back(); work.pop_back();
            if (!seen.insert(current.raw()).second) continue;
            if (current.kind() == bw::Kind::Symbol) inputs.push_back(current);
            for (auto child : current.children()) work.push_back(child);
        }
        return inputs;
    };
    // These roots are immutable, including failed bounded traversals. Keep
    // this cache local to the join so it cannot grow across recovered states.
    std::map<std::uint64_t, std::optional<std::vector<bw::Expr>>> input_symbol_cache;
    auto input_symbols = [&](bw::Expr root) -> const std::optional<std::vector<bw::Expr>> & {
        if (auto found = input_symbol_cache.find(root.raw()); found != input_symbol_cache.end()) return found->second;
        if (input_symbol_cache.size() == 256) input_symbol_cache.clear();
        return input_symbol_cache.emplace(root.raw(), scan_input_symbols(root)).first->second;
    };
    auto finite = [&](bw::Expr expression, const llvm::KnownBits &known)
        -> std::optional<std::vector<std::uint64_t>> {
        if (expression) return arena.finite(expression, finite_word_values);
        const auto unknown = ~(known.Zero | known.One);
        const auto count = unknown.popcount();
        if (count >= 32 || (std::uint64_t{1} << count) > finite_word_values) return std::nullopt;
        std::vector<std::uint64_t> values{known.One.getZExtValue()};
        for (unsigned bit = 0; bit < 64; ++bit) if (unknown[bit]) {
            const auto size = values.size();
            for (std::size_t i = 0; i < size; ++i) values.push_back(values[i] | (1ull << bit));
        }
        std::ranges::sort(values);
        return values;
    };
    auto choice_expr = [&](const std::vector<std::uint64_t> &values) {
        std::vector<bw::Expr> level;
        level.reserve(values.size());
        for (auto value : values) level.push_back(arena.context.constant(64, value));
        // One fresh bit per level selects within every pair. An odd final
        // element passes through unchanged, so every assignment still yields
        // a domain member and every member remains reachable. Bits are local
        // to this word construction; different words stay independent.
        while (level.size() > 1) {
            const auto selector = arena.context.fresh_symbol(1);
            std::vector<bw::Expr> next;
            next.reserve((level.size() + 1) / 2);
            for (std::size_t i = 0; i < level.size(); i += 2)
                next.push_back(i + 1 < level.size() ? selector.select(level[i + 1], level[i]) : level[i]);
            level = std::move(next);
        }
        return level.front();
    };
    struct SharedChoice {
        bw::Expr expression;
        std::vector<std::uint64_t> values;
        std::uint64_t zero, one;
    };
    // Both operand IDs identify the original path values, not just their
    // finite images. Reuse only within this join and with identical bounds.
    std::map<std::pair<std::uint64_t, std::uint64_t>, SharedChoice> shared_choices;
    struct FunctionalBase {
        std::uint64_t address;
        bw::Expr left, right, merged;
        std::vector<std::uint64_t> values;
    };
    std::vector<FunctionalBase> functional_bases;
    auto remember_base = [&](std::uint64_t at, bw::Expr a, bw::Expr b, bw::Expr merged,
                             const std::vector<std::uint64_t> &values) {
        // Packed operands may have a large fixed prefix and just one varying
        // bit. Bound cardinality, not magnitude; keep small counters first.
        if (!a || !b || !merged || values.size() < 2 || values.size() > 16) return;
        const auto found = std::ranges::find_if(functional_bases, [&](const auto &base) {
            return base.left == a && base.right == b;
        });
        if (found != functional_bases.end()) { *found = {at, a, b, merged, values}; return; }
        if (functional_bases.size() == 16) {
            if (values.back() > 256) return;
            const auto large = std::ranges::find_if(functional_bases, [](const auto &base) {
                return base.values.back() > 256;
            });
            if (large == functional_bases.end()) return;
            functional_bases.erase(large);
        }
        functional_bases.push_back({at, a, b, merged, values});
    };
    auto functional_choice = [&](std::uint64_t at, bw::Expr a, bw::Expr b,
                                  const std::vector<std::uint64_t> &domain) -> bw::Expr {
        if (functional_bases.empty()) return {};
        return measured(Allocation::Choice, [&]() -> bw::Expr {
            for (const auto &base : functional_bases | std::views::reverse) {
                if (base.address == at || base.values.size() < domain.size()) continue;
                const auto av = arena.finite_function(base.left, a), bv = arena.finite_function(base.right, b);
                if (!av || !bv) continue;
                auto function = *av;
                bool compatible = true;
                for (auto [x, y] : *bv) {
                    auto [found, inserted] = function.emplace(x, y);
                    if (!inserted && found->second != y) { compatible = false; break; }
                }
                if (!compatible || !std::ranges::all_of(base.values, [&](auto x) {
                    return function.contains(x) && std::ranges::binary_search(domain, function.at(x));
                })) continue;
                auto result = arena.context.constant(64, function.at(base.values.back()));
                for (std::size_t i = base.values.size() - 1; i-- > 0;)
                    result = base.merged.eq(base.merged.constant(base.values[i])).select(
                        arena.context.constant(64, function.at(base.values[i])), result);
                return result;
            }
            return {};
        });
    };
    // A VM register can be unchanged while a derived temporary is rejoined.
    // Identical expressions in both predecessors are stable anchors too.
    unsigned stable_base_work = 16;
    std::vector<std::pair<bool, std::uint64_t>> stable_candidates;
    for (const auto &[at, values] : joined_words_) {
        if (values.size() < 2 || values.size() > 16) continue;
        stable_candidates.emplace_back(values.back() > 256, at);
    }
    std::ranges::sort(stable_candidates);
    for (const auto &[large, at] : stable_candidates) {
        if (!stable_base_work--) break;
        const auto &values = joined_words_.at(at);
        const auto a = word_expr(*this, at, nullptr, Allocation::Left);
        const auto b = word_expr(other, at, nullptr, Allocation::Right);
        if (!a || a != b) continue;
        const auto complete = arena.finite(a, finite_word_values);
        if (complete && std::ranges::includes(values, *complete)) remember_base(at, a, b, a, values);
    }
    // (aligned word, root expression) pairs of this store's symbolic bytes,
    // collected on the first forget_shared_inputs query. That query can come
    // from the per-word join below, so words joined before it already show
    // their joined roots, not their pre-join ones.
    std::optional<std::vector<std::pair<std::uint64_t, std::uint64_t>>> stored_word_roots;
    std::map<std::pair<std::uint64_t, std::uint64_t>, bool> dependency_checks;
    auto may_depend = [&](std::uint64_t root, bw::Expr input) {
        const auto key = std::pair{root, input.raw()};
        if (auto found = dependency_checks.find(key); found != dependency_checks.end()) return found->second;
        std::vector<std::uint64_t> work{root};
        std::set<std::uint64_t> seen;
        bool result = false;
        while (!work.empty()) {
            const auto at = work.back(); work.pop_back();
            if (at < input.raw()) continue;
            if (at == input.raw() || seen.size() == 256) { result = true; break; }
            if (!seen.insert(at).second) continue;
            for (auto child : arena.context.wrap(at).children()) work.push_back(child.raw());
        }
        dependency_checks.emplace(key, result);
        return result;
    };
    auto forget_shared_inputs = [&](std::uint64_t address, bw::Expr before, bw::Expr incoming,
                                    unsigned subject_bit = UINT_MAX) {
        return measured(Allocation::Finite, [&]() {
        // Domain inclusion alone does not cover a predecessor that changes a
        // relation to another word. Inspect immutable symbolic dependencies;
        // only a complete proof of no shared input permits the scalar shortcut.
        std::vector<bw::Expr> work{before}, inputs;
        std::set<std::uint64_t> seen;
        while (!work.empty()) {
            if (seen.size() == 256) return true;
            const auto current = work.back(); work.pop_back();
            if (!seen.insert(current.raw()).second) continue;
            if (current.kind() == bw::Kind::Symbol) inputs.push_back(current);
            for (auto child : current.children()) work.push_back(child);
        }
        if (!stored_word_roots) {
            stored_word_roots.emplace();
            for (auto [byte_address, byte] : symbolic_bytes_) {
                const auto entry = std::pair{byte_address & ~7ull, byte.expression};
                if (stored_word_roots->empty() || stored_word_roots->back() != entry) stored_word_roots->push_back(entry);
            }
            std::ranges::sort(*stored_word_roots);
            stored_word_roots->erase(std::unique(stored_word_roots->begin(), stored_word_roots->end()), stored_word_roots->end());
        }
        for (auto [at, root] : *stored_word_roots) {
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
            const auto expression = arena.context.wrap(root);
            if (expression.width() > 64 || expression.width() % 8) return true;
            llvm::APInt affected(expression.width(), 0), stored(expression.width(), 0);
            std::optional<std::uint64_t> start;
            for (unsigned i = 0; i < 8; ++i) {
                const auto part = symbolic_bytes_.find(at + i);
                if (part == symbolic_bytes_.end() || part->second.expression != root) continue;
                const auto offset = part->second.offset;
                if (offset % 8 || offset + 8 > expression.width() || at + i < offset / 8) return true;
                stored |= llvm::APInt::getBitsSet(expression.width(), offset, offset + 8);
                start = at + i - offset / 8;
                if (subject_bit != UINT_MAX && at + i == address) stored.clearBit(offset + subject_bit);
            }
            for (auto input : inputs) {
                const auto mask = arena.dependent_bits(expression, input);
                if (!mask) return true;
                affected |= *mask;
            }
            affected &= stored;
            if (affected.isZero()) continue;
            if (!start || affected.popcount() > 16 || !incoming) return true;
            const unsigned bytes = expression.width() / 8;
            for (unsigned i = 0; i < bytes; ++i) {
                const auto part = symbolic_bytes_.find(*start + i);
                if (part == symbolic_bytes_.end() || part->second.expression != root || part->second.offset != i * 8) return true;
            }
            const auto old_value = arena.simplify(arena.specialize(expression, symbolic_bindings_, symbolic_masks_));
            const auto new_value = span_expr(other, *start, bytes);
            if (!new_value) return true;
            if (old_value == before && new_value == incoming && subject_bit == UINT_MAX) continue;
            for (unsigned bit = 0; bit < expression.width(); ++bit) if (affected[bit]) {
                const auto old_bit = arena.simplify(old_value.extract(bit, 1));
                const auto new_bit = arena.simplify(new_value.extract(bit, 1));
                const auto old_function = arena.finite_function(before, old_bit);
                const auto new_function = arena.finite_function(incoming, new_bit);
                if (!old_function || !new_function || !std::ranges::includes(*old_function, *new_function)) return true;
            }
        }
        return false;
        });
    };
    auto snapshot_bytes = [&](const ByteStore &store, std::uint64_t at, auto &out) {
        for (unsigned i = 0; i < 8; ++i) {
            const auto known = store.read_bits(at + i, 1);
            auto &byte = out[i];
            byte.value = store.read(at + i, 1);
            byte.known_zero = known.Zero.getZExtValue(); byte.known_one = known.One.getZExtValue();
            byte.source = std::string(store.source(at + i).substr(0, 160));
            if (auto def = store.symbolic_bytes_.find(at + i); def != store.symbolic_bytes_.end()) {
                byte.expression = SemanticExpression(store.symbolic_arena_, def->second.expression);
                byte.offset = def->second.offset;
            }
        }
    };
    std::vector<ByteStoreJoinRelatedWord> related_words;
    bool related_truncated = false;
    if (watch && watch->observe && watch->bytes) {
        std::set<std::uint64_t> seen;
        related_truncated = watch->related_addresses.size() > 16;
        for (std::size_t i = 0; i < std::min<std::size_t>(16, watch->related_addresses.size()); ++i) {
            const auto at = watch->related_addresses[i];
            if ((at & 7) || at > UINT64_MAX - 7 || !seen.insert(at).second) { related_truncated = true; continue; }
            auto &word = related_words.emplace_back();
            word.address = at;
            word.left = read_bits(at, 8); word.right = other.read_bits(at, 8);
            snapshot_bytes(*this, at, word.left_bytes); snapshot_bytes(other, at, word.right_bytes);
            auto domain = [&](const ByteStore &store, auto &out, auto &count) {
                if (auto found = store.joined_words_.find(at); found != store.joined_words_.end()) {
                    count = found->second.size();
                    out.assign(found->second.begin(), found->second.begin() + std::min<std::size_t>(16, found->second.size()));
                }
            };
            domain(*this, word.left_joined_values, word.left_joined_values_count);
            domain(other, word.right_joined_values, word.right_joined_values_count);
        }
    }
    const bool drop_bindings = (symbolic_bindings_ != other.symbolic_bindings_ && !symbolic_bindings_.empty()) ||
        (symbolic_masks_ != other.symbolic_masks_ && !symbolic_masks_.empty());
    std::set<std::uint64_t> words;
    for (auto at : addresses) words.insert(at & ~7ull);
    unsigned differing_words = 0;
    for (auto at : words) {
        bool different = read_bits(at, 8) != other.read_bits(at, 8);
        for (unsigned i = 0; i < 8 && !different; ++i) {
            const auto a = symbolic_bytes_.find(at + i), b = other.symbolic_bytes_.find(at + i);
            different = (a == symbolic_bytes_.end()) != (b == other.symbolic_bytes_.end()) ||
                (a != symbolic_bytes_.end() && b != other.symbolic_bytes_.end() &&
                    (a->second.expression != b->second.expression || a->second.offset != b->second.offset));
        }
        differing_words += different;
    }
    // Flags may precede the counter they describe in address order. Prepare
    // small finite bases before mutating any word, then reuse those exact
    // choices when their own words are processed.
    // Candidate words one join analyses as functional bases; bounds the
    // finite-function work below.
    constexpr unsigned max_base_words = 32;
    // A word whose known bits leave at most this many bits free has at most
    // 2^4 = 16 values, so enumerating it as a base is cheap.
    constexpr unsigned max_cheap_free_bits = 4;
    unsigned base_work = max_base_words;
    std::vector<std::pair<bool, std::uint64_t>> base_candidates;
    for (auto at : words) {
        if (differing_words < 2 && !drop_bindings) break;
        const auto left_bits = read_bits(at, 8), right_bits = other.read_bits(at, 8);
        const auto cheap_finite = [](const auto &bits) {
            return (~(bits.Zero | bits.One)).popcount() <= max_cheap_free_bits;
        };
        if ((!cheap_finite(left_bits) && !joined_words_.contains(at)) ||
            (!cheap_finite(right_bits) && !other.joined_words_.contains(at))) continue;
        auto small = [at](const ByteStore &store, const auto &bits) {
            if (auto bound = store.joined_words_.find(at); bound != store.joined_words_.end())
                return bound->second.back() <= 256;
            return (~bits.Zero).ule(256);
        };
        base_candidates.emplace_back(!small(*this, left_bits) || !small(other, right_bits), at);
    }
    std::ranges::sort(base_candidates);
    for (const auto &[large, at] : base_candidates) {
        auto a = word_expr(*this, at, nullptr, Allocation::Left);
        auto b = word_expr(other, at, nullptr, Allocation::Right);
        if (!a || !b) continue;
        const auto av = measured(Allocation::Finite, [&] { return arena.finite(a, finite_word_values); });
        const auto bv = measured(Allocation::Finite, [&] { return arena.finite(b, finite_word_values); });
        if (!av || !bv) continue;
        std::set<std::uint64_t> values(av->begin(), av->end());
        values.insert(bv->begin(), bv->end());
        if (values.size() < 2 || values.size() > std::min(16u, pointer_like ? data_word_values : finite_word_values)) continue;
        if (!base_work--) break;
        const std::vector<std::uint64_t> domain(values.begin(), values.end());
        const auto left = read_bits(at, 8), joined = left.intersectWith(other.read_bits(at, 8));
        auto merged = a;
        if (drop_bindings || joined != left || !std::ranges::includes(*av, *bv) || forget_shared_inputs(at, a, b)) {
            merged = functional_choice(at, a, b, domain);
            if (!merged) merged = measured(Allocation::Choice, [&] { return choice_expr(domain); });
        }
        const auto key = std::pair{a.raw(), b.raw()};
        if (auto found = shared_choices.find(key); found != shared_choices.end() && found->second.values == domain &&
            found->second.zero == joined.Zero.getZExtValue() && found->second.one == joined.One.getZExtValue()) merged = found->second.expression;
        else shared_choices[key] = {merged, domain, joined.Zero.getZExtValue(), joined.One.getZExtValue()};
        remember_base(at, a, b, merged, domain);
    }
    // A word whose bytes are identical in both stores (same concrete byte, same
    // unknown/partial facts, same symbolic root and offset) is a no-op below
    // under the same conditions as a shared page; compare it byte by byte.
    auto identical = [&](std::uint64_t at) {
        for (unsigned i = 0; i < 8; ++i) {
            const auto byte = at + i;
            const auto w = written_.find(byte), ow = other.written_.find(byte);
            if ((w == written_.end()) != (ow == other.written_.end()) ||
                (w != written_.end() && w->second != ow->second)) return false;
            if (unknown_.contains(byte) != other.unknown_.contains(byte)) return false;
            const auto p = partial_.find(byte), op = other.partial_.find(byte);
            if ((p == partial_.end()) != (op == other.partial_.end()) ||
                (p != partial_.end() && p->second != op->second)) return false;
            const auto s = symbolic_bytes_.find(byte), os = other.symbolic_bytes_.find(byte);
            if ((s == symbolic_bytes_.end()) != (os == other.symbolic_bytes_.end())) return false;
            if (s != symbolic_bytes_.end() &&
                (s->second.expression != os->second.expression || s->second.offset != os->second.offset)) return false;
        }
        return true;
    };
    for (auto at : words) {
        if (allocations) allocations->word_address = at;
        if (!full_scan && identical(at)) continue;
        // A slot neither path has written still holds the loader's value in
        // both: rejoining it would only drop its import identity.
        if (loader_imports_.contains(at) && image_ && image_->pointer_bytes() == 8) continue;
        const auto left = read_bits(at, 8), right = other.read_bits(at, 8);
        auto joined = left.intersectWith(right);
        if (left.isConstant() && joined == left) continue;
        const bool watched = watch && watch->observe && watch->bytes &&
            (at <= watch->address ? watch->address - at < 8 : at - watch->address < watch->bytes);
        bool has_expression = false;
        for (unsigned i = 0; i < 8; ++i) has_expression |= symbolic_bytes_.contains(at + i);
        // A bit-fact-only word already covers the incoming state; constructing
        // and simplifying expressions cannot affect this existing join result.
        if (!drop_bindings && joined == left && !has_expression) continue;
        bw::Expr raw_a, raw_b;
        auto a = word_expr(*this, at, &raw_a, Allocation::Left),
             b = word_expr(other, at, &raw_b, Allocation::Right);
        if (!drop_bindings && joined == left && a && b && a == b) continue;
        if (allocations) allocations->last_operand = Allocation::Left;
        auto normalized_av = measured(Allocation::Finite, [&] { return finite(a, left); });
        if (allocations) allocations->last_operand = Allocation::Right;
        auto normalized_bv = measured(Allocation::Finite, [&] { return finite(b, right); });
        std::optional<std::vector<std::uint64_t>> raw_av, raw_bv;
        const bool raw_a_evaluated = raw_a && a && raw_a != a;
        const bool raw_b_evaluated = raw_b && b && raw_b != b;
        if (raw_a_evaluated) {
            if (allocations) allocations->last_operand = Allocation::Left;
            raw_av = measured(Allocation::Finite, [&] { return arena.finite(raw_a, finite_word_values); });
        }
        if (raw_b_evaluated) {
            if (allocations) allocations->last_operand = Allocation::Right;
            raw_bv = measured(Allocation::Finite, [&] { return arena.finite(raw_b, finite_word_values); });
        }
        auto stored_domain = [at](const ByteStore &store)
            -> std::optional<std::vector<std::uint64_t>> {
            if (auto found = store.joined_words_.find(at); found != store.joined_words_.end())
                return found->second;
            return std::nullopt;
        };
        const auto stored_av = stored_domain(*this), stored_bv = stored_domain(other);
        auto effective = [finite_word_values](auto normalized, const auto &raw, const auto &stored) {
            // Both expressions denote the same specialized word. Their finite
            // sets over-approximate it, so intersection retains every value.
            // Simplification can obscure a structural remainder certificate;
            // keep the raw bound when normalized inference has no result.
            auto intersect = [&](const auto &bound) {
                if (!bound) return;
                if (!normalized) normalized = bound;
                else std::erase_if(*normalized, [&](auto value) {
                    return !std::ranges::binary_search(*bound, value);
                });
            };
            intersect(raw);
            // Reconstructing separate slices can hide their shared selector
            // from finite analysis. The live whole-word certificate still
            // bounds those bytes, including across different arenas. Writes
            // invalidate it; path specialization can only restrict its image.
            intersect(stored);
            // There is no whole-state infeasibility representation here. Avoid
            // passing an empty set to choice_expr or discarding a predecessor.
            if (normalized && (normalized->empty() || normalized->size() > finite_word_values)) normalized.reset();
            return normalized;
        };
        auto av = effective(normalized_av, raw_av, stored_av), bv = effective(normalized_bv, raw_bv, stored_bv);
        if (!drop_bindings && joined_words_.contains(at) && bv && joined == left &&
            std::ranges::includes(joined_words_.at(at), *bv) &&
            (!a || a == b || ((!shared_choices.contains({a.raw(), b ? b.raw() : 0}) ||
                shared_choices.at({a.raw(), b ? b.raw() : 0}).expression == a) && !forget_shared_inputs(at, a, b)))) {
            remember_base(at, a, b, a, joined_words_.at(at));
            continue;
        }
        bw::Expr merged;
        std::vector<std::uint64_t> finite_domain;
        if (av && bv) {
            std::set<std::uint64_t> values(av->begin(), av->end());
            values.insert(bv->begin(), bv->end());
            // Loop data (counters, accumulators) gains nothing from a finite
            // union but one more unrolled iteration; pointers keep theirs.
            const bool pointers = !pointer_like || std::ranges::all_of(values, *pointer_like);
            if (values.size() <= (pointers ? finite_word_values : data_word_values)) {
                finite_domain.assign(values.begin(), values.end());
                if (allocations) allocations->last_operand = Allocation::Merged;
                const auto key = std::pair{a ? a.raw() : 0, b ? b.raw() : 0};
                if (a && b) if (auto found = shared_choices.find(key); found != shared_choices.end()) {
                    const auto &choice = found->second;
                    if (choice.values == finite_domain && choice.zero == joined.Zero.getZExtValue() &&
                        choice.one == joined.One.getZExtValue()) merged = choice.expression;
                }
                if (!merged) {
                    // Retain a relation only after exhaustive joint evaluation
                    // proves the same function in both predecessor states.
                    // The marginal sets alone never justify pairing values.
                    merged = functional_choice(at, a, b, finite_domain);
                    if (!merged) merged = measured(Allocation::Choice, [&] { return choice_expr(finite_domain); });
                    if (a && b) shared_choices.try_emplace(key, SharedChoice{merged, finite_domain,
                        joined.Zero.getZExtValue(), joined.One.getZExtValue()});
                }
                remember_base(at, a, b, merged, finite_domain);
            }
        }
        if (!merged && a && b && a == b) merged = a;
        std::array<bw::Expr, 8> byte_results{};
        bool partial = false, partial_unchanged = false;
        if (!merged) measured(Allocation::Choice, [&] {
            // No store writes occur during this word's partial merge. Cache
            // each side separately and discard the spans before write_bits.
            std::array<std::array<bw::Expr, 8>, 2> spans{};
            std::array<std::array<bool, 8>, 2> span_seen{};
            auto byte_span = [&](const ByteStore &store, unsigned byte) {
                const unsigned side = &store == this ? 0 : 1;
                if (!span_seen[side][byte]) {
                    spans[side][byte] = span_expr(store, at + byte, 1);
                    span_seen[side][byte] = true;
                }
                return spans[side][byte];
            };
            llvm::APInt affected = functional_bases.empty() ? llvm::APInt(64, 0) :
                (left.Zero & right.One) | (left.One & right.Zero);
            for (const auto &base : functional_bases) {
                for (const auto &[store, source] : {std::pair{static_cast<const ByteStore *>(this), base.left}, std::pair{&other, base.right}}) {
                    const auto &inputs = input_symbols(source);
                    if (!inputs) { affected.setAllBits(); break; }
                    const auto value = store == this ? a : b;
                    for (auto input : *inputs) {
                        if (value) {
                            const auto mask = arena.dependent_bits(value, input);
                            if (!mask) { affected.setAllBits(); break; }
                            affected |= *mask;
                        } else for (unsigned byte = 0; byte < 8; ++byte) {
                            const auto part = byte_span(*store, byte);
                            if (!part) continue;
                            const auto mask = arena.dependent_bits(part, input);
                            if (!mask) { affected.setAllBits(); break; }
                            affected |= mask->zext(64).shl(byte * 8);
                        }
                    }
                }
            }
            // The budget counts only bits that can require a merge. Stable
            // neighboring bytes may depend on a wide input also used by a
            // finite anchor, but they are kept verbatim below. Including them
            // can discard an unrelated finite field in an unaligned store.
            llvm::APInt changing(64, 0);
            for (unsigned byte = 0; byte < 8; ++byte) {
                const auto old_byte = byte_span(*this, byte);
                const auto new_byte = byte_span(other, byte);
                if (old_byte && new_byte && old_byte != new_byte)
                    changing |= llvm::APInt(64, 255).shl(byte * 8);
            }
            affected &= changing & ~(joined.Zero | joined.One);
            const bool bounded = affected.popcount() <= 16;
            std::vector<unsigned> packed_bytes;
            std::vector<bw::Expr> packed_values;
            for (unsigned byte = 0; byte < 8; ++byte) {
                const auto old_byte = byte_span(*this, byte);
                const auto new_byte = byte_span(other, byte);
                const auto definition = symbolic_bytes_.find(at + byte);
                const bool residual = definition != symbolic_bytes_.end() &&
                    arena.context.wrap(definition->second.expression).width() == 8 &&
                    arena.context.wrap(definition->second.expression).kind() != bw::Kind::Symbol;
                if (old_byte && old_byte == new_byte) {
                    byte_results[byte] = old_byte;
                } else if (bounded && (residual || !affected.extractBits(8, byte * 8).isZero()) && old_byte && new_byte) {
                    bw::Expr result;
                    for (unsigned bit = 0; bit < 8; ++bit) {
                        const auto old_bit = arena.simplify(old_byte.extract(bit, 1));
                        const auto new_bit = arena.simplify(new_byte.extract(bit, 1));
                        bw::Expr value;
                        if (old_bit == new_bit) value = old_bit;
                        else for (const auto &base : functional_bases | std::views::reverse) {
                            const auto old_function = arena.finite_function(base.left, old_bit);
                            const auto new_function = arena.finite_function(base.right, new_bit);
                            if (!old_function || !new_function) continue;
                            auto function = *old_function;
                            bool compatible = true;
                            for (auto [x, y] : *new_function) {
                                auto [found, inserted] = function.emplace(x, y);
                                if (!inserted && found->second != y) { compatible = false; break; }
                            }
                            if (!compatible || !std::ranges::all_of(base.values, [&](auto x) { return function.contains(x); })) continue;
                            value = arena.context.constant(1, function.at(base.values.back()));
                            for (std::size_t i = base.values.size() - 1; i-- > 0;)
                                value = base.merged.eq(base.merged.constant(base.values[i])).select(
                                    arena.context.constant(1, function.at(base.values[i])), value);
                            value = arena.simplify(value);
                            break;
                        }
                        if (!value) {
                            const auto av = arena.finite(old_bit, 2), bv = arena.finite(new_bit, 2);
                            if (av && bv && std::ranges::includes(*av, *bv) &&
                                !forget_shared_inputs(at + byte, old_bit, new_bit, bit)) value = old_bit;
                            else if (joined.Zero[byte * 8 + bit] || joined.One[byte * 8 + bit])
                                value = arena.context.constant(1, joined.One[byte * 8 + bit] ? 1 : 0);
                            else value = arena.context.fresh_symbol(1);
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
            const auto normalized = arena.simplify_many(packed_values);
            for (unsigned i = 0; i < packed_bytes.size(); ++i) byte_results[packed_bytes[i]] = normalized[i];
            for (unsigned byte = 0; byte < 8; ++byte) {
                if (byte_results[byte]) {
                    const auto facts = arena.known(byte_results[byte]);
                    joined.Zero |= facts.Zero.zext(64).shl(byte * 8);
                    joined.One |= facts.One.zext(64).shl(byte * 8);
                    partial |= !byte_results[byte].value();
                }
            }
            if (joined == left) {
                bool same = true;
                for (unsigned byte = 0; byte < 8 && same; ++byte) {
                    const auto old = symbolic_bytes_.find(at + byte);
                    if (byte_results[byte] && !byte_results[byte].value())
                        same = old != symbolic_bytes_.end() && old->second.expression == byte_results[byte].raw() && old->second.offset == 0;
                    // Reads cache constant expressions too. They do not make
                    // a byte with unchanged concrete facts a changed state.
                    else same = old == symbolic_bytes_.end() || read_bits(at + byte, 1).isConstant();
                }
                partial_unchanged = same;
            }
            return 0;
        });
        if (partial_unchanged) continue;
        std::optional<ByteStoreJoinObservation> observation;
        if (watched) {
            observation.emplace();
            auto &event = *observation;
            event.address = at;
            event.left = left; event.right = right; event.joined = joined;
            auto expression = [&](bw::Expr value) { return value ? SemanticExpression(symbolic_arena_, value.raw()) : SemanticExpression{}; };
            event.left_raw = expression(raw_a); event.left_normalized = expression(a);
            event.right_raw = expression(raw_b); event.right_normalized = expression(b);
            event.result = !joined.isConstant() ? expression(merged) : SemanticExpression{};
            event.left_values = av; event.right_values = bv; event.result_values = finite_domain;
            event.left_normalized_values = normalized_av; event.right_normalized_values = normalized_bv;
            event.left_raw_values = raw_av; event.right_raw_values = raw_bv;
            event.left_stored_values = stored_av; event.right_stored_values = stored_bv;
            event.left_raw_finite_evaluated = raw_a_evaluated; event.right_raw_finite_evaluated = raw_b_evaluated;
            event.related_words = related_words; event.related_words_truncated = related_truncated;
            event.drop_bindings = drop_bindings;
            event.left_expression_dropped = has_expression && !event.result && !joined.isConstant();
            event.finite_domain_dropped = (joined_words_.contains(at) || av.has_value()) && finite_domain.empty() && !joined.isConstant();
            event.decision = !finite_domain.empty() ? "finite_union" : merged ? "same_expression" : partial ? "partial_bits" : "bit_facts";
            snapshot_bytes(*this, at, event.left_bytes); snapshot_bytes(other, at, event.right_bytes);
        }
        // Unknown symbolic data widens to bit facts; finite pointer alternatives
        // retain whole-word expressions until their finite-set bound is exceeded.
        write_bits(at, joined, "guest CFG join");
        if (merged && !joined.isConstant())
            symbolic_bytes_.assign_range(at, 8, [&](unsigned i) {
                return SymbolicByte{merged.raw(), i * 8};
            });
        else if (partial) for (unsigned byte = 0; byte < 8; ++byte)
            if (byte_results[byte] && !byte_results[byte].value()) symbolic_bytes_[at + byte] = {byte_results[byte].raw(), 0};
        if (!finite_domain.empty() && !joined.isConstant()) joined_words_[at] = std::move(finite_domain);
        changed = true;
        if (observation) watch->observe(*observation);
    }
#else
    for (auto at : addresses) {
        const auto left = read_bits(at, 1), right = other.read_bits(at, 1);
        const auto joined = left.intersectWith(right);
        const auto a = symbolic_bytes_.find(at);
        const auto b = other.symbolic_bytes_.find(at);
        const bool same_expression = a != symbolic_bytes_.end() && b != other.symbolic_bytes_.end() &&
            symbolic_arena_ == other.symbolic_arena_ && a->second.expression == b->second.expression &&
            a->second.offset == b->second.offset;
        if (joined == left && (left.isConstant() || a == symbolic_bytes_.end() || same_expression)) continue;
        write_bits(at, joined, "guest CFG join");
        changed = true;
    }
#endif
    if (symbolic_checked_predicates_ != other.symbolic_checked_predicates_ && !symbolic_checked_predicates_.empty()) {
        symbolic_checked_predicates_.clear();
        changed = true;
    }
    if (symbolic_bindings_ != other.symbolic_bindings_ && !symbolic_bindings_.empty()) {
        symbolic_bindings_.clear();
        changed = true;
    }
    if (symbolic_masks_ != other.symbolic_masks_ && !symbolic_masks_.empty()) {
        symbolic_masks_.clear();
        changed = true;
    }
    if (symbolic_indices_ != other.symbolic_indices_ && !symbolic_indices_.empty()) {
        symbolic_indices_.clear();
        changed = true;
    }
    return changed;
}

std::string_view ByteStore::source(std::uint64_t address) const {
    auto it = unknown_.find(address);
    if (it == unknown_.end() || it->second == 0) return {};
    return sources_->lookup(it->second);
}

// A value on the evaluated path: a number, or not known.
using Val = std::optional<llvm::APInt>;

class Evaluator {
public:
    Evaluator(const llvm::Function &fn, const lift::StateLayout &layout, ByteStore &memory,
              const EvalOptions &options, const llvm::BasicBlock *native_entry = nullptr)
        : native_entry_(native_entry), fn_(fn), layout_(layout), memory_(memory), options_(options) {}

    Result<EvalResult> run() {
        if (options_.allocation_profile)
            options_.allocation_profile->nodes_before = options_.allocation_profile->nodes_after = memory_.symbolic_node_count();
        {
        AllocationScope allocation(memory_, options_.allocation_profile, EvalAllocationDiagnostic::Initialize);
#if TAROO_HAS_BITWRIGHT
        if (!memory_.symbolic_arena_) memory_.symbolic_arena_ = std::make_shared<SymbolicArena>();
        locals_.symbolic_arena_ = memory_.symbolic_arena_;
        out_.memory_trace_complete = options_.capture_semantics && options_.capture_memory_effects;
#endif
        // The State lives at a fixed place in the evaluator's address space,
        // so a getelementptr on it is just arithmetic.
        for (const auto &[reg, value] : options_.registers) {
            const std::uint64_t bytes = layout_.store_size_of(reg);
            memory_.write(options_.state_base + layout_.offset_of(reg),
                          static_cast<unsigned>(std::min<std::uint64_t>(bytes, 8)), value);
        }
        if (options_.return_address && options_.seed_return_address) {
            const std::uint32_t sp = layout_.registers().stack_pointer();
            if (auto at = memory_.read(options_.state_base + layout_.offset_of(sp), 8))
                memory_.write(*at, 8, *options_.return_address);
        }
        set(fn_.getArg(0), llvm::APInt(64, options_.state_base));
        // The memory token is not an address; nothing may dereference it.
        set(fn_.getArg(1), llvm::APInt(64, 0));
        }

        const llvm::BasicBlock *block = &fn_.getEntryBlock();
        const llvm::BasicBlock *from = nullptr;
        while (block != nullptr) {
            if (out_.steps >= options_.max_steps) {
                out_.stop = EvalStop::Budget;
                return finish();
            }
            auto next = step(*block, from);
            if (!next) return std::unexpected(next.error());
            const auto *successor = *next && !from && block == &fn_.getEntryBlock() && native_entry_
                ? native_entry_ : *next;
            from = block;
            block = successor;
        }
        return finish();
    }

private:
    const llvm::BasicBlock *native_entry_ = nullptr;
    class AllocationScope {
    public:
        AllocationScope(ByteStore &memory, EvalAllocationDiagnostic *profile,
                        EvalAllocationDiagnostic::Stage stage,
                        std::optional<EvalAllocationDiagnostic::InstructionRecord> instruction = {})
            : memory_(memory), profile_(profile), stage_(stage), instruction_(instruction) {
            if (!profile_) return;
            before_ = memory_.symbolic_node_count();
            exceptions_ = std::uncaught_exceptions();
            started_ = std::chrono::steady_clock::now();
            profile_->last_stage = stage;
            if (instruction_) profile_->last_instruction = instruction_;
        }
        ~AllocationScope() {
            if (!profile_) return;
            const auto after = memory_.symbolic_node_count();
            const auto delta = after - before_;
            auto &counter = profile_->stages[stage_];
            ++counter.calls;
            counter.nodes += delta;
            counter.peak_call_nodes = std::max(counter.peak_call_nodes, delta);
            counter.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
            profile_->nodes_after = after;
            const bool failed = std::uncaught_exceptions() > exceptions_;
            profile_->failed |= failed;
            if (instruction_) {
                instruction_->nodes_before = before_;
                instruction_->nodes_after = after;
                instruction_->failed = failed;
                ++profile_->instructions_observed;
                profile_->last_instruction = instruction_;
                profile_->retain(*instruction_);
            }
        }
    private:
        ByteStore &memory_;
        EvalAllocationDiagnostic *profile_;
        EvalAllocationDiagnostic::Stage stage_;
        std::optional<EvalAllocationDiagnostic::InstructionRecord> instruction_;
        std::uint64_t before_ = 0;
        int exceptions_ = 0;
        std::chrono::steady_clock::time_point started_;
    };

    Result<EvalResult> finish() {
        AllocationScope allocation(memory_, options_.allocation_profile, EvalAllocationDiagnostic::Finalize);
        out_.memory_trace_complete &= out_.semantic_gaps.empty() &&
            (out_.stop == EvalStop::Dispatch || out_.stop == EvalStop::Returned);
        const std::size_t count = layout_.registers().registers().size();
#if TAROO_HAS_BITWRIGHT
        if (options_.normalize_state_at_boundaries &&
            (out_.stop == EvalStop::Dispatch || out_.stop == EvalStop::Returned)) {
            for (std::uint32_t reg = 0; reg < count; ++reg) {
                const auto bytes = layout_.store_size_of(reg);
                if (!bytes || bytes > 64) continue;
                const auto at = options_.state_base + layout_.offset_of(reg);
                const auto first = memory_.symbolic_bytes_.lower_bound(at);
                // Avoid materializing untouched registers as fresh inputs.
                if (first == memory_.symbolic_bytes_.end() || first->first >= at + bytes) continue;
                const auto original = read_expression(at, static_cast<unsigned>(bytes));
                // The purpose is to compact carried expressions, not to spend
                // the solver budget proving every volatile register constant.
                // Address/branch resolution still uses the configured prover.
                const auto normalized = normalize(original, false);
                if (!normalized || normalized == original) continue;
                memory_.write_bits(at, arena().known(normalized), "normalized register state");
                write_expression(at, static_cast<unsigned>(bytes), normalized);
                // The representation changed, but every expression still denotes
                // the same bits under the already recorded path constraints.
                specialized_.clear();
                facts_.reset();
            }
        }
#endif
        for (std::uint32_t reg = 0; reg < count; ++reg) {
            const std::uint64_t bytes = layout_.store_size_of(reg);
            if (bytes == 0 || bytes > 8) continue; // a vector: not a number here
            const std::uint64_t at = options_.state_base + layout_.offset_of(reg);
#if TAROO_HAS_BITWRIGHT
            if (options_.capture_semantics && options_.capture_register_expressions)
                out_.register_expressions.emplace(reg, snapshot(read_expression(at, static_cast<unsigned>(bytes))));
            // Ordinary data stores keep expressions lazy. At the function
            // return, expose constants proved by those expressions as outputs,
            // just as address/branch resolution does during the walk.
            if (out_.stop == EvalStop::Returned && !memory_.read(at, static_cast<unsigned>(bytes)) &&
                memory_.symbolic_bytes_.contains(at)) {
                const auto expression = read_expression(at, static_cast<unsigned>(bytes));
                const auto known = arena().known_with_indices(expression, memory_.symbolic_indices_);
                if (known.isConstant()) memory_.write(at, static_cast<unsigned>(bytes), known.getConstant().getZExtValue());
            }
#endif
            if (auto value = memory_.read(at, static_cast<unsigned>(bytes)))
                out_.registers[reg] = *value;
            else if (std::string_view source = memory_.source(at); !source.empty())
                out_.symbolic_registers[reg] = std::string(source);
        }
        return out_;
    }

    llvm::KnownBits bits(const llvm::Value *value) {
        if (auto concrete = get(value)) return llvm::KnownBits::makeConstant(*concrete);
        if (auto it = partial_.find(value); it != partial_.end()) return it->second;
        return llvm::KnownBits(value->getType()->isIntegerTy()
                                   ? value->getType()->getIntegerBitWidth() : 64);
    }

    struct DivisionAssumption { const llvm::Value *condition; bool truth; };

    // Definedness (poison) analysis. It began with signed division, but it
    // decides for any LLVM value whether it is a defined machine value, before
    // that value may become an exact expression, a recorded path predicate, a
    // memory address or a dispatch target:
    //   - is_defined_value: no poison or undef reaches the value;
    //   - freezes_are_defined: every freeze the value depends on freezes a
    //     defined value, so the freeze cannot pick an arbitrary result;
    //   - value_excludes: the value can never equal a candidate, given its
    //     known bits and the select conditions assumed on the way to it.

    // Work budget of each of the two walks of one defined_machine_value query.
    static constexpr unsigned definedness_work = 1024;

    // No poison reaches `value`, and every freeze it depends on freezes a
    // defined value, so its expression denotes what the machine computes.
    bool defined_machine_value(const llvm::Value *value) {
        unsigned defined_work = definedness_work, freeze_work = definedness_work;
        return is_defined_value(value, defined_work) && freezes_are_defined(value, freeze_work);
    }

    bool is_defined_value(const llvm::Value *value, unsigned &work, unsigned depth = 0) {
        if (!work || depth > 24) return false;
        --work;
        if (llvm::isa<llvm::ConstantInt>(value)) return true;
        if (llvm::isa<llvm::PoisonValue, llvm::UndefValue>(value)) return false;
        const auto *inst = llvm::dyn_cast<llvm::Instruction>(value);
        if (!inst || inst->hasPoisonGeneratingMetadata() || inst->hasPoisonGeneratingReturnAttributes())
            return false;
        auto child = [&](const llvm::Value *v) { return is_defined_value(v, work, depth + 1); };
        if (llvm::isa<llvm::FreezeInst>(inst)) return true;
        // These are reads of concrete machine bits in the evaluator's model.
        if (llvm::isa<llvm::LoadInst>(inst)) return true;
        if (const auto *call = llvm::dyn_cast<llvm::CallInst>(inst)) {
            if (const auto *callee = call->getCalledFunction(); callee &&
                callee->getName().starts_with("__taroo_read_")) return true;
            if (const auto *intr = llvm::dyn_cast<llvm::IntrinsicInst>(call)) {
                switch (intr->getIntrinsicID()) {
                case llvm::Intrinsic::umin: case llvm::Intrinsic::umax:
                case llvm::Intrinsic::smin: case llvm::Intrinsic::smax:
                case llvm::Intrinsic::uadd_sat: case llvm::Intrinsic::usub_sat:
                case llvm::Intrinsic::fshl: case llvm::Intrinsic::fshr:
                case llvm::Intrinsic::bswap: case llvm::Intrinsic::bitreverse:
                case llvm::Intrinsic::ctpop:
                    for (const auto &arg : call->args()) if (!child(arg)) return false;
                    return true;
                case llvm::Intrinsic::ctlz: case llvm::Intrinsic::cttz: {
                    if (!child(call->getArgOperand(0))) return false;
                    const auto flag = get(call->getArgOperand(1));
                    return flag && (flag->isZero() || !bits(call->getArgOperand(0)).One.isZero());
                }
                default: break;
                }
            }
            return false;
        }
        if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(inst)) {
            if (!child(cast->getOperand(0))) return false;
            if (cast->getOpcode() == llvm::Instruction::ZExt)
                return !cast->hasNonNeg() || bits(cast->getOperand(0)).isNonNegative();
            return (cast->getOpcode() == llvm::Instruction::SExt ||
                    cast->getOpcode() == llvm::Instruction::Trunc) && !cast->hasPoisonGeneratingFlags();
        }
        if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(inst))
            return child(select->getCondition()) && child(select->getTrueValue()) && child(select->getFalseValue());
        if (const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(inst)) {
            if (!child(cmp->getOperand(0)) || !child(cmp->getOperand(1))) return false;
            if (!cmp->hasSameSign()) return true;
            const auto a = bits(cmp->getOperand(0)), b = bits(cmp->getOperand(1));
            return (a.isNonNegative() && b.isNonNegative()) || (a.isNegative() && b.isNegative());
        }
        if (const auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
            if (!child(bin->getOperand(0)) || !child(bin->getOperand(1))) return false;
            switch (bin->getOpcode()) {
            case llvm::Instruction::And: case llvm::Instruction::Xor:
                return true;
            case llvm::Instruction::Or:
                return !llvm::cast<llvm::PossiblyDisjointInst>(bin)->isDisjoint() ||
                       (bits(bin->getOperand(0)).Zero | bits(bin->getOperand(1)).Zero).isAllOnes();
            case llvm::Instruction::Add: case llvm::Instruction::Sub: case llvm::Instruction::Mul:
                return !bin->hasPoisonGeneratingFlags();
            case llvm::Instruction::Shl: case llvm::Instruction::LShr: case llvm::Instruction::AShr: {
                const auto a = bits(bin->getOperand(0)), b = bits(bin->getOperand(1));
                const auto width = a.getBitWidth();
                if (!b.getMaxValue().ult(width)) return false;
                const auto shift = b.getMaxValue().getLimitedValue();
                if (bin->getOpcode() == llvm::Instruction::Shl)
                    return (!bin->hasNoUnsignedWrap() || a.countMinLeadingZeros() >= shift) &&
                           (!bin->hasNoSignedWrap() || a.countMinSignBits() > shift);
                return !bin->isExact() || a.countMinTrailingZeros() >= shift;
            }
            default: break;
            }
        }
        return false;
    }

    bool freezes_are_defined(const llvm::Value *value, unsigned &work, unsigned depth = 0) {
        if (!work || depth > 24) return false;
        --work;
        const auto *inst = llvm::dyn_cast<llvm::Instruction>(value);
        if (!inst || llvm::isa<llvm::LoadInst>(inst)) return true;
        if (const auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(inst)) {
            unsigned defined_work = 512;
            if (!is_defined_value(freeze->getOperand(0), defined_work)) return false;
        }
        if (const auto *call = llvm::dyn_cast<llvm::CallInst>(inst)) {
            if (!llvm::isa<llvm::IntrinsicInst>(call)) return true;
            for (const auto &arg : call->args())
                if (!freezes_are_defined(arg, work, depth + 1)) return false;
            return true;
        }
        for (const auto &operand : inst->operands())
            if (!freezes_are_defined(operand, work, depth + 1)) return false;
        return true;
    }

    // Evaluate only constants, casts, comparisons and Boolean connectives under
    // a hypothetical bad input. A contradiction with a select's path condition
    // is an exact certificate; an unrecognized shape simply returns unknown.
    Val division_hypothesis(const llvm::Value *value, const llvm::Value *a,
                            const llvm::APInt &av, const llvm::Value *b,
                            const llvm::APInt &bv, unsigned &work, unsigned depth = 0) {
        if (!work || depth > 24) return std::nullopt;
        --work;
        if (value == a) return av;
        if (value == b) return bv;
        if (auto concrete = get(value)) return concrete;
        auto child = [&](const llvm::Value *v) {
            return division_hypothesis(v, a, av, b, bv, work, depth + 1);
        };
        if (const auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(value))
            return child(freeze->getOperand(0));
        if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(value)) {
            auto v = child(cast->getOperand(0));
            if (!v || !cast->getType()->isIntegerTy()) return std::nullopt;
            const auto width = cast->getType()->getIntegerBitWidth();
            switch (cast->getOpcode()) {
            case llvm::Instruction::Trunc: return v->trunc(width);
            case llvm::Instruction::ZExt: return v->zext(width);
            case llvm::Instruction::SExt: return v->sext(width);
            default: return std::nullopt;
            }
        }
        if (const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(value)) {
            auto x = child(cmp->getOperand(0)), y = child(cmp->getOperand(1));
            if (!x || !y) return std::nullopt;
            return llvm::APInt(1, llvm::ICmpInst::compare(*x, *y, cmp->getPredicate()));
        }
        if (const auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(value);
            bin && bin->getType()->isIntegerTy(1)) {
            auto x = child(bin->getOperand(0)), y = child(bin->getOperand(1));
            switch (bin->getOpcode()) {
            case llvm::Instruction::And:
                if ((x && x->isZero()) || (y && y->isZero())) return llvm::APInt(1, 0);
                if (x && y) return *x & *y;
                break;
            case llvm::Instruction::Or:
                if ((x && !x->isZero()) || (y && !y->isZero())) return llvm::APInt(1, 1);
                if (x && y) return *x | *y;
                break;
            case llvm::Instruction::Xor:
                if (x && y) return *x ^ *y;
                break;
            default: break;
            }
        }
        return std::nullopt;
    }

    bool value_excludes(const llvm::Value *value, const llvm::APInt &candidate,
                        std::vector<DivisionAssumption> &assumptions,
                        unsigned &work, unsigned depth = 0) {
        if (!work || depth > 24) return false;
        --work;
        const auto known = bits(value);
        if (!(known.Zero & candidate).isZero() || !(known.One & ~candidate).isZero())
            return true;
        for (const auto &assumption : assumptions) {
            unsigned condition_work = 64;
            auto hypothetical = division_hypothesis(assumption.condition, value, candidate,
                nullptr, candidate, condition_work);
            if (hypothetical && !hypothetical->isZero() != assumption.truth) return true;
        }
        if (const auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(value))
            return value_excludes(freeze->getOperand(0), candidate, assumptions, work, depth + 1);
        if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(value)) {
            if (cast->getOpcode() != llvm::Instruction::ZExt &&
                cast->getOpcode() != llvm::Instruction::SExt) return false;
            const auto width = cast->getOperand(0)->getType()->getIntegerBitWidth();
            const auto narrow = candidate.trunc(width);
            const auto extended = cast->getOpcode() == llvm::Instruction::ZExt
                ? narrow.zext(candidate.getBitWidth()) : narrow.sext(candidate.getBitWidth());
            if (extended != candidate) return true;
            return value_excludes(cast->getOperand(0), narrow, assumptions, work, depth + 1);
        }
        if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(value)) {
            assumptions.push_back({select->getCondition(), true});
            const auto yes = value_excludes(select->getTrueValue(), candidate, assumptions, work, depth + 1);
            assumptions.back().truth = false;
            const auto no = value_excludes(select->getFalseValue(), candidate, assumptions, work, depth + 1);
            assumptions.pop_back();
            return yes && no;
        }
        if (const auto *intr = llvm::dyn_cast<llvm::IntrinsicInst>(value)) {
            switch (intr->getIntrinsicID()) {
            case llvm::Intrinsic::umin: case llvm::Intrinsic::umax:
            case llvm::Intrinsic::smin: case llvm::Intrinsic::smax:
                // Min/max always returns one operand. No range approximation
                // or assumed independence between operands is needed here.
                return value_excludes(intr->getArgOperand(0), candidate, assumptions, work, depth + 1) &&
                       value_excludes(intr->getArgOperand(1), candidate, assumptions, work, depth + 1);
            default: break;
            }
        }
        return false;
    }

    bool signed_division_domain(const llvm::Value *a, const llvm::Value *b,
                                std::vector<DivisionAssumption> &assumptions,
                                unsigned &work, unsigned depth = 0) {
        if (!work || depth > 24) return false;
        --work;
        if (const auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(a))
            return signed_division_domain(freeze->getOperand(0), b, assumptions, work, depth + 1);
        if (const auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(b))
            return signed_division_domain(a, freeze->getOperand(0), assumptions, work, depth + 1);
        const auto width = a->getType()->getIntegerBitWidth();
        const auto minimum = llvm::APInt::getSignedMinValue(width);
        const auto minus_one = llvm::APInt::getAllOnes(width);
        const bool nonzero = value_excludes(b, llvm::APInt(width, 0), assumptions, work);
        bool overflow_excluded = value_excludes(a, minimum, assumptions, work) ||
                                 value_excludes(b, minus_one, assumptions, work);
        if (!overflow_excluded)
            for (const auto &assumption : assumptions) {
                unsigned condition_work = 64;
                auto hypothetical = division_hypothesis(assumption.condition, a, minimum,
                    b, minus_one, condition_work);
                if (hypothetical && !hypothetical->isZero() != assumption.truth) {
                    overflow_excluded = true;
                    break;
                }
            }
        if (nonzero && overflow_excluded) return true;
        // Guarded division is relational: split the divisor's selects and use
        // their exact Boolean conditions, never just intersect independent bits.
        if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(b)) {
            assumptions.push_back({select->getCondition(), true});
            const auto yes = signed_division_domain(a, select->getTrueValue(), assumptions, work, depth + 1);
            assumptions.back().truth = false;
            const auto no = signed_division_domain(a, select->getFalseValue(), assumptions, work, depth + 1);
            assumptions.pop_back();
            return yes && no;
        }
        return false;
    }

    bool signed_division_operands_defined(const llvm::BinaryOperator *bin) {
        // Check freeze hazards before any KnownBits exclusion: the evaluator's
        // ordinary bit propagation cannot certify facts beneath a potentially
        // poison freeze, whose result may be any value of the full result type.
        unsigned freeze_work = 1024;
        if (!freezes_are_defined(bin->getOperand(0), freeze_work) ||
            !freezes_are_defined(bin->getOperand(1), freeze_work)) return false;
        unsigned defined_work = 1024;
        return is_defined_value(bin->getOperand(0), defined_work) &&
               is_defined_value(bin->getOperand(1), defined_work);
    }

    bool count_zero_defined(const llvm::CallInst *call) {
        // Count-zero is total only when is_zero_poison is false. Check machine
        // value definedness before using any facts that might cross a freeze.
        if (call->hasPoisonGeneratingMetadata()) return false;
        const auto *operand = call->getArgOperand(0);
        if (!defined_machine_value(operand)) return false;
        const auto flag = get(call->getArgOperand(1));
        if (!flag) return false;
        if (!flag->isZero()) {
            std::vector<DivisionAssumption> assumptions;
            unsigned work = 256;
            if (!value_excludes(operand,
                llvm::APInt(operand->getType()->getIntegerBitWidth(), 0), assumptions, work)) return false;
        }
        // LLVM can infer a narrow count range from a forced one bit. Keep the
        // annotation only after proving every possible count lies inside it;
        // an invalid range still makes this intrinsic's result opaque.
        const auto known = bits(operand);
        const auto width = known.getBitWidth();
        const bool leading = call->getCalledFunction()->getIntrinsicID() == llvm::Intrinsic::ctlz;
        const unsigned minimum = leading ? known.Zero.countLeadingOnes() : known.Zero.countTrailingOnes();
        unsigned maximum = leading ? known.One.countLeadingZeros() : known.One.countTrailingZeros();
        if (!flag->isZero()) maximum = std::min(maximum, width - 1);
        for (const auto &attribute : call->getAttributes().getRetAttrs()) {
            if (attribute.hasAttribute(llvm::Attribute::NoUndef)) continue;
            if (!attribute.hasAttribute(llvm::Attribute::Range)) return false;
            const auto &range = attribute.getValueAsConstantRange();
            for (unsigned count = minimum; count <= maximum; ++count)
                if (!range.contains(llvm::APInt(width, count))) return false;
        }
        return true;
    }

    bool signed_division_defined(const llvm::BinaryOperator *bin) {
        if (!signed_division_operands_defined(bin)) return false;
        std::vector<DivisionAssumption> assumptions;
        unsigned work = 256;
        if (!signed_division_domain(bin->getOperand(0), bin->getOperand(1), assumptions, work)) return false;
        if (bin->getOpcode() == llvm::Instruction::SDiv && bin->isExact()) {
            const auto a = get(bin->getOperand(0)), b = get(bin->getOperand(1));
            // An exact quotient additionally requires zero remainder. Recognize
            // only certified cases; unknown divisibility stays opaque.
            return (a && a->isZero()) || (b && (b->isOne() || b->isAllOnes())) ||
                   (a && b && a->srem(*b).isZero());
        }
        return true;
    }

    void set_bits(const llvm::Value *value, llvm::KnownBits known) {
#if TAROO_HAS_BITWRIGHT
        expressions_.erase(value);
#endif
        values_[value] = known.isConstant() ? Val(known.getConstant()) : std::nullopt;
        partial_.insert_or_assign(value, std::move(known));
    }

    void set(const llvm::Value *value, Val of) {
        if (!of && value->getType()->isIntegerTy()) {
            set_bits(value, infer_bits(value));
#if TAROO_HAS_BITWRIGHT
            if (!get(value)) {
                // Built from specialized operands, a specialized memory read or a
                // fresh leaf: already a fixed point of the current bindings.
                auto e = build_expression(value);
                expressions_[value] = e;
                if (e && !(memory_.symbolic_bindings_.empty() && memory_.symbolic_masks_.empty())) {
                    specialized_.emplace(e.raw(), e);
                    arena().mark_fixed(e, facts());
                }
            }
#endif
            return;
        }
#if TAROO_HAS_BITWRIGHT
        expressions_.erase(value);
#endif
        partial_.erase(value);
        values_[value] = std::move(of);
    }

#if TAROO_HAS_BITWRIGHT
    SymbolicArena &arena() { return *memory_.symbolic_arena_; }

    SemanticExpression snapshot(bw::Expr value) {
        return value ? SemanticExpression(memory_.symbolic_arena_, value.raw()) : SemanticExpression{};
    }

    // A pure LLVM round trip of `value` (normalize_expression_llvm), then,
    // with prove_constants, solver-proved constant substitution; repeated for
    // up to constant_proof_rounds while it keeps changing the expression.
    bw::Expr normalize(bw::Expr value, bool try_proof = true) {
        const bool prove = options_.prove_constants && try_proof;
        const auto rounds = prove ? std::max(1u, options_.constant_proof_rounds) : 1u;
        for (unsigned round=0; round<rounds; ++round) {
            const auto original = value;
            value = normalize_expression_llvm(arena(),value);
            if (prove)
                value = prove_expression_constants(arena(),value,options_.constant_proofs,
                                                    options_.constant_root_timeout_ms,
                                                    options_.constant_proof_cache);
            if (!value || value.value() || value == original) break;
        }
        return value;
    }

    // Specialization substitutes every path binding and mask through the whole
    // operand DAG; operands are revisited many times while a handler grows its
    // expressions. Results are memoized until the bindings or masks change
    // (constrain()). A specialized value is a fixed point: its bound inputs are
    // replaced and its masked inputs shielded.
    bw::Expr specialize(bw::Expr value) {
        if (!value) return value;
        if (memory_.symbolic_bindings_.empty() && memory_.symbolic_masks_.empty()) return value;
        if (auto found = specialized_.find(value.raw()); found != specialized_.end()) return found->second;
        auto result = arena().specialize(value, memory_.symbolic_bindings_, memory_.symbolic_masks_);
        specialized_.emplace(value.raw(), result);
        specialized_.emplace(result.raw(), result);
        return result;
    }

    void constrain(bw::Expr root, std::uint64_t chosen) {
        arena().constrain_address(root, chosen, memory_.symbolic_masks_);
        specialized_.clear();
        facts_.reset();
    }

    // Exact, defined path equalities include Boolean branches and selected
    // indexed addresses. Keep their original expression as proof evidence;
    // do not substitute an equality into itself when testing a candidate.
    void record_checked_predicate(const llvm::Value *value, bw::Expr root, std::uint64_t expected) {
        if (!root || root.width() > 64 || memory_.symbolic_checked_predicates_.size() >= 32) return;
        if (snapshot(root).exact() && defined_machine_value(value))
            memory_.symbolic_checked_predicates_.emplace_back(root.raw(), expected);
    }

    // Called only after the complete branch condition has exact, nonpoison
    // semantics. A taken equality (or untaken inequality) proves the operand's
    // bit pattern; the opposite branch does not prove any particular value.
    void constrain_branch_equality(const llvm::Value *value, bw::Expr condition, bool take) {
        const auto node = condition.node();
        if (condition.width() != 1 || node.kind != bw::Kind::Compare) return;
        const auto op = static_cast<bw::CmpOp>(node.op);
        if (!((op == bw::CmpOp::Eq && take) || (op == bw::CmpOp::Ne && !take))) return;
        auto operand = node.children[0], constant = node.children[1];
        if (!constant.value()) std::swap(operand, constant);
        const auto literal = constant.value();
        if (!literal || operand.value() || operand.width() > 64 ||
            operand.width() != constant.width()) return;
        const auto chosen = SymbolicArena::integer(*literal).getZExtValue();
        // Keep this derived equality separately from the Boolean predicate so
        // candidate checks can reconstruct only certified inverse constraints.
        record_checked_predicate(value, operand, chosen);
        constrain(operand, chosen);
    }

    bool candidate_contradicts_branch(bw::Expr address, std::uint64_t candidate) {
        if (!address || address.width() != 64 || memory_.symbolic_bindings_.size() > 256) return false;
        const auto &predicates = memory_.symbolic_checked_predicates_;
        if (predicates.empty()) return false;
        SymbolicArena::Masks certified_masks;
        for (auto [id, expected] : predicates)
            arena().constrain_address(arena().context.wrap(id), expected, certified_masks);
        auto base_masks = certified_masks;
        // Legacy address bindings can lack definedness evidence. They are not
        // proof inputs here. Nor may an equality substitute into itself.
        for (auto [id, expected] : predicates) base_masks.erase(id);
        SymbolicArena::Masks inferred;
        arena().constrain_address(address, candidate, inferred);
        for (const auto &[id, restriction] : inferred) {
            // Contradiction with a previously proved path bit is sufficient.
            if (auto found = certified_masks.find(id); found != certified_masks.end())
                if ((found->second.second ^ restriction.second) & found->second.first & restriction.first)
                    return true;
            auto &combined = base_masks[id];
            combined.second = (combined.second & ~restriction.first) | (restriction.second & restriction.first);
            combined.first |= restriction.first;
        }
        for (const auto &[id, expected] : predicates) {
            const auto condition = arena().context.wrap(id);
            if (!snapshot(condition).exact()) continue;
            const auto hypothetical = arena().specialize(condition, {}, base_masks);
            const auto known = arena().known(arena().simplify(hypothetical));
            if (known.isConstant() && known.getConstant().getZExtValue() != expected) return true;
        }
        return false;
    }

    void filter_branch_candidates(const llvm::Value *value, bw::Expr address,
                                  std::vector<std::uint64_t> &candidates) {
        if (memory_.symbolic_checked_predicates_.empty() || memory_.symbolic_bindings_.size() > 256) return;
        if (!address || !snapshot(address).exact() || !defined_machine_value(value)) return;
        std::erase_if(candidates, [&](auto candidate) { return candidate_contradicts_branch(address, candidate); });
    }

    bw::Expr fresh_expression(const llvm::KnownBits &known) {
        return arena().fresh(known);
    }

    // A Win64 call to `import` under its library contract: arguments in
    // rcx/rdx/r8/r9, [rsp] the return address. Afterwards rax holds the result,
    // the other volatile registers and status flags hold fresh call values,
    // DF is clear, the upper bits of xmm6-15 and all of zmm0-5/16-31 are fresh,
    // the return address is popped, and only the bytes the contract names
    // change. Returns false (the run stops at the import) when the contract
    // does not apply: an unknown function, or a non-concrete pointer or size.
    bool external_call(const image::Import &import, std::uint64_t slot, const llvm::Instruction &inst) {
        enum class Kind { Set, Copy, Compare, ReadOnlyResult, Opaque };
        Kind kind;
        // Opaque state functions: they write fixed-size objects through
        // pointer arguments (argument register, bytes) and nothing else. The
        // written bytes and the result are the call's values.
        static const std::map<std::string_view, std::vector<std::pair<std::string_view, unsigned>>> opaque{
            {"TlsSetValue", {}}, {"TlsGetValue", {}}, {"TlsFree", {}},
            {"GetSystemInfo", {{"rcx", 48}}}, {"GetNativeSystemInfo", {{"rcx", 48}}},
            {"QueryPerformanceFrequency", {{"rcx", 8}}}, {"QueryPerformanceCounter", {{"rcx", 8}}},
            {"GetSystemTimeAsFileTime", {{"rcx", 8}}},
            {"InitializeCriticalSection", {{"rcx", 40}}}, {"InitializeCriticalSectionAndSpinCount", {{"rcx", 40}}},
            {"EnterCriticalSection", {{"rcx", 40}}}, {"LeaveCriticalSection", {{"rcx", 40}}},
            {"DeleteCriticalSection", {{"rcx", 40}}}, {"TryEnterCriticalSection", {{"rcx", 40}}},
            {"AcquireSRWLockExclusive", {{"rcx", 8}}}, {"ReleaseSRWLockExclusive", {{"rcx", 8}}},
            {"AcquireSRWLockShared", {{"rcx", 8}}}, {"ReleaseSRWLockShared", {{"rcx", 8}}},
            {"WakeAllConditionVariable", {{"rcx", 8}}}, {"WakeConditionVariable", {{"rcx", 8}}},
            {"SleepConditionVariableSRW", {{"rcx", 8}, {"rdx", 8}}}};
        const auto opaque_outputs = opaque.find(import.name);
        if (opaque_outputs != opaque.end()) kind = Kind::Opaque;
        else if (import.name == "memset") kind = Kind::Set;
        else if (import.name == "memcpy" || import.name == "memmove") kind = Kind::Copy;
        else if (import.name == "memcmp") kind = Kind::Compare;
        else if (static const std::set<std::string_view> read_only{
                     "strlen", "wcslen", "strcmp", "strncmp", "_stricmp", "_strnicmp", "wcscmp", "wcsncmp",
                     "strchr", "strrchr", "strstr", "wcschr", "strspn", "strcspn", "strpbrk",
                     // Environment queries: no guest memory, the result is the call's.
                     "IsProcessorFeaturePresent", "IsThreadAFiber", "TlsAlloc", "GetCurrentThreadId",
                     "GetCurrentProcessId", "GetLastError", "GetTickCount"};
                 read_only.contains(import.name))
            kind = Kind::ReadOnlyResult;
        else return false;
        const auto &file = layout_.registers();
        auto slot_of = [&](std::string_view name) -> std::optional<std::uint64_t> {
            auto reg = file.find(name);
            if (!reg) return std::nullopt;
            return options_.state_base + layout_.offset_of(*reg);
        };
        for (std::string_view name : {"rax", "rcx", "rdx", "r8", "r9", "r10", "r11", "rsp", "df"})
            if (!slot_of(name)) return false;
        const auto rsp = memory_.read(*slot_of("rsp"), 8);
        if (!rsp) return false;
        const auto ret = memory_.read(*rsp, 8);
        if (!ret || !memory_.image() || !memory_.image()->is_mapped(*ret)) return false;
        auto concrete = [&](std::string_view name) { return memory_.read(*slot_of(name), 8); };
        auto value = [&](std::string_view name) { return read_expression(*slot_of(name), 8); };
        // Largest memory range a modelled library call may read or write.
        constexpr std::uint64_t max_bytes = 1u << 16;
        const auto a = concrete("rcx"), b = concrete("rdx"), n = concrete("r8");

        auto call = std::make_shared<SemanticExternalCall>();
        call->function = std::format("{}!{}", import.module, import.name);
        call->slot = slot;
        call->stack_pointer = *rsp;
        call->return_address = *ret;
        for (std::string_view name : {"rcx", "rdx", "r8", "r9"})
            call->arguments.emplace_back(std::string(name), snapshot(value(name)));
        const auto label = std::format("call{}", arena().external_calls++);
        auto call_value = [&](std::string_view what, const llvm::KnownBits &known) {
            auto e = arena().fresh(known);
            arena().call_values[e.raw()] = std::format("{}.{}", label, what);
            return e;
        };

        bw::Expr result;
        std::vector<std::pair<std::uint64_t, bw::Expr>> stores;
        switch (kind) {
        case Kind::Set: {
            if (!a || !n || *n > max_bytes) return false;
            const auto byte = value("rdx").extract(0, 8);
            for (std::uint64_t i = 0; i < *n; ++i) stores.emplace_back(*a + i, byte);
            call->writes.emplace_back(*a, *n);
            call->contract = "memset(dst, c, n): dst[0..n) = (uint8_t)c; returns dst";
            result = arena().constant(llvm::APInt(64, *a));
            break;
        }
        case Kind::Copy: {
            if (!a || !b || !n || *n > max_bytes) return false;
            // Every source byte as of the call, before any write: memmove,
            // and memcpy whenever memcpy is defined (disjoint ranges).
            for (std::uint64_t i = 0; i < *n; ++i) stores.emplace_back(*a + i, read_expression(*b + i, 1));
            call->reads.emplace_back(*b, *n);
            call->writes.emplace_back(*a, *n);
            call->contract = std::format("{}(dst, src, n): dst[0..n) = src[0..n) as of the call; returns dst",
                                         import.name);
            result = arena().constant(llvm::APInt(64, *a));
            break;
        }
        case Kind::Compare:
            if (!a || !b || !n || *n > max_bytes) return false;
            call->reads.emplace_back(*a, *n);
            call->reads.emplace_back(*b, *n);
            call->contract = "memcmp(a, b, n): reads a[0..n) and b[0..n); writes nothing; result is the call's";
            result = call_value("result", llvm::KnownBits(64));
            break;
        case Kind::Opaque: {
            unsigned index = 0;
            for (const auto &[reg, bytes] : opaque_outputs->second) {
                const auto at = concrete(reg);
                if (!at) return false;
                auto written = call_value(std::format("out{}", index++), llvm::KnownBits(bytes * 8));
                for (unsigned i = 0; i < bytes; ++i) stores.emplace_back(*at + i, written.extract(static_cast<std::uint16_t>(8 * i), 8));
                call->writes.emplace_back(*at, bytes);
            }
            call->contract = std::format("{}: writes only the objects its pointer arguments name (out<k>, in "
                                         "order); their bytes and the result are the call's", import.name);
            result = call_value("result", llvm::KnownBits(64));
            break;
        }
        case Kind::ReadOnlyResult:
            call->contract = std::format("{}: reads its string arguments through their terminators (the n "
                                         "variants: at most n characters); writes nothing; result is the call's",
                                         import.name);
            result = call_value("result", llvm::KnownBits(64));
            break;
        }

        // Every byte the call changes, guest memory and the State alike, is a
        // semantic write: a block that ends in the call has complete effects.
        auto assign = [&](std::uint64_t at, unsigned bytes, bw::Expr e) {
            if (options_.capture_semantics) out_.semantic_writes.push_back({at, bytes, snapshot(e)});
            if (auto constant = e.value(); constant && bytes <= 8) {
                memory_.write(at, bytes, SymbolicArena::integer(*constant).getZExtValue());
                return;
            }
            memory_.write_bits(at, arena().known(e), "external call");
            write_expression(at, bytes, e);
        };
        for (const auto &[at, byte] : stores) assign(at, 1, byte);
        assign(*slot_of("rax"), 8, result);
        call->result = snapshot(result);
        for (std::string_view name : {"rcx", "rdx", "r8", "r9", "r10", "r11"}) {
            auto clobbered = call_value(name, llvm::KnownBits(64));
            assign(*slot_of(name), 8, clobbered);
            call->clobbered.emplace_back(std::string(name), snapshot(clobbered));
        }
        for (std::string_view name : {"cf", "pf", "af", "zf", "sf", "of"}) {
            auto reg = file.find(name);
            if (!reg || layout_.store_size_of(*reg) != 1) continue;
            llvm::KnownBits flag(8);
            flag.Zero = llvm::APInt(8, 0xfe);
            auto clobbered = call_value(name, flag);
            assign(options_.state_base + layout_.offset_of(*reg), 1, clobbered);
            call->clobbered.emplace_back(std::string(name), snapshot(clobbered));
        }
        const auto df_bytes = static_cast<unsigned>(layout_.store_size_of(*file.find("df")));
        assign(*slot_of("df"), df_bytes, arena().constant(llvm::APInt(df_bytes * 8, 0)));
        for (unsigned i = 0; i < 32; ++i) {
            auto reg = file.find(std::format("zmm{}", i));
            if (!reg) continue;
            const auto at = options_.state_base + layout_.offset_of(*reg);
            const auto bytes = static_cast<unsigned>(layout_.store_size_of(*reg));
            if (bytes != 64) continue;
            const bool preserved_low = i >= 6 && i <= 15;
            auto high = call_value(std::format("zmm{}", i), llvm::KnownBits(preserved_low ? 384 : 512));
            auto after = preserved_low ? high.concat(read_expression(at, 16)) : high;
            assign(at, bytes, after);
            call->clobbered.emplace_back(std::format("zmm{}", i), snapshot(high));
        }
        assign(*slot_of("rsp"), 8, arena().constant(llvm::APInt(64, *rsp + 8)));

        if (options_.capture_semantics && options_.capture_memory_effects) {
            SemanticMemoryAccess event;
            event.address = *rsp;
            event.instruction = pc_of(inst);
            event.step = out_.steps;
            event.call = call;
            out_.memory_accesses.push_back(std::move(event));
        }
        out_.stop = EvalStop::Dispatch;
        out_.next = *ret;
        out_.import_slot = slot;
        out_.detail = std::format("external call {} returning to {:#x}", call->function, *ret);
        return true;
    }

    bw::Expr expression(const llvm::Value *value) {
        if (fp_format(value->getType())) {
            if (auto v = get(value)) return arena().constant(*v);
            if (auto it = expressions_.find(value); it != expressions_.end()) return specialize(it->second);
            return fresh_expression(llvm::KnownBits(value->getType()->getPrimitiveSizeInBits().getFixedValue()));
        }
        if (!value->getType()->isIntegerTy() || value->getType()->getIntegerBitWidth() > 512)
            return {};
        if (auto v = get(value)) return arena().constant(*v);
        if (auto it = expressions_.find(value); it != expressions_.end()) return specialize(it->second);
        // Unsupported operations get independent leaves, not fake semantics.
        return fresh_expression(bits(value));
    }

    void write_expression(std::uint64_t at, unsigned bytes, bw::Expr value) {
        write_expression(memory_, at, bytes, value);
    }

    void write_expression(ByteStore &store, std::uint64_t at, unsigned bytes, bw::Expr value) {
        if (!value) return;
        if (value.width() < bytes * 8) value = value.zext(static_cast<std::uint16_t>(bytes * 8));
        store.symbolic_bytes_.assign_range(at, bytes, [&](unsigned i) {
            return ByteStore::SymbolicByte{value.raw(), i * 8};
        });
    }

    bw::Expr read_expression(std::uint64_t at, unsigned bytes) {
        // The same specialization as semantic_value, under the cached facts.
        const auto stored = arena().context.wrap(memory_.semantic_value(at, bytes, false).id_);
        if (memory_.symbolic_bindings_.empty() && memory_.symbolic_masks_.empty()) return stored;
        return arena().specialize(stored, memory_.symbolic_bindings_, memory_.symbolic_masks_, facts());
    }

    bool sign_extended_width(bw::Expr value, unsigned narrow, unsigned depth = 0) {
        if (!value || !narrow || narrow > value.width() || depth > 8) return false;
        if (narrow == value.width()) return true;
        if (auto constant = value.value()) return SymbolicArena::integer(*constant).isSignedIntN(narrow);
        if (arena().known(value).countMinSignBits() > value.width() - narrow) return true;
        const auto node = value.node();
        if (node.kind == bw::Kind::Sext)
            return node.children[0].width() <= narrow ||
                   sign_extended_width(node.children[0], narrow, depth + 1);
        if (node.kind == bw::Kind::Extract && node.lo == 0)
            return sign_extended_width(node.children[0], narrow, depth + 1);
        auto sign_word = [&](bw::Expr high, bw::Expr low) {
            const auto h = high.node();
            if (high.width() != low.width() || h.kind != bw::Kind::Binary ||
                static_cast<bw::BinOp>(h.op) != bw::BinOp::AShr || h.children[0] != low)
                return false;
            const auto by = h.children[1].value();
            return by && SymbolicArena::integer(*by) == llvm::APInt(low.width(), low.width() - 1);
        };
        if (node.kind == bw::Kind::Concat && node.children[1].width() == narrow)
            return sign_word(node.children[0], node.children[1]);
        if (node.kind != bw::Kind::Binary || static_cast<bw::BinOp>(node.op) != bw::BinOp::Or ||
            value.width() != 2 * narrow) return false;
        // Raw CQO materialization: zext(x) | (zext(ashr(x,w-1)) << w).
        // The exact shared child identity is essential; a separate high word
        // with the same width or bit facts is not a sign-extension certificate.
        for (unsigned side = 0; side < 2; ++side) {
            const auto lo = node.children[side].node(), shift = node.children[1 - side].node();
            if (lo.kind != bw::Kind::Zext || lo.children[0].width() != narrow ||
                shift.kind != bw::Kind::Binary || static_cast<bw::BinOp>(shift.op) != bw::BinOp::Shl)
                continue;
            const auto by = shift.children[1].value();
            const auto hi = shift.children[0].node();
            if (!by || SymbolicArena::integer(*by) != llvm::APInt(value.width(), narrow) ||
                hi.kind != bw::Kind::Zext || hi.children[0].width() != narrow) continue;
            if (sign_word(hi.children[0], lo.children[0])) return true;
        }
        return false;
    }

    std::optional<bool> signed_quotient_fit_compare(const llvm::ICmpInst *cmp) {
        if ((cmp->getPredicate() != llvm::CmpInst::ICMP_EQ &&
             cmp->getPredicate() != llvm::CmpInst::ICMP_NE) || cmp->hasPoisonGeneratingAnnotations())
            return std::nullopt;
        for (unsigned side = 0; side < 2; ++side) {
            const auto *quotient = cmp->getOperand(side);
            const auto *extended = llvm::dyn_cast<llvm::SExtInst>(cmp->getOperand(1 - side));
            if (!extended || extended->hasPoisonGeneratingAnnotations()) continue;
            const auto *truncated = llvm::dyn_cast<llvm::TruncInst>(extended->getOperand(0));
            if (!truncated || truncated->hasPoisonGeneratingAnnotations() ||
                truncated->getOperand(0) != quotient || extended->getType() != quotient->getType()) continue;
            const auto narrow = truncated->getType()->getIntegerBitWidth();
            const auto wide = quotient->getType()->getIntegerBitWidth();
            if (narrow >= wide || wide > 512) continue;
            unsigned depth = 0;
            while (const auto *select = llvm::dyn_cast<llvm::SelectInst>(quotient)) {
                if (++depth > 8 || select->hasPoisonGeneratingAnnotations()) break;
                unsigned freeze_work = 256, defined_work = 256;
                const auto *condition = select->getCondition();
                if (!freezes_are_defined(condition, freeze_work) ||
                    !is_defined_value(condition, defined_work)) break;
                const auto chosen = get(condition);
                if (!chosen) break;
                quotient = chosen->isZero() ? select->getFalseValue() : select->getTrueValue();
            }
            const auto *division = llvm::dyn_cast<llvm::BinaryOperator>(quotient);
            if (!division || division->getOpcode() != llvm::Instruction::SDiv ||
                division->hasPoisonGeneratingMetadata() || division->hasPoisonGeneratingReturnAttributes() ||
                !signed_division_defined(division)) continue;
            const auto numerator = expression(division->getOperand(0));
            if (!sign_extended_width(numerator, narrow)) continue;
            // Rounding towards zero cannot increase magnitude. The sole way
            // a defined wide quotient escapes the narrow signed interval is
            // narrow MIN / -1. Preserve that real machine-overflow case.
            std::vector<DivisionAssumption> assumptions;
            unsigned work = 256;
            const auto minimum = llvm::APInt::getSignedMinValue(narrow).sext(wide);
            const bool numerator_safe = (narrow > 1 && sign_extended_width(numerator, narrow - 1)) ||
                value_excludes(division->getOperand(0), minimum, assumptions, work);
            const bool divisor_safe = value_excludes(division->getOperand(1),
                llvm::APInt::getAllOnes(wide), assumptions, work);
            if (numerator_safe || divisor_safe) return cmp->getPredicate() == llvm::CmpInst::ICMP_EQ;
        }
        return std::nullopt;
    }

    // Reuse the bounded address-choice replay protocol for indirect control.
    // Candidates over-approximate the expression; membership is not evidence
    // that a target is feasible, executable, or a successful function return.
    bool choose_dispatch(const llvm::ReturnInst &ret, Val &resolved) {
        const auto *value = ret.getReturnValue();
        if (!value || !value->getType()->isIntegerTy(64)) return false;
        if (!defined_machine_value(value)) return false;
        const auto raw = expression(value);
        auto target = options_.capture_semantics
            ? specialize(arena().simplify(raw)) : raw;
        auto candidates = arena().finite(target, options_.max_read_addresses);
        if (!candidates && options_.normalize_expressions) {
            target = specialize(normalize(target));
            candidates = arena().finite(target, options_.max_read_addresses);
        }
        if (target != raw)
            if (auto original = arena().finite(raw, options_.max_read_addresses)) {
                if (!candidates) candidates = std::move(original);
                else std::erase_if(*candidates, [&](auto at) {
                    return !std::ranges::binary_search(*original, at);
                });
            }
        const auto known = bits(value);
        auto conflicts = [&](auto at) {
            return (at & known.Zero.getZExtValue()) ||
                (at & known.One.getZExtValue()) != known.One.getZExtValue();
        };
        if (candidates) {
            std::erase_if(*candidates, conflicts);
            filter_branch_candidates(value, raw, *candidates);
        }
        if (auto pc=pc_of(ret); pc) {
            if (auto choice=options_.dispatch_choices_at.find(*pc); choice!=options_.dispatch_choices_at.end()) {
                const auto at=choice->second;
                if (!snapshot(raw).exact() || conflicts(at) ||
                    (candidates && !std::ranges::binary_search(*candidates,at))) {
                    out_.stop=EvalStop::Unsupported;
                    out_.detail=std::format("indirect target choice {:#x} at {:#x} conflicts with known semantics",at,*pc);
                    return true;
                }
                if (candidates && candidates->size()==1) {
                    resolved=llvm::APInt(64,at);
                    return false;
                }
                if (options_.capture_semantics)
                    out_.guards.push_back(snapshot(raw.eq(raw.constant(at))));
                record_checked_predicate(value,raw,at);
                memory_.symbolic_bindings_.emplace_back(raw.raw(),at);
                constrain(raw,at);
                out_.dispatch_choices_taken.emplace_back(*pc,at);
                resolved=llvm::APInt(64,at);
                return false;
            }
        }
        auto unresolved_dispatch = [&] {
            out_.dispatch_address = pc_of(ret);
            if (options_.capture_semantics) out_.unresolved_target = snapshot(raw);
        };
        if (!candidates || candidates->empty()) {
            unresolved_dispatch();
            return false;
        }
        if (candidates->size() == 1) {
            resolved = llvm::APInt(64, candidates->front());
            return false;
        }
        if (!options_.fork_indexed_reads) {
            unresolved_dispatch();
            return false;
        }
        if (out_.indexed_choices_taken >= options_.indexed_choices.size()) {
            unresolved_dispatch();
            out_.stop = EvalStop::DataBranch;
            out_.branch_address = pc_of(ret);
            out_.read_choices = *candidates;
            if (options_.capture_semantics) out_.fork_expression = snapshot(target);
            out_.detail = std::format("indirect dispatch at {} has {} candidate targets",
                                      address_of(ret), candidates->size());
            return true;
        }
        const auto selected = options_.indexed_choices[out_.indexed_choices_taken];
        if (selected >= candidates->size()) {
            out_.stop = EvalStop::Unsupported;
            out_.detail = std::format("dispatch choice {} is outside {} candidates", selected, candidates->size());
            return true;
        }
        const auto at = (*candidates)[selected];
        if (options_.capture_semantics)
            out_.guards.push_back(snapshot(target.eq(target.constant(at))));
        record_checked_predicate(value, raw, at);
        if (target != raw) {
            memory_.symbolic_bindings_.emplace_back(raw.raw(), at);
            constrain(raw, at);
        }
        memory_.symbolic_bindings_.emplace_back(target.raw(), at);
        constrain(target, at);
        ++out_.indexed_choices_taken;
        resolved = llvm::APInt(64, at);
        return false;
    }

    // A value no execution makes zero: known nonzero bits, or the lifter's
    // guard select(v == 0, nonzero, v) around a divisor, possibly nested.
    bool never_zero(const llvm::Value *value, unsigned depth = 0) {
        if (!bits(value).One.isZero()) return true;
        if (depth > 8) return false;
        if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(value);
            cast && (cast->getOpcode() == llvm::Instruction::ZExt || cast->getOpcode() == llvm::Instruction::SExt))
            return never_zero(cast->getOperand(0), depth + 1);
        const auto *select = llvm::dyn_cast<llvm::SelectInst>(value);
        if (!select) return false;
        const auto *a = select->getTrueValue(), *b = select->getFalseValue();
        if (never_zero(a, depth + 1) && never_zero(b, depth + 1)) return true;
        const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(select->getCondition());
        const auto *zero = cmp ? llvm::dyn_cast<llvm::ConstantInt>(cmp->getOperand(1)) : nullptr;
        if (!zero || !zero->isZero()) return false;
        const auto *tested = cmp->getOperand(0);
        if (cmp->getPredicate() == llvm::CmpInst::ICMP_EQ) return b == tested && never_zero(a, depth + 1);
        if (cmp->getPredicate() == llvm::CmpInst::ICMP_NE) return a == tested && never_zero(b, depth + 1);
        return false;
    }

    bw::Expr build_expression(const llvm::Value *value) {
        const auto width = static_cast<std::uint16_t>(value->getType()->getIntegerBitWidth());
        if (width > 512) return {};
        auto fallback = [&] { return fresh_expression(bits(value)); };
        if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(value)) {
            if (auto at = get(load->getPointerOperand()); at && width <= 64)
                return read_expression(at->getLimitedValue(), (width + 7) / 8).trunc(width);
        }
        if (const auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(value)) {
            const auto a = expression(bin->getOperand(0)), b = expression(bin->getOperand(1));
            if (!a || !b) return fallback();
            switch (bin->getOpcode()) {
            case llvm::Instruction::Add: return a + b;
            case llvm::Instruction::Sub: return a - b;
            case llvm::Instruction::Mul: return a * b;
            case llvm::Instruction::And: return a & b;
            case llvm::Instruction::Or: return a | b;
            case llvm::Instruction::Xor: return a ^ b;
            case llvm::Instruction::Shl: return a << b;
            case llvm::Instruction::LShr: return a >> b;
            case llvm::Instruction::AShr: return a.ashr(b);
            case llvm::Instruction::UDiv:
            case llvm::Instruction::URem:
                // Bitvector division is total; LLVM division is not. Keep an
                // unproved zero divisor opaque rather than inventing a value.
                if (never_zero(bin->getOperand(1)))
                    return bin->getOpcode() == llvm::Instruction::UDiv ? a.udiv(b) : a.urem(b);
                return fallback();
            case llvm::Instruction::SDiv:
            case llvm::Instruction::SRem:
                if (signed_division_defined(bin))
                    return bin->getOpcode() == llvm::Instruction::SDiv ? a.sdiv(b) : a.srem(b);
                return fallback();
            default: return fallback();
            }
        }
        if (const auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(value))
            return expression(freeze->getOperand(0));
        if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(value)) {
            auto a = expression(cast->getOperand(0));
            if (!a) return fallback();
            switch (cast->getOpcode()) {
            case llvm::Instruction::Trunc: return a.trunc(width);
            case llvm::Instruction::ZExt: return a.zext(width);
            case llvm::Instruction::SExt: return a.sext(width);
            default: return fallback();
            }
        }
        if (const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(value)) {
            const auto a = expression(cmp->getOperand(0)), b = expression(cmp->getOperand(1));
            if (!a || !b) return fallback();
            switch (cmp->getPredicate()) {
            case llvm::CmpInst::ICMP_EQ: return a.eq(b);
            case llvm::CmpInst::ICMP_NE: return a.ne(b);
            case llvm::CmpInst::ICMP_UGT: return a.ugt(b);
            case llvm::CmpInst::ICMP_UGE: return a.uge(b);
            case llvm::CmpInst::ICMP_ULT: return a.ult(b);
            case llvm::CmpInst::ICMP_ULE: return a.ule(b);
            case llvm::CmpInst::ICMP_SGT: return a.sgt(b);
            case llvm::CmpInst::ICMP_SGE: return a.sge(b);
            case llvm::CmpInst::ICMP_SLT: return a.slt(b);
            case llvm::CmpInst::ICMP_SLE: return a.sle(b);
            default: return fallback();
            }
        }
        if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(value)) {
            auto c = expression(select->getCondition()), a = expression(select->getTrueValue()),
                 b = expression(select->getFalseValue());
            if (c && a && b) return c.select(a, b);
        }
        if (const auto *call = llvm::dyn_cast<llvm::CallInst>(value)) {
            if (const auto *callee = call->getCalledFunction(); callee &&
                callee->getName().starts_with("__taroo_read_") && width <= 64)
                if (auto at = get(call->getArgOperand(1)))
                    return read_expression(at->getLimitedValue(), (width + 7) / 8).trunc(width);
            if (const auto *intr = llvm::dyn_cast<llvm::IntrinsicInst>(call)) {
                auto a = call->arg_empty() ? bw::Expr{} : expression(call->getArgOperand(0));
                if (!a) return fallback();
                switch (intr->getIntrinsicID()) {
                case llvm::Intrinsic::bswap: return a.bswap();
                case llvm::Intrinsic::bitreverse: return a.bitrev();
                case llvm::Intrinsic::ctpop: return a.popcnt();
                case llvm::Intrinsic::ctlz:
                case llvm::Intrinsic::cttz:
                    if (count_zero_defined(call))
                        return intr->getIntrinsicID() == llvm::Intrinsic::ctlz ? a.clz() : a.ctz();
                    break;
                case llvm::Intrinsic::umin:
                case llvm::Intrinsic::umax:
                case llvm::Intrinsic::smin:
                case llvm::Intrinsic::smax: {
                    auto b = expression(call->getArgOperand(1));
                    if (!b) break;
                    switch (intr->getIntrinsicID()) {
                    case llvm::Intrinsic::umin: return a.ult(b).select(a, b);
                    case llvm::Intrinsic::umax: return a.ugt(b).select(a, b);
                    case llvm::Intrinsic::smin: return a.slt(b).select(a, b);
                    default: return a.sgt(b).select(a, b);
                    }
                }
                case llvm::Intrinsic::fshl:
                case llvm::Intrinsic::fshr: {
                    auto b = expression(call->getArgOperand(1));
                    auto shift = expression(call->getArgOperand(2));
                    if (!b || !shift) break;
                    const bool left = intr->getIntrinsicID() == llvm::Intrinsic::fshl;
                    if (a == b) return left ? a.rotl(shift) : a.rotr(shift);
                    const auto size = shift.constant(width), by = shift.urem(size);
                    // Bitvector shifts are total at width. The zero-count case
                    // consequently selects a for fshl and b for fshr; export
                    // totalizes the shifts before emitting LLVM instructions.
                    return left ? (a << by) | (b >> (size - by))
                                : (a << (size - by)) | (b >> by);
                }
                case llvm::Intrinsic::usub_sat:
                case llvm::Intrinsic::uadd_sat: {
                    auto b = expression(call->getArgOperand(1));
                    if (!b) break;
                    if (intr->getIntrinsicID() == llvm::Intrinsic::usub_sat)
                        return a.ult(b).select(a.constant(0), a - b);
                    auto sum = a + b;
                    return sum.ult(a).select(~a.constant(0), sum);
                }
                default: break;
                }
            }
        }
        return fallback();
    }
#endif

    // IEEE 754 binary formats LLVM and bitwright share. x87's 80-bit type
    // is not one of them: it stays unmodeled, as before.
    static std::optional<bw::FpFormat> fp_format(const llvm::Type *type) {
        if (type->isHalfTy()) return bw::F16;
        if (type->isBFloatTy()) return bw::BF16;
        if (type->isFloatTy()) return bw::F32;
        if (type->isDoubleTy()) return bw::F64;
        if (type->isFP128Ty()) return bw::F128;
        return std::nullopt;
    }

    // A result built by floating(): a constant is the concrete value (the
    // operations on constants fold exactly), anything else an expression.
    void set_floating(const llvm::Instruction &inst, bw::Expr e) {
        if (!e) { set(&inst, std::nullopt); return; }
        if (auto value = e.value()) { set(&inst, SymbolicArena::integer(*value)); return; }
        if (inst.getType()->isIntegerTy()) set_bits(&inst, arena().known(e));
        else {
            partial_.erase(&inst);
            values_[&inst] = std::nullopt;
        }
        expressions_[&inst] = e;
        // Built from specialized operands: already a fixed point.
        if (!(memory_.symbolic_bindings_.empty() && memory_.symbolic_masks_.empty())) {
            specialized_.emplace(e.raw(), e);
            arena().mark_fixed(e, facts());
        }
    }

    // Floating-point instructions: exact IEEE 754 semantics under the
    // rounding the IR states (round to nearest even when it states none).
    // Returns false for an instruction that involves no supported format.
    bool floating(const llvm::Instruction &inst) {
        const auto result = fp_format(inst.getType());
        std::optional<bw::FpFormat> operand;
        for (const auto &use : inst.operands())
            if (auto f = fp_format(use.get()->getType())) { operand = f; break; }
        if (!result && !operand) return false;
        if (llvm::isa<llvm::PHINode, llvm::LoadInst, llvm::StoreInst>(inst)) return false;
        const auto format = operand ? *operand : *result;
        auto e = [&](unsigned i) { return expression(inst.getOperand(i)); };
        bw::Expr out;
        if (const auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(&inst)) {
            switch (bin->getOpcode()) {
            case llvm::Instruction::FAdd: out = e(0).fadd(e(1), format); break;
            case llvm::Instruction::FSub: out = e(0).fsub(e(1), format); break;
            case llvm::Instruction::FMul: out = e(0).fmul(e(1), format); break;
            case llvm::Instruction::FDiv: out = e(0).fdiv(e(1), format); break;
            default: break;  // frem is fmod, not the IEEE remainder
            }
        } else if (const auto *unary = llvm::dyn_cast<llvm::UnaryOperator>(&inst)) {
            if (unary->getOpcode() == llvm::Instruction::FNeg) out = e(0).fneg(format);
        } else if (llvm::isa<llvm::FCmpInst, llvm::ConstrainedFPCmpIntrinsic>(inst)) {
            const auto a = e(0), b = e(1);
            const auto unordered = a.fisnan(format) | b.fisnan(format);
            using P = llvm::CmpInst::Predicate;
            const auto *constrained = llvm::dyn_cast<llvm::ConstrainedFPCmpIntrinsic>(&inst);
            switch (constrained ? constrained->getPredicate() : llvm::cast<llvm::FCmpInst>(inst).getPredicate()) {
            case P::FCMP_FALSE: out = arena().constant(llvm::APInt(1, 0)); break;
            case P::FCMP_TRUE: out = arena().constant(llvm::APInt(1, 1)); break;
            case P::FCMP_OEQ: out = a.feq(b, format); break;
            case P::FCMP_OGT: out = a.fgt(b, format); break;
            case P::FCMP_OGE: out = a.fge(b, format); break;
            case P::FCMP_OLT: out = a.flt(b, format); break;
            case P::FCMP_OLE: out = a.fle(b, format); break;
            case P::FCMP_ONE: out = a.flt(b, format) | a.fgt(b, format); break;
            case P::FCMP_ORD: out = ~unordered; break;
            case P::FCMP_UNO: out = unordered; break;
            case P::FCMP_UEQ: out = unordered | a.feq(b, format); break;
            case P::FCMP_UGT: out = unordered | a.fgt(b, format); break;
            case P::FCMP_UGE: out = unordered | a.fge(b, format); break;
            case P::FCMP_ULT: out = unordered | a.flt(b, format); break;
            case P::FCMP_ULE: out = unordered | a.fle(b, format); break;
            case P::FCMP_UNE: out = ~a.feq(b, format); break;
            default: break;
            }
        } else if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(&inst)) {
            const auto a = e(0);
            const unsigned width = inst.getType()->getPrimitiveSizeInBits().getFixedValue();
            switch (cast->getOpcode()) {
            case llvm::Instruction::BitCast:
                if (a && a.width() == width) out = a;
                break;
            case llvm::Instruction::SIToFP:
            case llvm::Instruction::UIToFP:
                if (result) out = a.to_float(*result, bw::Rounding::Rne, cast->getOpcode() == llvm::Instruction::SIToFP);
                break;
            // Out-of-range conversions are poison in LLVM; saturation refines them.
            case llvm::Instruction::FPToSI:
            case llvm::Instruction::FPToUI:
                out = a.to_int(static_cast<std::uint16_t>(width), format, bw::Rounding::Rtz,
                               cast->getOpcode() == llvm::Instruction::FPToSI);
                break;
            case llvm::Instruction::FPExt:
            case llvm::Instruction::FPTrunc:
                if (result) out = a.fconvert(*result, format);
                break;
            default: break;
            }
        } else if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(&inst)) {
            if (auto cond = get(select->getCondition())) out = cond->isZero() ? e(2) : e(1);
            else if (const auto c = expression(select->getCondition())) out = c.select(e(1), e(2));
        } else if (llvm::isa<llvm::FreezeInst>(inst)) {
            out = e(0);
        } else if (const auto *intr = llvm::dyn_cast<llvm::IntrinsicInst>(&inst)) {
            const auto id = intr->getIntrinsicID();
            // Constrained intrinsics carry their rounding as metadata. The
            // dynamic mode is the default MXCSR/FPCR one, to nearest even.
            if (const auto *constrained = llvm::dyn_cast<llvm::ConstrainedFPIntrinsic>(intr))
                if (auto mode = constrained->getRoundingMode(); mode && *mode != llvm::RoundingMode::NearestTiesToEven &&
                    *mode != llvm::RoundingMode::Dynamic) {
                    set(&inst, std::nullopt);
                    return true;
                }
            std::optional<bw::Rounding> integral;
            switch (id) {
            case llvm::Intrinsic::trunc: case llvm::Intrinsic::experimental_constrained_trunc:
                integral = bw::Rounding::Rtz; break;
            case llvm::Intrinsic::floor: case llvm::Intrinsic::experimental_constrained_floor:
                integral = bw::Rounding::Rtn; break;
            case llvm::Intrinsic::ceil: case llvm::Intrinsic::experimental_constrained_ceil:
                integral = bw::Rounding::Rtp; break;
            case llvm::Intrinsic::round: case llvm::Intrinsic::experimental_constrained_round:
                integral = bw::Rounding::Rna; break;
            case llvm::Intrinsic::roundeven: case llvm::Intrinsic::experimental_constrained_roundeven:
            case llvm::Intrinsic::rint: case llvm::Intrinsic::experimental_constrained_rint:
            case llvm::Intrinsic::nearbyint: case llvm::Intrinsic::experimental_constrained_nearbyint:
                integral = bw::Rounding::Rne; break;
            default: break;
            }
            if (integral) out = e(0).fround(format, *integral);
            else switch (id) {
            case llvm::Intrinsic::sqrt: case llvm::Intrinsic::experimental_constrained_sqrt:
                out = e(0).fsqrt(format); break;
            case llvm::Intrinsic::fabs: out = e(0).fabs(format); break;
            case llvm::Intrinsic::copysign: out = e(0).fcopysign(e(1), format); break;
            case llvm::Intrinsic::fma: case llvm::Intrinsic::experimental_constrained_fma:
                out = e(0).ffma(e(1), e(2), format); break;
            case llvm::Intrinsic::experimental_constrained_fadd: out = e(0).fadd(e(1), format); break;
            case llvm::Intrinsic::experimental_constrained_fsub: out = e(0).fsub(e(1), format); break;
            case llvm::Intrinsic::experimental_constrained_fmul: out = e(0).fmul(e(1), format); break;
            case llvm::Intrinsic::experimental_constrained_fdiv: out = e(0).fdiv(e(1), format); break;
            case llvm::Intrinsic::fptosi_sat: case llvm::Intrinsic::fptoui_sat:
                out = e(0).to_int(static_cast<std::uint16_t>(inst.getType()->getIntegerBitWidth()), format,
                                  bw::Rounding::Rtz, id == llvm::Intrinsic::fptosi_sat);
                break;
            default: break;
            }
        } else {
            return false;  // calls keep their own handling
        }
        set_floating(inst, out);
        return true;
    }

    // Appends an environment read to the ordered memory trace: an event with
    // no call and no memory, whose record names the read, its inputs
    // (`arguments`) and its outputs (`clobbered`).
    void record_environment(const llvm::CallInst &call, SemanticExternalCall record) {
        record.environment = true;
        SemanticMemoryAccess event;
        event.instruction = pc_of(call);
        event.step = out_.steps;
        event.call = std::make_shared<const SemanticExternalCall>(std::move(record));
        out_.memory_accesses.push_back(std::move(event));
    }

    // CPUID: the CPU's answer for (leaf, subleaf), an exact input of the
    // program like a call's value; the lowering asks the running CPU.
    void cpuid(const llvm::CallInst &call) {
        set(&call, std::nullopt);
        const auto leaf = expression(call.getArgOperand(1)), subleaf = expression(call.getArgOperand(2));
        if (!leaf || !subleaf) return;
        auto [found, inserted] = arena().cpuid_values.try_emplace({leaf.raw(), subleaf.raw()});
        static constexpr const char *registers[] = {"eax", "ebx", "ecx", "edx"};
        if (inserted) {
            const auto label = std::format("cpuid{}", arena().environment_reads++);
            for (unsigned i = 0; i < 4; ++i) {
                found->second[i] = arena().fresh(llvm::KnownBits(32));
                arena().call_values[found->second[i].raw()] = std::format("{}.{}", label, registers[i]);
            }
        }
        aggregates_[&call] = {found->second.begin(), found->second.end()};
        if (options_.capture_semantics && options_.capture_memory_effects) {
            SemanticExternalCall record;
            record.function = "x86.cpuid";
            record.contract = "cpuid(eax, ecx): the CPU's identification for that leaf and subleaf";
            record.arguments = {{"eax", snapshot(leaf)}, {"ecx", snapshot(subleaf)}};
            record.result = snapshot(found->second[0]);
            for (unsigned i = 0; i < 4; ++i) record.clobbered.emplace_back(registers[i], snapshot(found->second[i]));
            record_environment(call, std::move(record));
        }
    }

    // XGETBV: the enabled-state register ecx selects, an exact input like
    // CPUID's answer (one identity per selector expression).
    void xgetbv(const llvm::CallInst &call) {
        set(&call, std::nullopt);
        const auto selector = expression(call.getArgOperand(1));
        if (!selector) return;
        auto [found, inserted] = arena().cpuid_values.try_emplace({~std::uint64_t{0}, selector.raw()});
        if (inserted) {
            found->second[0] = arena().fresh(llvm::KnownBits(64));
            arena().call_values[found->second[0].raw()] = std::format("xgetbv{}.value", arena().environment_reads++);
        }
        const auto value = found->second[0];
        set_bits(&call, arena().known(value));
        expressions_[&call] = value;
        if (options_.capture_semantics && options_.capture_memory_effects) {
            SemanticExternalCall record;
            record.function = "x86.xgetbv";
            record.contract = "xgetbv(ecx): edx:eax, the extended control register ecx selects";
            record.arguments = {{"ecx", snapshot(selector)}};
            record.result = snapshot(value);
            record.clobbered = {{"value", snapshot(value)}};
            record_environment(call, std::move(record));
        }
    }

    // RDTSC/RDTSCP: the time-stamp counter (selector 0) or TSC_AUX (1), read
    // where the guest reads it. Every dynamic read is a distinct input. The
    // read's index along the path, not this evaluation's step count, names
    // it: the step count restarts with every handler evaluation, so a handler
    // run twice on one path would otherwise read the same value twice.
    void timestamp(const llvm::CallInst &call, std::uint64_t selector) {
        set(&call, std::nullopt);
        const auto sequence = memory_.timestamp_reads_++;
        auto [found, inserted] = arena().timestamp_values.try_emplace({selector, pc_of(call).value_or(0), sequence});
        if (inserted) {
            llvm::KnownBits known(64);
            if (selector == 1) known.Zero = llvm::APInt::getHighBitsSet(64, 32);
            found->second = arena().fresh(known);
            arena().call_values[found->second.raw()] =
                std::format("{}{}.value", selector ? "tscaux" : "tsc", arena().environment_reads++);
        }
        const auto value = found->second;
        set_bits(&call, arena().known(value));
        expressions_[&call] = value;
        if (options_.capture_semantics && options_.capture_memory_effects) {
            SemanticExternalCall record;
            record.function = selector ? "x86.tsc_aux" : "x86.rdtsc";
            record.contract = selector ? "IA32_TSC_AUX as rdtscp reads it" : "the time-stamp counter, read at this point";
            record.result = snapshot(value);
            record.clobbered = {{"value", snapshot(value)}};
            record_environment(call, std::move(record));
        }
    }

    // Size of the finite value set resolve() enumerates to sharpen a value's
    // known bits. Independent of EvalOptions::max_read_addresses: it only
    // refines bit facts, it never chooses among alternatives.
    static constexpr unsigned resolve_finite_values = 16;

    // The concrete value of `value`, if the path determines it: directly, or
    // through the known bits of its expression under the path's facts (which
    // are recorded for the value either way).
    Val resolve(const llvm::Value *value) {
        if (auto concrete = get(value)) return concrete;
#if TAROO_HAS_BITWRIGHT
        auto e = expression(value);
        if (!e) return std::nullopt;
        auto known = arena().known_with_indices(e, memory_.symbolic_indices_);
        if (!known.isConstant() && e.width() <= 64)
            if (auto values = arena().finite(e, resolve_finite_values); values && !values->empty()) {
                auto bounded = llvm::KnownBits::makeConstant(llvm::APInt(64, values->front()).trunc(e.width()));
                for (auto value : *values)
                    bounded = bounded.intersectWith(llvm::KnownBits::makeConstant(llvm::APInt(64, value).trunc(e.width())));
                known = known.unionWith(bounded);
            }
        known = known.unionWith(bits(value));
        set_bits(value, known);
        expressions_[value] = e;
#endif
        return get(value);
    }

    Val resolve_memory_address(const llvm::Value *value) {
        if (auto concrete = resolve(value)) return concrete;
#if TAROO_HAS_BITWRIGHT
        if (options_.normalize_expressions) {
            if (defined_machine_value(value)) {
                auto normalized = specialize(normalize(
                    specialize(arena().simplify(expression(value)))));
                if (normalized)
                    if (auto constant = normalized.value()) return SymbolicArena::integer(*constant);
            }
        }
#endif
        return std::nullopt;
    }

#if TAROO_HAS_BITWRIGHT
    // An external proof may justify this choice, but the evaluator records it
    // only as an assumption. Bind the exact pre-choice address, not its sample.
    bool replay_memory_address(const llvm::CallInst &call, Val &resolved) {
        const auto pc = pc_of(call);
        if (!pc) return false;
        const auto choice = options_.memory_choices_at.find(*pc);
        if (choice == options_.memory_choices_at.end()) return false;
        const auto *value = call.getArgOperand(1);
        const auto raw = expression(value);
        const auto at = choice->second;
        const auto known = bits(value);
        auto candidates = raw ? arena().finite(specialize(raw), options_.max_read_addresses) : std::nullopt;
        if (!raw || raw.width() != 64 || !snapshot(raw).exact() || !defined_machine_value(value) ||
            (at & known.Zero.getZExtValue()) ||
            (at & known.One.getZExtValue()) != known.One.getZExtValue() ||
            (candidates && !std::ranges::binary_search(*candidates, at))) {
            out_.stop = EvalStop::Unsupported;
            out_.detail = std::format("memory address choice {:#x} at {:#x} conflicts with known semantics", at, *pc);
            return true;
        }
        if (options_.capture_semantics)
            out_.guards.push_back(snapshot(raw.eq(raw.constant(at))));
        record_checked_predicate(value, raw, at);
        memory_.symbolic_bindings_.emplace_back(raw.raw(), at);
        constrain(raw, at);
        out_.memory_choices_taken.emplace_back(*pc, at);
        resolved = llvm::APInt(64, at);
        return true;
    }
#endif

    // A non-relational abstraction: retain only facts valid for every guest
    // input. This does not pick values for unknown flags or assume that two
    // unrelated unknowns are equal. Memory owns the masks, never IR pointers.
    llvm::KnownBits infer_bits(const llvm::Value *value) {
        using K = llvm::KnownBits;
        const unsigned width = value->getType()->getIntegerBitWidth();
        if (const auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(value))
            return bits(freeze->getOperand(0));
        if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(value)) {
            if (auto at = get(load->getPointerOperand()); at && width <= 64)
                return memory_.read_bits(at->getLimitedValue(), (width + 7) / 8)
                    .zextOrTrunc(width);
        }
        if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(value)) {
            const auto a = bits(cast->getOperand(0));
            switch (cast->getOpcode()) {
            case llvm::Instruction::Trunc: return a.trunc(width);
            case llvm::Instruction::ZExt: return a.zext(width);
            case llvm::Instruction::SExt: return a.sext(width);
            default: break;
            }
        }
        if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(value)) {
            if (auto cond = get(select->getCondition()))
                return bits(cond->isZero() ? select->getFalseValue() : select->getTrueValue());
            return bits(select->getTrueValue()).intersectWith(bits(select->getFalseValue()));
        }
        if (const auto *bin = llvm::dyn_cast<llvm::BinaryOperator>(value)) {
            auto a = bits(bin->getOperand(0)), b = bits(bin->getOperand(1));
            switch (bin->getOpcode()) {
            case llvm::Instruction::Add: return K::add(a, b);
            case llvm::Instruction::Sub: return K::sub(a, b);
            case llvm::Instruction::Mul: return K::mul(a, b);
            case llvm::Instruction::And: return a & b;
            case llvm::Instruction::Or: return a | b;
            case llvm::Instruction::Xor: return a ^ b;
            case llvm::Instruction::UDiv:
                if (!b.One.isZero()) return K::udiv(a, b);
                break;
            case llvm::Instruction::URem:
                if (!b.One.isZero()) return K::urem(a, b);
                break;
            case llvm::Instruction::SDiv:
                if (signed_division_defined(bin)) return K::sdiv(a, b);
                break;
            case llvm::Instruction::SRem:
                if (signed_division_defined(bin)) return K::srem(a, b);
                break;
            // The concrete evaluator gives oversized shifts a total meaning;
            // LLVM's KnownBits assumes poison there. Only use its transfer
            // functions when every possible shift is in range.
            case llvm::Instruction::Shl:
                if (b.getMaxValue().ult(width)) return K::shl(a, b);
                break;
            case llvm::Instruction::LShr:
                if (b.getMaxValue().ult(width)) return K::lshr(a, b);
                break;
            case llvm::Instruction::AShr:
                if (b.getMaxValue().ult(width)) return K::ashr(a, b);
                break;
            default: break;
            }
        }
        if (const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(value)) {
#if TAROO_HAS_BITWRIGHT
            if (const auto fits = signed_quotient_fit_compare(cmp))
                return K::makeConstant(llvm::APInt(1, *fits));
#endif
            auto a = bits(cmp->getOperand(0)), b = bits(cmp->getOperand(1));
            std::optional<bool> result;
            switch (cmp->getPredicate()) {
            case llvm::CmpInst::ICMP_EQ: result = K::eq(a, b); break;
            case llvm::CmpInst::ICMP_NE: result = K::ne(a, b); break;
            case llvm::CmpInst::ICMP_UGT: result = K::ugt(a, b); break;
            case llvm::CmpInst::ICMP_UGE: result = K::uge(a, b); break;
            case llvm::CmpInst::ICMP_ULT: result = K::ult(a, b); break;
            case llvm::CmpInst::ICMP_ULE: result = K::ule(a, b); break;
            case llvm::CmpInst::ICMP_SGT: result = K::sgt(a, b); break;
            case llvm::CmpInst::ICMP_SGE: result = K::sge(a, b); break;
            case llvm::CmpInst::ICMP_SLT: result = K::slt(a, b); break;
            case llvm::CmpInst::ICMP_SLE: result = K::sle(a, b); break;
            default: break;
            }
            if (result) return K::makeConstant(llvm::APInt(1, *result));
        }
        if (const auto *call = llvm::dyn_cast<llvm::CallInst>(value)) {
            const auto *callee = call->getCalledFunction();
            if (callee && callee->getName().starts_with("__taroo_read_") && width <= 64)
                if (auto at = get(call->getArgOperand(1)))
                    return memory_.read_bits(at->getLimitedValue(), (width + 7) / 8)
                        .zextOrTrunc(width);
            if (const auto *intr = llvm::dyn_cast<llvm::IntrinsicInst>(call)) {
                switch (intr->getIntrinsicID()) {
                case llvm::Intrinsic::bswap: return bits(call->getArgOperand(0)).byteSwap();
                case llvm::Intrinsic::bitreverse: return bits(call->getArgOperand(0)).reverseBits();
                case llvm::Intrinsic::abs: return bits(call->getArgOperand(0)).abs();
                case llvm::Intrinsic::uadd_sat:
                    return K::uadd_sat(bits(call->getArgOperand(0)), bits(call->getArgOperand(1)));
                case llvm::Intrinsic::usub_sat:
                    return K::usub_sat(bits(call->getArgOperand(0)), bits(call->getArgOperand(1)));
                case llvm::Intrinsic::umin:
                case llvm::Intrinsic::umax:
                case llvm::Intrinsic::smin:
                case llvm::Intrinsic::smax: {
                    const auto a = bits(call->getArgOperand(0)), b = bits(call->getArgOperand(1));
                    switch (intr->getIntrinsicID()) {
                    case llvm::Intrinsic::umin: return K::umin(a, b);
                    case llvm::Intrinsic::umax: return K::umax(a, b);
                    case llvm::Intrinsic::smin: return K::smin(a, b);
                    default: return K::smax(a, b);
                    }
                }
                case llvm::Intrinsic::fshl:
                case llvm::Intrinsic::fshr: {
                    auto shift = get(call->getArgOperand(2));
                    if (!shift) break;
                    const unsigned by = static_cast<unsigned>(shift->urem(width));
                    const auto a = bits(call->getArgOperand(0));
                    const auto b = bits(call->getArgOperand(1));
                    const bool left = intr->getIntrinsicID() == llvm::Intrinsic::fshl;
                    if (by == 0) return left ? a : b;
                    auto amount = K::makeConstant(llvm::APInt(width, by));
                    auto rest = K::makeConstant(llvm::APInt(width, width - by));
                    return left ? K::shl(a, amount) | K::lshr(b, rest)
                                : K::shl(a, rest) | K::lshr(b, amount);
                }
                default: break;
                }
            }
        }
        return K(width);
    }

    // The value of an operand: a constant, or what the path computed.
    Val get(const llvm::Value *value) {
        if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(value)) return c->getValue();
        if (llvm::isa<llvm::ConstantPointerNull>(value)) return llvm::APInt(64, 0);
        // A floating-point value is its interchange encoding.
        if (const auto *c = llvm::dyn_cast<llvm::ConstantFP>(value)) return c->getValueAPF().bitcastToAPInt();
        if (auto it = values_.find(value); it != values_.end()) return it->second;
        return std::nullopt;
    }

    // What a phi receives along the edge from `from`, in the domain its type
    // is evaluated in: known bits (and an expression) for integers, an
    // expression for floating point, otherwise a concrete value. Without an
    // edge (`from` null) it receives nothing.
    struct PhiIncoming {
        llvm::KnownBits known;
        Val value;
#if TAROO_HAS_BITWRIGHT
        bw::Expr expression;
#endif
    };

    PhiIncoming phi_incoming(const llvm::PHINode &phi, const llvm::BasicBlock *from) {
        PhiIncoming incoming;
        if (!from) return incoming;
        const llvm::Value *value = phi.getIncomingValueForBlock(from);
        if (phi.getType()->isIntegerTy()) {
#if TAROO_HAS_BITWRIGHT
            incoming.expression = expression(value);
#endif
            incoming.known = bits(value);
        }
#if TAROO_HAS_BITWRIGHT
        else if (fp_format(phi.getType())) incoming.expression = expression(value);
#endif
        else incoming.value = get(value);
        return incoming;
    }

    void assign_phi(const llvm::PHINode &phi, const llvm::BasicBlock *from, const PhiIncoming &incoming) {
        if (from && phi.getType()->isIntegerTy()) {
            set_bits(&phi, incoming.known);
#if TAROO_HAS_BITWRIGHT
            expressions_[&phi] = incoming.expression;
#endif
        }
#if TAROO_HAS_BITWRIGHT
        else if (from && fp_format(phi.getType())) set_floating(phi, incoming.expression);
#endif
        else set(&phi, incoming.value);
    }

    // One block, to its successor. nullptr ends the run.
    Result<const llvm::BasicBlock *> step(const llvm::BasicBlock &block,
                                          const llvm::BasicBlock *from) {
        auto trace = [&](const llvm::Instruction &inst) {
            if (!options_.trace_dispatch_dependencies) return;
            provenance_.observe(inst, from, [&](const llvm::Value *v) -> std::optional<std::uint64_t> {
                auto n = get(v);
                return n && n->getBitWidth() <= 64 ? std::optional(n->getZExtValue()) : std::nullopt;
            }, [&](const llvm::Value *v) { return local_base(v) != nullptr; },
               memory_, options_, out_, layout_.size());
        };
        // A block's phis take their incoming values in parallel, as they
        // were on leaving `from`. A phi reading another phi of this block (a
        // loop header that swaps or rotates values) must not see that phi's
        // new value, so capture those incoming values before assigning any.
        using ParallelPhi = std::pair<const llvm::PHINode *, PhiIncoming>;
        std::vector<ParallelPhi> parallel_phis;
        if (from)
            for (const llvm::PHINode &phi : block.phis())
                if (const auto *source = llvm::dyn_cast<llvm::PHINode>(phi.getIncomingValueForBlock(from));
                    source && source->getParent() == &block)
                    parallel_phis.emplace_back(&phi, phi_incoming(phi, from));
        for (const llvm::Instruction &inst : block) {
            ++out_.steps;
            std::optional<EvalAllocationDiagnostic::InstructionRecord> allocation_instruction;
            if (options_.allocation_profile) {
                using Diagnostic = EvalAllocationDiagnostic;
                Diagnostic::Category category = Diagnostic::Ordinary;
                if (llvm::isa<llvm::ReturnInst>(inst)) category = Diagnostic::Return;
                else if (llvm::isa<llvm::BranchInst>(inst)) category = Diagnostic::Branch;
                else if (const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
                    category = Diagnostic::Call;
                    if (const auto *callee = call->getCalledFunction()) {
                        if (callee->getName().starts_with("__taroo_read_")) category = Diagnostic::Read;
                        else if (callee->getName().starts_with("__taroo_write_")) category = Diagnostic::Write;
                        else if (callee->isIntrinsic()) category = Diagnostic::Intrinsic;
                    }
                }
                allocation_instruction = Diagnostic::InstructionRecord{out_.steps, 0, 0,
                    pc_of(inst), inst.getOpcodeName(), category, false};
            }
            AllocationScope allocation(memory_, options_.allocation_profile,
                EvalAllocationDiagnostic::Instruction, allocation_instruction);
            if (const auto *phi = llvm::dyn_cast<llvm::PHINode>(&inst)) {
                const auto parallel = std::ranges::find(parallel_phis, phi, &ParallelPhi::first);
                assign_phi(*phi, from, parallel != parallel_phis.end() ? parallel->second : phi_incoming(*phi, from));
                trace(inst);
                continue;
            }
            if (const auto *ret = llvm::dyn_cast<llvm::ReturnInst>(&inst)) {
                Val value = ret->getReturnValue() == nullptr ? std::nullopt
                                                             : resolve(ret->getReturnValue());
                if (!value) {
#if TAROO_HAS_BITWRIGHT
                    if (ret->getReturnValue() && memory_.image()) {
                        const auto target = arena().simplify(expression(ret->getReturnValue()));
                        const auto binding = arena().import_slots.find(target.raw());
                        if (binding != arena().import_slots.end()) {
                            const auto *import = memory_.image()->import_at_slot(binding->second);
                            if (options_.model_external_calls && import &&
                                external_call(*import, binding->second, inst))
                                return nullptr;
                            out_.stop = EvalStop::Import;
                            out_.import_slot = binding->second;
                            out_.detail = std::format("{}!{} via slot {:#x} at {}",
                                import->module, import->name, binding->second, address_of(inst));
                            if (options_.trace_dispatch_dependencies)
                                out_.dispatch_sources = provenance_.sources(ret->getReturnValue());
                            return nullptr;
                        }
                    }
                    if (choose_dispatch(*ret, value)) return nullptr;
#endif
                    if (!value) {
                        out_.stop = EvalStop::Unknown;
                        out_.detail =
                            std::format("the dispatch target is not determined, at {}: from {}",
                                        address_of(inst), explain(ret->getReturnValue()));
                        if (ret->getReturnValue()) {
                            const auto known = bits(ret->getReturnValue());
                            if (known.getBitWidth() <= 64)
                                out_.detail += std::format(" (known zero {:#x}, one {:#x})",
                                                          known.Zero.getZExtValue(), known.One.getZExtValue());
                        }
                        return nullptr;
                    }
                }
                const std::uint64_t target = value->getLimitedValue();
                if (target == ~0ull) {
                    out_.stop = EvalStop::Fault;
                    return nullptr;
                }
                out_.stop = options_.return_address && target == *options_.return_address
                                ? EvalStop::Returned
                                : EvalStop::Dispatch;
                out_.next = target;
                if (options_.trace_dispatch_dependencies)
                    out_.dispatch_sources = provenance_.sources(ret->getReturnValue());
                return nullptr;
            }
            if (const auto *branch = llvm::dyn_cast<llvm::BranchInst>(&inst)) {
                if (branch->isUnconditional()) return branch->getSuccessor(0);
                const auto branch_pc=pc_of(inst);
                const auto branch_visit=branch_pc ? ++out_.conditional_branch_visits[*branch_pc] : 0;
                last_condition_ = branch->getCondition();
                if (options_.trace_dispatch_dependencies) provenance_.branch(branch->getCondition());
                Val cond = resolve(branch->getCondition());
                const bool positional_choice = out_.branches_taken < options_.branch_choices.size();
                std::optional<bool> supplied_choice;
                if (positional_choice) supplied_choice = options_.branch_choices[out_.branches_taken];
                else if (auto pc = pc_of(inst)) {
                    if (auto found=options_.branch_choices_at_visit.find({*pc,branch_visit});
                        found!=options_.branch_choices_at_visit.end()) supplied_choice=found->second;
                    else if (auto found = options_.branch_choices_at.find(*pc);
                        found != options_.branch_choices_at.end()) supplied_choice = found->second;
                }
#if TAROO_HAS_BITWRIGHT
                bw::Expr normalized_condition;
                if (!cond && options_.normalize_expressions) {
                    if (defined_machine_value(branch->getCondition())) {
                        normalized_condition = normalize(
                            specialize(arena().simplify(expression(branch->getCondition()))),
                            // Supplied choices are explicitly guarded replay
                            // assumptions. Spend solver work on the new fork;
                            // do not re-prove the entire replay prefix.
                            !supplied_choice.has_value());
                        // An earlier replay guard can have a different raw
                        // DAG but the same normalized predicate. These facts
                        // belong to this ByteStore path, never to the arena.
                        // Rebuilding an expression from specialized operands
                        // does not rule out matching a compound guard root.
                        // Bypass the "already fixed" cache for this fresh
                        // canonical form and apply equalities in path order.
                        auto under_guards = normalized_condition;
                        for (const auto &[id, chosen] : memory_.symbolic_bindings_) {
                            auto predicate = arena().context.wrap(id);
                            under_guards = arena().context.substitute(under_guards,
                                {{predicate, predicate.constant(chosen)}});
                        }
                        if (auto constant = under_guards.value())
                            cond = SymbolicArena::integer(*constant);
                    }
                }
#endif
                const bool trace_branch=branch_pc && options_.trace_branch_addresses.contains(*branch_pc);
                if (trace_branch && out_.conditional_branch_trace.size()>=256)
                    out_.conditional_branch_trace_truncated=true;
                if (trace_branch && out_.conditional_branch_trace.size()<256) {
                    ConditionalBranchTrace event;
                    event.instruction=*branch_pc;event.visit=branch_visit;event.step=out_.steps;
                    if (cond) event.resolved=!cond->isZero();
                    event.supplied=supplied_choice;
                    event.taken=event.resolved ? event.resolved : supplied_choice;
#if TAROO_HAS_BITWRIGHT
                    if (options_.capture_semantics) {
                        event.condition=snapshot(expression(branch->getCondition()));
                        if (!cond && supplied_choice) event.guard_index=out_.guards.size();
                    }
#endif
                    out_.conditional_branch_trace.push_back(std::move(event));
                }
                if (!cond) {
                    // Not the protector's doing: a branch the evaluator
                    // cannot decide is one the guest's own data decides. Both
                    // arms are ordinary addresses, so a caller can ask for
                    // either without the condition ever being solved.
                    if (supplied_choice) {
                        const bool take = *supplied_choice;
#if TAROO_HAS_BITWRIGHT
                        const auto condition = expression(branch->getCondition());
                        if (options_.capture_semantics) {
                            out_.guards.push_back(snapshot(take ? condition : ~condition));
                        }
                        if (condition && snapshot(condition).exact() &&
                            defined_machine_value(branch->getCondition())) {
                            record_checked_predicate(branch->getCondition(), condition, take ? 1 : 0);
                            memory_.symbolic_bindings_.emplace_back(condition.raw(), take ? 1 : 0);
                            if (normalized_condition)
                                memory_.symbolic_bindings_.emplace_back(normalized_condition.raw(), take ? 1 : 0);
                            constrain(condition, take ? 1 : 0);
                            constrain_branch_equality(branch->getCondition(), condition, take);
                        }
#endif
                        if (positional_choice) ++out_.branches_taken;
                        else out_.address_choices_taken.emplace_back(*pc_of(inst), take);
                        return branch->getSuccessor(take ? 0 : 1);
                    }
                    out_.stop = EvalStop::DataBranch;
#if TAROO_HAS_BITWRIGHT
                    if (options_.capture_semantics) out_.fork_expression = snapshot(expression(branch->getCondition()));
#endif
                    out_.branch_address = pc_of(inst);
                    out_.branch_visit = branch_visit;
                    out_.detail = std::format("at {}: from {}", address_of(inst),
                                              explain(branch->getCondition()));
                    return nullptr;
                }
                return branch->getSuccessor(cond->isZero() ? 1 : 0);
            }
            if (const auto *call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
                if (auto ok = visit_call(*call); !ok) return std::unexpected(ok.error());
                trace(inst);
                if (out_.stop != EvalStop::Budget) return nullptr;
                continue;
            }
            if (auto ok = visit(inst); !ok) return std::unexpected(ok.error());
            trace(inst);
            if (out_.stop != EvalStop::Budget) return nullptr;
        }
        out_.stop = EvalStop::Unsupported;
        out_.detail = "a block with no terminator";
        return nullptr;
    }

    std::optional<std::uint64_t> pc_of(const llvm::Instruction &inst) const {
        if (const llvm::MDNode *md = inst.getMetadata("taroo.pc"))
            if (md->getNumOperands() > 0)
                if (const auto *value = llvm::dyn_cast<llvm::ValueAsMetadata>(md->getOperand(0)))
                    if (const auto *c = llvm::dyn_cast<llvm::ConstantInt>(value->getValue()))
                        return c->getZExtValue();
        return std::nullopt;
    }

    std::string address_of(const llvm::Instruction &inst) const {
        auto pc = pc_of(inst);
        return pc ? std::format("{:#x}", *pc) : "?";
    }

    // Why a value came out unknown: the first thing on the way to it that
    // produced an unknown from nothing unknown -- a load of memory nothing
    // determined, or a call the evaluator does not model.
    std::string explain(const llvm::Value *value, int depth = 0) {
        if (depth > 64 || value == nullptr) return "?";
        const auto *inst = llvm::dyn_cast<llvm::Instruction>(value);
        if (inst == nullptr) return "a value with no definition";
        for (const llvm::Use &use : inst->operands()) {
            const llvm::Value *operand = use.get();
            if (!llvm::isa<llvm::Instruction>(operand)) continue;
            if (auto it = values_.find(operand); it != values_.end() && !it->second)
                return explain(operand, depth + 1);
        }
        // A load or a runtime read of memory the guest's data reached: keep
        // going, through what wrote that memory.
        std::optional<std::uint64_t> from;
        if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(inst)) {
            if (Val address = get(load->getPointerOperand())) from = address->getLimitedValue();
        } else if (const auto *call = llvm::dyn_cast<llvm::CallInst>(inst)) {
            if (const llvm::Function *callee = call->getCalledFunction();
                callee != nullptr && callee->getName().starts_with("__taroo_read_") &&
                call->arg_size() >= 2)
                if (Val address = get(call->getArgOperand(1))) from = address->getLimitedValue();
        }
        if (from)
            if (std::string_view source = memory_.source(*from); !source.empty())
                return std::string(source);

        std::string what = inst->getOpcodeName();
        if (const auto *call = llvm::dyn_cast<llvm::CallInst>(inst))
            if (const llvm::Function *callee = call->getCalledFunction())
                what = callee->getName().str();
        return std::format("{} at {}", what, address_of(*inst));
    }

    // Records where an unknown came from, the first time each place does it.
    void note_unknown(const std::string &why) {
        if (out_.unknown_roots.size() >= 16) return;
        for (const std::string &seen : out_.unknown_roots)
            if (seen == why) return;
        out_.unknown_roots.push_back(why);
    }

    void unsupported(const llvm::Instruction &inst, std::string_view what) {
        out_.stop = EvalStop::Unsupported;
        out_.detail = std::format("{} at {}", what, address_of(inst));
    }

    Result<void> visit_call(const llvm::CallInst &call) {
        if (const auto *intrinsic = llvm::dyn_cast<llvm::MemIntrinsic>(&call)) {
            const auto length = get(intrinsic->getLength());
            if (!length || length->ugt(max_local_bytes) || intrinsic->isVolatile()) {
                unsupported(call, "unbounded or volatile compiler memory intrinsic");
                return {};
            }
            const auto count = static_cast<unsigned>(length->getZExtValue());
            if (!count) return {};
            auto storage = [&](const llvm::Value *pointer, bool reading)
                -> std::optional<std::pair<ByteStore *, std::uint64_t>> {
                const auto value = get(pointer);
                if (!value || value->getBitWidth() > 64) return {};
                const auto at = value->getZExtValue();
                if (at > UINT64_MAX - (count - 1)) return {};
                if (local_base(pointer)) {
                    if (!local_address(pointer, count) || (reading && !local_initialized(at, count)))
                        return {};
                    return std::pair{&locals_, at};
                }
                if (!in_state(at) || count > layout_.size() - (at - options_.state_base)) return {};
                return std::pair{&memory_, at};
            };
            const auto destination = storage(intrinsic->getRawDest(), false);
            if (!destination) {
                unsupported(call, "compiler memory intrinsic without a bounded destination");
                return {};
            }
            if (const auto *set = llvm::dyn_cast<llvm::MemSetInst>(intrinsic)) {
                const auto known = bits(set->getValue());
#if TAROO_HAS_BITWRIGHT
                const auto value = expression(set->getValue());
#endif
                for (unsigned i = 0; i < count; ++i) {
                    const auto at = destination->second + i;
                    destination->first->write_bits(at, known, "compiler memset");
#if TAROO_HAS_BITWRIGHT
                    write_expression(*destination->first, at, 1, value);
                    if (options_.capture_semantics && destination->first == &memory_)
                        out_.semantic_writes.push_back({at, 1, snapshot(value)});
#endif
                }
                return {};
            }
            const auto *transfer = llvm::dyn_cast<llvm::MemTransferInst>(intrinsic);
            const auto source = transfer ? storage(transfer->getRawSource(), true) : std::nullopt;
            if (!source) {
                unsupported(call, "compiler memory transfer without a bounded initialized source");
                return {};
            }
            // Snapshot before any destination write: memmove may overlap.
            // Byte-sized expressions also preserve symbolic wide transfers
            // without exceeding the expression backend's integer width.
            std::vector<llvm::KnownBits> known;
            known.reserve(count);
#if TAROO_HAS_BITWRIGHT
            std::vector<bw::Expr> values;
            values.reserve(count);
#endif
            for (unsigned i = 0; i < count; ++i) {
                known.push_back(source->first->read_bits(source->second + i, 1));
#if TAROO_HAS_BITWRIGHT
                values.push_back(arena().context.wrap(source->first->semantic_value(source->second + i, 1, false).id_));
#endif
            }
            for (unsigned i = 0; i < count; ++i) {
                const auto at = destination->second + i;
                destination->first->write_bits(at, known[i], "compiler memory transfer");
#if TAROO_HAS_BITWRIGHT
                write_expression(*destination->first, at, 1, values[i]);
                if (options_.capture_semantics && destination->first == &memory_)
                    out_.semantic_writes.push_back({at, 1, snapshot(values[i])});
#endif
            }
            return {};
        }
#if TAROO_HAS_BITWRIGHT
        if (llvm::isa<llvm::IntrinsicInst>(call) && floating(call)) return {};
#endif
        const llvm::Function *callee = call.getCalledFunction();
        if (callee == nullptr) {
            unsupported(call, "an indirect call");
            return {};
        }
        llvm::StringRef name = callee->getName();
        if (const auto *intrinsic = llvm::dyn_cast<llvm::IntrinsicInst>(&call)) {
            switch (intrinsic->getIntrinsicID()) {
            case llvm::Intrinsic::ctpop: {
                Val v = get(call.getArgOperand(0));
                set(&call, v ? Val(llvm::APInt(v->getBitWidth(), v->popcount())) : std::nullopt);
                return {};
            }
            case llvm::Intrinsic::bswap: {
                Val v = get(call.getArgOperand(0));
                set(&call, v ? Val(v->byteSwap()) : std::nullopt);
                return {};
            }
            case llvm::Intrinsic::ctlz:
            case llvm::Intrinsic::cttz: {
                if (!count_zero_defined(&call)) {
                    set(&call, std::nullopt);
                    return {};
                }
                Val v = get(call.getArgOperand(0));
                if (!v) {
                    set(&call, std::nullopt);
                    return {};
                }
                const unsigned n = intrinsic->getIntrinsicID() == llvm::Intrinsic::ctlz
                                       ? v->countLeadingZeros()
                                       : v->countTrailingZeros();
                set(&call, llvm::APInt(v->getBitWidth(), n));
                return {};
            }
            case llvm::Intrinsic::fshl:
            case llvm::Intrinsic::fshr: {
                // A rotate: a protector's favourite, so worth the arithmetic.
                Val a = get(call.getArgOperand(0)), b = get(call.getArgOperand(1)),
                    c = get(call.getArgOperand(2));
                if (!a || !b || !c) {
                    set(&call, std::nullopt);
                    return {};
                }
                const unsigned bits = a->getBitWidth();
                unsigned by = static_cast<unsigned>(c->urem(llvm::APInt(bits, bits))
                                                        .getLimitedValue());
                if (intrinsic->getIntrinsicID() == llvm::Intrinsic::fshr) by = (bits - by) % bits;
                if (by == 0) {
                    set(&call, intrinsic->getIntrinsicID() == llvm::Intrinsic::fshl ? *a : *b);
                    return {};
                }
                set(&call, a->shl(by) | b->lshr(bits - by));
                return {};
            }
            case llvm::Intrinsic::bitreverse: {
                Val v = get(call.getArgOperand(0));
                set(&call, v ? Val(v->reverseBits()) : std::nullopt);
                return {};
            }
            case llvm::Intrinsic::abs: {
                Val v = get(call.getArgOperand(0));
                set(&call, v ? Val(v->abs()) : std::nullopt);
                return {};
            }
            case llvm::Intrinsic::umin:
            case llvm::Intrinsic::umax:
            case llvm::Intrinsic::smin:
            case llvm::Intrinsic::smax: {
                Val a = get(call.getArgOperand(0)), b = get(call.getArgOperand(1));
                if (!a || !b) {
                    set(&call, std::nullopt);
                    return {};
                }
                switch (intrinsic->getIntrinsicID()) {
                case llvm::Intrinsic::umin: set(&call, a->ult(*b) ? *a : *b); break;
                case llvm::Intrinsic::umax: set(&call, a->ugt(*b) ? *a : *b); break;
                case llvm::Intrinsic::smin: set(&call, a->slt(*b) ? *a : *b); break;
                default: set(&call, a->sgt(*b) ? *a : *b); break;
                }
                return {};
            }
            // Saturation is total even when ordinary addition/subtraction
            // would wrap. Preserve the exact expression for symbolic lanes.
            case llvm::Intrinsic::uadd_sat:
            case llvm::Intrinsic::usub_sat: {
                Val a = get(call.getArgOperand(0)), b = get(call.getArgOperand(1));
                set(&call, a && b ? Val(intrinsic->getIntrinsicID() == llvm::Intrinsic::uadd_sat
                    ? a->uadd_sat(*b) : a->usub_sat(*b)) : std::nullopt);
                return {};
            }
            case llvm::Intrinsic::assume:
            case llvm::Intrinsic::experimental_noalias_scope_decl:
            case llvm::Intrinsic::lifetime_start:
            case llvm::Intrinsic::lifetime_end:
            case llvm::Intrinsic::donothing: return {};
            default: break;
            }
            // Any other intrinsic the lift emitted: its result is unknown.
            if (options_.capture_semantics && call.mayHaveSideEffects())
                out_.semantic_gaps.push_back("unmodeled intrinsic effects: " + name.str());
            set(&call, std::nullopt);
            return {};
        }
        // Wide runtime accesses use an LLVM alloca as a transport buffer.
        // Its bytes belong to this evaluation, never to the guest snapshot.
        if (name == "__taroo_read" || name == "__taroo_write") {
            const auto count = get(call.getArgOperand(3));
            const auto address = resolve_memory_address(call.getArgOperand(1));
            if (!count || count->isZero() || count->ugt(64) || !address) {
                unsupported(call, "wide memory access with unresolved address or size");
                return {};
            }
            const auto bytes = static_cast<unsigned>(count->getZExtValue());
            const auto buffer = local_address(call.getArgOperand(2), bytes);
            if (!buffer || address->getLimitedValue() > UINT64_MAX - (bytes - 1)) {
                unsupported(call, "wide memory access without a bounded local buffer");
                return {};
            }
            const bool writing = name == "__taroo_write";
            const auto at = address->getLimitedValue();
            if (writing && !local_initialized(*buffer, bytes)) {
                unsupported(call, "wide write from an uninitialized local buffer");
                return {};
            }
            auto &source = writing ? locals_ : memory_;
            auto &destination = writing ? memory_ : locals_;
            const auto from = writing ? *buffer : at, to = writing ? at : *buffer;
            const auto known = source.read_bits(from, bytes);
#if TAROO_HAS_BITWRIGHT
            const auto value = specialize(arena().context.wrap(source.semantic_value(from, bytes, false).id_));
            if (options_.capture_semantics && writing)
                out_.semantic_writes.push_back({at, bytes, snapshot(value)});
            if (options_.capture_semantics && options_.capture_memory_effects) {
                auto captured = snapshot(value);
                out_.memory_trace_complete &= captured.exact();
                out_.memory_accesses.push_back({writing, at, bytes, captured, pc_of(call), out_.steps});
            }
#endif
            destination.write_bits(to, known, "wide runtime transfer");
#if TAROO_HAS_BITWRIGHT
            write_expression(destination, to, bytes, value);
#endif
            if (in_state(at)) return {}; // register traffic, as on the scalar path
            if (!writing) {
                out_.reads.emplace_back(at, bytes);
                return {};
            }
            // EvalWrite::value holds at most 8 bytes: log a fully concrete
            // transfer as concrete 8-byte chunks, so known data is not taken
            // for the guest's. Anything partly unknown stays one entry.
            std::vector<EvalWrite> chunks;
            for (unsigned offset = 0; offset < bytes; offset += 8) {
                const unsigned chunk = std::min(8u, bytes - offset);
                const auto value = source.read(from + offset, chunk);
                if (!value) {
                    chunks.clear();
                    break;
                }
                chunks.push_back({at + offset, chunk, value, {}, out_.steps});
            }
            if (chunks.empty()) out_.writes.push_back({at, bytes, std::nullopt, "wide runtime transfer", out_.steps});
            else out_.writes.insert(out_.writes.end(), chunks.begin(), chunks.end());
            return {};
        }
        // The runtime memory interface: the whole reason for a byte store.
        const bool writing = name.starts_with("__taroo_write_");
        const bool reading = name.starts_with("__taroo_read_");
        if (reading || writing) {
            llvm::StringRef width = name.drop_front(writing ? 14 : 13);
            unsigned bits = 0;
            if (width.getAsInteger(10, bits) || bits == 0 || bits % 8 != 0 || bits > 64) {
                // read_bytes / write_bytes: a block move, not modelled yet.
                unsupported(call, std::format("{}", name.str()));
                return {};
            }
            const unsigned bytes = bits / 8;
            Val address = resolve_memory_address(call.getArgOperand(1));
#if TAROO_HAS_BITWRIGHT
            if (!address && replay_memory_address(call, address) && !address) return {};
#endif
            if (!address) {
                // A replayed indexed store selects exactly one address before
                // entering the ordinary write path. Reads may also join values;
                // writes must never apply their effect to every alternative.
                const bool handled = access_indexed(call, bytes, writing, address);
                if (handled && (!writing || !address)) return {};
#if TAROO_HAS_BITWRIGHT
                if (!handled && !writing && immutable_table_read(call, bytes)) return {};
#endif
                if (!handled) {
                    out_.stop = EvalStop::Unknown;
                    out_.detail = std::format("a guest address the path does not determine, at {}",
                                              address_of(call));
                    const auto known = this->bits(call.getArgOperand(1));
                    if (known.getBitWidth() <= 64)
                        out_.detail += std::format(" (known zero {:#x}, one {:#x})",
                                                  known.Zero.getZExtValue(), known.One.getZExtValue());
                    out_.detail += ": " + explain(call.getArgOperand(1));
#if TAROO_HAS_BITWRIGHT
                    if (options_.trace_dispatch_dependencies)
                        out_.unresolved_address = snapshot(expression(call.getArgOperand(1)));
#endif
                    return {};
                }
            }
            const std::uint64_t at = address->getLimitedValue();
            if (writing) {
                if (at > UINT64_MAX - (bytes - 1)) {
                    unsupported(call, "guest write range wraps the address space");
                    return {};
                }
#if TAROO_HAS_BITWRIGHT
                if (options_.capture_semantics)
                    out_.semantic_writes.push_back({at, bytes, snapshot(expression(call.getArgOperand(2)))});
                if (options_.capture_semantics && options_.capture_memory_effects) {
                    auto value = snapshot(expression(call.getArgOperand(2)));
                    out_.memory_trace_complete &= value.exact();
                    out_.memory_accesses.push_back({true, at, bytes, value, pc_of(call), out_.steps});
                }
#endif
                Val value = get(call.getArgOperand(2));
                std::string why;
                if (value) {
                    memory_.write(at, bytes, value->getLimitedValue());
                } else {
                    why = explain(call.getArgOperand(2));
                    memory_.write_bits(at, this->bits(call.getArgOperand(2)), why);
#if TAROO_HAS_BITWRIGHT
                    write_expression(at, bytes, expression(call.getArgOperand(2)));
#endif
                    note_unknown(why);
                }
                if (!in_state(at)) {
                    EvalWrite write;
                    write.address = at;
                    write.bytes = bytes;
                    write.order = out_.steps;
                    if (value) write.value = value->getLimitedValue();
                    else write.symbolic = why;
                    out_.writes.push_back(write);
                }
                return {};
            }
            if (!in_state(at)) out_.reads.emplace_back(at, bytes);
#if TAROO_HAS_BITWRIGHT
            if (options_.capture_semantics && options_.capture_memory_effects) {
                auto value = snapshot(read_expression(at, bytes));
                out_.memory_trace_complete &= value.exact();
                out_.memory_accesses.push_back({false, at, bytes, value, pc_of(call), out_.steps});
            }
#endif
            auto value = memory_.read(at, bytes);
            set(&call, value ? Val(llvm::APInt(bits, *value)) : std::nullopt);
            return {};
        }
        // An architectural fault and a missing runtime model are different
        // blockers. Neither permits execution past the call or a fallback
        // environment value to be substituted for the real observation.
        if (name.starts_with("__taroo_")) {
            if (name == "__taroo_fault") {
                out_.stop = EvalStop::Fault;
                out_.detail = name.str();
                if (call.arg_size() == 4)
                    if (const auto *name_global = llvm::dyn_cast<llvm::GlobalVariable>(call.getArgOperand(3)->stripPointerCasts());
                        name_global && name_global->hasInitializer())
                        if (const auto *text = llvm::dyn_cast<llvm::ConstantDataSequential>(name_global->getInitializer());
                            text && text->isCString())
                            out_.fault = text->getAsCString().str();
#if TAROO_HAS_BITWRIGHT
                // The lifted divide tests (divisor == 0) | overflow before its
                // fault block: keep which one held, as an exact predicate.
                if (out_.fault == "#DE" && options_.capture_semantics)
                    if (const auto *either = llvm::dyn_cast_or_null<llvm::BinaryOperator>(last_condition_);
                        either && either->getOpcode() == llvm::Instruction::Or)
                        for (const auto *operand : {either->getOperand(0), either->getOperand(1)})
                            if (const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(operand);
                                cmp && cmp->getPredicate() == llvm::CmpInst::ICMP_EQ)
                                if (const auto *zero = llvm::dyn_cast<llvm::ConstantInt>(cmp->getOperand(1)); zero && zero->isZero()) {
                                    out_.fault_divisor_zero = snapshot(expression(cmp));
                                    break;
                                }
#endif
            } else if (name.starts_with("__taroo_op.x86.cpuid") && call.arg_size() == 3 &&
                       call.getType()->isStructTy() && call.getType()->getStructNumElements() == 4) {
                cpuid(call);
            } else if (name.starts_with("__taroo_op.x86.xgetbv") && call.arg_size() == 2 &&
                       call.getType()->isIntegerTy(64)) {
                xgetbv(call);
            } else if (name == "__taroo_environment" && call.arg_size() == 4 && call.getType()->isIntegerTy(64) &&
                       get(call.getArgOperand(1)) == llvm::APInt(32, 3) && get(call.getArgOperand(2)) &&
                       get(call.getArgOperand(2))->ult(2)) {
                timestamp(call, get(call.getArgOperand(2))->getZExtValue());
            } else if (name == "__taroo_environment" || name.starts_with("__taroo_op.x86.cpuid") ||
                       name.starts_with("__taroo_op.x86.xgetbv")) {
                // Reads of the machine environment (time stamp, CPU identity,
                // enabled state) without memory effects. Their result is no
                // value recovery may assume: an unknown, so any use stays
                // inexact, while protector junk that discards it is exact.
                if (!call.getType()->isVoidTy()) set(&call, std::nullopt);
                if (options_.capture_semantics) out_.environment_reads.push_back(address_of(call));
            } else if (name == "__taroo_opaque" || name.starts_with("__taroo_op.")) {
                unsupported(call, "intrinsic model required: " + name.str());
            } else {
                unsupported(call, "runtime helper model required: " + name.str());
            }
            return {};
        }
        if (options_.capture_semantics) out_.semantic_gaps.push_back("unmodeled call: " + name.str());
        set(&call, std::nullopt);
        return {};
    }

    bool in_state(std::uint64_t address) const {
        return address >= options_.state_base && address - options_.state_base < layout_.size();
    }

    // Only alloca/GEP provenance grants access to compiler-local storage;
    // a guest integer with the same numerical address must not alias it.
    const llvm::AllocaInst *local_base(const llvm::Value *pointer) const {
        pointer = pointer->stripPointerCasts();
        while (const auto *gep = llvm::dyn_cast<llvm::GEPOperator>(pointer))
            pointer = gep->getPointerOperand()->stripPointerCasts();
        return llvm::dyn_cast<llvm::AllocaInst>(pointer);
    }

    std::optional<std::uint64_t> local_address(const llvm::Value *pointer, unsigned bytes) {
        const auto *base = local_base(pointer);
        const auto allocation = allocations_.find(base);
        const auto address = get(pointer), start = base ? get(base) : Val{};
        if (allocation == allocations_.end() || !address || !start) return {};
        const auto at = address->getLimitedValue(), first = start->getLimitedValue();
        if (at < first || at - first > allocation->second || bytes > allocation->second - (at - first))
            return {};
        return at;
    }

    bool local_initialized(std::uint64_t at, unsigned bytes) const {
        for (unsigned i = 0; i < bytes; ++i)
            if (!locals_.written_.contains(at + i) && !locals_.unknown_.contains(at + i)) return false;
        return true;
    }

    // A read of constant image memory at an address its known bits confine
    // to a small cube inside non-writable sections: the value is a selection
    // over every address of the cube (a table lookup), without forking.
    bool immutable_table_read(const llvm::CallInst &call, unsigned bytes) {
        const auto *image = memory_.image();
        if (!image) return false;
        const auto known = this->bits(call.getArgOperand(1));
        if (known.getBitWidth() != 64) return false;
        const std::uint64_t fixed = known.One.getZExtValue();
        const std::uint64_t free = ~(known.Zero | known.One).getZExtValue();
        // Each entry is a select node in every expression that reads it.
        if (std::popcount(free) > 6) return false;
        auto constant_at = [&](std::uint64_t at) -> std::optional<std::uint64_t> {
            for (unsigned i = 0; i < bytes; ++i) {
                const auto *segment = image->segment_at(at + i);
                if (!segment || image::has(segment->perms, image::Perm::Write) || memory_.written().contains(at + i))
                    return std::nullopt;
            }
            return memory_.read(at, bytes);
        };
        std::vector<std::pair<std::uint64_t, std::uint64_t>> table;
        // Every subset of the free bits, in increasing order.
        for (std::uint64_t subset = 0;; subset = (subset - free) & free) {
            const auto at = fixed | subset;
            const auto value = constant_at(at);
            if (!value) return false;
            table.emplace_back(at, *value);
            if (subset == free) break;
        }
        const auto address = expression(call.getArgOperand(1));
        if (!address) return false;
        const unsigned width = bytes * 8;
        auto result = arena().constant(llvm::APInt(width, table.back().second));
        for (std::size_t i = table.size() - 1; i-- > 0;)
            if (table[i].second != table.back().second)
                result = address.eq(arena().constant(llvm::APInt(64, table[i].first)))
                             .select(arena().constant(llvm::APInt(width, table[i].second)), result);
        set_bits(&call, arena().known(result));
        expressions_[&call] = result;
        // Like a joined indexed read: the selection is the value, but it does
        // not identify the one table entry the guest actually read.
        if (options_.capture_semantics && options_.capture_memory_effects) out_.memory_trace_complete = false;
        return true;
    }

    bool access_indexed(const llvm::CallInst &call, unsigned bytes, bool writing, Val &resolved) {
        const auto address = bits(call.getArgOperand(1));
        if (address.getBitWidth() != 64) return false;
        const llvm::APInt unknown = ~(address.Zero | address.One);
        const unsigned count = unknown.popcount();
        std::vector<std::uint64_t> addresses;
#if TAROO_HAS_BITWRIGHT
        const auto raw_index = expression(call.getArgOperand(1));
        // Block semantics needs one predicate for equivalent address formulas,
        // even when MBA noise gives repeated accesses different expression trees.
        auto index = options_.capture_semantics
            ? specialize(arena().simplify(raw_index)) : raw_index;
        if (auto candidates = arena().finite(index, options_.max_read_addresses))
            addresses = std::move(*candidates);
        if (addresses.empty() && options_.normalize_expressions) {
            if (defined_machine_value(call.getArgOperand(1))) {
                index = specialize(normalize(index));
                if (auto candidates = arena().finite(index, options_.max_read_addresses))
                    addresses = std::move(*candidates);
            }
        }
        // Normalization can expose equivalent addresses but lose structural
        // finite-set precision (e.g. a zext(i1) rewritten into flag arithmetic).
        // Both sets over-approximate the same value, so retain their intersection.
        if (options_.capture_semantics && index != raw_index)
            if (auto original = arena().finite(raw_index, options_.max_read_addresses)) {
                if (addresses.empty()) addresses = std::move(*original);
                else std::erase_if(addresses, [&](auto value) {
                    return !std::ranges::binary_search(*original, value);
                });
            }
#endif
        std::erase_if(addresses, [&](auto value) {
            return (value & address.Zero.getZExtValue()) || (value & address.One.getZExtValue()) != address.One.getZExtValue();
        });
        if (addresses.empty()) {
            if (count >= 32 || (std::uint64_t{1} << count) > options_.max_read_addresses)
                return false;
            addresses.push_back(address.One.getZExtValue());
            for (unsigned bit = 0; bit < 64; ++bit) {
                if (!unknown[bit]) continue;
                const auto size = addresses.size();
                for (std::size_t i = 0; i < size; ++i)
                    addresses.push_back(addresses[i] | (std::uint64_t{1} << bit));
            }
        }
#if TAROO_HAS_BITWRIGHT
        filter_branch_candidates(call.getArgOperand(1), raw_index, addresses);
        if (addresses.empty()) {
            out_.stop = EvalStop::Unknown;
            out_.detail = "no indexed address satisfies the recorded path equalities";
            return true;
        }
#endif
        // The joined-read representation describes a value, not simultaneous
        // accesses. There is no corresponding sound unconditional joined store.
        if (writing && addresses.size() > 1 && !options_.fork_indexed_reads) return false;
        if (options_.fork_indexed_reads && addresses.size() > 1) {
            if (out_.indexed_choices_taken >= options_.indexed_choices.size()) {
                out_.stop = EvalStop::DataBranch;
                out_.branch_address = pc_of(call);
                out_.read_choices = addresses;
#if TAROO_HAS_BITWRIGHT
                if (options_.capture_semantics) out_.fork_expression = snapshot(index);
#endif
                out_.detail = std::format("indexed {} at {} has {} candidate addresses",
                                          writing ? "write" : "read", address_of(call), addresses.size());
                return true;
            }
            const unsigned selected = options_.indexed_choices[out_.indexed_choices_taken];
            if (selected >= addresses.size()) {
                out_.stop = EvalStop::Unsupported;
                out_.detail = std::format("indexed-{} choice {} is outside {} candidates",
                                          writing ? "write" : "read", selected, addresses.size());
                return true;
            }
#if TAROO_HAS_BITWRIGHT
            if (options_.capture_semantics)
                out_.guards.push_back(snapshot(index.eq(index.constant(addresses[selected]))));
            record_checked_predicate(call.getArgOperand(1), raw_index, addresses[selected]);
            if (index != raw_index) {
                memory_.symbolic_bindings_.emplace_back(raw_index.raw(), addresses[selected]);
                constrain(raw_index, addresses[selected]);
            }
            memory_.symbolic_bindings_.emplace_back(index.raw(), addresses[selected]);
            constrain(index, addresses[selected]);
#endif
            ++out_.indexed_choices_taken;
            const auto at = addresses[selected];
            if (writing) {
                out_.indexed_writes.push_back({bytes, addresses, selected});
                resolved = llvm::APInt(64, at);
                return true;
            }
            out_.indexed_reads.push_back({bytes, addresses, selected});
            out_.reads.emplace_back(at, bytes);
            set_bits(&call, memory_.read_bits(at, bytes));
#if TAROO_HAS_BITWRIGHT
            expressions_[&call] = read_expression(at, bytes);
            if (options_.capture_semantics && options_.capture_memory_effects) {
                auto value = snapshot(expressions_[&call]);
                out_.memory_trace_complete &= value.exact();
                out_.memory_accesses.push_back({false, at, bytes, value, pc_of(call), out_.steps});
            }
#endif
            return true;
        }
        if (writing) {
            // A proved singleton needs no path choice, just like a concrete
            // address. Finite-set inference is a conservative over-approximation.
            out_.indexed_writes.push_back({bytes, addresses, 0u});
            resolved = llvm::APInt(64, addresses.front());
            return true;
        }
        llvm::KnownBits joined(bytes * 8);
        bool first = true;
#if TAROO_HAS_BITWRIGHT
        bw::Expr selected;
        memory_.symbolic_indices_[index.raw()] = addresses;
#endif
        for (auto at : addresses) {
            const auto candidate = memory_.read_bits(at, bytes);
            joined = first ? candidate : joined.intersectWith(candidate);
#if TAROO_HAS_BITWRIGHT
            auto value = read_expression(at, bytes);
            selected = first ? value : index.eq(index.constant(at)).select(value, selected);
#endif
            first = false;
        }
        out_.indexed_reads.push_back({bytes, std::move(addresses), std::nullopt});
        set_bits(&call, std::move(joined));
#if TAROO_HAS_BITWRIGHT
        expressions_[&call] = selected;
        if (options_.capture_semantics && options_.capture_memory_effects) {
            const auto &actual_addresses = out_.indexed_reads.back().addresses;
            if (actual_addresses.size() == 1) {
                auto value = snapshot(selected);
                out_.memory_trace_complete &= value.exact();
                out_.memory_accesses.push_back({false, actual_addresses.front(), bytes, value, pc_of(call), out_.steps});
            } else {
                // A joined value is sufficient for value recovery but does not
                // identify the one memory operation that actually occurred.
                out_.memory_trace_complete = false;
            }
        }
#endif
        return true;
    }

    Result<void> visit(const llvm::Instruction &inst) {
#if TAROO_HAS_BITWRIGHT
        if (const auto *extract = llvm::dyn_cast<llvm::ExtractValueInst>(&inst);
            extract && extract->getNumIndices() == 1 && inst.getType()->isIntegerTy())
            if (auto found = aggregates_.find(extract->getAggregateOperand());
                found != aggregates_.end() && extract->getIndices()[0] < found->second.size()) {
                const auto e = found->second[extract->getIndices()[0]];
                set_bits(&inst, arena().known(e));
                expressions_[&inst] = e;
                return {};
            }
        if (floating(inst)) return {};
#endif
        if (const auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&inst)) {
            Val base = get(gep->getPointerOperand());
            llvm::APInt offset(64, 0);
            llvm::SmallMapVector<llvm::Value *, llvm::APInt, 4> variable;
            if (!base || !llvm::cast<llvm::GEPOperator>(gep)->collectOffset(
                             fn_.getDataLayout(), 64, variable, offset) ||
                !variable.empty()) {
                set(gep, std::nullopt);
                return {};
            }
            set(gep, *base + offset);
            return {};
        }
        if (const auto *alloca = llvm::dyn_cast<llvm::AllocaInst>(&inst)) {
            // Somewhere of its own, below the State, sized by the allocation.
            const auto allocation = alloca->getAllocationSize(fn_.getDataLayout());
            if (!allocation || allocation->isScalable() || allocation->getFixedValue() > max_local_bytes) {
                unsupported(inst, "unbounded compiler-local allocation");
                return {};
            }
            const std::uint64_t size = allocation->getFixedValue();
            next_alloca_ -= size + alloca_gap;
            allocations_[alloca] = size;
            set(alloca, llvm::APInt(64, next_alloca_));
            return {};
        }
        if (const auto *load = llvm::dyn_cast<llvm::LoadInst>(&inst)) {
            Val address = get(load->getPointerOperand());
            llvm::Type *type = load->getType();
            if (!address || !type->isIntegerTy() || type->getIntegerBitWidth() > 512) {
                out_.memory_trace_complete = false;
                set(load, std::nullopt);
                return {};
            }
            const unsigned bits = type->getIntegerBitWidth();
            const auto bytes = (bits + 7) / 8;
            const bool local = local_base(load->getPointerOperand()) != nullptr;
            if (local && (!local_address(load->getPointerOperand(), bytes) ||
                          !local_initialized(address->getLimitedValue(), bytes))) {
                unsupported(inst, "out-of-bounds or uninitialized compiler-local load");
                return {};
            }
            if ((!local && (!in_state(address->getLimitedValue()) ||
                bytes > layout_.size() - (address->getLimitedValue() - options_.state_base))) ||
                load->isAtomic() || load->isVolatile())
                out_.memory_trace_complete = false;
            auto &storage = local ? locals_ : memory_;
            set_bits(load, storage.read_bits(address->getLimitedValue(), bytes).trunc(bits));
#if TAROO_HAS_BITWRIGHT
            if (!get(load)) expressions_[load] = specialize(arena().context.wrap(
                storage.semantic_value(address->getLimitedValue(), bytes, false).id_)).trunc(bits);
#endif
            return {};
        }
        if (const auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst)) {
            Val address = get(store->getPointerOperand());
            if (!address) {
                out_.memory_trace_complete = false;
                if (options_.capture_semantics) out_.semantic_gaps.push_back("store with unknown address");
                return {};
            }
            llvm::Type *type = store->getValueOperand()->getType();
            // The bytes the store overwrites: (N+7)/8 for iN, and the full
            // width of a float, x86_fp80 (10) or vector (e.g. 16 for <2 x i64>),
            // so no byte of a wide non-integer store keeps a stale value.
            const llvm::TypeSize store_size = fn_.getDataLayout().getTypeStoreSize(type);
            if (store_size.isScalable()) {
                unsupported(inst, "scalable store");
                return {};
            }
            const auto bytes = static_cast<unsigned>(store_size.getFixedValue());
            const bool local = local_base(store->getPointerOperand()) != nullptr;
            if (local && (!local_address(store->getPointerOperand(), bytes) ||
                          !type->isIntegerTy() || type->getIntegerBitWidth() > 512)) {
                unsupported(inst, "unsupported compiler-local store");
                return {};
            }
            auto &storage = local ? locals_ : memory_;
            if ((!local && (!in_state(address->getLimitedValue()) ||
                bytes > layout_.size() - (address->getLimitedValue() - options_.state_base))) ||
                store->isAtomic() || store->isVolatile())
                out_.memory_trace_complete = false;
#if TAROO_HAS_BITWRIGHT
            if (options_.capture_semantics && !local) out_.semantic_writes.push_back({address->getLimitedValue(), bytes,
                type->isIntegerTy() ? snapshot(expression(store->getValueOperand())) : SemanticExpression{}});
#endif
            Val value = type->isIntegerTy() && type->getIntegerBitWidth() <= 64
                            ? get(store->getValueOperand())
                            : std::nullopt;
            if (value) {
                storage.write(address->getLimitedValue(), bytes, value->getLimitedValue());
            } else {
                std::string why = explain(store->getValueOperand());
                if (type->isIntegerTy())
                    storage.write_bits(address->getLimitedValue(), bits(store->getValueOperand()), why);
                else storage.forget(address->getLimitedValue(), bytes, why);
#if TAROO_HAS_BITWRIGHT
                if (type->isIntegerTy())
                    write_expression(storage, address->getLimitedValue(), bytes, expression(store->getValueOperand()));
#endif
                note_unknown(why);
            }
            return {};
        }
        if (const auto *freeze = llvm::dyn_cast<llvm::FreezeInst>(&inst)) {
            // Defined machine values are unchanged by LLVM's freeze. Opaque
            // inputs stay opaque; in particular this does not define poison.
            set(freeze, get(freeze->getOperand(0)));
            return {};
        }
        if (const auto *select = llvm::dyn_cast<llvm::SelectInst>(&inst)) {
            Val cond = get(select->getCondition());
            // Keep selects symbolic. A replay choice belongs to a branch
            // that stopped evaluation; an earlier select must not consume it.
            if (!cond) {
                set(select, std::nullopt);
                return {};
            }
            const auto *chosen = cond->isZero() ? select->getFalseValue() : select->getTrueValue();
#if TAROO_HAS_BITWRIGHT
            auto e = expression(chosen);
#endif
            if (select->getType()->isIntegerTy()) set_bits(select, bits(chosen));
            else set(select, get(chosen));
#if TAROO_HAS_BITWRIGHT
            if (e) expressions_[select] = e;
#endif
            return {};
        }
        if (const auto *cmp = llvm::dyn_cast<llvm::ICmpInst>(&inst)) {
            Val a = get(cmp->getOperand(0)), b = get(cmp->getOperand(1));
            if (!a || !b) {
                set(cmp, std::nullopt);
                return {};
            }
            bool result = false;
            switch (cmp->getPredicate()) {
            case llvm::CmpInst::ICMP_EQ: result = a->eq(*b); break;
            case llvm::CmpInst::ICMP_NE: result = a->ne(*b); break;
            case llvm::CmpInst::ICMP_UGT: result = a->ugt(*b); break;
            case llvm::CmpInst::ICMP_UGE: result = a->uge(*b); break;
            case llvm::CmpInst::ICMP_ULT: result = a->ult(*b); break;
            case llvm::CmpInst::ICMP_ULE: result = a->ule(*b); break;
            case llvm::CmpInst::ICMP_SGT: result = a->sgt(*b); break;
            case llvm::CmpInst::ICMP_SGE: result = a->sge(*b); break;
            case llvm::CmpInst::ICMP_SLT: result = a->slt(*b); break;
            case llvm::CmpInst::ICMP_SLE: result = a->sle(*b); break;
            default: unsupported(inst, "an icmp predicate"); return {};
            }
            set(cmp, llvm::APInt(1, result));
            return {};
        }
        if (const auto *cast = llvm::dyn_cast<llvm::CastInst>(&inst)) {
            Val v = get(cast->getOperand(0));
            llvm::Type *to = cast->getType();
            if (!v || !to->isIntegerTy()) {
                set(cast, std::nullopt);
                return {};
            }
            const unsigned bits = to->getIntegerBitWidth();
            switch (cast->getOpcode()) {
            case llvm::Instruction::Trunc: set(cast, v->trunc(bits)); return {};
            case llvm::Instruction::ZExt: set(cast, v->zext(bits)); return {};
            case llvm::Instruction::SExt: set(cast, v->sext(bits)); return {};
            case llvm::Instruction::PtrToInt:
            case llvm::Instruction::IntToPtr:
            case llvm::Instruction::BitCast: set(cast, v->zextOrTrunc(bits)); return {};
            default: set(cast, std::nullopt); return {};
            }
        }
        if (const auto *binary = llvm::dyn_cast<llvm::BinaryOperator>(&inst)) {
            Val a = get(binary->getOperand(0)), b = get(binary->getOperand(1));
            if (!a || !b) {
                set(binary, std::nullopt);
                return {};
            }
            const unsigned bits = a->getBitWidth();
            switch (binary->getOpcode()) {
            case llvm::Instruction::Add: set(binary, *a + *b); return {};
            case llvm::Instruction::Sub: set(binary, *a - *b); return {};
            case llvm::Instruction::Mul: set(binary, *a * *b); return {};
            case llvm::Instruction::And: set(binary, *a & *b); return {};
            case llvm::Instruction::Or: set(binary, *a | *b); return {};
            case llvm::Instruction::Xor: set(binary, *a ^ *b); return {};
            case llvm::Instruction::Shl:
                set(binary, b->uge(bits) ? llvm::APInt(bits, 0) : a->shl(*b));
                return {};
            case llvm::Instruction::LShr:
                set(binary, b->uge(bits) ? llvm::APInt(bits, 0) : a->lshr(*b));
                return {};
            case llvm::Instruction::AShr:
                set(binary, a->ashr(b->uge(bits) ? bits - 1 : b->getLimitedValue()));
                return {};
            case llvm::Instruction::UDiv:
            case llvm::Instruction::URem:
            case llvm::Instruction::SDiv:
            case llvm::Instruction::SRem: {
                const bool signed_op = binary->getOpcode() == llvm::Instruction::SDiv ||
                                       binary->getOpcode() == llvm::Instruction::SRem;
                if (signed_op && !signed_division_operands_defined(binary)) {
                    // Apparent constants from poison-generating instructions
                    // are not concrete facts. Keep this result opaque too.
                    set(binary, std::nullopt);
                    return {};
                }
                if (b->isZero()) {
                    // The guest divides by zero: a fault, as on the machine.
                    out_.stop = EvalStop::Fault;
                    out_.detail = std::format("a division by zero at {}", address_of(inst));
                    return {};
                }
                if (signed_op && a->isMinSignedValue() && b->isAllOnes()) {
                    out_.stop = EvalStop::Fault;
                    out_.detail = std::format("a signed division overflow at {}", address_of(inst));
                    return {};
                }
                if (binary->getOpcode() == llvm::Instruction::SDiv && binary->isExact() &&
                    !a->srem(*b).isZero()) {
                    out_.stop = EvalStop::Fault;
                    out_.detail = std::format("an undefined exact signed division at {}", address_of(inst));
                    return {};
                }
                switch (binary->getOpcode()) {
                case llvm::Instruction::UDiv: set(binary, a->udiv(*b)); break;
                case llvm::Instruction::URem: set(binary, a->urem(*b)); break;
                case llvm::Instruction::SDiv: set(binary, a->sdiv(*b)); break;
                default: set(binary, a->srem(*b)); break;
                }
                return {};
            }
            default: set(binary, std::nullopt); return {};
            }
        }
        if (llvm::isa<llvm::UnreachableInst>(&inst)) {
            out_.stop = EvalStop::Fault;
            out_.detail = "unreachable";
            return {};
        }
        // Anything else leaves its result unknown rather than stopping: it
        // may well be dead, and an unknown is a fact the caller can use.
        // Side effects cannot be discarded merely because the result is dead
        // (notably fences and atomic read/modify/write instructions).
        if (inst.mayHaveSideEffects()) {
            out_.memory_trace_complete = false;
            if (options_.capture_semantics)
                out_.semantic_gaps.push_back("unmodeled instruction effects: " + std::string(inst.getOpcodeName()));
        }
        if (!inst.getType()->isVoidTy()) set(&inst, std::nullopt);
        return {};
    }

    const llvm::Function &fn_;
    const lift::StateLayout &layout_;
    ByteStore &memory_;
    ByteStore locals_;
    llvm::DenseMap<const llvm::AllocaInst *, std::uint64_t> allocations_;
    const EvalOptions &options_;
    // Evaluation looks up immutable LLVM identities; no ordering or retained
    // references are needed across insertions. These tables are handler-local.
    llvm::DenseMap<const llvm::Value *, Val> values_;
    llvm::DenseMap<const llvm::Value *, llvm::KnownBits> partial_;
#if TAROO_HAS_BITWRIGHT
    llvm::DenseMap<const llvm::Value *, bw::Expr> expressions_;
    // Members of struct-typed results (cpuid) by index, for extractvalue.
    llvm::DenseMap<const llvm::Value *, std::vector<bw::Expr>> aggregates_;
#endif
    // Compiler-local allocations live in `locals_`, their own address space,
    // carved downward from here. The value only has to keep them apart from
    // each other; it matches the default State base to read well in traces.
    static constexpr std::uint64_t alloca_top = 0xdead'0000'0000;
    // Unused bytes between consecutive allocations.
    static constexpr std::uint64_t alloca_gap = 16;
    // Largest alloca or compiler memory intrinsic (memset/memcpy) modelled
    // byte by byte. Lifted handlers use small transport buffers only.
    static constexpr std::uint64_t max_local_bytes = 1u << 20;
    std::uint64_t next_alloca_ = alloca_top;
    EvalResult out_;
    DispatchProvenance provenance_;
    std::unordered_map<std::uint64_t, bw::Expr> specialized_;
    const llvm::Value *last_condition_ = nullptr;  // of the last conditional branch taken
    // The arena's name for the current bindings and masks, until constrain().
    std::optional<SymbolicArena::Facts> facts_;
    const SymbolicArena::Facts &facts() {
        if (!facts_) facts_ = SymbolicArena::facts(memory_.symbolic_bindings_, memory_.symbolic_masks_);
        return *facts_;
    }
};

Result<EvalResult> evaluate(const llvm::Function &fn, const lift::StateLayout &layout,
                            ByteStore &memory, const EvalOptions &options) {
    return detail::evaluate_native_entry(fn, layout, memory, options, nullptr);
}

Result<EvalResult> detail::evaluate_native_entry(const llvm::Function &fn, const lift::StateLayout &layout,
                            ByteStore &memory, const EvalOptions &options, const llvm::BasicBlock *entry) {
    if (fn.isDeclaration())
        return make_error(ErrorCode::InvalidArgument, "the region function has no body");
    if (fn.arg_size() != 2)
        return make_error(ErrorCode::InvalidArgument, "not a region function");
    if (options.fork_indexed_reads && !symbolic_evaluation_available())
        return make_error(ErrorCode::Unsupported, "indexed-read forks require bitwright");
    if (entry) {
        const auto &start = fn.getEntryBlock();
        const auto *branch = llvm::dyn_cast<llvm::BranchInst>(start.getTerminator());
        if (entry->getParent() != &fn || entry == &start || !entry->phis().empty() ||
            start.size() != 1 || !branch || !branch->isUnconditional())
            return make_error(ErrorCode::InvalidArgument, "invalid shared native entry");
    }
    Evaluator evaluator(fn, layout, memory, options, entry);
#if TAROO_HAS_BITWRIGHT
    try {
        auto result = evaluator.run();
        if (!result && options.allocation_profile) options.allocation_profile->mark_failed();
        return result;
    } catch (const bw::Error &error) {
        if (options.allocation_profile) options.allocation_profile->mark_failed();
        return make_error(ErrorCode::Unsupported, std::format("symbolic evaluation: {}", error.what()));
    }
#else
    auto result = evaluator.run();
    if (!result && options.allocation_profile) options.allocation_profile->mark_failed();
    return result;
#endif
}

std::uint64_t ByteStore::symbolic_node_count() const noexcept {
#if TAROO_HAS_BITWRIGHT
    return symbolic_arena_ ? symbolic_arena_->context.size() : 0;
#else
    return 0;
#endif
}

void EvalAllocationDiagnostic::retain(InstructionRecord record) noexcept {
    try {
        if (auto existing = std::ranges::find(instructions, record.step, &InstructionRecord::step);
            existing != instructions.end()) { *existing = record; return; }
        if (instructions.size() < 32) { instructions.push_back(record); return; }
        instructions_truncated = true;
        auto least = instructions.end();
        for (auto it = instructions.begin(); it != instructions.end(); ++it) {
            if (it->failed) continue;
            if (least == instructions.end() || it->nodes_after - it->nodes_before < least->nodes_after - least->nodes_before)
                least = it;
        }
        if (least != instructions.end() && (record.failed || record.nodes_after - record.nodes_before > least->nodes_after - least->nodes_before))
            *least = record;
    } catch (...) { instructions_truncated = true; }
}

void EvalAllocationDiagnostic::mark_failed() noexcept {
    failed = true;
    if (last_stage == Instruction && last_instruction) {
        last_instruction->failed = true;
        retain(*last_instruction);
    }
}

} // namespace taroo::devirt
