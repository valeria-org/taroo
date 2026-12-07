#pragma once

// The symbolic side of the evaluator (implementation detail, bitwright builds
// only). SymbolicArena owns the bitwright Context and Engine in which every
// symbolic value of a ByteStore lineage lives, plus the analyses the
// evaluator runs over those expressions and their memo caches:
//   - simplify / specialize: canonical forms, and substitution of a path's
//     facts (bindings to constants, bit masks) into an expression;
//   - finite / finite_function: bounded value sets, and proofs that one word
//     is a function of another (used by the CFG join);
//   - known / known_with_indices: structural known bits;
//   - constrain_address: the bit facts implied by choosing one address;
//   - dependent_bits, remainder_values, reciprocal_quotient: certificates for
//     the magic-number division and remainder idioms compilers emit.
// Bitwright expressions are immutable handles into this arena; no handle
// refers into a lifted handler's LLVM IR, so expressions outlive the
// LLVMContext each handler was lifted into.

#include <set>

#if TAROO_HAS_BITWRIGHT
#include <bitwright.hpp>
#include <llvm/ADT/APInt.h>
#include <llvm/Support/KnownBits.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace taroo::devirt {
namespace bw = bitwright;
struct SymbolicArena;
// Pure, bounded round trip through LLVM. Returns the original on unsupported
// nodes/IR; input identities and declared facts stay in this same arena.
bw::Expr normalize_expression_llvm(SymbolicArena &arena, bw::Expr value);
struct ConstantProof;
class ConstantProofCache;
bw::Expr prove_expression_constants(SymbolicArena &arena, bw::Expr value,
                                    std::vector<ConstantProof> *proofs,
                                    unsigned root_timeout_ms = 5000,
                                    const ConstantProofCache *cache = nullptr);

struct SymbolicArena {
    // Node capacity of each new arena; a process-wide setting (taroo-vmcfg
    // --arena-nodes) read when an arena is created.
    static inline std::uint32_t capacity = 1u << 20;
    bw::Context context{capacity, 20000};
    bw::Engine engine = bw::Engine::deobfuscate();
    std::map<std::uint64_t, bw::Expr> simplified;
    std::map<std::uint64_t, bw::Expr> llvm_normalized;
    std::map<std::uint64_t, bw::Expr> proved_constants;
    std::map<std::uint64_t, std::uint64_t> input_addresses;
    // A node's operation and input origins are immutable once exposed as a
    // semantic expression. Shared replay prefixes need only one exactness
    // proof per node; completed proofs remain valid after a bounded failure.
    std::map<std::uint64_t, bool> semantic_exact;
    std::map<std::uint64_t, std::uint64_t> import_slots;
    // Symbols an external call produced (its result, a volatile register it
    // left), by label: exact, unlike an unmapped leaf.
    std::map<std::uint64_t, std::string> call_values;
    std::uint64_t external_calls = 0;
    // CPUID results by (leaf, subleaf) expression: one identity per query,
    // so replays of a path prefix agree on the values they read.
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::array<bw::Expr, 4>> cpuid_values;
    std::uint64_t environment_reads = 0;
    // Time-stamp reads by (selector, instruction, the path's read sequence
    // number from ByteStore::timestamp_reads_): each dynamic read is its own
    // input; replays of the same path prefix meet the same one.
    std::map<std::tuple<std::uint64_t, std::uint64_t, std::uint64_t>, bw::Expr> timestamp_values;
    using FiniteValues = std::optional<std::vector<llvm::APInt>>;
    // Expressions and their declared input facts are immutable. Path facts
    // create substituted expressions, so sibling paths cannot contaminate
    // this cache. Different enumeration limits have separate entries.
    std::map<std::pair<std::uint64_t, unsigned>, FiniteValues> finite_cache;
    using FiniteFunction = std::map<std::uint64_t, std::uint64_t>;
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::optional<FiniteFunction>> finite_functions;
    std::map<std::pair<std::uint64_t, std::uint64_t>, llvm::APInt> dependent_bit_cache;
    // Structural facts are true for every input, including after path-local
    // substitutions. Cache immutable expression IDs, never a path's masks.
    std::map<std::uint64_t, llvm::KnownBits> structural_known_cache;
    // Reachability is a property of the immutable DAG, independent of path
    // facts. Incomplete traversals never prove absence. Bound both the retained
    // roots and traversal work so large VM expressions retain the old behavior.
    static constexpr std::size_t substitution_root_limit = 1024;
    static constexpr std::size_t substitution_visit_limit = 16384;
    std::map<std::uint64_t, std::optional<std::vector<std::uint64_t>>> substitution_nodes;

    // An APInt as a plain bitwright value. Allocates no arena node.
    static bw::Value value_of(const llvm::APInt &value) {
        return bw::Value::from_limbs(static_cast<std::uint16_t>(value.getBitWidth()),
            {value.getRawData(), value.getRawData() + value.getNumWords()});
    }

    bw::Expr fresh(const llvm::KnownBits &known) {
        auto e = context.fresh_symbol(static_cast<std::uint16_t>(known.getBitWidth()));
        context.declare_known(e, {value_of(known.Zero), value_of(known.One)});
        return e;
    }

    static llvm::APInt integer(const bw::Value &value) {
        llvm::APInt result(value.width(), 0);
        for (unsigned i = 0; i * 64 < value.width(); ++i)
            result.insertBits(value.limb(i), i * 64,
                              std::min<unsigned>(64, value.width() - i * 64));
        return result;
    }

    bw::Expr constant(const llvm::APInt &value) { return context.constant(value_of(value)); }

    static bw::Budget simplification_budget(unsigned roots = 1) {
        bw::Budget budget;
        budget.node_visits = 20000 * roots;
        budget.fact_work = 20000 * roots;
        budget.pass_work = 20000 * roots;
        budget.new_nodes = 10000 * roots;
        budget.mba_calls = 16 * roots;
        budget.eqsat_work = 0;
        return budget;
    }

    bw::Expr simplify(bw::Expr value) {
        if (auto it = simplified.find(value.raw()); it != simplified.end()) return it->second;
        const auto budget = simplification_budget();
        const auto result = engine.run({value}, &budget).front().expr;
        simplified[value.raw()] = result;
        return result;
    }

    // Packed bytes often share the same finite selector graph. Give each
    // bounded batch the work of its separate calls, while sharing traversal.
    std::vector<bw::Expr> simplify_many(const std::vector<bw::Expr> &values) {
        std::vector<bw::Expr> results(values.size());
        for (std::size_t start = 0; start < values.size(); start += 8) {
            const auto end = std::min(values.size(), start + 8);
            std::vector<bw::Expr> pending;
            for (auto i = start; i < end; ++i)
                if (!simplified.contains(values[i].raw()) && std::ranges::find(pending, values[i]) == pending.end())
                    pending.push_back(values[i]);
            if (!pending.empty()) {
                const auto budget = simplification_budget(static_cast<unsigned>(pending.size()));
                const auto outcomes = engine.run(pending, &budget);
                for (std::size_t i = 0; i < pending.size(); ++i)
                    simplified[pending[i].raw()] = outcomes[i].expr;
            }
            for (auto i = start; i < end; ++i) results[i] = simplified.at(values[i].raw());
        }
        return results;
    }

    using Masks = std::map<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>>;

    bool may_contain_substitution_target(bw::Expr root, bw::Expr target) {
        // Do not suppress the backend's foreign-context/invalid-handle errors.
        if (!root || root.context() != context.wrap(root.raw()).context() ||
            target.context() != root.context()) return true;
        if (root == target) return true;
        auto found = substitution_nodes.find(root.raw());
        if (found == substitution_nodes.end()) {
            std::unordered_set<std::uint64_t> seen;
            std::vector<bw::Expr> pending{root};
            std::size_t work = 0;
            bool complete = true;
            while (!pending.empty()) {
                if (++work > substitution_visit_limit) { complete = false; break; }
                const auto current = pending.back();
                pending.pop_back();
                if (!seen.insert(current.raw()).second) continue;
                const auto node = current.node();
                if (pending.size() + node.children.size() > substitution_visit_limit) {
                    complete = false; break;
                }
                // Include every dependency, including select conditions,
                // poison operands and extension nodes; no semantic pruning.
                pending.insert(pending.end(), node.children.begin(), node.children.end());
            }
            if (substitution_nodes.size() >= substitution_root_limit)
                substitution_nodes.erase(substitution_nodes.begin());
            std::optional<std::vector<std::uint64_t>> reached;
            if (complete) {
                reached.emplace(seen.begin(), seen.end());
                std::ranges::sort(*reached);
            }
            found = substitution_nodes.emplace(root.raw(), std::move(reached)).first;
        }
        if (!found->second) return true;
        const auto &nodes = *found->second;
        return std::binary_search(nodes.begin(), nodes.end(), target.raw());
    }

    bw::Expr specialize(bw::Expr value,
        const std::vector<std::pair<std::uint64_t, std::uint64_t>> &bindings,
        const Masks &masks) {
        if (bindings.empty() && masks.empty()) return value;
        return specialize(value, bindings, masks, facts(bindings, masks));
    }

    // Every read re-specializes its value under the path's facts, and a path
    // only ever appends bindings. Results are memoized by (value, the exact
    // ordered binding prefix), resuming from the longest prefix already
    // applied, and then by (value, the masks). A prefix is named by two
    // independent 64-bit mixes and its length.
    struct Mix {
        std::uint64_t a = 0x9e3779b97f4a7c15ull, b = 0xc2b2ae3d27d4eb4full;
        void operator()(std::uint64_t x) {
            a = (a ^ x) * 0xff51afd7ed558ccdull; a ^= a >> 33;
            b = (b + x) * 0xc4ceb9fe1a85ec53ull; b ^= b >> 29;
        }
    };
    struct Facts { std::vector<Mix> prefix; Mix masked; bool has_masks = false; };
    static Facts facts(const std::vector<std::pair<std::uint64_t, std::uint64_t>> &bindings, const Masks &masks) {
        Facts f;
        f.prefix.resize(bindings.size() + 1);
        for (std::size_t i = 0; i < bindings.size(); ++i) {
            f.prefix[i + 1] = f.prefix[i];
            f.prefix[i + 1](bindings[i].first); f.prefix[i + 1](bindings[i].second); f.prefix[i + 1](i + 1);
        }
        for (const auto &[id, constraint] : masks) { f.masked(id); f.masked(constraint.first); f.masked(constraint.second); }
        f.masked(masks.size()); f.masked(~std::uint64_t{0});
        f.has_masks = !masks.empty();
        return f;
    }
    // `value` is already a fixed point of these facts (built from operands
    // specialized under them): later reads need not substitute into it.
    void mark_fixed(bw::Expr value, const Facts &f) {
        if (!value) return;
        if (f.prefix.size() > 1) specialize_cache.emplace(SpecializeKey{value.raw(), f.prefix.back().a, f.prefix.back().b}, value);
        if (f.has_masks) specialize_cache.emplace(SpecializeKey{value.raw(), f.masked.a, f.masked.b}, value);
    }
    bw::Expr specialize(bw::Expr value,
        const std::vector<std::pair<std::uint64_t, std::uint64_t>> &bindings,
        const Masks &masks, const Facts &f) {
        if (bindings.empty() && masks.empty()) return value;
        const auto &prefix = f.prefix;
        const auto original = value;
        std::size_t applied = 0;
        for (std::size_t i = bindings.size(); i > 0; --i)
            if (auto found = specialize_cache.find({original.raw(), prefix[i].a, prefix[i].b}); found != specialize_cache.end()) {
                value = found->second;
                applied = i;
                break;
            }
        // Chronological equalities may depend on earlier substitutions.
        for (std::size_t i = applied; i < bindings.size(); ++i) {
            const auto [id, chosen] = bindings[i];
            auto index = context.wrap(id);
            const auto width = index.width();
            // Out-of-range constants must still reach the backend's existing
            // validation even when the target is absent.
            if ((width >= 64 || chosen < (std::uint64_t{1} << width)) &&
                !may_contain_substitution_target(value, index)) continue;
            value = context.substitute(value, {{index, index.constant(chosen)}});
        }
        if (specialize_cache.size() > (1u << 21)) specialize_cache.clear();
        if (!bindings.empty() && applied < bindings.size())
            specialize_cache.emplace(SpecializeKey{original.raw(), prefix.back().a, prefix.back().b}, value);
        if (masks.empty()) { mark_fixed(value, f); return value; }
        const auto &masked = f.masked;
        const SpecializeKey mask_key{value.raw(), masked.a, masked.b};
        if (auto found = specialize_cache.find(mask_key); found != specialize_cache.end()) return found->second;
        const auto unmasked = value;
        for (auto [id, constraint] : masks) {
            auto input = context.wrap(id);
            const auto width = input.width();
            auto [mask, bits] = constraint;
            if ((width >= 64 || mask < (std::uint64_t{1} << width)) &&
                !may_contain_substitution_target(value, input)) continue;
            auto replacement = (input & ~input.constant(mask)) | input.constant(bits & mask);
            if (replacement == input) continue;
            // The mask projection r(x)=(x&~mask)|(bits&mask) is idempotent
            // for every bitvector. A previous specialization may already
            // contain exactly r(input); descending into it would construct
            // r(r(input)) again. Shield that exact immutable subtree. This
            // preserves each ordered substitution's value, including compound
            // inputs and overlapping masks, without introducing global facts.
            value = context.substitute(value, {{input, replacement}, {replacement, replacement}});
        }
        specialize_cache.emplace(SpecializeKey{unmasked.raw(), masked.a, masked.b}, value);
        mark_fixed(value, f);
        return value;
    }
    struct SpecializeKey {
        std::uint64_t value, a, b;
        bool operator==(const SpecializeKey &) const = default;
    };
    struct SpecializeHash {
        std::size_t operator()(const SpecializeKey &k) const noexcept { return k.value * 31 + k.a ^ (k.b << 1); }
    };
    std::unordered_map<SpecializeKey, bw::Expr, SpecializeHash> specialize_cache;

    // Backward bit propagation for address equality. Every restriction follows
    // from the recorded guard; unconstrained bits retain their original input.
    // Unsupported operations stop propagation instead of guessing an inverse.
    void constrain_address(bw::Expr root, std::uint64_t chosen, Masks &masks) {
        std::function<void(bw::Expr, llvm::APInt, llvm::APInt, unsigned)> visit;
        visit = [&](bw::Expr e, llvm::APInt mask, llvm::APInt value, unsigned depth) {
            if (depth > 64 || !e || e.width() > 64 || mask.isZero()) return;
            value &= mask;
            const auto node = e.node();
            if (node.kind == bw::Kind::Const) return;
            {
                auto &constraint = masks[e.raw()];
                const auto m = mask.getZExtValue(), v = value.getZExtValue();
                // Conflicting constraints describe an infeasible replay. The
                // original guards still exclude it; retain the earlier facts.
                if ((constraint.second ^ v) & constraint.first & m) return;
                constraint.second = (constraint.second & ~m) | v;
                constraint.first |= m;
            }
            if (node.kind == bw::Kind::Symbol) return;
            if ((node.kind == bw::Kind::Zext || node.kind == bw::Kind::Sext ||
                 node.kind == bw::Kind::Extract) && node.children[0].width() <= 64) {
                const auto width = node.children[0].width();
                const unsigned offset = node.kind == bw::Kind::Extract ? node.lo : 0;
                visit(node.children[0], mask.zextOrTrunc(width).shl(offset),
                      value.zextOrTrunc(width).shl(offset), depth + 1);
                return;
            }
            if (node.kind == bw::Kind::Concat) {
                const auto high = node.children[0], low = node.children[1];
                visit(high, mask.lshr(low.width()).trunc(high.width()),
                      value.lshr(low.width()).trunc(high.width()), depth + 1);
                visit(low, mask.trunc(low.width()), value.trunc(low.width()), depth + 1);
                return;
            }
            if (node.kind == bw::Kind::Unary) {
                const auto op = static_cast<bw::UnOp>(node.op);
                if (op == bw::UnOp::Not) visit(node.children[0], mask, ~value, depth + 1);
                if (op == bw::UnOp::Neg && mask.isMask()) visit(node.children[0], mask, -value, depth + 1);
                return;
            }
            if (node.kind != bw::Kind::Binary) return;
            auto op = static_cast<bw::BinOp>(node.op);
            auto a = node.children[0], b = node.children[1];
            auto constant_value = b.value();
            bool swapped = false;
            if (!constant_value) { constant_value = a.value(); std::swap(a, b); swapped = true; }
            if (!constant_value) return;
            const auto c = integer(*constant_value);
            switch (op) {
            case bw::BinOp::And:
                visit(a, mask & c, value & c, depth + 1); return;
            case bw::BinOp::Or:
                visit(a, mask & ~c, value & ~c, depth + 1); return;
            case bw::BinOp::Xor:
                visit(a, mask, value ^ c, depth + 1); return;
            case bw::BinOp::Add:
            case bw::BinOp::Sub:
                // Low contiguous bits are a congruence modulo a power of two.
                if (mask.isMask()) visit(a, mask, op == bw::BinOp::Add ? value - c :
                    swapped ? c - value : value + c, depth + 1);
                return;
            case bw::BinOp::Shl:
                if (!swapped && c.ult(e.width()))
                    visit(a, mask.lshr(c.getZExtValue()), value.lshr(c.getZExtValue()), depth + 1);
                return;
            case bw::BinOp::LShr:
                if (!swapped && c.ult(e.width()))
                    visit(a, mask.shl(c.getZExtValue()), value.shl(c.getZExtValue()), depth + 1);
                return;
            case bw::BinOp::Mul:
                if (c.isPowerOf2()) visit(a, mask.lshr(c.logBase2()), value.lshr(c.logBase2()), depth + 1);
                return;
            default: return;
            }
        };
        if (root && root.width() <= 64)
            visit(root, llvm::APInt::getAllOnes(root.width()), llvm::APInt(64, chosen).trunc(root.width()), 0);
    }

    struct Quotient {
        bw::Expr numerator;
        std::uint64_t divisor;
    };

    // Recognize only an unsigned full-width product's high half. The integer
    // certificate below proves the quotient for every input, not just samples.
    std::optional<Quotient> reciprocal_quotient(bw::Expr expression) {
        const unsigned width = expression.width();
        if (!width || width > 64) return {};
        const auto outer = expression.node();
        if (outer.kind == bw::Kind::Extract && outer.lo == 0 &&
            outer.children[0].width() <= 64 && outer.children[0].width() > width) {
            if (auto quotient = reciprocal_quotient(outer.children[0])) {
                // Low-word subtraction/multiplication commute with truncation:
                // trunc(x)-d*trunc(q) == trunc(x-d*q).
                quotient->numerator = quotient->numerator.trunc(static_cast<std::uint16_t>(width));
                return quotient;
            }
        }
        unsigned shift = width;
        auto high = expression;
        auto n = high.node();
        if (n.kind == bw::Kind::Binary && n.op == static_cast<int>(bw::BinOp::LShr)) {
            auto amount = n.children[1].value();
            if (!amount || integer(*amount).uge(width)) return {};
            shift += static_cast<unsigned>(integer(*amount).getZExtValue());
            high = n.children[0];
            n = high.node();
        }
        bw::Expr numerator;
        std::optional<bw::Value> multiplier;
        if (n.kind == bw::Kind::Binary && n.op == static_cast<int>(bw::BinOp::UMulHi)) {
            numerator = n.children[0];
            multiplier = n.children[1].value();
            if (!multiplier) { multiplier = numerator.value(); numerator = n.children[1]; }
        } else if (n.kind == bw::Kind::Extract && n.width == width && n.children[0].width() == width * 2) {
            auto product = n.children[0];
            if (n.lo == 0) {
                const auto shifted = product.node();
                if (shifted.kind != bw::Kind::Binary || shifted.op != static_cast<int>(bw::BinOp::LShr)) return {};
                auto amount = shifted.children[1].value();
                if (!amount || integer(*amount) != width) return {};
                product = shifted.children[0];
            } else if (n.lo != width) return {};
            const auto multiply = product.node();
            if (multiply.kind != bw::Kind::Binary || multiply.op != static_cast<int>(bw::BinOp::Mul)) return {};
            auto extended = multiply.children[0];
            multiplier = multiply.children[1].value();
            if (!multiplier) { multiplier = extended.value(); extended = multiply.children[1]; }
            const auto extension = extended.node();
            if (extension.kind != bw::Kind::Zext || extension.children[0].width() != width) return {};
            numerator = extension.children[0];
        } else return {};
        if (!multiplier || !numerator || numerator.width() != width) return {};
        const auto m = integer(*multiplier).zextOrTrunc(256);
        const auto maximum = llvm::APInt::getLowBitsSet(256, width);
        if (m.isZero() || m.ugt(maximum)) return {};
        const auto scale = llvm::APInt(256, 1).shl(shift);
        const auto divisor = (scale + m - 1).udiv(m);
        if (divisor.ult(2) || divisor.ugt(maximum)) return {};
        const auto error = divisor * m - scale;
        const auto q = maximum.udiv(divisor), r = maximum.urem(divisor);
        // x=q*d+r gives x*m=q*scale + q*error+r*m. Maximize the
        // residual over the last full quotient interval and the final partial
        // one. All arithmetic here is wider than every possible input product.
        const auto full = (q - 1) * error + (divisor - 1) * m;
        const auto last = q * error + r * m;
        if (full.uge(scale) || last.uge(scale)) return {};
        return Quotient{numerator, divisor.getZExtValue()};
    }

    // Affine forms of a certified remainder include compiler LEAs and the
    // VM's ~(~x+d*q) subtraction. Coefficients are modular bitvectors, so this
    // also handles a scaled table address without guessing any input bits.
    std::optional<std::vector<llvm::APInt>> remainder_values(bw::Expr root, unsigned limit) {
        const unsigned width = root.width();
        if (!width || width > 64) return {};
        const auto n = root.node();
        if (n.kind == bw::Kind::Binary && n.op == static_cast<int>(bw::BinOp::URem)) {
            if (auto value = n.children[1].value()) {
                const auto divisor = integer(*value).getZExtValue();
                if (divisor && divisor <= limit) {
                    std::vector<llvm::APInt> values;
                    for (std::uint64_t i = 0; i < divisor; ++i) values.emplace_back(width, i);
                    return values;
                }
            }
        }
        struct Term { bw::Expr expression; llvm::APInt coefficient; };
        std::map<std::uint64_t, Term> terms;
        std::map<std::uint64_t, Quotient> quotients;
        std::map<std::uint64_t, bool> numerators;
        llvm::APInt offset(width, 0);
        unsigned work = 128;
        std::function<bool(bw::Expr, llvm::APInt)> collect = [&](bw::Expr e, llvm::APInt coefficient) {
            if (!work) return false;
            --work;
            if (coefficient.isZero()) return true;
            if (auto value = e.value()) { offset += coefficient * integer(*value).trunc(width); return true; }
            const auto atom = e.trunc(static_cast<std::uint16_t>(width));
            if (auto quotient = reciprocal_quotient(e)) {
                quotient->numerator = quotient->numerator.trunc(static_cast<std::uint16_t>(width));
                quotients.emplace(atom.raw(), *quotient);
            }
            else if (!numerators.contains(atom.raw())) {
                const auto node = e.node();
                // Low-word affine operations commute with truncation. Never
                // cross a nonzero extract, extension, or right shift here.
                if (node.kind == bw::Kind::Extract && node.lo == 0)
                    return collect(node.children[0], coefficient);
                if (node.kind == bw::Kind::Unary) {
                    const auto op = static_cast<bw::UnOp>(node.op);
                    if (op == bw::UnOp::Not) offset -= coefficient;
                    if (op == bw::UnOp::Neg || op == bw::UnOp::Not)
                        return collect(node.children[0], -coefficient);
                }
                if (node.kind == bw::Kind::Binary) {
                    const auto op = static_cast<bw::BinOp>(node.op);
                    if (op == bw::BinOp::Add || op == bw::BinOp::Sub)
                        return collect(node.children[0], coefficient) &&
                            collect(node.children[1], op == bw::BinOp::Add ? coefficient : -coefficient);
                    if (op == bw::BinOp::Mul) {
                        for (unsigned side = 0; side < 2; ++side)
                            if (auto c = node.children[side].value())
                                return collect(node.children[1 - side], coefficient * integer(*c).trunc(width));
                    }
                    if (op == bw::BinOp::Shl)
                        if (auto c = node.children[1].value(); c && integer(*c).ult(width))
                            return collect(node.children[0], coefficient.shl(integer(*c).getZExtValue()));
                }
            }
            auto [it, inserted] = terms.try_emplace(atom.raw(), Term{atom, coefficient});
            if (!inserted) it->second.coefficient += coefficient;
            return true;
        };
        if (!collect(root, llvm::APInt(width, 1))) return {};
        // A certified quotient may divide an arbitrary compound bitvector,
        // e.g. (a+b) modulo its width. If affine expansion lost that numerator,
        // retry with the exact certified expression as an atom. Discover the
        // boundaries from the completed first pass so operand order is immaterial;
        // ordinary leaf numerators keep the original single bounded traversal.
        for (const auto &[id, quotient] : quotients)
            if (!terms.contains(quotient.numerator.raw())) numerators.emplace(quotient.numerator.raw(), true);
        if (!numerators.empty()) {
            terms.clear();
            quotients.clear();
            offset.clearAllBits();
            work = 128;
            if (!collect(root, llvm::APInt(width, 1))) return {};
        }
        std::erase_if(terms, [](const auto &entry) { return entry.second.coefficient.isZero(); });
        if (terms.size() != 2) return {};
        for (const auto &[id, quotient] : quotients) {
            const auto q = terms.find(id), x = terms.find(quotient.numerator.raw());
            if (q == terms.end() || x == terms.end() || quotient.divisor > limit) continue;
            const auto d = llvm::APInt(64, quotient.divisor).trunc(width);
            if (q->second.coefficient != -x->second.coefficient * d) continue;
            std::vector<llvm::APInt> values;
            for (std::uint64_t i = 0; i < quotient.divisor; ++i)
                values.push_back(offset + x->second.coefficient * llvm::APInt(64, i).trunc(width));
            return values;
        }
        return {};
    }

    // A conservative mask of outputs that can depend on one symbolic input.
    // Complete zero masks prove independence; a budget failure proves nothing.
    std::optional<llvm::APInt> dependent_bits(bw::Expr root, bw::Expr input) {
        unsigned remaining = 512;
        std::function<std::optional<llvm::APInt>(bw::Expr, unsigned)> visit;
        visit = [&](bw::Expr e, unsigned depth) -> std::optional<llvm::APInt> {
            const auto key = std::pair{e.raw(), input.raw()};
            if (auto found = dependent_bit_cache.find(key); found != dependent_bit_cache.end()) return found->second;
            if (!remaining-- || depth > 128) return {};
            const auto width = e.width();
            llvm::APInt result(width, 0);
            if (e.raw() < input.raw() || e.value()) return result;
            if (e == input) {
                const auto facts = bw::facts(input);
                return ~(integer(facts.known_zero) | integer(facts.known_one));
            }
            const auto n = e.node();
            std::vector<llvm::APInt> children;
            for (auto child : n.children) {
                auto mask = visit(child, depth + 1);
                if (!mask) return {};
                children.push_back(*mask);
            }
            const auto any = std::ranges::any_of(children, [](const auto &mask) { return !mask.isZero(); });
            auto carry = [&](llvm::APInt mask) {
                return mask.isZero() ? mask : llvm::APInt::getHighBitsSet(mask.getBitWidth(),
                    mask.getBitWidth() - mask.countr_zero());
            };
            if (n.kind == bw::Kind::Symbol) { }
            else if (n.kind == bw::Kind::Extract) result = children[0].extractBits(width, n.lo);
            else if (n.kind == bw::Kind::Zext) result = children[0].zext(width);
            else if (n.kind == bw::Kind::Sext) result = children[0].sext(width);
            else if (n.kind == bw::Kind::Concat) result = children[0].concat(children[1]);
            else if (n.kind == bw::Kind::Compare) result = llvm::APInt(width, any ? 1 : 0);
            else if (n.kind == bw::Kind::Select) {
                result = children[1] | children[2];
                if (!children[0].isZero() && n.children[1] != n.children[2]) {
                    auto a = n.children[1].value(), b = n.children[2].value();
                    result |= a && b ? integer(*a) ^ integer(*b) : llvm::APInt::getAllOnes(width);
                }
            } else if (n.kind == bw::Kind::Unary) {
                const auto op = static_cast<bw::UnOp>(n.op);
                result = op == bw::UnOp::Not ? children[0] : op == bw::UnOp::Neg ? carry(children[0]) :
                    any ? llvm::APInt::getAllOnes(width) : result;
            } else if (n.kind == bw::Kind::Binary) {
                const auto op = static_cast<bw::BinOp>(n.op);
                if (op == bw::BinOp::And || op == bw::BinOp::Or || op == bw::BinOp::Xor) {
                    auto a = children[0], b = children[1];
                    if (op != bw::BinOp::Xor) {
                        if (auto v = n.children[1].value()) a &= op == bw::BinOp::And ? integer(*v) : ~integer(*v);
                        if (auto v = n.children[0].value()) b &= op == bw::BinOp::And ? integer(*v) : ~integer(*v);
                    }
                    result = a | b;
                } else if (op == bw::BinOp::Add || op == bw::BinOp::Sub || op == bw::BinOp::Mul) {
                    result = carry(children[0] | children[1]);
                } else if (op == bw::BinOp::Shl || op == bw::BinOp::LShr || op == bw::BinOp::AShr) {
                    if (auto v = n.children[1].value()) {
                        const auto count = integer(*v).getLimitedValue();
                        if (op == bw::BinOp::Shl) result = count >= width ? result : children[0].shl(count);
                        else if (op == bw::BinOp::LShr) result = count >= width ? result : children[0].lshr(count);
                        else result = children[0].ashr(std::min<std::uint64_t>(count, width - 1));
                    } else if (any) result = llvm::APInt::getAllOnes(width);
                } else if (any) result = llvm::APInt::getAllOnes(width);
            } else if (any) result = llvm::APInt::getAllOnes(width);
            const auto fixed = known(e);
            result &= ~(fixed.Zero | fixed.One);
            if (dependent_bit_cache.size() == 4096) dependent_bit_cache.clear();
            dependent_bit_cache.emplace(key, result);
            return result;
        };
        return visit(root, 0);
    }

    // Prove that the second word is a function of the first over every
    // assignment of their shared inputs. A marginal value set is insufficient:
    // two independent words with the same set need not have any relation.
    // Bound both the inspected DAG and all free input bits; never sample.
    std::optional<FiniteFunction> finite_function(bw::Expr base, bw::Expr value) {
        if (!base || !value || base.width() > 64 || value.width() > 64) return {};
        const auto key = std::pair{base.raw(), value.raw()};
        if (auto found = finite_functions.find(key); found != finite_functions.end()) return found->second;
        if (base == value) {
            if (auto values = finite(base, 16)) {
                FiniteFunction identity;
                for (auto v : *values) identity.emplace(v, v);
                finite_functions.emplace(key, identity);
                return identity;
            }
        }
        auto prove = [&]() -> std::optional<FiniteFunction> {
            std::vector<bw::Expr> work{base, value}, inputs;
            std::vector<std::pair<unsigned, unsigned>> free_bits;
            std::vector<std::pair<bw::Expr, bw::Value>> environment;
            std::set<std::uint64_t> seen;
            while (!work.empty()) {
                if (seen.size() == 256) return {};
                const auto current = work.back(); work.pop_back();
                if (!seen.insert(current.raw()).second) continue;
                if (current.kind() == bw::Kind::Symbol) {
                    if (current.width() > 64) return {};
                    const auto facts = bw::facts(current);
                    const auto one = facts.known_one.limb(0), zero = facts.known_zero.limb(0);
                    const auto mask = llvm::APInt::getAllOnes(current.width()).getZExtValue();
                    const auto unknown = mask & ~(zero | one);
                    if (free_bits.size() + llvm::APInt(64, unknown).popcount() > 6) return {};
                    const auto index = static_cast<unsigned>(inputs.size());
                    inputs.push_back(current);
                    environment.emplace_back(current, bw::Value(current.width(), one));
                    for (unsigned bit = 0; bit < current.width(); ++bit)
                        if (unknown & (1ull << bit)) free_bits.emplace_back(index, bit);
                }
                for (auto child : current.children()) work.push_back(child);
            }
            FiniteFunction result;
            for (unsigned assignment = 0; assignment < (1u << free_bits.size()); ++assignment) {
                auto values = environment;
                for (unsigned bit = 0; bit < free_bits.size(); ++bit) if (assignment & (1u << bit)) {
                    const auto [index, offset] = free_bits[bit];
                    values[index].second = bw::Value(inputs[index].width(), values[index].second.limb(0) | (1ull << offset));
                }
                const auto x = integer(context.eval(base, values)).getZExtValue();
                const auto y = integer(context.eval(value, values)).getZExtValue();
                auto [at, inserted] = result.emplace(x, y);
                if ((!inserted && at->second != y) || result.size() > 16) return {};
            }
            return result;
        };
        std::optional<FiniteFunction> result;
        try { result = prove(); } catch (const bw::Error &) { }
        if (finite_functions.size() == 256) finite_functions.clear();
        finite_functions.emplace(key, result);
        return result;
    }

    // A complete over-approximation, never a sample. Structural propagation
    // preserves sparse sets (e.g. a one-bit predicate multiplied by 24), which
    // independent bit masks would expand to four possibilities instead of two.
    std::optional<std::vector<std::uint64_t>> finite(bw::Expr root, unsigned limit) {
        using Values = FiniteValues;
        std::map<std::uint64_t, Values> memo;
        unsigned work = 2000;
        bool exhausted = false;
        std::function<Values(bw::Expr, unsigned)> visit = [&](bw::Expr e, unsigned depth) -> Values {
            if (auto it = finite_cache.find({e.raw(), limit}); it != finite_cache.end()) return it->second;
            if (!work || depth > 128) { exhausted = true; return std::nullopt; }
            --work;
            if (auto it = memo.find(e.raw()); it != memo.end()) return it->second;
            const auto n = e.node();
            if (auto v = e.value()) return std::vector<llvm::APInt>{integer(*v)};
            if (auto bounded = remainder_values(e, limit)) {
                memo[e.raw()] = bounded;
                finite_cache[{e.raw(), limit}] = bounded;
                return bounded;
            }
            auto append = [&](std::vector<llvm::APInt> &out, const llvm::APInt &v) {
                if (std::find(out.begin(), out.end(), v) == out.end()) out.push_back(v);
                return out.size() <= limit;
            };
            Values values;
            if (n.kind == bw::Kind::Select) {
                auto a = visit(n.children[1], depth + 1), b = visit(n.children[2], depth + 1);
                if (a && b) {
                    values = *a;
                    for (const auto &v : *b)
                        if (!append(*values, v)) { values.reset(); break; }
                }
            } else if (n.kind == bw::Kind::Binary || n.kind == bw::Kind::Concat || n.kind == bw::Kind::Compare) {
                auto a = visit(n.children[0], depth + 1), b = visit(n.children[1], depth + 1);
                if (a && b) {
                    std::optional<FiniteFunction> forward, backward;
                    if (n.children[0] != n.children[1] && !n.children[0].value() && !n.children[1].value()) {
                        forward = finite_function(n.children[0], n.children[1]);
                        if (!forward) backward = finite_function(n.children[1], n.children[0]);
                    }
                    values = std::vector<llvm::APInt>{};
                    for (const auto &x : *a) {
                        for (const auto &y : *b) {
                            if (n.children[0] == n.children[1] && x != y) continue;
                            if (forward && (!forward->contains(x.getZExtValue()) || forward->at(x.getZExtValue()) != y.getZExtValue())) continue;
                            if (backward && (!backward->contains(y.getZExtValue()) || backward->at(y.getZExtValue()) != x.getZExtValue())) continue;
                            auto expr = n.kind == bw::Kind::Concat ? constant(x).concat(constant(y))
                                : n.kind == bw::Kind::Compare ? constant(x).cmp(static_cast<bw::CmpOp>(n.op), constant(y))
                                : constant(x).bin(static_cast<bw::BinOp>(n.op), constant(y));
                            if (!append(*values, integer(context.eval(expr, {})))) {
                                values.reset(); break;
                            }
                        }
                        if (!values) break;
                    }
                }
            } else if (n.kind == bw::Kind::Unary || n.kind == bw::Kind::Zext ||
                       n.kind == bw::Kind::Sext || n.kind == bw::Kind::Extract) {
                if (auto a = visit(n.children[0], depth + 1)) {
                    values = std::vector<llvm::APInt>{};
                    for (const auto &x : *a) {
                        auto expr = constant(x);
                        switch (n.kind) {
                        case bw::Kind::Unary: expr = expr.un(static_cast<bw::UnOp>(n.op)); break;
                        case bw::Kind::Zext: expr = expr.zext(n.width); break;
                        case bw::Kind::Sext: expr = expr.sext(n.width); break;
                        default: expr = expr.extract(n.lo, n.width); break;
                        }
                        if (!append(*values, integer(context.eval(expr, {})))) {
                            values.reset(); break;
                        }
                    }
                }
            }
            // No caller represents an empty abstract state here. If bounds
            // disagree, conservatively retain the ordinary bit-fact fallback.
            if (values && values->empty()) values.reset();
            if (!values && n.width <= 64) {
                auto f = bw::facts(e);
                const auto zero = f.known_zero.limb(0), one = f.known_one.limb(0);
                const auto mask = llvm::APInt::getAllOnes(n.width).getZExtValue();
                const auto unknown = (~(zero | one)) & mask;
                const auto count = llvm::APInt(64, unknown).popcount();
                if (count < 32 && (std::uint64_t{1} << count) <= limit) {
                    values = std::vector<llvm::APInt>{llvm::APInt(n.width, one)};
                    for (unsigned bit = 0; bit < n.width; ++bit) {
                        if (!(unknown & (std::uint64_t{1} << bit))) continue;
                        const auto size = values->size();
                        for (std::size_t i = 0; i < size; ++i)
                            values->push_back((*values)[i] | llvm::APInt(n.width, std::uint64_t{1} << bit));
                    }
                }
            }
            memo[e.raw()] = values;
            // Do not make a traversal-budget failure sticky when this node is
            // queried later as a shallower root with a fresh work budget.
            if (values || !exhausted) finite_cache[{e.raw(), limit}] = values;
            return values;
        };
        if (root.width() > 64 || !limit) return std::nullopt;
        auto values = visit(root, 0);
        if (!values) return std::nullopt;
        std::vector<std::uint64_t> result;
        for (const auto &value : *values) result.push_back(value.getZExtValue());
        std::sort(result.begin(), result.end());
        result.erase(std::unique(result.begin(), result.end()), result.end());
        return result;
    }

    // Facts bitwright's own analysis gives a single node.
    static llvm::KnownBits ordinary_known(bw::Expr e) {
        const auto f = bw::facts(e);
        llvm::KnownBits result(e.width());
        result.Zero = integer(f.known_zero);
        result.One = integer(f.known_one);
        return result;
    }

    // known() descends only through bitwise wrappers: not/and/or/xor,
    // extensions, extract, concat and comparisons. Unrelated arithmetic stays
    // a leaf with bitwright's ordinary facts; in particular an AND's
    // decrement operand does not trigger an arithmetic walk.
    static bool known_descends(const bw::Node &n) {
        if (n.kind == bw::Kind::Unary) return static_cast<bw::UnOp>(n.op) == bw::UnOp::Not;
        if (n.kind == bw::Kind::Binary) {
            const auto op = static_cast<bw::BinOp>(n.op);
            return op == bw::BinOp::And || op == bw::BinOp::Or || op == bw::BinOp::Xor;
        }
        return n.kind == bw::Kind::Zext || n.kind == bw::Kind::Sext || n.kind == bw::Kind::Extract ||
               n.kind == bw::Kind::Concat || n.kind == bw::Kind::Compare;
    }

    // Whether `decrement` is x - 1 (or x + -1) at x's exact bitvector width.
    // Operands are never equated across truncation or extension.
    static bool is_decrement_of(bw::Expr decrement, bw::Expr x) {
        const auto d = decrement.node();
        if (d.kind != bw::Kind::Binary || decrement.width() != x.width()) return false;
        const auto op = static_cast<bw::BinOp>(d.op);
        if (op == bw::BinOp::Sub && d.children[0] == x) {
            auto c = d.children[1].value();
            return c && integer(*c).isOne();
        }
        bool same = false;
        if (op == bw::BinOp::Add)
            for (unsigned term = 0; term < 2; ++term)
                if (d.children[term] == x)
                    if (auto c = d.children[1 - term].value())
                        same |= integer(*c).isAllOnes();
        return same;
    }

    // The facts a node known_descends() into derives from its children's
    // facts, which `local` already holds.
    static std::optional<llvm::KnownBits> known_combine(bw::Expr e,
                                                        const std::map<std::uint64_t, llvm::KnownBits> &local) {
        using K = llvm::KnownBits;
        const auto n = e.node();
        auto child = [&](unsigned i) { return local.at(n.children[i].raw()); };
        if (n.kind == bw::Kind::Binary) {
            const auto op = static_cast<bw::BinOp>(n.op);
            if (op != bw::BinOp::And && op != bw::BinOp::Or && op != bw::BinOp::Xor) return std::nullopt;
            const auto a = child(0), b = child(1);
            if (op == bw::BinOp::Or) return a | b;
            if (op == bw::BinOp::Xor) return a ^ b;
            auto result = a & b;
            // x & (x - 1) clears x's lowest set bit: if x's low t bits are
            // zero, the subtraction borrows through them and complements
            // bit t, so the AND clears one further bit, even when x = 0.
            for (unsigned side = 0; side < 2; ++side) {
                const auto x = n.children[side];
                if (!is_decrement_of(n.children[1 - side], x)) continue;
                const auto &facts = side == 0 ? a : b;
                const unsigned zeros = std::min<unsigned>(x.width(), facts.Zero.countr_one() + 1);
                result.Zero |= llvm::APInt::getLowBitsSet(x.width(), zeros);
            }
            return result;
        }
        if (n.kind == bw::Kind::Unary) {
            if (static_cast<bw::UnOp>(n.op) != bw::UnOp::Not) return std::nullopt;
            auto result = child(0);
            std::swap(result.Zero, result.One);
            return result;
        }
        if (n.kind == bw::Kind::Zext) return child(0).zext(n.width);
        if (n.kind == bw::Kind::Sext) return child(0).sext(n.width);
        if (n.kind == bw::Kind::Extract) return child(0).extractBits(n.width, n.lo);
        if (n.kind == bw::Kind::Concat) return child(0).concat(child(1));
        if (n.kind == bw::Kind::Compare) {
            const auto a = child(0), b = child(1);
            std::optional<bool> comparison;
            switch (static_cast<bw::CmpOp>(n.op)) {
            case bw::CmpOp::Eq: comparison = K::eq(a, b); break;
            case bw::CmpOp::Ne: comparison = K::ne(a, b); break;
            case bw::CmpOp::Ult: comparison = K::ult(a, b); break;
            case bw::CmpOp::Ule: comparison = K::ule(a, b); break;
            case bw::CmpOp::Ugt: comparison = K::ugt(a, b); break;
            case bw::CmpOp::Uge: comparison = K::uge(a, b); break;
            case bw::CmpOp::Slt: comparison = K::slt(a, b); break;
            case bw::CmpOp::Sle: comparison = K::sle(a, b); break;
            case bw::CmpOp::Sgt: comparison = K::sgt(a, b); break;
            case bw::CmpOp::Sge: comparison = K::sge(a, b); break;
            }
            if (comparison) return K::makeConstant(llvm::APInt(1, *comparison));
        }
        return std::nullopt;
    }

    // Nodes one known() query may expand. The walk is an explicit postorder,
    // not recursion: a deep wrapper chain would otherwise exhaust the Windows
    // native stack. Nodes past the bound keep their ordinary facts.
    static constexpr unsigned known_expansion_limit = 2000;

    // Structural known bits of `root`: bitwright's facts, sharpened through
    // bitwise wrappers. True for every input, so results are cached by ID.
    llvm::KnownBits known(bw::Expr root) {
        if (auto it = structural_known_cache.find(root.raw()); it != structural_known_cache.end())
            return it->second;
        unsigned remaining = known_expansion_limit;
        std::map<std::uint64_t, llvm::KnownBits> local;
        std::vector<std::pair<bw::Expr, bool>> pending{{root, false}};
        while (!pending.empty()) {
            auto [e, expanded] = pending.back();
            pending.pop_back();
            if (!expanded) {
                if (local.contains(e.raw())) continue;
                if (auto it = structural_known_cache.find(e.raw()); it != structural_known_cache.end()) {
                    local.emplace(e.raw(), it->second);
                    continue;
                }
                auto result = ordinary_known(e);
                local.emplace(e.raw(), result);
                if (result.isConstant() || !remaining) continue;
                --remaining;
                const auto n = e.node();
                if (!known_descends(n)) continue;
                pending.emplace_back(e, true);
                for (auto child : n.children) pending.emplace_back(child, false);
                continue;
            }
            auto result = local.at(e.raw());
            if (const auto additional = known_combine(e, local)) result = result.unionWith(*additional);
            // A cutoff can hide a nested clear-bit operation. Keep its weaker
            // facts sound, but allow a later root query to use a fresh budget.
            local.at(e.raw()) = result;
            if (remaining) structural_known_cache.emplace(e.raw(), result);
        }
        return local.at(root.raw());
    }

    llvm::KnownBits known_with_indices(bw::Expr e,
        const std::map<std::uint64_t, std::vector<std::uint64_t>> &read_indices) {
        auto result = known(simplify(e));
        for (const auto &[id, values] : read_indices) {
            const auto index = context.wrap(id);
            bool first = true;
            llvm::KnownBits joined(e.width());
            for (auto value : values) {
                const auto replaced = context.substitute(e, {{index, index.constant(value)}});
                if (replaced == e) { first = true; break; }
                const auto facts = known(simplify(replaced));
                joined = first ? facts : joined.intersectWith(facts);
                first = false;
            }
            if (!first) result = result.unionWith(joined);
        }
        return result;
    }
};
} // namespace taroo::devirt
#endif
