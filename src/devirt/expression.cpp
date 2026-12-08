// SemanticExpression, the public handle on an evaluator expression: a shared
// SymbolicArena plus a node ID, with human-readable formatting, input/exactness
// inspection, normalization, optional Z3 constant proving, and concrete
// evaluation.

#include "taroo/devirt/expression.hpp"
#include "symbolic.hpp"
#include <algorithm>
#include <set>

namespace taroo::devirt {
#if TAROO_HAS_BITWRIGHT
namespace {
std::vector<bw::Expr> nodes(bw::Expr root) {
    std::vector<bw::Expr> result, work{root};
    std::set<std::uint64_t> seen;
    while (!work.empty()) {
        auto at = work.back();
        work.pop_back();
        if (!seen.insert(at.raw()).second) continue;
        result.push_back(at);
        for (auto child : at.children()) work.push_back(child);
    }
    return result;
}

std::vector<ExpressionInput> inputs_of(const std::vector<bw::Expr> &expressions, SymbolicArena &arena) {
    std::vector<ExpressionInput> result;
    for (auto expr : expressions) {
        if (expr.kind() != bw::Kind::Symbol) continue;
        const auto found = arena.input_addresses.find(expr.raw());
        std::optional<std::uint64_t> address;
        if (found != arena.input_addresses.end()) address = found->second;
        std::optional<std::string> call;
        if (auto produced = arena.call_values.find(expr.raw()); produced != arena.call_values.end())
            call = produced->second;
        result.push_back({expr.raw(), expr.name().value_or(""), expr.width(), address,
                          !address.has_value() && !call, arena.known(expr), call});
    }
    return result;
}

bool is_supported_node(const bw::Node &node) {
    if (node.kind == bw::Kind::Binary) switch (static_cast<bw::BinOp>(node.op)) {
        case bw::BinOp::Add: case bw::BinOp::Sub: case bw::BinOp::Mul:
        case bw::BinOp::UMulHi: case bw::BinOp::SMulHi:
        case bw::BinOp::UDiv: case bw::BinOp::URem: case bw::BinOp::SDiv: case bw::BinOp::SRem:
        case bw::BinOp::And: case bw::BinOp::Or: case bw::BinOp::Xor:
        case bw::BinOp::Shl: case bw::BinOp::LShr: case bw::BinOp::AShr:
        case bw::BinOp::RotL: case bw::BinOp::RotR:
        case bw::BinOp::Pdep: case bw::BinOp::Pext:
            return true;
        default: return false;
    }
    if (node.kind == bw::Kind::Unary) switch (static_cast<bw::UnOp>(node.op)) {
        case bw::UnOp::Not: case bw::UnOp::Neg: case bw::UnOp::Popcnt:
        case bw::UnOp::Clz: case bw::UnOp::Ctz: case bw::UnOp::Bswap: case bw::UnOp::BitRev:
            return true;
        default: return false;
    }
    if (node.kind == bw::Kind::Compare) switch (static_cast<bw::CmpOp>(node.op)) {
        case bw::CmpOp::Eq: case bw::CmpOp::Ne:
        case bw::CmpOp::Ult: case bw::CmpOp::Ule: case bw::CmpOp::Ugt: case bw::CmpOp::Uge:
        case bw::CmpOp::Slt: case bw::CmpOp::Sle: case bw::CmpOp::Sgt: case bw::CmpOp::Sge:
            return true;
        default: return false;
    }
    if (node.kind == bw::Kind::Fp) switch (static_cast<bw::FpOp>(node.op)) {
        case bw::FpOp::Add: case bw::FpOp::Mul: case bw::FpOp::Div: case bw::FpOp::Fma:
        case bw::FpOp::Sqrt: case bw::FpOp::Rem: case bw::FpOp::Round:
        case bw::FpOp::Min: case bw::FpOp::Max:
        case bw::FpOp::Eq: case bw::FpOp::Lt: case bw::FpOp::Le:
        case bw::FpOp::Convert: case bw::FpOp::FromSbv: case bw::FpOp::FromUbv:
        case bw::FpOp::ToSbv: case bw::FpOp::ToUbv:
            return true;
        default: return false;
    }
    switch (node.kind) {
    case bw::Kind::Const:
    case bw::Kind::Symbol:
    case bw::Kind::Zext:
    case bw::Kind::Sext:
    case bw::Kind::Extract:
    case bw::Kind::Concat:
    case bw::Kind::Select:
        return true;
    default:
        return false;
    }
}
} // namespace
#endif

unsigned SemanticExpression::width() const {
#if TAROO_HAS_BITWRIGHT
    if (arena_) return arena_->context.wrap(id_).width();
#endif
    return 0;
}

SemanticExpression SemanticExpression::normalized() const {
#if TAROO_HAS_BITWRIGHT
    if (arena_) return SemanticExpression(arena_,
        normalize_expression_llvm(*arena_, arena_->context.wrap(id_)).raw());
#endif
    return *this;
}

SemanticExpression SemanticExpression::proved_constants(std::vector<ConstantProof> *proofs) const {
#if TAROO_HAS_BITWRIGHT
    if (arena_) return SemanticExpression(arena_,
        prove_expression_constants(*arena_, arena_->context.wrap(id_), proofs).raw());
#endif
    return *this;
}

std::optional<SemanticExpression> SemanticExpression::conjunction(
    std::span<const SemanticExpression> predicates) {
#if TAROO_HAS_BITWRIGHT
    if (predicates.empty() || !predicates.front().arena_) return std::nullopt;
    const auto arena = predicates.front().arena_;
    // Validate every operand before allocating nodes. Expressions from another
    // arena may have the same numeric ID and still denote independent inputs.
    if (!std::ranges::all_of(predicates, [&](const auto &predicate) {
        return predicate.arena_ == arena && predicate.width() == 1;
    })) return std::nullopt;
    try {
        std::vector<bw::Expr> level;
        level.reserve(predicates.size());
        for (const auto &predicate : predicates) level.push_back(arena->context.wrap(predicate.id_));
        // Keep added depth logarithmic even for long path prefixes. Shared
        // immutable operand DAGs retain their IDs and input preconditions.
        while (level.size() > 1) {
            std::size_t next = 0;
            for (std::size_t i = 0; i < level.size(); i += 2)
                level[next++] = i + 1 < level.size() ? level[i] & level[i + 1] : level[i];
            level.resize(next);
        }
        return SemanticExpression(arena, level.front().raw());
    } catch (const bw::Error &) {
        return std::nullopt;
    }
#endif
    return std::nullopt;
}

std::string SemanticExpression::text() const {
#if TAROO_HAS_BITWRIGHT
    if (arena_) return arena_->simplify(arena_->context.wrap(id_)).str();
#endif
    return {};
}

std::string SemanticExpression::raw_text() const {
#if TAROO_HAS_BITWRIGHT
    if (arena_) return arena_->context.wrap(id_).str();
#endif
    return {};
}

std::size_t SemanticExpression::node_count() const {
#if TAROO_HAS_BITWRIGHT
    if (arena_) return nodes(arena_->context.wrap(id_)).size();
#endif
    return 0;
}

std::vector<ExpressionInput> SemanticExpression::inputs() const {
    std::vector<ExpressionInput> result;
#if TAROO_HAS_BITWRIGHT
    if (arena_) return inputs_of(nodes(arena_->context.wrap(id_)), *arena_);
#endif
    return result;
}

bool SemanticExpression::exact() const {
    if (!arena_) return false;
#if TAROO_HAS_BITWRIGHT
    auto &cache = arena_->semantic_exact;
    if (auto found = cache.find(id_); found != cache.end()) return found->second;
    std::vector<std::pair<bw::Expr, bool>> work{{arena_->context.wrap(id_), false}};
    while (!work.empty()) {
        const auto [expr, expanded] = work.back();
        work.pop_back();
        if (cache.contains(expr.raw())) continue;
        const auto node = expr.node();
        if (node.kind == bw::Kind::Symbol) {
            cache.emplace(expr.raw(), arena_->input_addresses.contains(expr.raw()) ||
                                      arena_->call_values.contains(expr.raw()));
        } else if (node.kind == bw::Kind::Const) {
            cache.emplace(expr.raw(), true);
        } else if (!is_supported_node(node)) {
            cache.emplace(expr.raw(), false);
        } else if (!expanded) {
            work.emplace_back(expr, true);
            for (auto child : node.children)
                if (!cache.contains(child.raw())) work.emplace_back(child, false);
        } else {
            // Cache only completed proofs. If an arena query fails above,
            // unfinished ancestors have no entry that another call can trust.
            const bool exact = std::ranges::all_of(node.children,
                [&](auto child) { return cache.at(child.raw()); });
            cache.emplace(expr.raw(), exact);
        }
    }
    return cache.at(id_);
#else
    return false;
#endif
}

Result<llvm::APInt> SemanticExpression::evaluate(const std::map<std::uint64_t, llvm::APInt> &values) const {
#if TAROO_HAS_BITWRIGHT
    if (arena_) try {
        std::vector<std::pair<bw::Expr, bw::Value>> environment;
        for (const auto &input : inputs()) {
            const auto found = values.find(input.id);
            if (found == values.end() || found->second.getBitWidth() != input.width)
                return make_error(ErrorCode::InvalidArgument, "missing or incorrectly sized semantic input");
            const auto &value = found->second;
            if (!(value & input.known.Zero).isZero() || (value & input.known.One) != input.known.One)
                return make_error(ErrorCode::InvalidArgument, "semantic input violates known-bit precondition");
            environment.emplace_back(arena_->context.wrap(input.id), SymbolicArena::value_of(value));
        }
        return SymbolicArena::integer(arena_->context.eval(arena_->context.wrap(id_), environment));
    } catch (const bw::Error &error) { return make_error(ErrorCode::Unsupported, error.what()); }
#endif
    return make_error(ErrorCode::Unsupported, "semantic expression unavailable");
}

} // namespace taroo::devirt
