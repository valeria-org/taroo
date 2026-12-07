// SemanticExpression, the public handle on an evaluator expression: a shared
// SymbolicArena plus a node ID. Besides inspection (width, text, inputs,
// exactness) and concrete evaluation, it serializes the expression DAG as JSON
// (schema "taroo.bitvector.v1"): every reachable node once, by ID, followed by
// the inputs and their declared known bits. SemanticExpressionJsonWriter
// (a bounded cache of serialized DAGs) and SemanticExpressionJsonTable
// (references into one shared table) avoid writing a shared DAG repeatedly.

#include "taroo/devirt/expression.hpp"
#include "symbolic.hpp"
#include <llvm/Support/JSON.h>
#include <llvm/Support/raw_ostream.h>
#include <algorithm>
#include <format>
#include <set>
#include <unordered_map>

namespace taroo::devirt {
#if TAROO_HAS_BITWRIGHT
namespace {
std::vector<bw::Expr> nodes(bw::Expr root) {
    std::vector<bw::Expr> result, work{root};
    std::set<std::uint64_t> seen;
    while (!work.empty()) {
        auto at = work.back(); work.pop_back();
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
std::string operation(const bw::Node &node) {
    if (node.kind == bw::Kind::Binary) switch (static_cast<bw::BinOp>(node.op)) {
#define OP(x, s) case bw::BinOp::x: return s;
        OP(Add, "add") OP(Sub, "sub") OP(Mul, "mul") OP(UMulHi, "umulhi") OP(SMulHi, "smulhi")
        OP(UDiv, "udiv") OP(URem, "urem") OP(SDiv, "sdiv") OP(SRem, "srem")
        OP(And, "and") OP(Or, "or") OP(Xor, "xor") OP(Shl, "shl") OP(LShr, "lshr")
        OP(AShr, "ashr") OP(RotL, "rotl") OP(RotR, "rotr") OP(Pdep, "pdep") OP(Pext, "pext")
#undef OP
    }
    if (node.kind == bw::Kind::Unary) switch (static_cast<bw::UnOp>(node.op)) {
#define OP(x, s) case bw::UnOp::x: return s;
        OP(Not, "not") OP(Neg, "neg") OP(Popcnt, "popcnt") OP(Clz, "clz")
        OP(Ctz, "ctz") OP(Bswap, "bswap") OP(BitRev, "bitrev")
#undef OP
    }
    if (node.kind == bw::Kind::Compare) switch (static_cast<bw::CmpOp>(node.op)) {
#define OP(x, s) case bw::CmpOp::x: return s;
        OP(Eq, "eq") OP(Ne, "ne") OP(Ult, "ult") OP(Ule, "ule") OP(Ugt, "ugt")
        OP(Uge, "uge") OP(Slt, "slt") OP(Sle, "sle") OP(Sgt, "sgt") OP(Sge, "sge")
#undef OP
    }
    // IEEE 754 operations on interchange encodings (format and rounding are
    // separate attributes). Sub, neg, abs, copysign and the classification
    // tests are built from these and from bit-vector operators.
    if (node.kind == bw::Kind::Fp) switch (static_cast<bw::FpOp>(node.op)) {
#define OP(x, s) case bw::FpOp::x: return s;
        OP(Add, "fp.add") OP(Mul, "fp.mul") OP(Div, "fp.div") OP(Fma, "fp.fma") OP(Sqrt, "fp.sqrt")
        OP(Rem, "fp.rem") OP(Round, "fp.round") OP(Min, "fp.min") OP(Max, "fp.max") OP(Eq, "fp.eq")
        OP(Lt, "fp.lt") OP(Le, "fp.le") OP(Convert, "fp.convert") OP(FromSbv, "fp.from_sbv")
        OP(FromUbv, "fp.from_ubv") OP(ToSbv, "fp.to_sbv") OP(ToUbv, "fp.to_ubv")
#undef OP
    }
    switch (node.kind) {
    case bw::Kind::Const: return "constant";
    case bw::Kind::Symbol: return "input";
    case bw::Kind::Zext: return "zext";
    case bw::Kind::Sext: return "sext";
    case bw::Kind::Extract: return "extract";
    case bw::Kind::Concat: return "concat";
    case bw::Kind::Select: return "select";
    default: return "unsupported";
    }
}
}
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
        prove_expression_constants(*arena_,arena_->context.wrap(id_),proofs).raw());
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
        } else if (operation(node) == "unsupported") {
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

std::string SemanticExpression::json() const {
    std::string result;
    llvm::raw_string_ostream stream(result);
    llvm::json::OStream json(stream);
    write_json(json);
    return result;
}

void SemanticExpression::write_json(llvm::json::OStream &json) const {
    if (!arena_) { json.value(nullptr); return; }
#if TAROO_HAS_BITWRIGHT
    const auto expressions = nodes(arena_->context.wrap(id_));
    const auto inputs = inputs_of(expressions, *arena_);
    // The analyses run before the JSON object opens, and the callbacks below
    // only read immutable nodes, so a bitwright error never unwinds through
    // llvm::json::OStream frames or leaves a half-written object.
    const bool is_exact = exact();
    json.object([&] {
        json.attribute("schema", "taroo.bitvector.v1");
        json.attribute("root", id_);
        json.attribute("exact", is_exact);
        json.attributeArray("nodes", [&] {
            for (auto expr : expressions) json.object([&] {
                const auto node = expr.node();
                json.attribute("id", expr.raw());
                json.attribute("width", node.width);
                json.attribute("op", operation(node));
                if (auto value = expr.value()) json.attribute("value", value->hex());
                if (node.kind == bw::Kind::Extract) json.attribute("offset", node.lo);
                if (auto fp = expr.fp_node()) {
                    static constexpr const char *modes[] = {"rne", "rna", "rtp", "rtn", "rtz"};
                    auto format = [&](const char *name, const bw::FpFormat &f) {
                        json.attributeArray(name, [&] { json.value(f.eb); json.value(f.sb); });
                    };
                    format("format", fp->format);
                    if (fp->to) format("to", *fp->to);
                    if (fp->rm) json.attribute("rounding", modes[static_cast<int>(*fp->rm)]);
                }
                if (auto name = expr.name()) json.attribute("name", *name);
                json.attributeArray("args", [&] { for (auto child : node.children) json.value(child.raw()); });
            });
        });
        json.attributeArray("inputs", [&] {
            for (const auto &input : inputs) json.object([&] {
                json.attribute("id", input.id);
                json.attribute("opaque", input.opaque);
                if (input.address) json.attribute("address", std::format("{:#x}", *input.address));
                if (input.call) json.attribute("call", *input.call);
                // Plain values, not arena constants: serialization must never
                // allocate nodes (a full arena would throw through LLVM's
                // JSON callbacks).
                json.attribute("known_zero", SymbolicArena::value_of(input.known.Zero).hex());
                json.attribute("known_one", SymbolicArena::value_of(input.known.One).hex());
            });
        });
    });
#else
    json.value(nullptr);
#endif
}

struct SemanticExpressionJsonWriter::Impl {
    struct Key {
        const SymbolicArena *arena;
        std::uint64_t root;
        bool operator==(const Key &) const = default;
    };
    struct Hash {
        std::size_t operator()(const Key &key) const noexcept {
            return std::hash<const void *>{}(key.arena) ^ std::hash<std::uint64_t>{}(key.root);
        }
    };
    struct Entry {
        // Retain ownership so allocator address reuse can never alias a key.
        SemanticExpression expression;
        std::string text;
    };
    std::unordered_map<Key, Entry, Hash> values;
    std::size_t max_bytes, max_entries, bytes = 0, hits = 0;
};

SemanticExpressionJsonWriter::SemanticExpressionJsonWriter(std::size_t max_bytes, std::size_t max_entries)
    : impl_(std::make_unique<Impl>()) {
    impl_->max_bytes = max_bytes;
    impl_->max_entries = max_entries;
}
SemanticExpressionJsonWriter::~SemanticExpressionJsonWriter() = default;
std::size_t SemanticExpressionJsonWriter::entries() const noexcept { return impl_->values.size(); }
std::size_t SemanticExpressionJsonWriter::bytes() const noexcept { return impl_->bytes; }
std::size_t SemanticExpressionJsonWriter::hits() const noexcept { return impl_->hits; }

void SemanticExpressionJsonWriter::write(const SemanticExpression &value, llvm::json::OStream &json) {
    if (!value) { json.value(nullptr); return; }
    auto &cache = *impl_;
    const Impl::Key key{value.arena_.get(), value.id_};
    if (auto found = cache.values.find(key); found != cache.values.end()) {
        ++cache.hits;
        json.rawValue(found->second.text);
        return;
    }
    if (cache.values.size() >= cache.max_entries || cache.bytes >= cache.max_bytes) {
        value.write_json(json);
        return;
    }
#if TAROO_HAS_BITWRIGHT
    // Only walk immutable dependencies. Limit both distinct nodes and visits;
    // large/shared guards keep streaming without a second full serialization.
    // Small DAGs (path guards, register values) are the ones worth caching.
    constexpr unsigned max_cached_visits = 192;
    constexpr std::size_t max_cached_nodes = 64;
    constexpr std::size_t max_fragment_bytes = 128u << 10;
    std::vector<bw::Expr> work{value.arena_->context.wrap(value.id_)};
    std::vector<std::uint64_t> seen;
    unsigned visits = 0;
    while (!work.empty()) {
        const auto node = work.back(); work.pop_back();
        if (++visits > max_cached_visits) { value.write_json(json); return; }
        if (std::ranges::find(seen, node.raw()) != seen.end()) continue;
        if (seen.size() == max_cached_nodes) { value.write_json(json); return; }
        seen.push_back(node.raw());
        const auto children = node.children();
        work.insert(work.end(), children.begin(), children.end());
    }
    // Bounded temporary storage also handles unusually long input names.
    class FragmentStream final : public llvm::raw_ostream {
    public:
        explicit FragmentStream(std::size_t limit) : limit_(limit) { SetUnbuffered(); }
        std::string text;
        bool overflow = false;
    private:
        void write_impl(const char *data, std::size_t size) override {
            if (size > limit_ - text.size()) overflow = true;
            if (!overflow) text.append(data, size);
        }
        std::uint64_t current_pos() const override { return text.size(); }
        std::size_t limit_;
    } stream(std::min<std::size_t>(max_fragment_bytes, cache.max_bytes - cache.bytes));
    llvm::json::OStream fragment(stream);
    value.write_json(fragment);
    if (!stream.overflow) {
        auto inserted = cache.values.emplace(key, Impl::Entry{value, std::move(stream.text)}).first;
        cache.bytes += inserted->second.text.size();
        json.rawValue(inserted->second.text);
        return;
    }
#endif
    value.write_json(json);
}

struct SemanticExpressionJsonTable::Impl {
    struct Key {
        const SymbolicArena *arena;
        std::uint64_t root;
        bool operator==(const Key &) const = default;
    };
    struct Hash {
        std::size_t operator()(const Key &key) const noexcept {
            return std::hash<const void *>{}(key.arena) ^ std::hash<std::uint64_t>{}(key.root);
        }
    };
    std::unordered_map<Key, std::size_t, Hash> indices;
    std::vector<SemanticExpression> expressions;
};

SemanticExpressionJsonTable::SemanticExpressionJsonTable() : impl_(std::make_unique<Impl>()) {}
SemanticExpressionJsonTable::~SemanticExpressionJsonTable() = default;
std::size_t SemanticExpressionJsonTable::size() const noexcept { return impl_->expressions.size(); }

void SemanticExpressionJsonTable::write_reference(const SemanticExpression &value, llvm::json::OStream &json) {
    if (!value) { json.value(nullptr); return; }
    const Impl::Key key{value.arena_.get(), value.id_};
    auto [found, inserted] = impl_->indices.emplace(key, impl_->expressions.size());
    if (inserted) {
        try { impl_->expressions.push_back(value); }
        catch (...) { impl_->indices.erase(found); throw; }
    }
    json.object([&] {
        json.attribute("schema", "taroo.bitvector.ref.v1");
        json.attribute("index", found->second);
    });
}

void SemanticExpressionJsonTable::write_table(llvm::json::OStream &json) const {
    json.array([&] {
        for (const auto &value : impl_->expressions) value.write_json(json);
    });
}
} // namespace taroo::devirt
