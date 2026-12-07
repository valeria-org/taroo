#pragma once

// Symbolic expressions as the devirtualizer hands them out.
//
// SemanticExpression is an immutable handle to a bitwright expression in a
// shared arena, with a printable and JSON form. Guards, written bytes and
// memory accesses of recovered semantics (block_semantics.hpp, EvalResult)
// are expressed with it. ConstantProof / ConstantProofCache carry Z3 proofs
// that a subexpression is constant (prove_constants.cpp), so a later run can
// reuse them after checking each one again.

#include "taroo/core/error.hpp"
#include <llvm/ADT/APInt.h>
#include <llvm/Support/KnownBits.h>
#include <cstdint>
#include <atomic>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace llvm::json { class OStream; }

namespace taroo::devirt {

// A theorem over all input bits. Earlier constant replacements may occur in
// this query; node identities refer to the same immutable symbolic arena.
struct ConstantProof {
    std::uint64_t node = 0;
    unsigned width = 0;
    std::string value; // unsigned decimal
    std::string query; // counterexample SMT-LIB, checked UNSAT
};
bool constant_proving_available() noexcept;
// Imported queries are rechecked without assumptions. Only the exact same
// counterexample query may reuse an UNSAT result; no node IDs alone are trusted.
// Populate before evaluation; concurrent read-only lookups are supported.
class ConstantProofCache {
    std::set<std::string, std::less<>> queries_;
    mutable std::atomic<std::size_t> hits_{0};
public:
    bool validate(std::string_view query, unsigned timeout_ms = 5000);
    bool contains(std::string_view query) const;
    std::size_t size() const noexcept { return queries_.size(); }
    std::size_t hits() const noexcept { return hits_.load(); }
};
struct SymbolicArena;
class Evaluator;
class ByteStore;

struct ExpressionInput {
    std::uint64_t id = 0;
    std::string name;
    unsigned width = 0;
    std::optional<std::uint64_t> address;
    // Unmapped leaves represent unsupported arithmetic or analysis choices.
    // They must never be presented as recovered program semantics.
    bool opaque = true;
    llvm::KnownBits known;
    // A value an external call produced ("call0.result", "call0.rcx").
    std::optional<std::string> call;
};

// An immutable bit-vector expression owning its arena, independent of LLVM
// modules and evaluator lifetimes. IDs identify leaves within this arena.
class SemanticExpression {
public:
    SemanticExpression() = default;
    explicit operator bool() const { return arena_ != nullptr; }
    unsigned width() const;
    std::string text() const;
    std::vector<ExpressionInput> inputs() const;
    bool exact() const;
    // Simplify pure bitvector arithmetic while retaining this arena's inputs.
    // Unsupported expressions are returned unchanged.
    SemanticExpression normalized() const;
    SemanticExpression proved_constants(std::vector<ConstantProof> *proofs = nullptr) const;
    Result<llvm::APInt> evaluate(const std::map<std::uint64_t, llvm::APInt> &inputs) const;
    // A self-contained, typed DAG, with leaf origins and preconditions.
    std::string json() const;
    // Stream directly into a containing document without constructing a DOM.
    void write_json(llvm::json::OStream &json) const;
    // Compose Boolean predicates in one shared arena. Empty, absent,
    // non-Boolean or cross-arena inputs cannot be combined; callers retain
    // their original conjunction in that case, including on arena exhaustion.
    static std::optional<SemanticExpression> conjunction(std::span<const SemanticExpression> predicates);
private:
    friend class SemanticExpressionJsonWriter;
    friend class SemanticExpressionJsonTable;
    friend class Evaluator;
    friend class ByteStore;
    friend struct GuestFailureDiagnosticBuilder;
    SemanticExpression(std::shared_ptr<SymbolicArena> arena, std::uint64_t id)
        : arena_(std::move(arena)), id_(id) {}
    std::shared_ptr<SymbolicArena> arena_;
    std::uint64_t id_ = 0;
};

// One serialization scope over completed recovery expressions. Repeated small
// DAGs remain self-contained JSON values; the cache never changes the schema.
// Do not reuse the writer while input origins/facts are being constructed.
class SemanticExpressionJsonWriter {
public:
    explicit SemanticExpressionJsonWriter(std::size_t max_bytes = 16u << 20,
                                          std::size_t max_entries = 16384);
    ~SemanticExpressionJsonWriter();
    SemanticExpressionJsonWriter(const SemanticExpressionJsonWriter &) = delete;
    SemanticExpressionJsonWriter &operator=(const SemanticExpressionJsonWriter &) = delete;
    void write(const SemanticExpression &value, llvm::json::OStream &json);
    std::size_t entries() const noexcept;
    std::size_t bytes() const noexcept;
    std::size_t hits() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Optional row-local root table. References preserve encounter order, and each
// entry remains a complete legacy DAG. Retained expressions own their arenas;
// no node IDs or structurally similar roots are merged across arena owners.
class SemanticExpressionJsonTable {
public:
    SemanticExpressionJsonTable();
    ~SemanticExpressionJsonTable();
    SemanticExpressionJsonTable(const SemanticExpressionJsonTable &) = delete;
    SemanticExpressionJsonTable &operator=(const SemanticExpressionJsonTable &) = delete;
    void write_reference(const SemanticExpression &value, llvm::json::OStream &json);
    // Emit after all references in this row have been written.
    void write_table(llvm::json::OStream &json) const;
    std::size_t size() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace taroo::devirt
