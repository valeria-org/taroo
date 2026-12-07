#pragma once

// Facts derived from a lifted, optimized program module: cross-references,
// the call graph, stack-pointer deltas and frame sizes, strings, native
// signatures and their calling-convention conformance, and recognized
// runtime helpers. analyze() builds them; export.hpp turns them into JSON /
// DOT, the CLI prints them, and clean.hpp uses the frame sizes and
// signatures to build native-callable modules.

#include "taroo/analysis/signature.hpp"
#include "taroo/discover/program.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace llvm {
class Module;
}

namespace taroo::analysis {

// How an instruction refers to an address: calls or jumps to it, reads or
// writes guest memory there, or uses it as a constant.
enum class XrefKind { Call, Jump, Read, Write, Address };
std::string_view to_string(XrefKind kind) noexcept;

// A cross-reference from an instruction to an address.
struct Xref {
    std::uint64_t from = 0; // instruction address (0 if unknown)
    std::uint64_t to = 0;
    XrefKind kind = XrefKind::Address;
    std::uint16_t bits = 0; // access width for Read / Write
    std::string target_name; // imports: "import.<name>"

    friend auto operator<=>(const Xref &, const Xref &) = default;
};

// Everything analyze() learns about one lifted function.
struct FunctionFacts {
    std::uint64_t entry = 0;
    std::string name;
    std::size_t blocks = 0;
    std::size_t instructions = 0; // guest instructions
    bool noreturn = false;
    // Stack pointer at the function's returns minus at entry (x86-64: +8
    // for a plain `ret`), when every return agrees.
    std::optional<std::int64_t> sp_delta;
    // Deepest stack access below the entry stack pointer, in bytes (through
    // the stack pointer or a frame pointer).
    std::int64_t frame_bytes = 0;
    // Stack slots: offset from the entry stack pointer → accesses.
    struct StackSlot {
        std::uint16_t bits = 0; // widest access
        std::size_t reads = 0;
        std::size_t writes = 0;
    };
    std::map<std::int64_t, StackSlot> stack_slots;
    std::optional<Signature> signature;
    std::string prototype; // format_signature
    // Follows the calling convention: callee-saved registers preserved,
    // the ABI's stack delta (or noreturn), nothing unexpected read at
    // entry. Otherwise, what deviates ("clobbers rbx", "sp delta 16", ...).
    bool abi_conforming = false;
    std::vector<std::string> abi_deviations;
    // A compiler runtime helper with a fixed custom convention, recognized by
    // its code and treated by its meaning instead of checked against the ABI.
    enum class Helper {
        None,
        StackProbe,     // __chkstk: rax = frame size; probes the guard pages; preserves every register
        DispatchThunk,  // CFG dispatch (`jmp rax`, or `jmp [slot]` to one): calls rax
        DelayLoadThunk, // __tailMerge_*: resolves a delay-loaded import (rax = its slot), jumps to it
    };
    Helper helper = Helper::None;
    std::set<std::uint64_t> callees;   // lifted functions
    std::set<std::string> imports;     // imported functions called
    std::vector<Xref> xrefs;
};

// A string found in the image's data.
struct StringInfo {
    std::uint64_t address = 0;
    std::string text; // UTF-8
    bool wide = false; // found as UTF-16LE
};

// The facts of a whole program, by function entry.
struct ProgramFacts {
    std::map<std::uint64_t, FunctionFacts> functions;
    // Imports' prototypes from their call sites ("import.X" → signature),
    // and the formatted form with the plain import name.
    std::map<std::string, Signature> import_signatures;
    std::map<std::string, std::string> import_prototypes;
    std::vector<StringInfo> strings;
    // Every xref, indexed by target.
    std::multimap<std::uint64_t, Xref> xrefs_to;

    // Functions with a call or jump xref to `entry`.
    std::set<std::uint64_t> callers(std::uint64_t entry) const;
};

// Printable ASCII / UTF-16LE runs of at least `min_length` characters in
// non-executable mapped data, ending in a NUL or the segment's end, sorted
// by address.
std::vector<StringInfo> find_strings(const image::BinaryImage &image, std::size_t min_length = 4);

// "stack probe", "CFG dispatch", "delay-load thunk" (empty for None).
std::string_view helper_name(FunctionFacts::Helper helper) noexcept;

// `module` must come from lift_program over `program` with analysis_markers.
ProgramFacts analyze(const discover::Program &program, const llvm::Module &module);

} // namespace taroo::analysis
