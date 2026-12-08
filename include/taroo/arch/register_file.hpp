#pragma once

// Per-architecture register files: one entry per *parent* register (RAX, not
// EAX/AL/AH), keyed by archsem's register identity, plus the sub-register
// aliasing and write-back rules archsem's reference machine applies.
//
// The tables mirror Architectura's manifests (architectura/src/x86/regmap.rs,
// manifest.rs; architectura/src/arm64 likewise) and are validated against lifted code
// by sem::check_registers. Where archsem declares no alias relationship for
// an architecturally aliased register (x87 status/control words), taroo
// models the architectural aliasing.

#include "taroo/core/arch.hpp"
#include "taroo/core/error.hpp"

#include <compare>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace taroo::arch {

// Values match ARCHSEM_REGISTER_ROLE_* (static_asserts in sem/registers.cpp).
enum class RegRole : std::uint8_t {
    Physical = 0,
    Flag = 1,
    System = 2,
    ProgramCounter = 3,
    Other = 255,
};

// archsem's register identity without the slice offset.
struct RegKey {
    std::uint8_t bank = 0; // archsem "arch" byte: 0 = x86, 1 = aarch64
    RegRole role = RegRole::Physical;
    std::uint32_t cid = 0;

    friend auto operator<=>(const RegKey &, const RegKey &) = default;
};

// taroo's coarse category of a register, used to lay out the state struct,
// pick registers for differential testing and group CLI output.
enum class RegClass : std::uint8_t {
    Gpr,
    Flag,
    ProgramCounter,
    Vector,
    Mask,       // AVX-512 k0..k7
    X87,        // st0..st7, and the MMX registers mm0..mm7 that alias them
    X87Control, // fpcw, fpsw, fptw, top
    Tile,       // AMX tmm0..tmm7
    Segment,
    SegmentBase,
    Control,
    Debug,
    FpControl, // mxcsr, fpcr, fpsr
    Other,
};

// How narrower accesses relate to the parent, and what a Default-policy
// write does to the bits outside the slice.
enum class AliasRule : std::uint8_t {
    Exact,       // only full-width, offset-0 accesses
    GprNested,   // slices; a 32-bit write at offset 0 zero-extends, others merge
    VectorMerge, // x86 XMM/YMM/ZMM: narrower writes merge by default
    VectorZext,  // AArch64 B/H/S/D/Q: narrower writes zero-extend by default
    Slices,      // any in-range slice; narrower writes merge
    ZeroExtendSlices, // any in-range slice; narrower writes zero-extend
};

// One entry of a register table: a *parent* register (rax, zmm0, v0). Not
// to be confused with sem::Register, which is archsem's descriptor of one
// register *access* (possibly a slice such as eax or ah) inside a fragment.
struct Register {
    std::string name;
    RegKey key;
    std::uint16_t bits = 0;
    RegClass cls = RegClass::Other;
    AliasRule alias = AliasRule::Exact;
};

// The policy archsem attaches to a WRITE_REG; values match
// ARCHSEM_WRITE_POLICY_* (DEFAULT=1, MERGE=2, ZERO_UPPER=3). Default means
// "what the architecture does", which the register's AliasRule decides.
enum class WritePolicy : std::uint8_t { Default = 1, Merge = 2, ZeroUpper = 3 };

// What a write actually does to its parent register (see write_kind()).
enum class WriteKind : std::uint8_t {
    Replace,    // the slice is the whole register
    Merge,      // bits outside the slice keep their value
    ZeroExtend, // bits outside the slice become zero
};

// A resolved access: bits [offset, offset + bits) of registers()[reg].
struct Slice {
    std::uint32_t reg = 0;
    std::uint16_t offset = 0;
    std::uint16_t bits = 0;

    friend bool operator==(const Slice &, const Slice &) = default;
};

// The immutable register table of one architecture. Consumers obtain it with
// get(); the builder members at the end are only for the table definitions in
// src/arch/x86_64.cpp and src/arch/aarch64.cpp.
class RegisterFile {
public:
    // Built on first use and shared for the life of the process.
    static const RegisterFile &get(Arch arch);

    Arch arch() const noexcept { return arch_; }

    // Parent registers, in State-struct field order.
    std::span<const Register> registers() const noexcept { return registers_; }
    const Register &at(std::uint32_t index) const { return registers_.at(index); }

    // Index of the parent register with archsem identity `key`.
    std::optional<std::uint32_t> index_of(RegKey key) const noexcept;
    // Index of the parent register named `name` (linear search).
    std::optional<std::uint32_t> find(std::string_view name) const noexcept;

    // Maps an archsem register access onto its parent. Fails for unknown
    // registers, out-of-range slices, and slices the alias rule forbids.
    Result<Slice> resolve(RegKey key, std::uint16_t offset, std::uint16_t bits) const;

    // AArch64 XZR/WZR: reads as zero, writes are discarded; not in the state.
    bool is_zero_register(RegKey key) const noexcept {
        return zero_register_ && *zero_register_ == key;
    }

    // What writing `slice` with `policy` does to the rest of its parent: an
    // explicit Merge/ZeroUpper policy wins; Default follows the AliasRule
    // (e.g. an x86 32-bit GPR write zero-extends, a 16-bit one merges).
    WriteKind write_kind(const Slice &slice, WritePolicy policy) const;

    // Indices of well-known registers, found by finalize().
    std::uint32_t stack_pointer() const noexcept { return stack_pointer_; }
    std::uint32_t program_counter() const noexcept { return program_counter_; }
    std::optional<std::uint32_t> frame_pointer() const noexcept { return frame_pointer_; }
    std::optional<std::uint32_t> link_register() const noexcept { return link_register_; }
    std::span<const std::uint32_t> flags() const noexcept { return flags_; }

    // Builder interface for the per-architecture tables: add() every parent
    // register in state-struct order, then finalize() once.
    RegisterFile(Arch arch, std::uint8_t bank) : arch_(arch), bank_(bank) {}
    // Appends a parent register and returns its index.
    std::uint32_t add(std::string name, RegRole role, std::uint32_t cid, std::uint16_t bits,
                      RegClass cls, AliasRule alias);
    void set_zero_register(RegKey key) { zero_register_ = key; }
    // Builds the key index and locates the PC, SP, LR and flags.
    void finalize();

private:
    Arch arch_;
    std::uint8_t bank_; // archsem bank byte stamped on every added key
    std::vector<Register> registers_;
    std::vector<std::pair<RegKey, std::uint32_t>> by_key_; // sorted
    std::vector<std::uint32_t> flags_;
    std::optional<RegKey> zero_register_;
    std::uint32_t stack_pointer_ = 0;
    std::uint32_t program_counter_ = 0;
    std::optional<std::uint32_t> frame_pointer_;
    std::optional<std::uint32_t> link_register_;
};

// Short lower-case name of a register class ("gpr", "x87-control", ...).
std::string_view to_string(RegClass cls) noexcept;

} // namespace taroo::arch
