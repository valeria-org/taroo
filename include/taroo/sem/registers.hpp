#pragma once

// Bridges archsem register descriptors and taroo's arch::RegisterFile.
//
// Every READ_REG / WRITE_REG node of a lifted fragment names a register
// access: an archsem identity (bank, role, cid) plus a slice (offset, bits).
// resolve() maps that onto a parent register of taroo's table, which is what
// the translator reads and writes in the LLVM state struct. check_registers()
// and RegisterSweep verify that the hand-written tables cover every access
// archsem produces; `taroo regcheck` and a test use them to detect drift when
// Architectura changes.

#include "taroo/arch/register_file.hpp"
#include "taroo/sem/lifter.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace taroo::sem {

// The table key of an archsem register access (its identity without the slice).
arch::RegKey key_of(const Register &reg) noexcept;

// Resolves one archsem register access (a READ_REG / WRITE_REG operand) to a
// slice of a parent register. Fails for registers missing from `file`, for
// slices its alias rule forbids, and for the AArch64 zero register (which is
// not part of the state): check file.is_zero_register(key_of(reg)) first.
Result<arch::Slice> resolve(const arch::RegisterFile &file, const Register &reg);

// One register access that does not resolve against a register file.
struct RegisterIssue {
    std::string register_name; // archsem's name for the access
    arch::RegKey key;
    std::uint16_t offset = 0;
    std::uint16_t bits = 0;
    std::string message; // why resolve() rejected it
};

// Every register access of `fragment` that does not resolve against `file`.
// Zero-register accesses are accepted. Indexed-bank accesses must cover a
// contiguous run of same-width registers.
std::vector<RegisterIssue> check_registers(const arch::RegisterFile &file,
                                           const FragmentRef &fragment);

// Accumulates check_registers() over many fragments: distinct issues with a
// count and the first instruction that showed each.
class RegisterSweep {
public:
    explicit RegisterSweep(const arch::RegisterFile &file) : file_(&file) {}

    void add(const FragmentRef &fragment);

    std::size_t fragments() const noexcept { return fragments_; }
    // Direct READ_REG / WRITE_REG / WRITE_REG_COND accesses seen (indexed
    // bank accesses are checked but not counted).
    std::size_t accesses_checked() const noexcept { return accesses_; }
    // Registers of the file that some direct access resolved to.
    const std::vector<bool> &touched() const noexcept { return touched_; }

    struct Entry {
        std::size_t count = 0;
        std::string example; // "0x1000: add ah, 1"
    };
    // Keyed by "<archsem register name>: <message>".
    const std::map<std::string, Entry> &issues() const noexcept { return issues_; }

private:
    const arch::RegisterFile *file_;
    std::size_t fragments_ = 0;
    std::size_t accesses_ = 0;
    std::vector<bool> touched_;
    std::map<std::string, Entry> issues_;
};

} // namespace taroo::sem
