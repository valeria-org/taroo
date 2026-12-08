// Architecture-independent half of the register tables: lookup by archsem
// identity or name, resolution of an access to a slice of its parent
// register, and the write semantics of a slice. The tables themselves are
// built in x86_64.cpp and aarch64.cpp.

#include "taroo/arch/register_file.hpp"

#include "tables.hpp"

#include <algorithm>
#include <cassert>
#include <format>

namespace taroo::arch {

const RegisterFile &RegisterFile::get(Arch arch) {
    static const RegisterFile x86_64 = make_x86_64_register_file();
    static const RegisterFile aarch64 = make_aarch64_register_file();
    return arch == Arch::X86_64 ? x86_64 : aarch64;
}

std::uint32_t RegisterFile::add(std::string name, RegRole role, std::uint32_t cid,
                                std::uint16_t bits, RegClass cls, AliasRule alias) {
    auto index = static_cast<std::uint32_t>(registers_.size());
    registers_.push_back({std::move(name), RegKey{bank_, role, cid}, bits, cls, alias});
    return index;
}

void RegisterFile::finalize() {
    by_key_.clear();
    flags_.clear();
    frame_pointer_.reset();
    link_register_.reset();
    for (std::uint32_t i = 0; i < registers_.size(); ++i) {
        const Register &reg = registers_[i];
        by_key_.emplace_back(reg.key, i);
        if (reg.cls == RegClass::Flag) flags_.push_back(i);
        if (reg.cls == RegClass::ProgramCounter) program_counter_ = i;
        if (reg.name == "rsp" || reg.name == "sp") stack_pointer_ = i;
        if (reg.name == "rbp" || reg.name == "x29") frame_pointer_ = i;
        if (arch_ == Arch::AArch64 && reg.name == "x30") link_register_ = i;
    }
    std::ranges::sort(by_key_, {}, &std::pair<RegKey, std::uint32_t>::first);
    assert(std::ranges::adjacent_find(by_key_, {}, &std::pair<RegKey, std::uint32_t>::first) ==
               by_key_.end() &&
           "two registers share an archsem key");
}

std::optional<std::uint32_t> RegisterFile::index_of(RegKey key) const noexcept {
    auto it = std::ranges::lower_bound(by_key_, key, {}, &std::pair<RegKey, std::uint32_t>::first);
    if (it == by_key_.end() || it->first != key) return std::nullopt;
    return it->second;
}

std::optional<std::uint32_t> RegisterFile::find(std::string_view name) const noexcept {
    for (std::uint32_t i = 0; i < registers_.size(); ++i)
        if (registers_[i].name == name) return i;
    return std::nullopt;
}

Result<Slice> RegisterFile::resolve(RegKey key, std::uint16_t offset, std::uint16_t bits) const {
    auto index = index_of(key);
    if (!index)
        return make_error(ErrorCode::Unsupported,
                          std::format("unknown register bank={} role={} cid=0x{:x}", key.bank,
                                      static_cast<unsigned>(key.role), key.cid));
    const Register &reg = registers_[*index];
    if (bits == 0 || offset + bits > reg.bits)
        return make_error(ErrorCode::Unsupported,
                          std::format("{}: slice [{}, +{}) exceeds {} bits", reg.name, offset,
                                      bits, reg.bits));
    if (reg.alias == AliasRule::Exact && (offset != 0 || bits != reg.bits))
        return make_error(ErrorCode::Unsupported,
                          std::format("{}: partial access [{}, +{}) to an unaliased register",
                                      reg.name, offset, bits));
    return Slice{*index, offset, bits};
}

WriteKind RegisterFile::write_kind(const Slice &slice, WritePolicy policy) const {
    const Register &reg = registers_[slice.reg];
    if (slice.offset == 0 && slice.bits >= reg.bits) return WriteKind::Replace;
    if (policy == WritePolicy::Merge) return WriteKind::Merge;
    if (policy == WritePolicy::ZeroUpper) return WriteKind::ZeroExtend;
    switch (reg.alias) {
    case AliasRule::GprNested:
        // x86 EAX / AArch64 Wn writes clear the upper half of a 64-bit
        // register; AL/AH/AX (and every other slice) merge.
        return slice.offset == 0 && reg.bits == 64 && slice.bits == 32 ? WriteKind::ZeroExtend
                                                                       : WriteKind::Merge;
    case AliasRule::VectorZext:
    case AliasRule::ZeroExtendSlices: return WriteKind::ZeroExtend;
    case AliasRule::VectorMerge:
    case AliasRule::Slices:
    case AliasRule::Exact: return WriteKind::Merge;
    }
    return WriteKind::Merge;
}

std::string_view to_string(RegClass cls) noexcept {
    switch (cls) {
    case RegClass::Gpr: return "gpr";
    case RegClass::Flag: return "flag";
    case RegClass::ProgramCounter: return "pc";
    case RegClass::Vector: return "vector";
    case RegClass::Mask: return "mask";
    case RegClass::X87: return "x87";
    case RegClass::X87Control: return "x87-control";
    case RegClass::Tile: return "tile";
    case RegClass::Segment: return "segment";
    case RegClass::SegmentBase: return "segment-base";
    case RegClass::Control: return "control";
    case RegClass::Debug: return "debug";
    case RegClass::FpControl: return "fp-control";
    case RegClass::Other: return "other";
    }
    return "?";
}

} // namespace taroo::arch
