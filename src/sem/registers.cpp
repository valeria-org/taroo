// Maps archsem register accesses onto taroo's register tables and checks
// that every access a lifted fragment makes is covered (see registers.hpp).

#include "taroo/sem/registers.hpp"

#include <format>

namespace taroo::sem {

// arch::RegRole and arch::WritePolicy are cast directly from archsem's
// values (here and in lift/translator.cpp), so they must stay in step.
static_assert(static_cast<unsigned>(arch::RegRole::Physical) == ARCHSEM_REGISTER_ROLE_PHYSICAL);
static_assert(static_cast<unsigned>(arch::RegRole::Flag) == ARCHSEM_REGISTER_ROLE_FLAG);
static_assert(static_cast<unsigned>(arch::RegRole::System) == ARCHSEM_REGISTER_ROLE_SYSTEM);
static_assert(static_cast<unsigned>(arch::RegRole::ProgramCounter) ==
              ARCHSEM_REGISTER_ROLE_PROGRAM_COUNTER);
static_assert(static_cast<unsigned>(arch::RegRole::Other) == ARCHSEM_REGISTER_ROLE_OTHER);
static_assert(static_cast<unsigned>(arch::WritePolicy::Default) == ARCHSEM_WRITE_POLICY_DEFAULT);
static_assert(static_cast<unsigned>(arch::WritePolicy::Merge) == ARCHSEM_WRITE_POLICY_MERGE);
static_assert(static_cast<unsigned>(arch::WritePolicy::ZeroUpper) ==
              ARCHSEM_WRITE_POLICY_ZERO_UPPER);

arch::RegKey key_of(const Register &reg) noexcept {
    return {reg.bank(), static_cast<arch::RegRole>(reg.role()), reg.cid()};
}

Result<arch::Slice> resolve(const arch::RegisterFile &file, const Register &reg) {
    return file.resolve(key_of(reg), reg.offset(), reg.bits());
}

std::vector<RegisterIssue> check_registers(const arch::RegisterFile &file,
                                           const FragmentRef &fragment) {
    std::vector<RegisterIssue> issues;
    auto report = [&](const Register &reg, std::string message) {
        issues.push_back({std::string(reg.name()), key_of(reg), reg.offset(), reg.bits(),
                          std::move(message)});
    };

    for (Node node : fragment.nodes()) {
        switch (node.kind()) {
        case NodeKind::ReadReg:
        case NodeKind::WriteReg:
        case NodeKind::WriteRegCond: {
            Register reg = node.reg();
            if (file.is_zero_register(key_of(reg))) break;
            if (auto slice = resolve(file, reg); !slice) report(reg, slice.error().message);
            break;
        }
        case NodeKind::IndexedRegisterRead:
        case NodeKind::IndexedRegisterWrite: {
            // reg = the bank's first element, lane = element count; every
            // element must resolve at the same slice.
            Register reg = node.reg();
            arch::RegKey key = key_of(reg);
            for (std::uint32_t i = 0; i < node.lane(); ++i) {
                arch::RegKey element{key.bank, key.role, key.cid + i};
                auto slice = file.resolve(element, reg.offset(), reg.bits());
                if (!slice) {
                    report(reg, std::format("indexed element {}: {}", i, slice.error().message));
                    break;
                }
            }
            break;
        }
        default: break;
        }
    }
    return issues;
}

void RegisterSweep::add(const FragmentRef &fragment) {
    ++fragments_;
    if (touched_.empty()) touched_.assign(file_->registers().size(), false);
    for (Node node : fragment.nodes()) {
        if (node.kind() != NodeKind::ReadReg && node.kind() != NodeKind::WriteReg &&
            node.kind() != NodeKind::WriteRegCond) continue;
        ++accesses_;
        if (auto slice = resolve(*file_, node.reg())) touched_[slice->reg] = true;
    }
    for (const RegisterIssue &issue : check_registers(*file_, fragment)) {
        Entry &entry = issues_[issue.register_name + ": " + issue.message];
        if (entry.count++ == 0)
            entry.example = std::format("0x{:x}: {}", fragment.address().value_or(0),
                                        fragment.disassembly());
    }
}

} // namespace taroo::sem
