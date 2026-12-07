// Heuristic handler summaries over a concrete walk.
//
// An older, lighter layer than guest_cfg.cpp: given the evaluated steps of a
// walk, infer which registers act as the VM's bytecode pointer (vip) and
// virtual stack pointer (vsp) from the addresses each step touched, then
// classify each handler by its stack shape (push, pop, unary, binary). No
// protector code is inspected; only the evaluator's reads, writes and
// register files.

#include "taroo/devirt/summary.hpp"

#include <algorithm>
#include <format>

namespace taroo::devirt {

namespace {

// How near an access has to be to a register's value to count as addressed
// through it. A handler reaches a few slots either side of the pointer it
// works with, not across the address space.
constexpr std::int64_t kNear = 256;

// Bytecode-stream bytes a handler reads for its own decoding (the opcode and
// its dispatch bookkeeping) whether or not it has an operand. Only reads past
// this count as an immediate operand. An empirical threshold.
constexpr unsigned kOpcodeBytes = 2;

bool near(std::uint64_t base, std::uint64_t address) {
    const std::int64_t delta = static_cast<std::int64_t>(address - base);
    return delta >= -kNear && delta <= kNear;
}

// The register whose value most of `addresses` sit beside. Ties go to the
// register with the closest accesses, so a stack pointer wins over something
// that merely happens to hold a nearby number.
std::optional<std::uint32_t> addressed_by(const std::map<std::uint32_t, std::uint64_t> &registers,
                                          const std::vector<std::uint64_t> &addresses,
                                          const arch::RegisterFile &file) {
    std::optional<std::uint32_t> best;
    std::size_t best_hits = 0;
    std::uint64_t best_distance = ~0ull;
    for (const auto &[reg, value] : registers) {
        if (value == 0) continue; // a zero register addresses everything badly
        if (file.at(reg).cls != arch::RegClass::Gpr) continue;
        std::size_t hits = 0;
        std::uint64_t distance = 0;
        for (std::uint64_t address : addresses)
            if (near(value, address)) {
                ++hits;
                const std::int64_t delta = static_cast<std::int64_t>(address - value);
                distance += static_cast<std::uint64_t>(delta < 0 ? -delta : delta);
            }
        if (hits == 0) continue;
        if (hits > best_hits || (hits == best_hits && distance < best_distance)) {
            best = reg;
            best_hits = hits;
            best_distance = distance;
        }
    }
    return best;
}

std::int64_t moved(const std::map<std::uint32_t, std::uint64_t> &before,
                   const std::map<std::uint32_t, std::uint64_t> &after, std::uint32_t reg) {
    auto from = before.find(reg), to = after.find(reg);
    if (from == before.end() || to == after.end()) return 0;
    return static_cast<std::int64_t>(to->second - from->second);
}

} // namespace

std::string HandlerSummary::line(const arch::RegisterFile &file) const {
    std::string out = std::format("{:#x}", handler);
    if (vip)
        out += std::format("  vip {} {:+} @{:#x}", file.at(*vip).name, vip_delta,
                           vip_at.value_or(0));
    if (vsp) out += std::format("  vsp {} {:+}", file.at(*vsp).name, vsp_delta);
    if (!reads.empty() || !writes.empty()) {
        out += std::format("  r{} w{}", reads.size(), writes.size());
        for (const SlotAccess &write : writes)
            out += std::format("  [{:+}]={}", write.offset,
                               write.guest_data ? "guest" : "const");
    }
    if (operand_bytes != 0) out += std::format("  imm {}B", operand_bytes);
    out += std::format("  -> {}", to_string(stop));
    if (next) out += std::format(" {:#x}", *next);
    return out;
}

std::set<std::uint64_t> carried_memory(const std::vector<WalkStep> &steps) {
    std::set<std::uint64_t> out;
    std::map<std::uint64_t, std::size_t> written; // address -> the step that did
    for (std::size_t i = 0; i < steps.size(); ++i) {
        for (const auto &[address, bytes] : steps[i].result.reads)
            for (unsigned b = 0; b < bytes; ++b)
                if (auto it = written.find(address + b); it != written.end() && it->second < i)
                    out.insert(address + b);
        for (const EvalWrite &write : steps[i].result.writes)
            for (unsigned b = 0; b < write.bytes; ++b) written[write.address + b] = i;
    }
    return out;
}

std::set<std::uint64_t> guest_memory(const std::vector<WalkStep> &steps) {
    std::set<std::uint64_t> out;
    for (const WalkStep &step : steps)
        for (const EvalWrite &write : step.result.writes)
            if (!write.value)
                for (unsigned b = 0; b < write.bytes; ++b) out.insert(write.address + b);
    return out;
}

std::vector<HandlerSummary> summarize_walk(const arch::RegisterFile &file,
                                           const std::vector<WalkStep> &steps,
                                           const image::BinaryImage *image) {
    // Two passes over the walk. The first, filtered, only votes on which
    // register is the stack pointer; the second summarizes every step again
    // with that register fixed and no filter.
    // Where the guest's values went, when any did; otherwise fall back to
    // what the VM carried between handlers.
    std::set<std::uint64_t> filter = guest_memory(steps);
    if (filter.empty()) filter = carried_memory(steps);
    // Which register the walk settled on as the stack pointer. Found with
    // the filter above -- only the guest's values give it away -- and then
    // used without it: once the register is known, everything beside it is
    // stack traffic, including the slots that only ever hold constants. With
    // the filter still on, those are invisible and the handler looks idle.
    std::map<std::uint32_t, std::size_t> votes;
    for (const WalkStep &step : steps) {
        auto found = summarize_handler(file, step.handler, step.before, step.result, &filter, image);
        if (found.vsp) ++votes[*found.vsp];
    }
    std::optional<std::uint32_t> elected;
    std::size_t best = 0;
    for (const auto &[reg, count] : votes)
        if (count > best) {
            elected = reg;
            best = count;
        }

    std::vector<HandlerSummary> out;
    out.reserve(steps.size());
    // A step only shows which register is the stack pointer when it touches
    // the stack, and most do not. The role belongs to the VM, not to the
    // step, so it carries forward until something says otherwise.
    std::optional<std::uint32_t> vsp = elected, vip;
    for (const WalkStep &step : steps) {
        HandlerSummary summary =
            summarize_handler(file, step.handler, step.before, step.result, nullptr, image, elected);
        if (summary.vsp) vsp = summary.vsp;
        else if (vsp && step.before.contains(*vsp)) {
            summary.vsp = vsp;
            summary.vsp_delta = moved(step.before, step.result.registers, *vsp);
        }
        if (summary.vip) vip = summary.vip;
        else if (vip && step.before.contains(*vip)) {
            summary.vip = vip;
            summary.vip_at = step.before.at(*vip);
            summary.vip_delta = moved(step.before, step.result.registers, *vip);
        }
        out.push_back(std::move(summary));
    }
    return out;
}

std::string_view to_string(GuestOp op) noexcept {
    switch (op) {
    case GuestOp::Decode: return "decode";
    case GuestOp::PushImm: return "push.imm";
    case GuestOp::Push: return "push";
    case GuestOp::Pop: return "pop";
    case GuestOp::Unary: return "unary";
    case GuestOp::Binary: return "binary";
    case GuestOp::Other: return "other";
    }
    return "?";
}

GuestOp classify(const HandlerSummary &summary) {
    const std::size_t reads = summary.reads.size(), writes = summary.writes.size();
    if (reads == 0 && writes == 0) return GuestOp::Decode;
    // An operand the handler read out of the bytecode stream: more than the
    // opcode itself, which every handler takes.
    const bool immediate = summary.operand_bytes > kOpcodeBytes;
    if (summary.vsp_delta < 0 && writes >= 1 && reads == 0)
        return immediate ? GuestOp::PushImm : GuestOp::Push;
    if (summary.vsp_delta > 0 && reads >= 1 && writes == 0) return GuestOp::Pop;
    if (summary.vsp_delta == 0 && reads == 1 && writes == 1) return GuestOp::Unary;
    // Two slots in, one out: the stack is one shallower than it was.
    if (summary.vsp_delta > 0 && reads >= 2 && writes >= 1) return GuestOp::Binary;
    if (summary.vsp_delta == 0 && reads >= 1 && writes >= 1) return GuestOp::Unary;
    return GuestOp::Other;
}

std::string program_line(const HandlerSummary &summary) {
    std::string out = summary.vip_at ? std::format("{:#x}", *summary.vip_at) : std::string("?");
    out += std::format("  {:<9}", to_string(classify(summary)));
    if (summary.operand_bytes > kOpcodeBytes) out += std::format(" {}B read", summary.operand_bytes);
    for (const SlotAccess &write : summary.writes)
        if (write.guest_data) {
            out += "  ; the guest's";
            break;
        }
    return out;
}

HandlerSummary summarize_handler(const arch::RegisterFile &file, std::uint64_t handler,
                                 const std::map<std::uint32_t, std::uint64_t> &before,
                                 const EvalResult &after, const std::set<std::uint64_t> *carried,
                                 const image::BinaryImage *image,
                                 std::optional<std::uint32_t> stack_register) {
    HandlerSummary out;
    out.handler = handler;
    out.stop = after.stop;
    out.next = after.next;

    // The virtual stack pointer addresses the traffic; the bytecode pointer
    // addresses the reads that are not stack traffic. Pick the stack first,
    // since it carries both reads and writes, then let the bytecode pointer
    // explain what is left.
    // Only the memory the VM carries counts towards the stack pointer, when
    // the walk could say which that is: the protector's scratch outnumbers
    // the operand stack by an order of magnitude and would win every time.
    auto kept = [&](std::uint64_t address) { return carried == nullptr || carried->contains(address); };
    std::vector<std::uint64_t> touched;
    for (const auto &[address, bytes] : after.reads)
        if (kept(address)) touched.push_back(address);
    for (const EvalWrite &write : after.writes)
        if (kept(write.address)) touched.push_back(write.address);
    out.vsp = stack_register && before.contains(*stack_register)
                  ? stack_register
                  : addressed_by(before, touched, file);

    // The bytecode pointer explains the reads the stack pointer does not,
    // and those are read, never written, so they are never carried.
    std::vector<std::uint64_t> elsewhere;
    const std::optional<std::uint64_t> stack =
        out.vsp ? std::optional<std::uint64_t>(before.at(*out.vsp)) : std::nullopt;
    for (const auto &[address, bytes] : after.reads) {
        if (stack && near(*stack, address)) continue;
        // The stream a handler decodes is in the file; the protector's
        // scratch is on the stack, and there is a lot more of it.
        if (image != nullptr && !image->is_mapped(address)) continue;
        elsewhere.push_back(address);
    }
    out.vip = addressed_by(before, elsewhere, file);
    if (out.vip && out.vsp && *out.vip == *out.vsp) out.vip.reset();

    // A stack pointer moves by whole slots and not far. A register that
    // merely happened to sit beside the traffic does not, and saying nothing
    // is better than naming the wrong one: the walk then carries forward the
    // role it already knows.
    if (out.vsp) {
        const std::int64_t delta = moved(before, after.registers, *out.vsp);
        if (delta % 8 != 0 || delta < -kNear || delta > kNear) out.vsp.reset();
    }
    if (out.vsp) {
        const std::uint64_t base = before.at(*out.vsp);
        out.vsp_delta = moved(before, after.registers, *out.vsp);
        for (const auto &[address, bytes] : after.reads)
            if (near(base, address) && kept(address))
                out.reads.push_back({static_cast<std::int64_t>(address - base), bytes, false, {}});
        for (const EvalWrite &write : after.writes)
            if (near(base, write.address) && kept(write.address))
                out.writes.push_back({static_cast<std::int64_t>(write.address - base), write.bytes,
                                      !write.value.has_value(), write.symbolic});
        std::ranges::sort(out.reads, {}, &SlotAccess::offset);
        std::ranges::sort(out.writes, {}, &SlotAccess::offset);
    }
    if (out.vip) {
        const std::uint64_t base = before.at(*out.vip);
        out.vip_at = base;
        out.vip_delta = moved(before, after.registers, *out.vip);
        for (const auto &[address, bytes] : after.reads)
            if (near(base, address) && (image == nullptr || image->is_mapped(address)))
                out.operand_bytes += bytes;
    }
    return out;
}

} // namespace taroo::devirt
