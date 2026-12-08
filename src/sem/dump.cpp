// sem::dump: renders an archsem fragment as text, one RTL node per line (see
// dump.hpp for the format). Purely presentational; nothing parses the output.

#include "taroo/sem/dump.hpp"

#include <format>
#include <iterator>
#include <string_view>

namespace taroo::sem {
namespace {

std::string_view role_suffix(RegisterRole role) {
    switch (role) {
    case RegisterRole::Flag: return ",flag";
    case RegisterRole::System: return ",sys";
    case RegisterRole::ProgramCounter: return ",pc";
    default: return "";
    }
}

// name{cid=..,off=..,bits=..[,flag|,sys|,pc]}
void append_register(std::string &out, const Register &reg) {
    std::format_to(std::back_inserter(out), "{}{{cid={},off={},bits={}{}}}", reg.name(),
                   reg.cid(), reg.offset(), reg.bits(), role_suffix(reg.role()));
}

// Hex of a little-endian limb array, most significant limb first and
// without leading zeros in that limb.
void append_wide_constant(std::string &out, archsem::Span<std::uint64_t> limbs) {
    auto it = std::back_inserter(out);
    out += "0x";
    for (std::size_t i = limbs.size(); i-- > 0;) {
        if (i + 1 == limbs.size())
            std::format_to(it, "{:x}", limbs[i]);
        else
            std::format_to(it, "{:016x}", limbs[i]);
    }
}

std::string_view effect_name(archsem::OpaqueEffect effect) {
    switch (effect) {
    case archsem::OpaqueEffect::Read: return "read";
    case archsem::OpaqueEffect::Write: return "write";
    case archsem::OpaqueEffect::Clobber: return "clobber";
    case archsem::OpaqueEffect::Undefined: return "undefined";
    case archsem::OpaqueEffect::Preserved: return "preserved";
    default: return "other";
    }
}

// The metadata and register effects of the intrinsic node at `index`, on
// extra indented lines.
void append_intrinsic(std::string &out, const FragmentRef &fragment, std::size_t index) {
    auto info = fragment.intrinsic(index);
    if (!info) return;
    auto it = std::back_inserter(out);
    std::format_to(it, "      intrinsic {} v{} reason={} memory={} faults={} control={}{}\n",
                   info->name(), info->revision(), static_cast<unsigned>(info->reason()),
                   static_cast<unsigned>(info->memory()), static_cast<unsigned>(info->faults()),
                   static_cast<unsigned>(info->control()), info->is_volatile() ? " volatile" : "");
    for (archsem::IntrinsicRegisterEffect effect : info->registers())
        std::format_to(it, "        {} target={} {}\n", effect_name(effect.effect()),
                       static_cast<unsigned>(effect.target()), effect.reg().name());
}

// "    v0:i64 = <kind>.<op> i64 <operands> v1, v2  [mem ...]"
void append_node(std::string &out, const FragmentRef &fragment, const Node &node, std::size_t index) {
    auto it = std::back_inserter(out);
    out += "    ";
    bool first = true;
    for (ValueId value : node.outputs()) {
        std::format_to(it, "{}v{}:i{}", first ? "" : ", ", value, fragment.bits_of(value));
        first = false;
    }
    if (!first) out += " = ";

    std::string_view op = node.op_name();
    std::format_to(it, "{}", archsem::to_string(node.kind()));
    if (!op.empty()) std::format_to(it, ".{}", op);
    if (node.bits() != 0) std::format_to(it, " i{}", node.bits());

    switch (node.kind()) {
    case NodeKind::Const: std::format_to(it, " 0x{:x}", node.constant()); break;
    case NodeKind::WideConst:
        out += ' ';
        append_wide_constant(out, node.limbs());
        break;
    case NodeKind::ReadReg:
    case NodeKind::WriteReg:
    case NodeKind::WriteRegCond:
        out += ' ';
        append_register(out, node.reg());
        break;
    default: break;
    }

    for (std::size_t i = 0; i < node.inputs().size(); ++i)
        std::format_to(it, "{}v{}", i == 0 ? " " : ", ", node.inputs()[i]);

    if (node.is_memory())
        std::format_to(it, "  [mem data={} addr={}]", node.memory().data_bits(),
                       node.memory().address_bits());
    out += '\n';
    if (node.kind() == NodeKind::Intrinsic) append_intrinsic(out, fragment, index);
}

} // namespace

std::string dump(const FragmentRef &fragment) {
    std::string out;
    auto it = std::back_inserter(out);

    if (auto address = fragment.address())
        std::format_to(it, "0x{:x}", *address);
    else
        out += "<no address>";
    std::format_to(it, "  {}   [{}, len={}]\n", fragment.disassembly(), fragment.semantic_row(),
                   fragment.length());

    std::size_t index = 0;
    for (Node node : fragment.nodes()) append_node(out, fragment, node, index++);

    Control control = fragment.control();
    std::format_to(it, "  control: {}", archsem::to_string(control.kind()));
    if (auto condition = control.condition()) std::format_to(it, " if v{}", *condition);
    for (archsem::Successor successor : control.successors()) {
        if (auto address = successor.address())
            std::format_to(it, " -> 0x{:x}", *address);
        else if (auto value = successor.target_value())
            std::format_to(it, " -> [v{}]", *value);
        else
            std::format_to(it, " -> ({})", successor.detail());
    }
    out += '\n';
    return out;
}

std::string dump_bit_effects(const BitEffects &effects) {
    std::string out;
    auto it = std::back_inserter(out);
    auto append_limbs = [&](const std::uint64_t *limbs, std::uint32_t count) {
        if (limbs == nullptr || count == 0) {
            out += "0x0";
            return;
        }
        std::size_t top = count;
        while (top > 1 && limbs[top - 1] == 0) --top;
        append_wide_constant(out, archsem::Span<std::uint64_t>(limbs, top));
    };

    out += "bit-facts:\n";
    for (const archsem_register_read_demand &read : effects.reads()) {
        std::format_to(it, "  read  {}[+{},{}b] demanded=", read.reg.name ? read.reg.name : "?",
                       read.reg.offset, read.reg.bits);
        append_limbs(read.demanded, read.limb_count);
        std::format_to(it, " ({} bits)\n", read.demanded_bit_count);
    }
    for (const archsem_register_write_facts &write : effects.writes()) {
        std::format_to(it, "  write {}[+{},{}b] zero=", write.reg.name ? write.reg.name : "?",
                       write.reg.offset, write.reg.bits);
        append_limbs(write.known_zero, write.limb_count);
        out += " one=";
        append_limbs(write.known_one, write.limb_count);
        if (write.has_unsigned_range) {
            out += " range=[";
            append_limbs(write.range_min, write.limb_count);
            out += ", ";
            append_limbs(write.range_max, write.limb_count);
            out += ']';
        }
        if (write.conditional) out += " cond";
        if (write.may_be_invalid) out += " may_fail";
        if (write.choice_dependent) out += " choice";
        out += '\n';
    }
    if (effects.indexed_access()) out += "  indexed-register-access\n";
    return out;
}

} // namespace taroo::sem
