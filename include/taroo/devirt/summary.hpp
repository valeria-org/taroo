#pragma once

// What one handler did, read off an evaluated step.
//
// A virtualizing protector's handler is a few words of bookkeeping around one
// operation: it takes its operands off a virtual stack, puts a result back,
// steps a bytecode pointer, and jumps to whatever that pointer now selects.
// The evaluator already produces the facts -- the memory the step touched and
// the register file either side of it -- so the summary is a matter of saying
// which register was playing which part, and what the traffic means relative
// to it.
//
// Nothing here looks at the protector's code. The roles are inferred from the
// addresses the step actually used, which is what makes it work on a handler
// whose registers the protector reassigned.

#include "taroo/arch/register_file.hpp"
#include "taroo/devirt/eval.hpp"
#include "taroo/image/image.hpp"

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace taroo::devirt {

// A virtual-stack access, as an offset from the stack pointer the handler
// started with: negative is deeper than the handler found it.
struct SlotAccess {
    std::int64_t offset = 0;
    unsigned bytes = 0;
    bool guest_data = false; // the value is the guest's, not a number
    std::string source;      // where that data came from, when it is
};

// The roles and stack traffic one evaluated handler step showed.
struct HandlerSummary {
    std::uint64_t handler = 0;
    // The registers the step used as the bytecode pointer and the virtual
    // stack pointer, picked by what its accesses addressed.
    std::optional<std::uint32_t> vip, vsp;
    // How far each moved. A bytecode pointer steps by the operand bytes the
    // handler consumed; a stack pointer by what it pushed or popped.
    std::int64_t vip_delta = 0;
    std::int64_t vsp_delta = 0;
    // Where the bytecode pointer started, when there is one.
    std::optional<std::uint64_t> vip_at;
    // Virtual-stack traffic, by offset from the entry stack pointer.
    std::vector<SlotAccess> reads;
    std::vector<SlotAccess> writes;
    // Bytes read from the bytecode stream: a handler's immediate operand.
    unsigned operand_bytes = 0;
    // Where it went, and how the step ended.
    EvalStop stop = EvalStop::Budget;
    std::optional<std::uint64_t> next;

    // The virtual stack pointer moved up (the stack grows down): the handler
    // consumed more slots than it left.
    bool pops() const noexcept { return vsp_delta > 0; }
    // One line, for a walk's trace.
    std::string line(const arch::RegisterFile &file) const;
};

// `before` is the register file the step started with (the previous step's
// `registers`), `after` what evaluating it produced. `carried` is the memory
// the VM keeps between handlers, when a whole walk is at hand: supplying it
// is what separates the virtual stack from the protector's scratch.
HandlerSummary summarize_handler(const arch::RegisterFile &file, std::uint64_t handler,
                                 const std::map<std::uint32_t, std::uint64_t> &before,
                                 const EvalResult &after,
                                 const std::set<std::uint64_t> *carried = nullptr,
                                 const image::BinaryImage *image = nullptr,
                                 std::optional<std::uint32_t> stack_register = std::nullopt);

// What a handler does to the virtual stack, as its shape gives it away.
// This says how many operands an operation takes and leaves, not which
// operation it is: naming `add` apart from `xor` needs the expression the
// handler computed, and this is read off the stack traffic alone.
enum class GuestOp : std::uint8_t {
    Decode,  // touched no stack: the interpreter's own bookkeeping
    PushImm, // made a slot from bytes it read out of the stream
    Push,    // made a slot from somewhere else (a register, guest memory)
    Pop,     // consumed a slot and left nothing
    Unary,   // consumed one and left one
    Binary,  // consumed two and left one
    Other,
};

std::string_view to_string(GuestOp op) noexcept;

// The stack shape of one summarized handler (see GuestOp).
GuestOp classify(const HandlerSummary &summary);

// `<bytecode address>  <op>`, the line of a recovered stack-machine program.
std::string program_line(const HandlerSummary &summary);

// One handler of a walk, as the walk saw it.
struct WalkStep {
    std::uint64_t handler = 0;
    std::map<std::uint32_t, std::uint64_t> before;
    EvalResult result;
};

// The addresses a step wrote and a later step read back. A protector spills
// scratch around the native stack pointer and never looks at it again, while
// the VM's own memory -- its operand stack and context -- is exactly what one
// handler leaves for another. Telling them apart needs the whole walk, which
// is why a single step cannot do it.
std::set<std::uint64_t> carried_memory(const std::vector<WalkStep> &steps);

// The addresses that ever hold the guest's data. A protector's scratch is
// bookkeeping and comes out as numbers; the values the program is actually
// computing do not, so this is the virtual stack and the virtual register
// file, and nothing else. It is a better filter than carried_memory, whose
// assumption -- that scratch is written and dropped -- does not hold: the
// junk reads itself back.
std::set<std::uint64_t> guest_memory(const std::vector<WalkStep> &steps);

// `image`, when given, is what tells a bytecode pointer from a scratch
// pointer: the stream a handler decodes is in the file, the protector's
// scratch is on the stack.
std::vector<HandlerSummary> summarize_walk(const arch::RegisterFile &file,
                                           const std::vector<WalkStep> &steps,
                                           const image::BinaryImage *image = nullptr);

} // namespace taroo::devirt
