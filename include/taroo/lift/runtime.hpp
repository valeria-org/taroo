#pragma once

// The runtime interface lifted code calls (the "intrinsic" memory model).
// Lifted code never touches guest memory directly: it calls these functions
// with `mem`, an opaque token threaded through every lifted function; the
// host decides what it points to (a JIT test memory, an emulator, ...).
// Each declaration carries LLVM memory effects (guest memory is
// `inaccessiblemem`), so the optimizer knows guest memory cannot alias the
// State and can keep registers in SSA values across loads and stores.
//
//   i<N> __taroo_read_<N>(ptr mem, i64 addr)              N = 8, 16, 32, 64
//   void __taroo_write_<N>(ptr mem, i64 addr, i<N> value)
//   void __taroo_read(ptr mem, i64 addr, ptr out, i64 size)   any size, LE bytes
//   void __taroo_write(ptr mem, i64 addr, ptr in, i64 size)
//   void __taroo_fault(ptr state, ptr mem, i64 pc, ptr name)  then the lifted
//        function returns. `state` is the caller's State, already holding
//        every register update up to the fault and `pc` as program counter
//        (also in whole-function lifts, which write their promoted state
//        back first); `name` is a C string such as "#DE"
//   void __taroo_stop(ptr state, ptr mem, i64 pc, ptr reason) likewise
//   void __taroo_monitor_arm(ptr mem, i64 addr, i64 size)     load-exclusive
//   i1   __taroo_monitor_check(ptr mem, i64 addr, i64 size)   store-exclusive:
//        true when the reservation still holds; clears it either way
//   ptr  __taroo_call_indirect(ptr state, ptr mem, i64 target) a call whose
//        target is only known at run time; returns the memory token
//   ptr  __taroo_unresolved(ptr state, ptr mem, i64 target)  control reached an
//        address no lifted function starts at (the dispatcher's default)
//   i1   __taroo_tick(ptr mem)   block budget (FunctionOptions::block_budget):
//        false when exhausted, and the lifted function returns
//   void __taroo_jump_site(i64 site, i64 target)  analysis marker for an
//        indirect jump (FunctionOptions::mark_indirect_jumps); has no
//        effect when executed (the JIT runtime defines it as a no-op)
//   void __taroo_return_site(ptr state, i64 function, i64 pc)  analysis
//        marker on a guest return's exit path (after the state write-back)
//        of the function entered at `function` (FunctionOptions::
//        mark_returns); inlining can move it into callers, hence the entry
//        address
//   i64  __taroo_environment(ptr mem, i32 kind, i32 id, i64 fallback)  a value
//        from the environment (rdtsc, rdrand: archsem ENVIRONMENT / ENTROPY
//        choices); `fallback` is the canonical (least permitted) value
//   i64  __taroo_unwind(ptr mem, i64 call_site)  after a call guarded by
//        exception handlers: the handler address control resumes at if the
//        callee raised, else 0
//   void __taroo_opaque(ptr state, ptr mem, ptr name, ptr args, ptr results)
//        (called from typed `__taroo_op.<name>.<signature>[.<contract>]`
//        wrappers; contract letters s/n/p/w, see opaque_wrapper)
//        args/results: arrays of i64 limbs, each operand ceil(bits/64) limbs,
//        in operand order. `state` is null unless the intrinsic's
//        descriptor lists register effects; in whole-function lifts it is
//        the promoted local State, which only holds the registers the
//        function's own nodes touch

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace llvm {
class CallInst;
class Function;
class FunctionCallee;
class Instruction;
class Module;
class Value;
} // namespace llvm

namespace taroo::lift::runtime {

inline constexpr std::string_view kPrefix = "__taroo_";
inline constexpr std::string_view kReadPrefix = "__taroo_read_";
inline constexpr std::string_view kWritePrefix = "__taroo_write_";
inline constexpr std::string_view kOpaqueOpPrefix = "__taroo_op.";

inline constexpr std::string_view kReadBytes = "__taroo_read";
inline constexpr std::string_view kWriteBytes = "__taroo_write";
inline constexpr std::string_view kFault = "__taroo_fault";
inline constexpr std::string_view kStop = "__taroo_stop";
inline constexpr std::string_view kOpaque = "__taroo_opaque";
inline constexpr std::string_view kMonitorArm = "__taroo_monitor_arm";
inline constexpr std::string_view kMonitorCheck = "__taroo_monitor_check";
inline constexpr std::string_view kCallIndirect = "__taroo_call_indirect";
inline constexpr std::string_view kTick = "__taroo_tick";
inline constexpr std::string_view kUnresolved = "__taroo_unresolved";
inline constexpr std::string_view kEnvironment = "__taroo_environment";
inline constexpr std::string_view kUnwind = "__taroo_unwind";
inline constexpr std::string_view kJumpSite = "__taroo_jump_site";
inline constexpr std::string_view kReturnSite = "__taroo_return_site";

// Argument indices for memory-access runtime calls:
//   scalar read:       (mem, address)
//   scalar write:      (mem, address, value)
//   byte read / write: (mem, address, buffer, length)
inline constexpr unsigned kMemArg = 0;
inline constexpr unsigned kAddressArg = 1;
inline constexpr unsigned kValueArg = 2;
inline constexpr unsigned kBufferArg = 2;
inline constexpr unsigned kLengthArg = 3;

// "__taroo_read_32" etc.
std::string read_name(unsigned bits);
std::string write_name(unsigned bits);

// Whether __taroo_read_<bits> / __taroo_write_<bits> exist (8, 16, 32, 64);
// other widths go through the byte-buffer __taroo_read / __taroo_write.
bool has_scalar_access(unsigned bits) noexcept;

// Zero-allocation IR call predicates.
bool is_call_to(const llvm::Function *callee, std::string_view name) noexcept;
bool is_call_to(const llvm::Instruction &inst, std::string_view name) noexcept;
bool is_runtime_call(const llvm::Function *callee) noexcept;
bool is_runtime_call(const llvm::Instruction &inst) noexcept;
bool is_opaque_op(const llvm::Function *callee) noexcept;
std::optional<std::string_view> opaque_op_name(const llvm::Function *callee) noexcept;

// Guest memory access classification shared by analysis, discover, and devirt.
enum class AccessKind : std::uint8_t { Read, Write, ReadBytes, WriteBytes };

struct MemoryAccess {
    AccessKind kind = AccessKind::Read;
    unsigned scalar_bits = 0;           // 8/16/32/64 for Read/Write; 0 for ReadBytes/WriteBytes
    std::optional<std::uint64_t> bytes; // scalar_bits / 8, or constant length; nullopt if dynamic
    const llvm::Value *address = nullptr;
    const llvm::Value *value = nullptr;  // Write only (arg 2)
    const llvm::Value *buffer = nullptr; // ReadBytes/WriteBytes only (arg 2)
    const llvm::Value *length = nullptr; // ReadBytes/WriteBytes only (arg 3)

    bool is_read() const noexcept { return kind == AccessKind::Read || kind == AccessKind::ReadBytes; }
    bool is_write() const noexcept { return kind == AccessKind::Write || kind == AccessKind::WriteBytes; }
    bool is_scalar() const noexcept { return kind == AccessKind::Read || kind == AccessKind::Write; }
    bool is_bytes() const noexcept { return kind == AccessKind::ReadBytes || kind == AccessKind::WriteBytes; }
};

// Matches scalar (__taroo_read_<N> / __taroo_write_<N>) and byte-buffer
// (__taroo_read / __taroo_write) guest memory calls, validating arity without
// heap allocations.
std::optional<MemoryAccess> match_memory_access(const llvm::Instruction &inst) noexcept;

// Matches scalar-only (__taroo_read_<N> / __taroo_write_<N>) guest memory calls.
std::optional<MemoryAccess> match_scalar_access(const llvm::Instruction &inst) noexcept;

// Matches `__taroo_return_site(state, function, pc)`.
bool is_return_site(const llvm::Instruction &inst) noexcept;
std::optional<std::uint64_t> return_site_function(const llvm::Instruction &inst) noexcept;

// Declarations of the functions above in `module` (created on first use,
// with their attributes).
llvm::FunctionCallee read(llvm::Module &module, unsigned bits);
llvm::FunctionCallee write(llvm::Module &module, unsigned bits);
llvm::FunctionCallee read_bytes(llvm::Module &module);
llvm::FunctionCallee write_bytes(llvm::Module &module);
llvm::FunctionCallee fault(llvm::Module &module);
llvm::FunctionCallee stop(llvm::Module &module);
llvm::FunctionCallee opaque(llvm::Module &module);
llvm::FunctionCallee monitor_arm(llvm::Module &module);
llvm::FunctionCallee monitor_check(llvm::Module &module);
llvm::FunctionCallee call_indirect(llvm::Module &module);
llvm::FunctionCallee tick(llvm::Module &module);
llvm::FunctionCallee unresolved(llvm::Module &module);
llvm::FunctionCallee environment(llvm::Module &module);
llvm::FunctionCallee unwind(llvm::Module &module);
llvm::FunctionCallee jump_site(llvm::Module &module);
llvm::FunctionCallee return_site(llvm::Module &module);

} // namespace taroo::lift::runtime
