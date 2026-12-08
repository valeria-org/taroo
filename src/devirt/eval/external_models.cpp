// Win64 external library call contracts and machine-environment instruction
// models (cpuid, xgetbv, rdtsc/rdtscp) for taroo::devirt::Evaluator.

#include "eval_internal.hpp"

#if TAROO_HAS_BITWRIGHT

#include "taroo/arch/abi.hpp"
#include "taroo/arch/register_file.hpp"

#include <cstdint>
#include <format>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace taroo::devirt {
namespace {

enum class ExternalCallKind { Set, Copy, Compare, ReadOnlyResult, Opaque };

using OpaqueOutputs = std::vector<std::pair<std::string_view, unsigned>>;

struct ExternalCallSpec {
    ExternalCallKind kind;
    const OpaqueOutputs *opaque_outputs;
};

// Matches a Win64 import name against the supported library call contracts:
// fixed-size opaque output writers, bulk memory ops, or read-only queries.
std::optional<ExternalCallSpec> classify_external_call(std::string_view name) {
    // Opaque state functions: they write fixed-size objects through pointer
    // arguments (argument register, bytes) and nothing else. The written bytes
    // and the result are the call's values.
    static const std::map<std::string_view, OpaqueOutputs> opaque{
        {"TlsSetValue", {}}, {"TlsGetValue", {}}, {"TlsFree", {}},
        {"GetSystemInfo", {{"rcx", 48}}}, {"GetNativeSystemInfo", {{"rcx", 48}}},
        {"QueryPerformanceFrequency", {{"rcx", 8}}}, {"QueryPerformanceCounter", {{"rcx", 8}}},
        {"GetSystemTimeAsFileTime", {{"rcx", 8}}},
        {"InitializeCriticalSection", {{"rcx", 40}}}, {"InitializeCriticalSectionAndSpinCount", {{"rcx", 40}}},
        {"EnterCriticalSection", {{"rcx", 40}}}, {"LeaveCriticalSection", {{"rcx", 40}}},
        {"DeleteCriticalSection", {{"rcx", 40}}}, {"TryEnterCriticalSection", {{"rcx", 40}}},
        {"AcquireSRWLockExclusive", {{"rcx", 8}}}, {"ReleaseSRWLockExclusive", {{"rcx", 8}}},
        {"AcquireSRWLockShared", {{"rcx", 8}}}, {"ReleaseSRWLockShared", {{"rcx", 8}}},
        {"WakeAllConditionVariable", {{"rcx", 8}}}, {"WakeConditionVariable", {{"rcx", 8}}},
        {"SleepConditionVariableSRW", {{"rcx", 8}, {"rdx", 8}}}};
    if (const auto found = opaque.find(name); found != opaque.end())
        return ExternalCallSpec{ExternalCallKind::Opaque, &found->second};
    if (name == "memset") return ExternalCallSpec{ExternalCallKind::Set, nullptr};
    if (name == "memcpy" || name == "memmove") return ExternalCallSpec{ExternalCallKind::Copy, nullptr};
    if (name == "memcmp") return ExternalCallSpec{ExternalCallKind::Compare, nullptr};
    static const std::set<std::string_view> read_only{
        "strlen", "wcslen", "strcmp", "strncmp", "_stricmp", "_strnicmp", "wcscmp", "wcsncmp",
        "strchr", "strrchr", "strstr", "wcschr", "strspn", "strcspn", "strpbrk",
        // Environment queries: no guest memory, the result is the call's.
        "IsProcessorFeaturePresent", "IsThreadAFiber", "TlsAlloc", "GetCurrentThreadId",
        "GetCurrentProcessId", "GetLastError", "GetTickCount"};
    if (read_only.contains(name)) return ExternalCallSpec{ExternalCallKind::ReadOnlyResult, nullptr};
    return std::nullopt;
}

} // namespace

// A Win64 call to `import` under its library contract: arguments in
// rcx/rdx/r8/r9, [rsp] the return address. Afterwards rax holds the result,
// the other volatile registers and status flags hold fresh call values,
// DF is clear, the upper bits of xmm6-15 and all of zmm0-5/16-31 are fresh,
// the return address is popped, and only the bytes the contract names
// change. Returns false (the run stops at the import) when the contract
// does not apply: an unknown function, or a non-concrete pointer or size.
bool Evaluator::external_call(const image::Import &import, std::uint64_t slot, const llvm::Instruction &inst) {
    const auto spec = classify_external_call(import.name);
    if (!spec) return false;

    const arch::Abi &abi = arch::Abi::get(arch::CallingConv::Win64);
    const auto &file = layout_.registers();
    if (file.arch() != Arch::X86_64) return false;
    auto df_reg = file.find("df");
    if (!df_reg) return false;
    auto slot_of = [&](std::uint32_t reg) { return options_.state_base + layout_.offset_of(reg); };
    auto name_slot = [&](std::string_view name) -> std::optional<std::uint64_t> {
        auto reg = file.find(name);
        if (!reg) return std::nullopt;
        return slot_of(*reg);
    };
    const auto rsp = memory_.read(slot_of(abi.stack_pointer), 8);
    if (!rsp) return false;
    const auto ret = memory_.read(*rsp, 8);
    if (!ret || !memory_.image() || !memory_.image()->is_mapped(*ret)) return false;
    auto concrete = [&](std::uint32_t reg) { return memory_.read(slot_of(reg), 8); };
    auto value = [&](std::uint32_t reg) { return read_expression(slot_of(reg), 8); };
    // Largest memory range a modelled library call may read or write.
    constexpr std::uint64_t max_bytes = 1u << 16;
    const auto a = concrete(abi.int_args[0]), b = concrete(abi.int_args[1]), n = concrete(abi.int_args[2]);

    auto call = std::make_shared<SemanticExternalCall>();
    call->function = std::format("{}!{}", import.module, import.name);
    call->slot = slot;
    call->stack_pointer = *rsp;
    call->return_address = *ret;
    for (std::uint32_t reg : abi.int_args)
        call->arguments.emplace_back(std::string(file.at(reg).name), snapshot(value(reg)));
    const auto label = std::format("call{}", arena().external_calls++);
    auto call_value = [&](std::string_view what, const llvm::KnownBits &known) {
        auto e = arena().fresh(known);
        arena().call_values[e.raw()] = std::format("{}.{}", label, what);
        return e;
    };

    bw::Expr result;
    std::vector<std::pair<std::uint64_t, bw::Expr>> stores;
    switch (spec->kind) {
    case ExternalCallKind::Set: {
        if (!a || !n || *n > max_bytes) return false;
        const auto byte = value(abi.int_args[1]).extract(0, 8);
        for (std::uint64_t i = 0; i < *n; ++i) stores.emplace_back(*a + i, byte);
        call->writes.emplace_back(*a, *n);
        call->contract = "memset(dst, c, n): dst[0..n) = (uint8_t)c; returns dst";
        result = arena().constant(llvm::APInt(64, *a));
        break;
    }
    case ExternalCallKind::Copy: {
        if (!a || !b || !n || *n > max_bytes) return false;
        // Every source byte as of the call, before any write: memmove,
        // and memcpy whenever memcpy is defined (disjoint ranges).
        for (std::uint64_t i = 0; i < *n; ++i) stores.emplace_back(*a + i, read_expression(*b + i, 1));
        call->reads.emplace_back(*b, *n);
        call->writes.emplace_back(*a, *n);
        call->contract = std::format("{}(dst, src, n): dst[0..n) = src[0..n) as of the call; returns dst",
                                     import.name);
        result = arena().constant(llvm::APInt(64, *a));
        break;
    }
    case ExternalCallKind::Compare:
        if (!a || !b || !n || *n > max_bytes) return false;
        call->reads.emplace_back(*a, *n);
        call->reads.emplace_back(*b, *n);
        call->contract = "memcmp(a, b, n): reads a[0..n) and b[0..n); writes nothing; result is the call's";
        result = call_value("result", llvm::KnownBits(64));
        break;
    case ExternalCallKind::Opaque: {
        unsigned index = 0;
        for (const auto &[reg, bytes] : *spec->opaque_outputs) {
            const auto slot_addr = name_slot(reg);
            const auto at = slot_addr ? memory_.read(*slot_addr, 8) : std::nullopt;
            if (!at) return false;
            auto written = call_value(std::format("out{}", index++), llvm::KnownBits(bytes * 8));
            for (unsigned i = 0; i < bytes; ++i)
                stores.emplace_back(*at + i, written.extract(static_cast<std::uint16_t>(8 * i), 8));
            call->writes.emplace_back(*at, bytes);
        }
        call->contract = std::format("{}: writes only the objects its pointer arguments name (out<k>, in "
                                     "order); their bytes and the result are the call's", import.name);
        result = call_value("result", llvm::KnownBits(64));
        break;
    }
    case ExternalCallKind::ReadOnlyResult:
        call->contract = std::format("{}: reads its string arguments through their terminators (the n "
                                     "variants: at most n characters); writes nothing; result is the call's",
                                     import.name);
        result = call_value("result", llvm::KnownBits(64));
        break;
    }

    // Every byte the call changes, guest memory and the State alike, is a
    // semantic write: a block that ends in the call has complete effects.
    auto assign = [&](std::uint64_t at, unsigned bytes, bw::Expr e) {
        if (options_.capture_semantics) out_.semantic_writes.push_back({at, bytes, snapshot(e)});
        if (auto constant = e.value(); constant && bytes <= 8) {
            memory_.write(at, bytes, SymbolicArena::integer(*constant).getZExtValue());
            return;
        }
        memory_.write_bits(at, arena().known(e), "external call");
        write_expression(at, bytes, e);
    };
    for (const auto &[at, byte] : stores) assign(at, 1, byte);
    assign(slot_of(abi.int_return), 8, result);
    call->result = snapshot(result);
    for (std::uint32_t reg : abi.volatile_gprs) {
        if (reg == abi.int_return) continue;
        std::string_view name = file.at(reg).name;
        auto clobbered = call_value(name, llvm::KnownBits(64));
        assign(slot_of(reg), 8, clobbered);
        call->clobbered.emplace_back(std::string(name), snapshot(clobbered));
    }
    for (std::uint32_t reg : abi.volatile_flags) {
        if (layout_.store_size_of(reg) != 1) continue;
        std::string_view name = file.at(reg).name;
        llvm::KnownBits flag(8);
        flag.Zero = llvm::APInt(8, 0xfe);
        auto clobbered = call_value(name, flag);
        assign(slot_of(reg), 1, clobbered);
        call->clobbered.emplace_back(std::string(name), snapshot(clobbered));
    }
    const auto df_bytes = static_cast<unsigned>(layout_.store_size_of(*df_reg));
    assign(slot_of(*df_reg), df_bytes, arena().constant(llvm::APInt(df_bytes * 8, 0)));
    for (std::uint32_t reg : abi.volatile_vectors) {
        const auto bytes = static_cast<unsigned>(layout_.store_size_of(reg));
        if (bytes != 64) continue;
        std::string_view name = file.at(reg).name;
        auto clobbered = call_value(name, llvm::KnownBits(bytes * 8));
        assign(slot_of(reg), bytes, clobbered);
        call->clobbered.emplace_back(std::string(name), snapshot(clobbered));
    }
    for (const arch::PreservedVector &v : abi.callee_saved_vectors) {
        const auto bytes = static_cast<unsigned>(layout_.store_size_of(v.reg));
        if (bytes != 64 || v.bits >= bytes * 8) continue;
        const auto at = slot_of(v.reg);
        std::string_view name = file.at(v.reg).name;
        auto high = call_value(name, llvm::KnownBits(bytes * 8 - v.bits));
        assign(at, bytes, high.concat(read_expression(at, v.bits / 8)));
        call->clobbered.emplace_back(std::string(name), snapshot(high));
    }
    assign(slot_of(abi.stack_pointer), 8,
           arena().constant(llvm::APInt(64, *rsp + static_cast<std::uint64_t>(arch::return_address_bytes(abi.cc)))));

    if (options_.capture_semantics && options_.capture_memory_effects) {
        SemanticMemoryAccess event;
        event.address = *rsp;
        event.instruction = pc_of(inst);
        event.step = out_.steps;
        event.call = call;
        out_.memory_accesses.push_back(std::move(event));
    }
    out_.stop = EvalStop::Dispatch;
    out_.next = *ret;
    out_.import_slot = slot;
    out_.detail = std::format("external call {} returning to {:#x}", call->function, *ret);
    return true;
}

// Appends an environment read to the ordered memory trace: an event with
// no call and no memory, whose record names the read, its inputs
// (`arguments`) and its outputs (`clobbered`).
void Evaluator::record_environment(const llvm::CallInst &call, SemanticExternalCall record) {
    record.environment = true;
    SemanticMemoryAccess event;
    event.instruction = pc_of(call);
    event.step = out_.steps;
    event.call = std::make_shared<const SemanticExternalCall>(std::move(record));
    out_.memory_accesses.push_back(std::move(event));
}

// CPUID: the CPU's answer for (leaf, subleaf), an exact input of the
// program like a call's value; the lowering asks the running CPU.
void Evaluator::cpuid(const llvm::CallInst &call) {
    set(&call, std::nullopt);
    const auto leaf = expression(call.getArgOperand(1)), subleaf = expression(call.getArgOperand(2));
    if (!leaf || !subleaf) return;
    auto [found, inserted] = arena().cpuid_values.try_emplace({leaf.raw(), subleaf.raw()});
    static constexpr const char *registers[] = {"eax", "ebx", "ecx", "edx"};
    if (inserted) {
        const auto label = std::format("cpuid{}", arena().environment_reads++);
        for (unsigned i = 0; i < 4; ++i) {
            found->second[i] = arena().fresh(llvm::KnownBits(32));
            arena().call_values[found->second[i].raw()] = std::format("{}.{}", label, registers[i]);
        }
    }
    aggregates_[&call] = {found->second.begin(), found->second.end()};
    if (options_.capture_semantics && options_.capture_memory_effects) {
        SemanticExternalCall record;
        record.function = "x86.cpuid";
        record.contract = "cpuid(eax, ecx): the CPU's identification for that leaf and subleaf";
        record.arguments = {{"eax", snapshot(leaf)}, {"ecx", snapshot(subleaf)}};
        record.result = snapshot(found->second[0]);
        for (unsigned i = 0; i < 4; ++i) record.clobbered.emplace_back(registers[i], snapshot(found->second[i]));
        record_environment(call, std::move(record));
    }
}

// XGETBV: the enabled-state register ecx selects, an exact input like
// CPUID's answer (one identity per selector expression).
void Evaluator::xgetbv(const llvm::CallInst &call) {
    set(&call, std::nullopt);
    const auto selector = expression(call.getArgOperand(1));
    if (!selector) return;
    auto [found, inserted] = arena().cpuid_values.try_emplace({~std::uint64_t{0}, selector.raw()});
    if (inserted) {
        found->second[0] = arena().fresh(llvm::KnownBits(64));
        arena().call_values[found->second[0].raw()] = std::format("xgetbv{}.value", arena().environment_reads++);
    }
    const auto value = found->second[0];
    set_bits(&call, arena().known(value));
    expressions_[&call] = value;
    if (options_.capture_semantics && options_.capture_memory_effects) {
        SemanticExternalCall record;
        record.function = "x86.xgetbv";
        record.contract = "xgetbv(ecx): edx:eax, the extended control register ecx selects";
        record.arguments = {{"ecx", snapshot(selector)}};
        record.result = snapshot(value);
        record.clobbered = {{"value", snapshot(value)}};
        record_environment(call, std::move(record));
    }
}

// RDTSC/RDTSCP: the time-stamp counter (selector 0) or TSC_AUX (1), read
// where the guest reads it. Every dynamic read is a distinct input. The
// read's index along the path, not this evaluation's step count, names
// it: the step count restarts with every handler evaluation, so a handler
// run twice on one path would otherwise read the same value twice.
void Evaluator::timestamp(const llvm::CallInst &call, std::uint64_t selector) {
    set(&call, std::nullopt);
    const auto sequence = memory_.timestamp_reads_++;
    auto [found, inserted] = arena().timestamp_values.try_emplace({selector, pc_of(call).value_or(0), sequence});
    if (inserted) {
        llvm::KnownBits known(64);
        if (selector == 1) known.Zero = llvm::APInt::getHighBitsSet(64, 32);
        found->second = arena().fresh(known);
        arena().call_values[found->second.raw()] =
            std::format("{}{}.value", selector ? "tscaux" : "tsc", arena().environment_reads++);
    }
    const auto value = found->second;
    set_bits(&call, arena().known(value));
    expressions_[&call] = value;
    if (options_.capture_semantics && options_.capture_memory_effects) {
        SemanticExternalCall record;
        record.function = selector ? "x86.tsc_aux" : "x86.rdtsc";
        record.contract = selector ? "IA32_TSC_AUX as rdtscp reads it" : "the time-stamp counter, read at this point";
        record.result = snapshot(value);
        record.clobbered = {{"value", snapshot(value)}};
        record_environment(call, std::move(record));
    }
}

} // namespace taroo::devirt

#endif // TAROO_HAS_BITWRIGHT
