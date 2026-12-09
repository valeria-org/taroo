// Randomized C differential tester for taroo's analysis and clean-IR pipeline
// (see analysis_difftest.hpp).
//
// Each generated C program is a freestanding DAG of 6-7 exported noinline
// functions with known prototypes, zero undefined behavior, and guaranteed-live
// parameters. Every generated program is compiled with Clang across
// (x86-64 SysV, x86-64 Win64, AArch64 SysV) x (-O0, -O1, -O2), alternating
// -fno-omit-frame-pointer and -fomit-frame-pointer, and checked against:
//   1. Recovered Signature / ABI conformance vs. the C prototype.
//   2. lift_clean native JIT execution vs. archsem::Machine on random inputs.
//   3. promote_stack state-passing JIT execution vs. archsem::Machine, while
//      collecting StackPromotionStats rejection counts.

#include "taroo/testing/analysis_difftest.hpp"

#include "taroo/analysis/clean.hpp"
#include "taroo/analysis/facts.hpp"
#include "taroo/analysis/program_module.hpp"
#include "taroo/analysis/signature.hpp"
#include "taroo/arch/abi.hpp"
#include "taroo/arch/register_file.hpp"
#include "taroo/discover/program.hpp"
#include "taroo/image/loader.hpp"
#include "taroo/lift/function.hpp"
#include "taroo/lift/optimize.hpp"
#include "taroo/lift/state.hpp"
#include "taroo/lift/translator.hpp"
#include "taroo/sem/choice.hpp"
#include "taroo/sem/lifter.hpp"
#include "taroo/sem/registers.hpp"
#include "taroo/testing/jit_runtime.hpp"

#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/Process.h>
#include <llvm/Support/Program.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <poll.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace taroo::testing {

std::string_view to_string(TargetAbi target) noexcept {
    switch (target) {
    case TargetAbi::X64SysV: return "x86_64-sysv";
    case TargetAbi::X64Win64: return "x86_64-win64";
    case TargetAbi::AArch64SysV: return "aarch64-sysv";
    }
    return "?";
}

namespace {

constexpr std::uint64_t kStackTop = 0x7fff'0000ull;
constexpr std::uint64_t kSentinelRet = 0x0000'0000'feed'0000ull;
constexpr std::uint64_t kGuestBufBase = 0x1000'0000ull;
constexpr std::uint64_t kGuestBufStride = 0x1000ull;
constexpr std::size_t kBufElements = 8; // 8 x u64 = 64 bytes per pointer parameter
constexpr std::size_t kBufBytes = kBufElements * sizeof(std::uint64_t);
constexpr std::uint64_t kMachineMaxInsns = 200000;
constexpr std::size_t kMaxRecordedFailures = 64;

enum class CType { I32, U32, I64, U64, F32, F64, PtrU32, PtrU64 };

bool is_float_type(CType t) { return t == CType::F32 || t == CType::F64; }
bool is_ptr_type(CType t) { return t == CType::PtrU32 || t == CType::PtrU64; }
bool is_32bit_scalar(CType t) { return t == CType::I32 || t == CType::U32 || t == CType::F32; }

const char *c_type_name(CType t) {
    switch (t) {
    case CType::I32: return "i32";
    case CType::U32: return "u32";
    case CType::I64: return "i64";
    case CType::U64: return "u64";
    case CType::F32: return "float";
    case CType::F64: return "double";
    case CType::PtrU32: return "u32 *";
    case CType::PtrU64: return "u64 *";
    }
    return "u64";
}

struct GenParam {
    CType type = CType::U64;
    std::string name;
};

struct GenFunc {
    std::string name;
    std::optional<CType> ret; // nullopt => void
    std::vector<GenParam> params;
    std::string role;
    bool writes_ptr = false;
};

struct GenProgram {
    std::string source;
    std::vector<GenFunc> functions;
    bool frame_pointer = false;
};

// ─── deterministic C program generator ──────────────────────────────────────

CType pick_scalar_type(std::mt19937_64 &rng, bool allow_float) {
    static constexpr std::array<CType, 4> kInts{CType::I32, CType::U32, CType::I64, CType::U64};
    static constexpr std::array<CType, 6> kAll{CType::I32, CType::U32, CType::I64,
                                               CType::U64, CType::F32, CType::F64};
    if (allow_float) return kAll[rng() % kAll.size()];
    return kInts[rng() % kInts.size()];
}

CType pick_param_type(std::mt19937_64 &rng, bool allow_float, bool allow_ptr) {
    if (allow_ptr && (rng() % 6 == 0)) return (rng() & 1) ? CType::PtrU32 : CType::PtrU64;
    return pick_scalar_type(rng, allow_float);
}

std::string format_proto(const GenFunc &fn) {
    std::string out = "EXPORT __attribute__((noinline)) ";
    out += fn.ret ? c_type_name(*fn.ret) : "void";
    out += " ";
    out += fn.name;
    out += "(";
    if (fn.params.empty()) {
        out += "void";
    } else {
        for (std::size_t i = 0; i < fn.params.size(); ++i) {
            if (i > 0) out += ", ";
            out += c_type_name(fn.params[i].type);
            if (!is_ptr_type(fn.params[i].type)) out += " ";
            out += fn.params[i].name;
        }
    }
    out += ")";
    return out;
}

// Emits statements folding every parameter into `u64 acc` and `double facc` so
// Clang cannot dead-code-eliminate any parameter at -O1/-O2.
void emit_fold_params(std::ostringstream &out, const GenFunc &fn, std::mt19937_64 &rng) {
    out << "  u64 acc = " << (0x100u + (rng() % 0xfffu)) << "ull;\n";
    out << "  double facc = 1.25;\n";
    for (std::size_t i = 0; i < fn.params.size(); ++i) {
        const auto &p = fn.params[i];
        const unsigned mult = static_cast<unsigned>(3 + (i * 2 + (rng() % 5)) % 13);
        const unsigned shift = static_cast<unsigned>((i * 3 + 1) % 7);
        switch (p.type) {
        case CType::I32:
            out << "  acc += (u64)(u32)" << p.name << " * " << mult << "ull + " << (i + 1) << "ull;\n";
            out << "  acc ^= (u64)(u32)" << p.name << " << " << shift << ";\n";
            break;
        case CType::U32:
            out << "  acc += (u64)" << p.name << " * " << mult << "ull;\n";
            out << "  acc ^= ((u64)" << p.name << " << " << shift << ");\n";
            break;
        case CType::I64:
            out << "  acc += (u64)" << p.name << " * " << mult << "ull + " << (i + 1) << "ull;\n";
            break;
        case CType::U64:
            out << "  acc = (acc + " << p.name << " * " << mult << "ull) ^ (" << p.name << " >> " << (shift + 1)
                << ");\n";
            break;
        case CType::F32:
            out << "  facc = facc + (double)" << p.name << " * " << (0.25 * static_cast<double>(1 + (i % 5)))
                << ";\n";
            break;
        case CType::F64:
            out << "  facc = facc + " << p.name << " * " << (0.25 * static_cast<double>(1 + (i % 5))) << ";\n";
            break;
        case CType::PtrU32:
            out << "  acc += (u64)" << p.name << "[0] * " << mult << "ull + (u64)" << p.name << "[1];\n";
            break;
        case CType::PtrU64:
            out << "  acc += " << p.name << "[0] * " << mult << "ull + " << p.name << "[1];\n";
            break;
        }
    }
}

void emit_return(std::ostringstream &out, const GenFunc &fn) {
    bool has_float_param = std::ranges::any_of(fn.params, [](const GenParam &p) { return is_float_type(p.type); });
    if (!fn.ret) {
        // Void function: write accumulated value through the first pointer param.
        for (const auto &p : fn.params) {
            if (p.type == CType::PtrU32) {
                out << "  " << p.name << "[2] = (u32)(acc + (u64)(i64)facc);\n";
                return;
            }
            if (p.type == CType::PtrU64) {
                out << "  " << p.name << "[2] = acc + (u64)(i64)facc;\n";
                return;
            }
        }
        return;
    }
    switch (*fn.ret) {
    case CType::I32:
        if (has_float_param) out << "  acc += (u64)(i64)facc;\n";
        out << "  return (i32)(u32)acc;\n";
        break;
    case CType::U32:
        if (has_float_param) out << "  acc += (u64)(i64)facc;\n";
        out << "  return (u32)acc;\n";
        break;
    case CType::I64:
        if (has_float_param) out << "  acc += (u64)(i64)facc;\n";
        out << "  return (i64)acc;\n";
        break;
    case CType::U64:
        if (has_float_param) out << "  acc += (u64)(i64)facc;\n";
        out << "  return acc;\n";
        break;
    case CType::F32:
        out << "  return (float)(facc + (double)(i32)(acc & 0xfffu) * 0.125);\n";
        break;
    case CType::F64:
        out << "  return facc + (double)(i32)(acc & 0xfffu) * 0.125;\n";
        break;
    case CType::PtrU32:
    case CType::PtrU64:
        out << "  return 0;\n";
        break;
    }
}

// Builds a call expression to `callee` synthesizing arguments from `acc`, `facc`,
// and any available local pointer `local_u32` / `local_u64`.
std::string build_call_expr(const GenFunc &callee, const std::string &local_u32, const std::string &local_u64,
                            std::mt19937_64 &rng) {
    std::ostringstream call;
    call << callee.name << "(";
    for (std::size_t i = 0; i < callee.params.size(); ++i) {
        if (i > 0) call << ", ";
        const unsigned k = static_cast<unsigned>(1 + (rng() % 17));
        switch (callee.params[i].type) {
        case CType::I32: call << "(i32)(u32)(acc + " << k << "u)"; break;
        case CType::U32: call << "(u32)(acc ^ " << k << "u)"; break;
        case CType::I64: call << "(i64)(acc + " << k << "ull)"; break;
        case CType::U64: call << "(acc + " << (k * 3) << "ull)"; break;
        case CType::F32: call << "(float)(facc + " << (0.25 * k) << ")"; break;
        case CType::F64: call << "(facc + " << (0.5 * k) << ")"; break;
        case CType::PtrU32: call << local_u32; break;
        case CType::PtrU64: call << local_u64; break;
        }
    }
    call << ")";
    return call.str();
}

GenProgram generate_program(std::uint64_t seed, std::size_t case_index) {
    std::mt19937_64 rng(seed * 0x9e3779b97f4a7c15ull + case_index * 0xbf58476d1ce4e5b9ull + 1);
    GenProgram prog;
    prog.frame_pointer = (case_index % 2) == 1;

    std::ostringstream out;
    out << "// Generated by taroo analysis_difftest (seed=" << seed << ", case=" << case_index << ")\n";
    out << "typedef int i32;\n";
    out << "typedef unsigned int u32;\n";
    out << "typedef long long i64;\n";
    out << "typedef unsigned long long u64;\n";
    out << "#ifdef _WIN32\n";
    out << "int _fltused;\n";
    out << "#define EXPORT __declspec(dllexport)\n";
    out << "#else\n";
    out << "#define EXPORT __attribute__((visibility(\"default\")))\n";
    out << "#endif\n\n";

    auto add_params = [&](GenFunc &fn, std::size_t count, bool allow_float, bool allow_ptr) {
        for (std::size_t i = 0; i < count; ++i)
            fn.params.push_back({pick_param_type(rng, allow_float, allow_ptr), std::format("p{}", i)});
    };

    // fn_0: small leaf helper taking a pointer + scalar (target for address-taken local tests)
    {
        GenFunc fn;
        fn.name = "fn_ptr_helper";
        fn.role = "ptr-leaf";
        fn.ret = (rng() & 1) ? CType::U64 : CType::U32;
        fn.params.push_back({(rng() & 1) ? CType::PtrU64 : CType::PtrU32, "p0"});
        fn.params.push_back({pick_scalar_type(rng, false), "p1"});
        fn.writes_ptr = true;
        out << format_proto(fn) << " {\n";
        emit_fold_params(out, fn, rng);
        if (fn.params[0].type == CType::PtrU64) {
            out << "  p0[2] = acc + p0[0];\n";
            out << "  p0[3] = p0[1] ^ acc;\n";
        } else {
            out << "  p0[2] = (u32)acc + p0[0];\n";
            out << "  p0[3] = p0[1] ^ (u32)acc;\n";
        }
        emit_return(out, fn);
        out << "}\n\n";
        prog.functions.push_back(std::move(fn));
    }

    // fn_1: pure leaf (0..4 args, mix of int & float, int or float return)
    {
        GenFunc fn;
        fn.name = "fn_leaf";
        fn.role = "leaf";
        fn.ret = pick_scalar_type(rng, true);
        std::size_t n = 1 + (rng() % 4);
        add_params(fn, n, true, false);
        out << format_proto(fn) << " {\n";
        emit_fold_params(out, fn, rng);
        out << "  if ((acc & 3u) == 1u) acc = (acc * 5u) ^ 0x5au;\n";
        out << "  else acc = acc + 17u;\n";
        emit_return(out, fn);
        out << "}\n\n";
        prog.functions.push_back(std::move(fn));
    }

    // fn_2: many arguments including stack arguments (7..10 args, mixed int + float)
    {
        GenFunc fn;
        fn.name = "fn_stack_args";
        fn.role = "stack-args";
        fn.ret = pick_scalar_type(rng, true);
        // Ensure enough integer args (9..10) so Win64 (4 regs), SysV (6 regs),
        // AND AArch64 (8 regs) all spill arguments onto the stack!
        std::size_t int_count = 9 + (rng() % 2);
        std::size_t float_count = 1 + (rng() % 3);
        std::vector<CType> types;
        for (std::size_t i = 0; i < int_count; ++i) types.push_back(pick_scalar_type(rng, false));
        for (std::size_t i = 0; i < float_count; ++i) types.push_back((rng() & 1) ? CType::F32 : CType::F64);
        std::shuffle(types.begin(), types.end(), rng);
        for (std::size_t i = 0; i < types.size(); ++i) fn.params.push_back({types[i], std::format("p{}", i)});
        out << format_proto(fn) << " {\n";
        emit_fold_params(out, fn, rng);
        emit_return(out, fn);
        out << "}\n\n";
        prog.functions.push_back(std::move(fn));
    }

    // fn_3: local array with constant and dynamic indexing
    {
        GenFunc fn;
        fn.name = "fn_local_array";
        fn.role = "local-array";
        fn.ret = pick_scalar_type(rng, true);
        add_params(fn, 2 + (rng() % 4), true, false);
        out << format_proto(fn) << " {\n";
        emit_fold_params(out, fn, rng);
        out << "  u64 arr[8];\n";
        out << "  for (u32 i = 0; i < 8; ++i) arr[i] = acc + (u64)i * 19ull + 3ull;\n";
        out << "  u32 idx = (u32)(acc & 7u);\n";
        out << "  arr[idx] ^= acc >> 3;\n";
        out << "  acc += arr[(idx + 3u) & 7u] + arr[0] + arr[7];\n";
        emit_return(out, fn);
        out << "}\n\n";
        prog.functions.push_back(std::move(fn));
    }

    // fn_4: address-taken local passed to fn_ptr_helper
    {
        GenFunc fn;
        fn.name = "fn_addr_local";
        fn.role = "addr-local";
        fn.ret = pick_scalar_type(rng, true);
        add_params(fn, 2 + (rng() % 3), true, false);
        const auto &helper = prog.functions[0];
        out << format_proto(fn) << " {\n";
        emit_fold_params(out, fn, rng);
        out << "  u32 buf32[8];\n";
        out << "  u64 buf64[8];\n";
        out << "  for (u32 i = 0; i < 8; ++i) { buf32[i] = (u32)(acc + i * 7u); buf64[i] = acc + i * 11ull; }\n";
        out << "  u64 r = (u64)" << build_call_expr(helper, "buf32", "buf64", rng) << ";\n";
        out << "  acc += r + buf64[2] + (u64)buf32[2] + buf64[3] + (u64)buf32[3];\n";
        emit_return(out, fn);
        out << "}\n\n";
        prog.functions.push_back(std::move(fn));
    }

    // fn_5: non-leaf caller making multiple calls (register pressure + callee-saved spills)
    {
        GenFunc fn;
        fn.name = "fn_caller";
        fn.role = "multi-call";
        fn.ret = pick_scalar_type(rng, true);
        add_params(fn, 3 + (rng() % 4), true, false);
        const auto &leaf = prog.functions[1];
        const auto &stack_fn = prog.functions[2];
        const auto &arr_fn = prog.functions[3];
        out << format_proto(fn) << " {\n";
        emit_fold_params(out, fn, rng);
        out << "  u64 saved1 = acc ^ 0x12345ull;\n";
        out << "  double fsaved = facc * 1.5;\n";
        auto emit_consume = [&](const GenFunc &callee, const char *var) {
            out << "  " << c_type_name(*callee.ret) << " " << var << " = " << build_call_expr(callee, "0", "0", rng)
                << ";\n";
            if (is_float_type(*callee.ret))
                out << "  facc += (double)" << var << " * 0.5;\n";
            else
                out << "  acc += (u64)" << var << ";\n";
        };
        emit_consume(leaf, "r1");
        emit_consume(stack_fn, "r2");
        emit_consume(arr_fn, "r3");
        out << "  acc += saved1;\n";
        out << "  facc += fsaved;\n";
        emit_return(out, fn);
        out << "}\n\n";
        prog.functions.push_back(std::move(fn));
    }

    // fn_6: tail call to an earlier scalar-returning function (both register-arg and stack-arg targets)
    {
        const auto &target = (case_index % 2 == 0) ? prog.functions[1] : prog.functions[2];
        GenFunc fn;
        fn.name = "fn_tail";
        fn.role = "tail-call";
        fn.ret = target.ret;
        // Forward all parameters of `target` directly (with light adjustment on first arg)
        // so Clang emits a genuine tail call at -O1/-O2 (including stack arg forwarding!).
        fn.params = target.params;
        out << format_proto(fn) << " {\n";
        out << "  return " << target.name << "(";
        for (std::size_t i = 0; i < fn.params.size(); ++i) {
            if (i > 0) out << ", ";
            const auto &p = fn.params[i];
            if (i == 0 && !is_float_type(p.type) && !is_ptr_type(p.type)) {
                out << "(" << c_type_name(p.type) << ")((u64)" << p.name << " + 1u)";
            } else {
                out << p.name;
            }
        }
        out << ");\n";
        out << "}\n\n";
        prog.functions.push_back(std::move(fn));
    }

    // fn_7: 0-argument function calling fn_leaf (or pure constant computation)
    {
        GenFunc fn;
        fn.name = "fn_zero_arg";
        fn.role = "zero-arg";
        fn.ret = (rng() & 1) ? CType::I64 : CType::F64;
        const auto &leaf = prog.functions[1];
        out << format_proto(fn) << " {\n";
        out << "  u64 acc = 42ull;\n";
        out << "  double facc = 3.5;\n";
        if (is_float_type(*leaf.ret))
            out << "  facc += (double)" << build_call_expr(leaf, "0", "0", rng) << ";\n";
        else
            out << "  acc += (u64)" << build_call_expr(leaf, "0", "0", rng) << ";\n";
        emit_return(out, fn);
        out << "}\n\n";
        prog.functions.push_back(std::move(fn));
    }

    prog.source = out.str();
    return prog;
}

// ─── ABI slot assignment for generated C prototypes ─────────────────────────

struct ExpectedSlot {
    bool is_stack = false;
    std::uint32_t reg = 0;        // when !is_stack
    std::int64_t stack_offset = 0; // when is_stack
    analysis::ParamKind kind = analysis::ParamKind::Int;
    std::uint16_t bits = 64;
    bool pointer = false;
    std::size_t c_index = 0;
};

analysis::CallingConv target_cc(TargetAbi target) {
    switch (target) {
    case TargetAbi::X64SysV: return analysis::CallingConv::SysV64;
    case TargetAbi::X64Win64: return analysis::CallingConv::Win64;
    case TargetAbi::AArch64SysV: return analysis::CallingConv::Aapcs64;
    }
    return analysis::CallingConv::SysV64;
}

Arch target_arch(TargetAbi target) {
    return target == TargetAbi::AArch64SysV ? Arch::AArch64 : Arch::X86_64;
}

std::vector<ExpectedSlot> expected_slots(const GenFunc &fn, analysis::CallingConv cc, const arch::RegisterFile &file) {
    const auto int_regs = analysis::argument_registers(cc, file);
    const auto fp_regs = analysis::float_argument_registers(cc, file);
    const std::int64_t first_stack = analysis::first_stack_param_offset(cc);

    std::vector<ExpectedSlot> slots;
    if (cc == analysis::CallingConv::Win64) {
        for (std::size_t i = 0; i < fn.params.size(); ++i) {
            const CType t = fn.params[i].type;
            ExpectedSlot s;
            s.c_index = i;
            s.pointer = is_ptr_type(t);
            s.bits = is_32bit_scalar(t) ? 32 : 64;
            if (i < int_regs.size()) {
                s.is_stack = false;
                s.kind = is_float_type(t) ? analysis::ParamKind::Float : analysis::ParamKind::Int;
                s.reg = is_float_type(t) ? fp_regs[i] : int_regs[i];
            } else {
                s.is_stack = true;
                // Signature recovery models stack args as raw 32/64-bit slots.
                s.kind = analysis::ParamKind::Int;
                s.stack_offset = first_stack + static_cast<std::int64_t>(i - int_regs.size()) * 8;
            }
            slots.push_back(s);
        }
    } else {
        std::size_t next_int = 0;
        std::size_t next_fp = 0;
        std::int64_t next_stack = first_stack;
        for (std::size_t i = 0; i < fn.params.size(); ++i) {
            const CType t = fn.params[i].type;
            ExpectedSlot s;
            s.c_index = i;
            s.pointer = is_ptr_type(t);
            s.bits = is_32bit_scalar(t) ? 32 : 64;
            if (is_float_type(t)) {
                if (next_fp < fp_regs.size()) {
                    s.is_stack = false;
                    s.kind = analysis::ParamKind::Float;
                    s.reg = fp_regs[next_fp++];
                } else {
                    s.is_stack = true;
                    s.kind = analysis::ParamKind::Int;
                    s.stack_offset = next_stack;
                    next_stack += 8;
                }
            } else {
                if (next_int < int_regs.size()) {
                    s.is_stack = false;
                    s.kind = analysis::ParamKind::Int;
                    s.reg = int_regs[next_int++];
                } else {
                    s.is_stack = true;
                    s.kind = analysis::ParamKind::Int;
                    s.stack_offset = next_stack;
                    next_stack += 8;
                }
            }
            slots.push_back(s);
        }
    }
    return slots;
}

// Checks recovered signature against the known C prototype. Returns empty string
// on match, or a concise diagnostic describing the discrepancy.
std::string verify_signature(const GenFunc &fn, const analysis::FunctionFacts &facts,
                             analysis::CallingConv cc, const arch::RegisterFile &file) {
    if (!facts.signature) return "no signature recovered";
    const analysis::Signature &sig = *facts.signature;
    if (!facts.abi_conforming) {
        std::string devs;
        for (const auto &d : facts.abi_deviations) {
            if (!devs.empty()) devs += ", ";
            devs += d;
        }
        return std::format("not ABI-conforming ({}) [proto: {}]", devs, facts.prototype);
    }
    if (sig.variadic) return std::format("unexpectedly marked variadic [proto: {}]", facts.prototype);

    // Return check.
    if (fn.ret) {
        if (!sig.ret) return std::format("missing return value [proto: {}]", facts.prototype);
        const analysis::ParamKind want_kind =
            is_float_type(*fn.ret) ? analysis::ParamKind::Float : analysis::ParamKind::Int;
        if (sig.ret->kind != want_kind)
            return std::format("return kind mismatch: got {} [proto: {}]",
                               sig.ret->kind == analysis::ParamKind::Float ? "float" : "int", facts.prototype);
        if (want_kind == analysis::ParamKind::Float) {
            const std::uint16_t want_bits = *fn.ret == CType::F32 ? 32 : 64;
            if (sig.ret->bits != want_bits)
                return std::format("float return width mismatch: got f{}, want f{} [proto: {}]",
                                   sig.ret->bits, want_bits, facts.prototype);
        }
    }

    const auto expected = expected_slots(fn, cc, file);
    if (sig.params.size() != expected.size()) {
        return std::format("param count mismatch: got {}, want {} [proto: {}]",
                           sig.params.size(), expected.size(), facts.prototype);
    }

    // Match every expected register/stack slot against recovered params.
    for (const ExpectedSlot &exp : expected) {
        const analysis::Param *found = nullptr;
        for (const analysis::Param &p : sig.params) {
            if (exp.is_stack) {
                if (p.stack_offset && *p.stack_offset == exp.stack_offset) {
                    found = &p;
                    break;
                }
            } else {
                if (!p.stack_offset && p.reg == exp.reg) {
                    found = &p;
                    break;
                }
            }
        }
        if (found == nullptr) {
            if (exp.is_stack)
                return std::format("missing stack param [sp+0x{:x}] [proto: {}]", exp.stack_offset, facts.prototype);
            return std::format("missing register param {} [proto: {}]", file.at(exp.reg).name, facts.prototype);
        }
        if (!exp.is_stack && found->kind != exp.kind)
            return std::format("param {} kind mismatch [proto: {}]", file.at(exp.reg).name, facts.prototype);
        if (!exp.is_stack && exp.kind == analysis::ParamKind::Float && found->bits != exp.bits)
            return std::format("float param {} width mismatch: got f{}, want f{} [proto: {}]",
                               file.at(exp.reg).name, found->bits, exp.bits, facts.prototype);
        if (exp.pointer && !found->pointer)
            return std::format("pointer param p{} not marked pointer [proto: {}]", exp.c_index, facts.prototype);
    }
    return {};
}

// ─── compilation helper ─────────────────────────────────────────────────────

Result<void> compile_c(const std::string &clang_path, const std::vector<std::string> &lld_dirs,
                       TargetAbi target, int opt_level, bool frame_pointer,
                       const std::filesystem::path &src_path, const std::filesystem::path &out_path,
                       const std::filesystem::path &err_path) {
    std::string exe = clang_path;
    if (exe.empty()) {
        auto found = llvm::sys::findProgramByName("clang");
        if (!found) return make_error(ErrorCode::Internal, "could not find clang on PATH");
        exe = *found;
    }

    std::vector<std::string> owned;
    owned.push_back(exe);
    switch (target) {
    case TargetAbi::X64SysV:
        owned.push_back("--target=x86_64-linux-gnu");
        owned.push_back("-fPIC");
        owned.push_back("-shared");
        owned.push_back("-Wl,-Bsymbolic");
        break;
    case TargetAbi::X64Win64:
        owned.push_back("--target=x86_64-pc-windows-msvc");
        owned.push_back("-shared");
        owned.push_back("-Wl,-noentry");
        break;
    case TargetAbi::AArch64SysV:
        owned.push_back("--target=aarch64-linux-gnu");
        owned.push_back("-fPIC");
        owned.push_back("-shared");
        owned.push_back("-Wl,-Bsymbolic");
        break;
    }
    owned.push_back(std::format("-O{}", opt_level));
    owned.push_back(frame_pointer ? "-fno-omit-frame-pointer" : "-fomit-frame-pointer");
    owned.push_back("-nostdlib");
    owned.push_back("-fno-builtin");
    owned.push_back("-ffp-contract=off");
    owned.push_back("-fuse-ld=lld");
    for (const std::string &dir : lld_dirs) owned.push_back("-B" + dir);
    owned.push_back("-o");
    owned.push_back(out_path.string());
    owned.push_back(src_path.string());

    std::vector<llvm::StringRef> argv;
    argv.reserve(owned.size());
    for (const std::string &s : owned) argv.push_back(s);

    std::string err_str = err_path.string();
    std::optional<llvm::StringRef> redirects[3] = {std::nullopt, std::nullopt, llvm::StringRef(err_str)};
    std::string exec_err;
    int rc = llvm::sys::ExecuteAndWait(exe, argv, std::nullopt, redirects, 0, 0, &exec_err);
    if (rc != 0) {
        std::string stderr_text;
        std::ifstream ifs(err_path);
        if (ifs) {
            std::ostringstream ss;
            ss << ifs.rdbuf();
            stderr_text = ss.str();
        }
        return make_error(ErrorCode::Internal,
                          std::format("clang failed (rc={}): {} {}", rc, exec_err, stderr_text));
    }
    return {};
}

// ─── reference execution via archsem::Machine ───────────────────────────────

struct InputVector {
    std::vector<std::uint64_t> raw_args;                       // one per C parameter (host ptrs filled later)
    std::map<std::size_t, std::array<std::uint64_t, kBufElements>> buffers; // per pointer param index
};

InputVector random_inputs(const GenFunc &fn, std::mt19937_64 &rng) {
    InputVector vec;
    vec.raw_args.resize(fn.params.size(), 0);
    for (std::size_t i = 0; i < fn.params.size(); ++i) {
        switch (fn.params[i].type) {
        case CType::I32:
        case CType::U32:
            vec.raw_args[i] = static_cast<std::uint32_t>(rng());
            break;
        case CType::I64:
        case CType::U64:
            vec.raw_args[i] = rng();
            break;
        case CType::F32: {
            float v = static_cast<float>(static_cast<int>(rng() % 65) - 32) * 0.25f;
            vec.raw_args[i] = std::bit_cast<std::uint32_t>(v);
            break;
        }
        case CType::F64: {
            double v = static_cast<double>(static_cast<int>(rng() % 65) - 32) * 0.25;
            vec.raw_args[i] = std::bit_cast<std::uint64_t>(v);
            break;
        }
        case CType::PtrU32:
        case CType::PtrU64: {
            auto &buf = vec.buffers[i];
            for (auto &w : buf) w = rng();
            vec.raw_args[i] = kGuestBufBase + static_cast<std::uint64_t>(i) * kGuestBufStride;
            break;
        }
        }
    }
    return vec;
}

struct MachineRunner {
    Arch arch;
    analysis::CallingConv cc;
    const arch::RegisterFile &file;
    std::optional<archsem::Lifter> lifter;
    std::optional<archsem::Machine> base;
    std::vector<std::optional<archsem::Register>> theirs;

    MachineRunner(const image::BinaryImage &image, analysis::CallingConv conv)
        : arch(image.arch()), cc(conv), file(arch::RegisterFile::get(arch)) {
        try {
            lifter.emplace(sem::to_archsem(arch), sem::archsem_lifter_options(arch));
        } catch (const archsem::Error &) {
            return;
        }

        archsem::MachineOptions mopts;
        mopts.zero_registers = true;
        mopts.zero_memory = true;
        base.emplace(sem::to_archsem(arch), mopts);

        archsem::RegisterFile rf(sem::to_archsem(arch));
        theirs.assign(file.registers().size(), std::nullopt);
        for (archsem::RegisterInfo info : rf.parents()) {
            if (info.is_zero_register()) continue;
            if (auto idx = file.index_of(sem::key_of(info.reg()))) theirs[*idx] = info.reg();
        }
        for (const image::Segment &seg : image.segments())
            if (!seg.data.empty()) base->write(seg.address, seg.data.data(), seg.data.size());
        for (const auto &[slot, val] : image.pointers()) {
            std::uint8_t b[8];
            for (unsigned i = 0; i < 8; ++i) b[i] = static_cast<std::uint8_t>(val >> (8 * i));
            base->write(slot, b, 8);
        }
        base->set_floating_point(archsem::host_floating_point());
        base->set_choice([](const archsem_choice_request &req) {
            return std::optional(sem::canonical_choice(req));
        });
        base->set_opaque([](const archsem::OpaqueCall &call, std::vector<std::vector<std::uint64_t>> &outputs) {
            if (lift::is_hint_intrinsic(call.name)) return true;
            // Default non-SVE user-mode AArch64 environment (matches
            // translator.cpp inline lowering and Architectura's Arm64Guest).
            if (call.name == "aarch64.simd.write_extent" && outputs.size() == 1 && !outputs[0].empty()) {
                outputs[0][0] = 128;
                return true;
            }
            if (call.name.starts_with("aarch64.") && call.name.ends_with(".effects") && outputs.empty()) return true;
            if ((call.name == "aarch64.scvtf.fixed" || call.name == "aarch64.ucvtf.fixed" ||
                 call.name == "aarch64.fcvtzs.fixed" || call.name == "aarch64.fcvtzu.fixed") &&
                call.arguments.size() == 2 && outputs.size() == 1 && !outputs[0].empty() &&
                call.argument_bits.size() == 2 && call.output_bits.size() == 1) {
                const std::uint64_t src = call.arguments[0].empty() ? 0 : call.arguments[0][0];
                const std::uint64_t fb_raw = call.arguments[1].empty() ? 0 : (call.arguments[1][0] & 63u);
                const std::uint64_t fbits = fb_raw == 0 ? 64 : fb_raw;
                const unsigned sbits = call.argument_bits[0];
                const unsigned obits = call.output_bits[0];
                if ((sbits == 32 || sbits == 64) && (obits == 32 || obits == 64)) {
                    if (call.name == "aarch64.scvtf.fixed" || call.name == "aarch64.ucvtf.fixed") {
                        const bool is_signed = call.name == "aarch64.scvtf.fixed";
                        if (obits == 32) {
                            float f = is_signed
                                          ? (sbits == 32 ? static_cast<float>(static_cast<std::int32_t>(src))
                                                         : static_cast<float>(static_cast<std::int64_t>(src)))
                                          : (sbits == 32 ? static_cast<float>(static_cast<std::uint32_t>(src))
                                                         : static_cast<float>(src));
                            const float scale = std::bit_cast<float>(static_cast<std::uint32_t>((127u - fbits) << 23));
                            outputs[0][0] = std::bit_cast<std::uint32_t>(f * scale);
                        } else {
                            double d = is_signed
                                           ? (sbits == 32 ? static_cast<double>(static_cast<std::int32_t>(src))
                                                          : static_cast<double>(static_cast<std::int64_t>(src)))
                                           : (sbits == 32 ? static_cast<double>(static_cast<std::uint32_t>(src))
                                                          : static_cast<double>(src));
                            const double scale =
                                std::bit_cast<double>(static_cast<std::uint64_t>((1023ull - fbits) << 52));
                            outputs[0][0] = std::bit_cast<std::uint64_t>(d * scale);
                        }
                        return true;
                    }
                    double d = sbits == 32 ? static_cast<double>(std::bit_cast<float>(static_cast<std::uint32_t>(src)))
                                           : std::bit_cast<double>(src);
                    const double scale = std::bit_cast<double>(static_cast<std::uint64_t>((1023ull + fbits) << 52));
                    d *= scale;
                    const bool is_signed = call.name == "aarch64.fcvtzs.fixed";
                    if (d != d) { // NaN -> 0
                        outputs[0][0] = 0;
                    } else if (is_signed) {
                        if (obits == 32) {
                            if (d >= 2147483648.0) outputs[0][0] = 0x7fffffffu;
                            else if (d <= -2147483648.0) outputs[0][0] = 0x80000000u;
                            else outputs[0][0] = static_cast<std::uint32_t>(static_cast<std::int32_t>(d));
                        } else {
                            if (d >= 9223372036854775808.0) outputs[0][0] = 0x7fffffffffffffffuLL;
                            else if (d <= -9223372036854775808.0) outputs[0][0] = 0x8000000000000000uLL;
                            else outputs[0][0] = static_cast<std::uint64_t>(static_cast<std::int64_t>(d));
                        }
                    } else {
                        if (d <= 0.0) {
                            outputs[0][0] = 0;
                        } else if (obits == 32) {
                            outputs[0][0] = d >= 4294967296.0 ? 0xffffffffu
                                                              : static_cast<std::uint32_t>(d);
                        } else {
                            outputs[0][0] = d >= 18446744073709551616.0 ? 0xffffffffffffffffuLL
                                                                       : static_cast<std::uint64_t>(d);
                        }
                    }
                    return true;
                }
            }
            if (!has_opaque_model(call.name)) return false;
            std::vector<std::uint64_t> args, results(outputs.size(), 0);
            for (const auto &a : call.arguments) args.push_back(a.empty() ? 0 : a[0]);
            if (!emulate_opaque(call.name, args, results)) return false;
            for (std::size_t i = 0; i < outputs.size(); ++i)
                if (!outputs[i].empty()) outputs[i][0] = results[i];
            return true;
        });
    }

    struct RunResult {
        std::uint64_t ret = 0;
        std::map<std::size_t, std::array<std::uint64_t, kBufElements>> out_buffers;
    };

    Result<RunResult> run(std::uint64_t entry, const GenFunc &fn, const std::vector<ExpectedSlot> &slots,
                          const InputVector &inputs) const {
        if (!lifter || !base) return make_error(ErrorCode::Internal, "reference machine unavailable");
        try {
            archsem::Machine m = base->clone();
            auto set_reg = [&](std::uint32_t reg_idx, std::uint64_t value) {
                if (!theirs[reg_idx]) return;
                std::vector<std::uint64_t> limbs((file.at(reg_idx).bits + 63) / 64, 0);
                limbs[0] = value;
                m.set(*theirs[reg_idx], limbs);
            };
            auto write_u64 = [&](std::uint64_t addr, std::uint64_t value) {
                std::uint8_t b[8];
                for (unsigned i = 0; i < 8; ++i) b[i] = static_cast<std::uint8_t>(value >> (8 * i));
                m.write(addr, b, 8);
            };

            const std::uint64_t sp = arch::abi_entry_sp(arch, kStackTop);
            set_reg(file.stack_pointer(), sp);
            for (const arch::EnvironmentValue &env : arch::user_mode_environment(arch))
                if (auto reg = file.find(env.reg)) set_reg(*reg, env.value);
            if (arch == Arch::X86_64) {
                write_u64(sp, kSentinelRet);
            } else if (auto lr = file.link_register()) {
                set_reg(*lr, kSentinelRet);
            }
            // Write pointer buffers into guest memory.
            for (const auto &[idx, buf] : inputs.buffers) {
                const std::uint64_t guest_addr = inputs.raw_args[idx];
                m.write(guest_addr, reinterpret_cast<const std::uint8_t *>(buf.data()), kBufBytes);
            }
            // Populate ABI registers and stack slots.
            for (const ExpectedSlot &slot : slots) {
                const std::uint64_t val = inputs.raw_args[slot.c_index];
                if (slot.is_stack)
                    write_u64(sp + static_cast<std::uint64_t>(slot.stack_offset), val);
                else
                    set_reg(slot.reg, val);
            }
            m.set_pc(entry);

            const archsem::ExecutionResult res = m.run(*lifter, kMachineMaxInsns, {kSentinelRet});
            if (res.exit != archsem::Exit::Breakpoint || m.pc() != kSentinelRet) {
                return make_error(ErrorCode::Incomplete,
                                  std::format("machine exited with status {} at pc=0x{:x} ({})",
                                              static_cast<unsigned>(res.exit), m.pc(), res.detail));
            }
            RunResult out;
            if (fn.ret) {
                const std::uint32_t ret_reg = is_float_type(*fn.ret) ? analysis::float_return_register(cc, file)
                                                                     : analysis::return_register(cc, file);
                if (theirs[ret_reg]) {
                    auto limbs = m.get(*theirs[ret_reg]);
                    out.ret = limbs.empty() ? 0 : limbs[0];
                }
                if (is_32bit_scalar(*fn.ret)) out.ret &= 0xffff'ffffull;
            }
            for (const auto &[idx, _] : inputs.buffers) {
                auto bytes = m.read(inputs.raw_args[idx], kBufBytes);
                if (bytes.size() == kBufBytes) std::memcpy(out.out_buffers[idx].data(), bytes.data(), kBufBytes);
            }
            return out;
        } catch (const archsem::Error &err) {
            return make_error(ErrorCode::Internal, std::format("archsem: {}", err.what()));
        }
    }
};

// ─── clean & stack-promoted JIT helpers ─────────────────────────────────────

void init_native_target() {
    static std::once_flag once;
    std::call_once(once, [] {
        llvm::InitializeNativeTarget();
        llvm::InitializeNativeTargetAsmPrinter();
        llvm::InitializeNativeTargetAsmParser();
    });
}

std::uint64_t find_export(const image::BinaryImage &img, std::string_view name) {
    for (const auto &exp : img.exports())
        if (exp.name == name) return exp.address;
    for (const auto &sym : img.symbols())
        if (sym.name == name) return sym.address;
    return 0;
}

llvm::Function *add_clean_trampoline(llvm::Module &module, llvm::Function *target, std::string_view name) {
    llvm::LLVMContext &ctx = module.getContext();
    llvm::Type *ptr = llvm::PointerType::getUnqual(ctx);
    llvm::Type *i64 = llvm::Type::getInt64Ty(ctx);
    auto *fn = llvm::Function::Create(llvm::FunctionType::get(i64, {ptr}, false),
                                      llvm::Function::ExternalLinkage, std::format("clean_call.{}", name), module);
    llvm::IRBuilder<> b(llvm::BasicBlock::Create(ctx, "entry", fn));
    std::vector<llvm::Value *> args;
    for (unsigned i = 0; i < target->arg_size(); ++i) {
        llvm::Type *ty = target->getArg(i)->getType();
        llvm::Value *raw = b.CreateLoad(i64, b.CreateConstGEP1_64(i64, fn->getArg(0), i));
        if (ty->isPointerTy())
            args.push_back(b.CreateIntToPtr(raw, ty));
        else if (ty->isFloatingPointTy())
            args.push_back(b.CreateBitCast(b.CreateTrunc(raw, b.getIntNTy(ty->getPrimitiveSizeInBits())), ty));
        else if (auto *vec = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
            llvm::Value *elem = b.CreateTruncOrBitCast(raw, vec->getElementType());
            args.push_back(b.CreateInsertElement(llvm::Constant::getNullValue(vec), elem, std::uint64_t{0}));
        } else
            args.push_back(b.CreateTrunc(raw, ty));
    }
    llvm::Value *res = b.CreateCall(target, args);
    llvm::Type *ret = target->getReturnType();
    if (ret->isVoidTy())
        b.CreateRet(b.getInt64(0));
    else if (ret->isPointerTy())
        b.CreateRet(b.CreatePtrToInt(res, i64));
    else if (ret->isFloatingPointTy())
        b.CreateRet(b.CreateZExt(b.CreateBitCast(res, b.getIntNTy(ret->getPrimitiveSizeInBits())), i64));
    else if (ret->isVectorTy())
        b.CreateRet(b.CreateZExtOrBitCast(b.CreateExtractElement(res, std::uint64_t{0}), i64));
    else
        b.CreateRet(b.CreateZExt(res, i64));
    return fn;
}

void accumulate_stats(analysis::StackPromotionStats &dst, const analysis::StackPromotionStats &src) {
    dst.functions += src.functions;
    dst.promoted += src.promoted;
    dst.accesses += src.accesses;
    dst.rejected_escape += src.rejected_escape;
    dst.rejected_unknown_call_sp += src.rejected_unknown_call_sp;
    dst.rejected_callee_unknown_reach += src.rejected_callee_unknown_reach;
    dst.rejected_callees_reach_entry += src.rejected_callees_reach_entry;
    dst.rejected_straddle += src.rejected_straddle;
    dst.rejected_no_window_accesses += src.rejected_no_window_accesses;
    dst.rejected_too_large += src.rejected_too_large;
}

void record_failure(AnalysisDiffReport &report, std::string msg) {
    if (report.failures.size() < kMaxRecordedFailures) report.failures.push_back(std::move(msg));
}

using CleanTrampoline = std::uint64_t (*)(const std::uint64_t *);
using StateEntry = void *(*)(void *, void *);

#if defined(_WIN32)
struct GuardedCall {
    CleanTrampoline clean_fn = nullptr;
    const std::uint64_t *clean_args = nullptr;
    StateEntry state_fn = nullptr;
    void *state_ptr = nullptr;
    void *mem_ptr = nullptr;
    std::uint64_t out = 0;
    std::uint32_t fault_code = 0;
    bool returned = false;
};

thread_local GuardedCall *t_guarded_call = nullptr;
constexpr DWORD kDbgSetThreadName = 0x406D1388;

long __stdcall guarded_worker_veh(EXCEPTION_POINTERS *info) {
    if (t_guarded_call == nullptr) return EXCEPTION_CONTINUE_SEARCH;
    DWORD code = info->ExceptionRecord->ExceptionCode;
    if (code == DBG_PRINTEXCEPTION_C || code == kDbgSetThreadName) return EXCEPTION_CONTINUE_SEARCH;
    t_guarded_call->fault_code = static_cast<std::uint32_t>(code);
    ExitThread(2);
}

unsigned long __stdcall guarded_worker_entry(void *param) {
    static const bool installed = AddVectoredExceptionHandler(1, &guarded_worker_veh) != nullptr;
    (void)installed;
    auto *call = static_cast<GuardedCall *>(param);
    t_guarded_call = call;
    if (call->clean_fn != nullptr)
        call->out = call->clean_fn(call->clean_args);
    else if (call->state_fn != nullptr)
        (void)call->state_fn(call->state_ptr, call->mem_ptr);
    call->returned = true;
    t_guarded_call = nullptr;
    return 0;
}

bool run_guarded_worker(GuardedCall &call, std::size_t stack_bytes, unsigned timeout_ms) {
    HANDLE thread = CreateThread(nullptr, stack_bytes, &guarded_worker_entry, &call, STACK_SIZE_PARAM_IS_A_RESERVATION,
                                 nullptr);
    if (thread == nullptr) {
        call.fault_code = 1;
        return false;
    }
    if (WaitForSingleObject(thread, timeout_ms) != WAIT_OBJECT_0) {
        TerminateThread(thread, 1);
        WaitForSingleObject(thread, INFINITE);
        CloseHandle(thread);
        call.fault_code = 0xDEAD0001u; // timeout
        return false;
    }
    CloseHandle(thread);
    return call.returned;
}

bool invoke_clean_guarded(CleanTrampoline fn, const std::uint64_t *args, std::uint64_t &out,
                          std::uint32_t &fault_code) {
    GuardedCall call;
    call.clean_fn = fn;
    call.clean_args = args;
    bool ok = run_guarded_worker(call, 64u << 20, 3000);
    out = call.out;
    fault_code = call.fault_code;
    return ok;
}

bool invoke_state_guarded(StateEntry fn, void *state, void *mem, std::uint32_t &fault_code) {
    GuardedCall call;
    call.state_fn = fn;
    call.state_ptr = state;
    call.mem_ptr = mem;
    bool ok = run_guarded_worker(call, 128u << 20, 5000);
    fault_code = call.fault_code;
    return ok;
}
#else
bool invoke_clean_guarded(CleanTrampoline fn, const std::uint64_t *args, std::uint64_t &out,
                          std::uint32_t &fault_code) {
    fault_code = 0;
    out = fn(args);
    return true;
}

bool invoke_state_guarded(StateEntry fn, void *state, void *mem, std::uint32_t &fault_code) {
    fault_code = 0;
    (void)fn(state, mem);
    return true;
}
#endif

} // namespace

Result<AnalysisDiffReport> run_analysis_difftest(const AnalysisDiffOptions &options) {
    init_native_target();

    const char *keep_env = std::getenv("TAROO_ANALYSIS_DIFF_KEEP");
    const bool keep_failures = options.keep_failures || (keep_env != nullptr && keep_env[0] != '\0');
    static std::atomic<std::uint64_t> run_seq{0};
    const std::uint64_t uid =
        (static_cast<std::uint64_t>(llvm::sys::Process::getProcessId()) << 16) ^ run_seq.fetch_add(1);
    std::filesystem::path work_root =
        (keep_env != nullptr && keep_env[0] != '\0')
            ? std::filesystem::path(keep_env)
            : (options.work_dir.empty()
                   ? std::filesystem::temp_directory_path() /
                         std::format("taroo-analysis-diff-{}-{}", options.seed, uid)
                   : std::filesystem::path(options.work_dir));
    std::error_code ec;
    std::filesystem::create_directories(work_root, ec);
    if (ec) return make_error(ErrorCode::Io, std::format("cannot create {}: {}", work_root.string(), ec.message()));

    AnalysisDiffReport report;

    for (std::size_t c = 0; c < options.cases; ++c) {
        const GenProgram gen = generate_program(options.seed, c);
        const std::filesystem::path src_path = work_root / std::format("case_{}.c", c);
        {
            std::ofstream ofs(src_path, std::ios::binary);
            if (!ofs) return make_error(ErrorCode::Io, "cannot write " + src_path.string());
            ofs << gen.source;
        }

        for (TargetAbi target : options.targets) {
            const Arch arch = target_arch(target);
            const analysis::CallingConv cc = target_cc(target);
            const arch::RegisterFile &file = arch::RegisterFile::get(arch);

            for (int opt : options.opt_levels) {
                const std::string tag = std::format("case{}_{}_O{}_{}", c, to_string(target), opt,
                                                    gen.frame_pointer ? "fp" : "nofp");
                const char *ext = target == TargetAbi::X64Win64 ? ".dll" : ".so";
                const std::filesystem::path bin_path = work_root / (tag + ext);
                const std::filesystem::path err_path = work_root / (tag + ".stderr");

                auto compiled = compile_c(options.clang_path, options.lld_dirs, target, opt, gen.frame_pointer,
                                          src_path, bin_path, err_path);
                if (!compiled) return std::unexpected(compiled.error());
                ++report.programs;

                auto img = image::load_file(bin_path);
                if (!img) {
                    record_failure(report, std::format("{}: load_file failed: {}", tag, img.error().message));
                    ++report.execution_failed;
                    continue;
                }
                auto program = discover::discover_program(*img);
                if (!program) {
                    record_failure(report, std::format("{}: discover_program failed: {}", tag, program.error().message));
                    ++report.execution_failed;
                    continue;
                }

                // 1. Lift with analysis markers & analyze.
                llvm::LLVMContext analysis_ctx;
                analysis::ProgramLiftOptions lift_opts;
                lift_opts.analysis_markers = true;
                auto lifted = analysis::lift_program(analysis_ctx, *program, lift_opts);
                if (!lifted) {
                    record_failure(report, std::format("{}: lift_program failed: {}", tag, lifted.error().message));
                    ++report.execution_failed;
                    continue;
                }
                analysis::ProgramFacts facts = analysis::analyze(*program, *lifted->module);

                // Check recovered signatures for every generated function.
                bool case_had_failure = false;
                for (const GenFunc &fn : gen.functions) {
                    ++report.functions;
                    const std::uint64_t entry = find_export(*img, fn.name);
                    if (entry == 0) {
                        ++report.signature_mismatches;
                        case_had_failure = true;
                        record_failure(report, std::format("{} {}: export missing from image", tag, fn.name));
                        continue;
                    }
                    auto it = facts.functions.find(entry);
                    if (it == facts.functions.end()) {
                        ++report.signature_mismatches;
                        case_had_failure = true;
                        record_failure(report, std::format("{} {}: function not discovered", tag, fn.name));
                        continue;
                    }
                    if (options.check_signatures) {
                        ++report.signature_checked;
                        if (std::string diff = verify_signature(fn, it->second, cc, file); !diff.empty()) {
                            ++report.signature_mismatches;
                            case_had_failure = true;
                            record_failure(report, std::format("{} {} ({}): {}", tag, fn.name, fn.role, diff));
                        }
                    }
                }

                // 2. Lift clean & JIT-compile it.
                std::unique_ptr<llvm::orc::LLJIT> clean_jit;
                std::map<std::string, std::string> clean_fn_names;
                if (options.check_clean_execution) {
                    auto clean_ctx = std::make_unique<llvm::LLVMContext>();
                    auto clean = analysis::lift_clean(*clean_ctx, *program, facts);
                    if (!clean) {
                        ++report.execution_failed;
                        case_had_failure = true;
                        record_failure(report, std::format("{}: lift_clean failed: {}", tag, clean.error().message));
                    } else {
                        std::string verify_err;
                        llvm::raw_string_ostream vs(verify_err);
                        if (llvm::verifyModule(*clean->module, &vs)) {
                            ++report.execution_failed;
                            case_had_failure = true;
                            record_failure(report, std::format("{}: clean IR verify failed: {}", tag, verify_err));
                        } else {
                            for (const GenFunc &fn : gen.functions) {
                                const std::uint64_t entry = find_export(*img, fn.name);
                                auto name_it = clean->names.find(entry);
                                if (name_it == clean->names.end()) continue;
                                llvm::Function *cfn = clean->module->getFunction(name_it->second);
                                if (cfn == nullptr || cfn->isDeclaration()) continue;
                                add_clean_trampoline(*clean->module, cfn, fn.name);
                                clean_fn_names[fn.name] = name_it->second;
                            }
                            auto jit_or = llvm::orc::LLJITBuilder().create();
                            if (!jit_or) {
                                return make_error(ErrorCode::Internal, llvm::toString(jit_or.takeError()));
                            }
                            clean_jit = std::move(*jit_or);
                            clean->module->setTargetTriple(clean_jit->getTargetTriple());
                            clean->module->setDataLayout(clean_jit->getDataLayout());
                            if (auto err = define_compiler_support(*clean_jit)) {
                                return make_error(ErrorCode::Internal, llvm::toString(std::move(err)));
                            }
                            if (auto err = clean_jit->addIRModule(
                                    llvm::orc::ThreadSafeModule(std::move(clean->module), std::move(clean_ctx)))) {
                                ++report.execution_failed;
                                case_had_failure = true;
                                record_failure(report, std::format("{}: clean JIT addIRModule failed: {}", tag,
                                                                   llvm::toString(std::move(err))));
                                clean_jit.reset();
                            }
                        }
                    }
                }

                // 3. Lift with stack promotion & measure rejection stats + JIT-compile state module.
                std::unique_ptr<llvm::orc::LLJIT> promo_jit;
                if (options.check_stack_promotion) {
                    auto promo_ctx = std::make_unique<llvm::LLVMContext>();
                    analysis::ProgramLiftOptions po;
                    po.optimize = true;
                    po.promote_stack = false;
                    auto promo_lifted = analysis::lift_program(*promo_ctx, *program, po);
                    if (promo_lifted) {
                        const analysis::StackPromotionStats st =
                            analysis::promote_stack(*promo_lifted->module, *program, cc);
                        accumulate_stats(report.stack_promotion, st);
                        if (st.promoted != 0) lift::optimize(*promo_lifted->module);

                        std::string verify_err;
                        llvm::raw_string_ostream vs(verify_err);
                        if (llvm::verifyModule(*promo_lifted->module, &vs)) {
                            ++report.stack_promo_failed;
                            case_had_failure = true;
                            record_failure(report, std::format("{}: promoted IR verify failed: {}", tag, verify_err));
                        } else {
                            auto jit_or = llvm::orc::LLJITBuilder().create();
                            if (!jit_or) return make_error(ErrorCode::Internal, llvm::toString(jit_or.takeError()));
                            promo_jit = std::move(*jit_or);
                            promo_lifted->module->setTargetTriple(promo_jit->getTargetTriple());
                            promo_lifted->module->setDataLayout(promo_jit->getDataLayout());
                            if (auto err = define_runtime(*promo_jit)) {
                                return make_error(ErrorCode::Internal, llvm::toString(std::move(err)));
                            }
                            if (auto err = promo_jit->addIRModule(llvm::orc::ThreadSafeModule(
                                    std::move(promo_lifted->module), std::move(promo_ctx)))) {
                                ++report.stack_promo_failed;
                                case_had_failure = true;
                                record_failure(report, std::format("{}: promo JIT failed: {}", tag,
                                                                   llvm::toString(std::move(err))));
                                promo_jit.reset();
                            }
                        }
                    }
                }

                // 4. Differential execution vs archsem::Machine on random inputs.
                if (clean_jit || promo_jit) {
                    MachineRunner machine(*img, cc);
                    std::mt19937_64 input_rng(options.seed ^ (c * 0x10001ull) ^
                                              (static_cast<std::uint64_t>(target) << 32) ^
                                              static_cast<std::uint64_t>(opt));
                    llvm::LLVMContext layout_ctx;
                    lift::StateLayout state_layout(layout_ctx, file);

                    for (const GenFunc &fn : gen.functions) {
                        const std::uint64_t entry = find_export(*img, fn.name);
                        auto fact_it = facts.functions.find(entry);
                        if (entry == 0 || fact_it == facts.functions.end() || !fact_it->second.signature) continue;
                        const analysis::Signature &sig = *fact_it->second.signature;
                        const auto slots = expected_slots(fn, cc, file);

                        using CleanFn = std::uint64_t (*)(const std::uint64_t *);
                        using StateFn = void *(*)(void *, void *);
                        CleanFn clean_sym = nullptr;
                        StateFn promo_sym = nullptr;

                        if (clean_jit && clean_fn_names.contains(fn.name)) {
                            if (auto sym = clean_jit->lookup(std::format("clean_call.{}", fn.name)))
                                clean_sym = sym->toPtr<CleanFn>();
                            else
                                llvm::consumeError(sym.takeError());
                        }
                        if (promo_jit) {
                            if (auto sym = promo_jit->lookup(lift::function_name(entry)))
                                promo_sym = sym->toPtr<StateFn>();
                            else
                                llvm::consumeError(sym.takeError());
                        }

                        for (std::size_t r = 0; r < options.runs_per_function; ++r) {
                            const InputVector inputs = random_inputs(fn, input_rng);
                            auto ref = machine.run(entry, fn, slots, inputs);
                            if (!ref) {
                                ++report.skipped["machine: " + ref.error().message];
                                continue;
                            }

                            // 4a. Clean native execution vs archsem::Machine.
                            if (clean_sym != nullptr && fact_it->second.abi_conforming) {
                                std::map<std::size_t, std::array<std::uint64_t, kBufElements>> host_bufs =
                                    inputs.buffers;
                                std::vector<std::uint64_t> call_args(std::max<std::size_t>(sig.params.size(), 1), 0);
                                bool mapped_ok = true;
                                for (std::size_t pi = 0; pi < sig.params.size(); ++pi) {
                                    const analysis::Param &p = sig.params[pi];
                                    const ExpectedSlot *matched = nullptr;
                                    for (const ExpectedSlot &es : slots) {
                                        if (p.stack_offset && es.is_stack && *p.stack_offset == es.stack_offset) {
                                            matched = &es;
                                            break;
                                        }
                                        if (!p.stack_offset && !es.is_stack && p.reg == es.reg) {
                                            matched = &es;
                                            break;
                                        }
                                    }
                                    if (matched == nullptr) {
                                        mapped_ok = false;
                                        break;
                                    }
                                    if (matched->pointer) {
                                        call_args[pi] =
                                            reinterpret_cast<std::uint64_t>(host_bufs[matched->c_index].data());
                                    } else {
                                        call_args[pi] = inputs.raw_args[matched->c_index];
                                    }
                                }
                                if (mapped_ok) {
                                    ++report.execution_compared;
                                    std::uint64_t got = 0;
                                    std::uint32_t fault_code = 0;
                                    if (!invoke_clean_guarded(clean_sym, call_args.data(), got, fault_code)) {
                                        ++report.execution_failed;
                                        case_had_failure = true;
                                        record_failure(report,
                                                       std::format("{} {} ({}) run {}: clean FAULTED (0x{:08x}) "
                                                                   "[proto: {}]",
                                                                   tag, fn.name, fn.role, r, fault_code,
                                                                   fact_it->second.prototype));
                                        continue;
                                    }
                                    if (fn.ret && is_32bit_scalar(*fn.ret)) got &= 0xffff'ffffull;
                                    bool ok = (!fn.ret || got == ref->ret);
                                    std::string buf_diff;
                                    for (const auto &[idx, expected_buf] : ref->out_buffers) {
                                        if (host_bufs[idx] != expected_buf) {
                                            ok = false;
                                            buf_diff = std::format(" buffer p{} mismatch", idx);
                                            break;
                                        }
                                    }
                                    if (ok) {
                                        ++report.execution_passed;
                                    } else {
                                        ++report.execution_failed;
                                        case_had_failure = true;
                                        record_failure(report,
                                                       std::format("{} {} ({}) run {}: clean=0x{:x} machine=0x{:x}{}"
                                                                   " [proto: {}]",
                                                                   tag, fn.name, fn.role, r, got, ref->ret, buf_diff,
                                                                   fact_it->second.prototype));
                                    }
                                }
                            }

                            // 4b. Stack-promoted state-passing execution vs archsem::Machine.
                            if (promo_sym != nullptr) {
                                ++report.stack_promo_compared;
                                lift::StateBuffer state(state_layout);
                                JitMemory mem;
                                mem.attach(*img);
                                const std::uint64_t sp = arch::abi_entry_sp(arch, kStackTop);
                                state.set64(file.stack_pointer(), sp);
                                for (const arch::EnvironmentValue &env : arch::user_mode_environment(arch))
                                    if (auto reg = file.find(env.reg)) state.set64(*reg, env.value);
                                auto write_mem64 = [&](std::uint64_t addr, std::uint64_t val) {
                                    for (unsigned i = 0; i < 8; ++i)
                                        mem.put(addr + i, static_cast<std::uint8_t>(val >> (8 * i)));
                                };
                                if (arch == Arch::X86_64) {
                                    write_mem64(sp, kSentinelRet);
                                } else if (auto lr = file.link_register()) {
                                    state.set64(*lr, kSentinelRet);
                                }
                                for (const auto &[idx, buf] : inputs.buffers) {
                                    const auto *bytes = reinterpret_cast<const std::uint8_t *>(buf.data());
                                    for (std::size_t k = 0; k < kBufBytes; ++k)
                                        mem.put(inputs.raw_args[idx] + k, bytes[k]);
                                }
                                for (const ExpectedSlot &slot : slots) {
                                    const std::uint64_t val = inputs.raw_args[slot.c_index];
                                    if (slot.is_stack)
                                        write_mem64(sp + static_cast<std::uint64_t>(slot.stack_offset), val);
                                    else
                                        state.set64(slot.reg, val);
                                }

                                std::uint32_t state_fault = 0;
                                bool ok = invoke_state_guarded(promo_sym, state.data(), &mem, state_fault) &&
                                          !mem.faulted && !mem.stopped && !mem.opaque && !mem.unresolved;
                                std::uint64_t got = 0;
                                if (ok && fn.ret) {
                                    const std::uint32_t ret_reg = is_float_type(*fn.ret)
                                                                      ? analysis::float_return_register(cc, file)
                                                                      : analysis::return_register(cc, file);
                                    got = state.get64(ret_reg);
                                    if (is_32bit_scalar(*fn.ret)) got &= 0xffff'ffffull;
                                    ok = (got == ref->ret);
                                }
                                if (ok) {
                                    for (const auto &[idx, expected_buf] : ref->out_buffers) {
                                        std::array<std::uint64_t, kBufElements> got_buf{};
                                        auto *dst = reinterpret_cast<std::uint8_t *>(got_buf.data());
                                        for (std::size_t k = 0; k < kBufBytes; ++k)
                                            dst[k] = mem.get(inputs.raw_args[idx] + k);
                                        if (got_buf != expected_buf) {
                                            ok = false;
                                            break;
                                        }
                                    }
                                }
                                if (ok) {
                                    ++report.stack_promo_passed;
                                } else {
                                    ++report.stack_promo_failed;
                                    case_had_failure = true;
                                    record_failure(report,
                                                   std::format("{} {} ({}) run {}: promoted=0x{:x} machine=0x{:x}"
                                                               " (seh=0x{:x} fault={} stop={} reason={})",
                                                               tag, fn.name, fn.role, r, got, ref->ret, state_fault,
                                                               mem.faulted, mem.stopped, mem.reason));
                                }
                            }
                        }
                    }
                }

                if (!keep_failures || !case_had_failure) {
                    std::filesystem::remove(bin_path, ec);
                    std::filesystem::remove(err_path, ec);
                }
            }
        }
        if (!keep_failures) std::filesystem::remove(src_path, ec);
    }

    if (!keep_failures && options.work_dir.empty()) std::filesystem::remove_all(work_root, ec);
    return report;
}

std::string format_report(const AnalysisDiffReport &report) {
    std::ostringstream out;
    out << std::format("programs: {}  functions: {}\n", report.programs, report.functions);
    out << std::format("signatures: {} checked, {} mismatches\n", report.signature_checked,
                       report.signature_mismatches);
    out << std::format("clean vs machine: {} compared, {} passed, {} failed\n", report.execution_compared,
                       report.execution_passed, report.execution_failed);
    out << std::format("promoted vs machine: {} compared, {} passed, {} failed\n", report.stack_promo_compared,
                       report.stack_promo_passed, report.stack_promo_failed);
    const auto &sp = report.stack_promotion;
    out << std::format(
        "stack promotion: {}/{} promoted ({} accesses); rejected: escape={}, unknown_call_sp={}, "
        "callee_unknown_reach={}, callees_reach_entry={}, straddle={}, no_window_accesses={}, too_large={}\n",
        sp.promoted, sp.functions, sp.accesses, sp.rejected_escape, sp.rejected_unknown_call_sp,
        sp.rejected_callee_unknown_reach, sp.rejected_callees_reach_entry, sp.rejected_straddle,
        sp.rejected_no_window_accesses, sp.rejected_too_large);
    if (!report.skipped.empty()) {
        out << "skipped:\n";
        for (const auto &[why, count] : report.skipped) out << std::format("  {:6}  {}\n", count, why);
    }
    if (!report.failures.empty()) {
        out << "failures:\n";
        for (const auto &f : report.failures) out << "  " << f << "\n";
    }
    return out.str();
}

} // namespace taroo::testing
