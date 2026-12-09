// End-to-end C++ tests of devirt runtime modeling features:
//   - Win64 external library call contracts (memset, memcpy, memmove, memcmp,
//     strlen, GetSystemInfo, TlsSetValue, TlsGetValue)
//   - GS-relative thread environment (TEB fields and TLS slots)
//   - Exact IEEE-754 scalar floating-point semantics compared against archsem::Machine
//   - Architectural #DE fault exits (divide-by-zero vs. signed-overflow distinction)

#include "taroo/arch/abi.hpp"
#include "taroo/devirt/block_semantics.hpp"
#include "taroo/devirt/explore.hpp"
#include "taroo/devirt/guest_cfg.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/devirt/summary.hpp"
#include "taroo/image/loader.hpp"
#include "taroo/lift/state.hpp"
#include "taroo/sem/choice.hpp"
#include "taroo/sem/lifter.hpp"
#include "taroo/sem/registers.hpp"

#include <archsem.hpp>
#include <llvm/IR/LLVMContext.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <format>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <vector>

using namespace taroo;

namespace {

constexpr std::uint64_t kEntryRsp = 0x7ffe0008ull;
constexpr std::uint64_t kReturnAddress = 0xfeed00000000ull;

constexpr std::uint64_t kThreadTeb = 0x7ff000000000ull;
constexpr std::uint64_t kThreadTlsArray = 0x7ff000100000ull;
constexpr std::uint64_t kThreadTlsBlock = 0x7ff000200000ull;
constexpr std::uint64_t kThreadRegionBytes = 0x100000ull;
constexpr std::uint64_t kThreadTlsSlots = 64;
constexpr std::uint64_t kTebStackLimit = 0x10;
constexpr std::uint64_t kTebSelf = 0x30;
constexpr std::uint64_t kTebTlsPointer = 0x58;

std::filesystem::path fixture_path(std::string_view name) {
    return std::filesystem::path(TAROO_FIXTURE_DIR) / name;
}

std::uint64_t find_export(const image::BinaryImage &image, std::string_view name) {
    for (const auto &sym : image.exports()) {
        if (sym.name == name) return sym.address;
    }
    return 0;
}

void seed_thread_environment(const lift::StateLayout &layout, devirt::GuestRecoveryOptions &recovery,
                             devirt::ByteStore &entry_memory) {
    const auto gs = layout.registers().find("gs_base");
    ASSERT_TRUE(gs.has_value());
    recovery.eval.registers.emplace(*gs, kThreadTeb);
    entry_memory.write(kThreadTeb + kTebSelf, 8, kThreadTeb);
    entry_memory.write(kThreadTeb + kTebStackLimit, 8, (kEntryRsp - 0x100000ull) & ~0xfffull);
    entry_memory.write(kThreadTeb + kTebTlsPointer, 8, kThreadTlsArray);
    for (std::uint64_t slot = 0; slot < kThreadTlsSlots; ++slot)
        entry_memory.write(kThreadTlsArray + 8 * slot, 8, kThreadTlsBlock);
}

// ─── Minimal concrete interpreter over recovered BlockSemantics ──────────────

struct RunResult {
    std::uint64_t rax = 0;
    std::optional<std::string> fault;
    std::optional<bool> fault_divisor_zero;
    std::map<std::uint64_t, std::uint8_t> memory;
};

struct BlockProgram {
    const image::BinaryImage *image = nullptr;
    std::size_t entry_block = 0;
    std::uint64_t state_base = 0;
    std::uint64_t rax_addr = 0;
    std::uint64_t rcx_addr = 0;
    std::map<std::size_t, std::vector<devirt::BlockSemantics>> blocks;
    std::vector<std::string> call_functions;

    static std::uint8_t read_byte(const std::map<std::uint64_t, std::uint8_t> &mem,
                                  const image::BinaryImage *img, std::uint64_t addr) {
        if (auto it = mem.find(addr); it != mem.end()) return it->second;
        if (img) {
            std::uint8_t byte = 0;
            if (img->read(addr, std::span<std::uint8_t>(&byte, 1))) return byte;
        }
        return 0;
    }

    static llvm::APInt read_apint(const std::map<std::uint64_t, std::uint8_t> &mem,
                                  std::uint64_t addr, unsigned bits) {
        const unsigned nbytes = (bits + 7) / 8;
        llvm::APInt result(bits, 0);
        for (unsigned i = 0; i < nbytes; ++i) {
            std::uint8_t b = 0;
            if (auto it = mem.find(addr + i); it != mem.end()) b = it->second;
            llvm::APInt byte_val(bits, b);
            result |= byte_val.shl(8 * i);
        }
        return result;
    }

    static void write_apint(std::map<std::uint64_t, std::uint8_t> &mem,
                            std::uint64_t addr, unsigned bytes, const llvm::APInt &val) {
        for (unsigned i = 0; i < bytes; ++i) {
            mem[addr + i] = static_cast<std::uint8_t>(val.extractBitsAsZExtValue(8, 8 * i));
        }
    }

    static void write_u64(std::map<std::uint64_t, std::uint8_t> &mem, std::uint64_t addr, std::uint64_t val) {
        for (unsigned i = 0; i < 8; ++i) mem[addr + i] = static_cast<std::uint8_t>(val >> (8 * i));
    }

    static std::uint64_t read_u64(const std::map<std::uint64_t, std::uint8_t> &mem, std::uint64_t addr) {
        std::uint64_t v = 0;
        for (unsigned i = 0; i < 8; ++i) {
            auto it = mem.find(addr + i);
            if (it != mem.end()) v |= static_cast<std::uint64_t>(it->second) << (8 * i);
        }
        return v;
    }

    static std::optional<llvm::APInt> eval_expr(const devirt::SemanticExpression &expr,
                                                const std::map<std::uint64_t, std::uint8_t> &mem,
                                                const std::map<std::string, llvm::APInt> &calls) {
        std::map<std::uint64_t, llvm::APInt> env;
        for (const auto &in : expr.inputs()) {
            if (in.opaque) return std::nullopt;
            if (in.call) {
                auto it = calls.find(*in.call);
                if (it == calls.end()) return std::nullopt;
                env.emplace(in.id, it->second.zextOrTrunc(in.width));
            } else if (in.address) {
                env.emplace(in.id, read_apint(mem, *in.address, in.width));
            } else {
                return std::nullopt;
            }
        }
        auto val = expr.evaluate(env);
        if (!val) return std::nullopt;
        return *val;
    }

    struct CallEnv {
        std::array<std::uint64_t, 8> tls_slots{};
    };

    bool replay_calls(const devirt::BlockOutcome &outcome,
                      const std::map<std::uint64_t, std::uint8_t> &entry_mem,
                      std::map<std::string, llvm::APInt> &call_values,
                      CallEnv &call_env) const {
        std::map<std::uint64_t, std::uint8_t> cur = entry_mem;
        for (const auto &ev : outcome.memory_accesses) {
            if (!ev.call) {
                if (ev.write) {
                    auto v = eval_expr(ev.value, entry_mem, call_values);
                    if (!v) return false;
                    write_apint(cur, ev.address, ev.bytes, *v);
                }
                continue;
            }
            if (ev.call->environment) continue;
            std::map<std::string, std::uint64_t> args;
            for (const auto &[reg, expr] : ev.call->arguments) {
                auto v = eval_expr(expr, entry_mem, call_values);
                if (!v) return false;
                args[reg] = v->getZExtValue();
            }
            const std::uint64_t a = args["rcx"], b = args["rdx"], n = args["r8"];
            std::string_view fn = ev.call->function;
            if (auto bang = fn.rfind('!'); bang != std::string_view::npos) fn.remove_prefix(bang + 1);

            std::uint64_t ret = 0;
            bool opaque_out = false;
            if (fn == "memset") {
                for (std::uint64_t i = 0; i < n; ++i) cur[a + i] = static_cast<std::uint8_t>(b & 0xff);
                ret = a;
            } else if (fn == "memcpy" || fn == "memmove") {
                std::vector<std::uint8_t> tmp(static_cast<std::size_t>(n));
                for (std::uint64_t i = 0; i < n; ++i) tmp[i] = read_byte(cur, image, b + i);
                for (std::uint64_t i = 0; i < n; ++i) cur[a + i] = tmp[i];
                ret = a;
            } else if (fn == "memcmp") {
                std::int64_t diff = 0;
                for (std::uint64_t i = 0; i < n; ++i) {
                    const std::uint8_t ca = read_byte(cur, image, a + i);
                    const std::uint8_t cb = read_byte(cur, image, b + i);
                    if (ca != cb) {
                        diff = ca < cb ? -1 : 1;
                        break;
                    }
                }
                ret = static_cast<std::uint64_t>(diff);
            } else if (fn == "strlen") {
                std::uint64_t len = 0;
                while (read_byte(cur, image, a + len) != 0) ++len;
                ret = len;
            } else if (fn == "GetSystemInfo") {
                opaque_out = true;
                ret = 0;
            } else if (fn == "TlsSetValue") {
                opaque_out = true;
                call_env.tls_slots[a & 7u] = b;
                ret = 1;
            } else if (fn == "TlsGetValue") {
                opaque_out = true;
                ret = call_env.tls_slots[a & 7u];
            } else {
                return false;
            }

            std::string prefix;
            for (const auto &in : ev.call->result.inputs()) {
                if (in.call) {
                    call_values.insert_or_assign(*in.call, llvm::APInt(in.width, ret));
                    if (prefix.empty()) {
                        if (auto dot = in.call->rfind('.'); dot != std::string::npos)
                            prefix = in.call->substr(0, dot);
                    }
                }
            }
            if (opaque_out && !prefix.empty()) {
                for (std::size_t k = 0; k < ev.call->writes.size(); ++k) {
                    const auto [at, sz] = ev.call->writes[k];
                    llvm::APInt out_val(static_cast<unsigned>(sz * 8), 0);
                    for (std::uint64_t i = 0; i < sz; ++i) cur[at + i] = 0;
                    if (fn == "GetSystemInfo" && sz >= 8) {
                        // Store dwPageSize = 4096 at offset +4.
                        constexpr std::uint32_t kPageSize = 4096;
                        for (unsigned i = 0; i < 4; ++i) {
                            const std::uint8_t byte = static_cast<std::uint8_t>(kPageSize >> (8 * i));
                            cur[at + 4 + i] = byte;
                            out_val |= llvm::APInt(out_val.getBitWidth(), byte).shl(8 * (4 + i));
                        }
                    }
                    call_values.insert_or_assign(std::format("{}.out{}", prefix, k), out_val);
                }
            }
            for (const auto &[_, clob] : ev.call->clobbered) {
                for (const auto &in : clob.inputs()) {
                    if (in.call) call_values.insert_or_assign(*in.call, llvm::APInt(in.width, 0));
                }
            }
        }
        return true;
    }

    Result<RunResult> run(std::uint64_t seed,
                          const std::map<std::uint64_t, std::uint8_t> &initial_memory = {}) const {
        auto entry_it = blocks.find(entry_block);
        if (entry_it == blocks.end() || entry_it->second.size() != 1)
            return make_error(ErrorCode::Internal, "ambiguous or missing entry block");

        std::map<std::uint64_t, std::uint8_t> mem = initial_memory;
        for (const auto &[addr, byte] : entry_it->second[0].entry_constants) mem[addr] = byte;
        write_u64(mem, rcx_addr, seed);

        CallEnv call_env;
        std::size_t block = entry_block;
        for (unsigned step = 0; step < 4096; ++step) {
            auto bit = blocks.find(block);
            if (bit == blocks.end()) return make_error(ErrorCode::Internal, "missing CFG block");

            struct Match {
                std::optional<std::size_t> target;
                devirt::EvalStop stop;
                std::map<std::uint64_t, std::uint8_t> updates;
                std::string fault;
                std::optional<bool> fault_divisor_zero;
            };
            std::vector<Match> matches;

            for (const auto &variant : bit->second) {
                bool consts_ok = true;
                for (const auto &[addr, expected] : variant.entry_constants) {
                    const std::uint8_t actual = mem.contains(addr) ? mem.at(addr) : 0;
                    if (actual != expected) {
                        consts_ok = false;
                        break;
                    }
                }
                if (!consts_ok) continue;

                for (const auto &outcome : variant.outcomes) {
                    std::map<std::string, llvm::APInt> call_values;
                    CallEnv trial_env = call_env;
                    const bool has_calls = std::ranges::any_of(outcome.memory_accesses, [](const auto &a) {
                        return a.call && !a.call->environment;
                    });
                    if (has_calls && !replay_calls(outcome, mem, call_values, trial_env)) continue;

                    bool guards_ok = true;
                    for (const auto &g : outcome.guards) {
                        auto v = eval_expr(g, mem, call_values);
                        if (!v || v->isZero()) {
                            guards_ok = false;
                            break;
                        }
                    }
                    if (!guards_ok) continue;

                    std::map<std::uint64_t, std::uint8_t> updates;
                    bool effects_ok = true;
                    for (const auto &eff : outcome.effects) {
                        auto v = eval_expr(eff.value, mem, call_values);
                        if (!v) {
                            effects_ok = false;
                            break;
                        }
                        write_apint(updates, eff.address, eff.bytes, *v);
                    }
                    if (!effects_ok) continue;

                    std::optional<bool> div_zero;
                    if (outcome.stop == devirt::EvalStop::Fault && outcome.fault_divisor_zero) {
                        auto v = eval_expr(outcome.fault_divisor_zero, mem, call_values);
                        if (!v) continue;
                        div_zero = !v->isZero();
                    }

                    matches.push_back({outcome.target_block, outcome.stop, std::move(updates), outcome.fault, div_zero});
                    if (matches.size() == 1) call_env = trial_env;
                }
            }

            if (matches.empty())
                return make_error(ErrorCode::Incomplete, std::format("no matching outcome at block {}", block));
            for (std::size_t i = 1; i < matches.size(); ++i) {
                if (matches[i].stop != matches[0].stop || matches[i].target != matches[0].target ||
                    matches[i].updates != matches[0].updates || matches[i].fault != matches[0].fault)
                    return make_error(ErrorCode::Internal, std::format("ambiguous outcomes at block {}", block));
            }

            for (const auto &[addr, byte] : matches[0].updates) mem[addr] = byte;
            if (matches[0].stop == devirt::EvalStop::Fault)
                return RunResult{0, matches[0].fault, matches[0].fault_divisor_zero, std::move(mem)};
            if (matches[0].stop == devirt::EvalStop::Returned)
                return RunResult{read_u64(mem, rax_addr), std::nullopt, std::nullopt, std::move(mem)};
            if (!matches[0].target)
                return make_error(ErrorCode::Internal, "dispatch outcome without target_block");
            block = *matches[0].target;
        }
        return make_error(ErrorCode::Incomplete, "block execution budget exhausted");
    }
};

Result<BlockProgram> recover_program(const image::BinaryImage &image, std::string_view export_name,
                                     const devirt::GuestRecoveryOptions &base_opts,
                                     bool with_thread_env = false,
                                     bool capture_memory_effects = false) {
    auto lifter = sem::Lifter::create(image.arch());
    if (!lifter) return std::unexpected(lifter.error());
    const std::uint64_t entry = find_export(image, export_name);
    if (!entry) return make_error(ErrorCode::InvalidArgument, std::format("missing export {}", export_name));

    llvm::LLVMContext ctx;
    const auto &rf = arch::RegisterFile::get(image.arch());
    lift::StateLayout layout(ctx, rf);

    devirt::GuestRecoveryOptions opts = base_opts;
    opts.retain_block_entries = true;
    opts.eval.registers = devirt::with_user_environment(layout, devirt::concrete_registers(layout, {{"rsp", kEntryRsp}}));
    opts.eval.return_address = kReturnAddress;

    devirt::ByteStore entry_mem(&image);
    if (with_thread_env) seed_thread_environment(layout, opts, entry_mem);

    devirt::NativeHandlerCache cache(*lifter, image, opts.region, opts.max_cached_handlers);
    auto cfg = devirt::recover_guest_cfg(
        [&](auto at, auto &state, const auto &eval) { return cache.evaluate(at, state, eval); },
        image, entry, std::move(entry_mem), opts);
    if (!cfg) return std::unexpected(cfg.error());
    if (!cfg->exploration_complete) {
        std::string reason = cfg->unresolved.empty() ? "incomplete CFG" : cfg->unresolved.front();
        return make_error(ErrorCode::Incomplete, reason);
    }

    std::map<std::size_t, std::size_t> owner;
    for (std::size_t b = 0; b < cfg->blocks.size(); ++b)
        for (auto insn : cfg->blocks[b].instructions) owner[insn] = b;

    devirt::BlockSemanticOptions sem_opts;
    sem_opts.finite_word_values = opts.finite_word_values;
    sem_opts.eval.model_external_calls = opts.eval.model_external_calls;
    sem_opts.eval.return_address = kReturnAddress;
    sem_opts.fault_exits = opts.fault_exits;
    sem_opts.capture_memory_effects = capture_memory_effects;
    sem_opts.eval.max_read_addresses = opts.eval.max_read_addresses;
    sem_opts.max_paths = opts.max_handler_paths;
    sem_opts.max_evaluations = opts.max_evaluations;

    BlockProgram prog;
    prog.image = &image;
    prog.entry_block = cfg->entry_block;
    prog.state_base = opts.eval.state_base;
    prog.rax_addr = opts.eval.state_base + layout.offset_of(*rf.find("rax"));
    prog.rcx_addr = opts.eval.state_base + layout.offset_of(*rf.find("rcx"));

    for (auto &entry_state : cfg->block_entries) {
        const auto &block = cfg->blocks[entry_state.block];
        std::vector<std::uint64_t> handlers;
        for (auto id : block.instructions) handlers.push_back(cfg->instructions[id].handler);
        auto recovered = devirt::recover_block_semantics(
            [&](auto at, auto &state, const auto &eval) { return cache.evaluate(at, state, eval); },
            image, handlers, std::move(entry_state.memory), sem_opts);
        if (!recovered) return std::unexpected(recovered.error());
        for (auto &outcome : recovered->outcomes) {
            if (outcome.stop == devirt::EvalStop::Dispatch) {
                for (const auto &edge : cfg->instructions[block.instructions.back()].edges) {
                    const auto &target = cfg->instructions[edge.target];
                    if (target.handler == outcome.next && target.location == outcome.dispatch)
                        outcome.target_block = owner[edge.target];
                }
                if (!outcome.target_block)
                    return make_error(ErrorCode::Incomplete, "dispatch outcome has no matching CFG edge");
            }
            if (!outcome.exact) return make_error(ErrorCode::Incomplete, "non-exact block outcome");
            if (capture_memory_effects && outcome.stop != devirt::EvalStop::Fault && !outcome.memory_trace_complete)
                return make_error(ErrorCode::Incomplete, "incomplete memory trace");
            for (const auto &ev : outcome.memory_accesses) {
                if (ev.call && !ev.call->environment) prog.call_functions.push_back(ev.call->function);
            }
        }
        if (!recovered->complete) return make_error(ErrorCode::Incomplete, "incomplete block semantics");
        prog.blocks[entry_state.block].push_back(std::move(*recovered));
    }
    return prog;
}

// Reference execution of a single-argument Win64 function on archsem::Machine.
class X64ReferenceMachine {
public:
    explicit X64ReferenceMachine(const image::BinaryImage &image)
        : file_(arch::RegisterFile::get(Arch::X86_64)),
          lifter_(sem::to_archsem(Arch::X86_64), sem::archsem_lifter_options(Arch::X86_64)) {
        archsem::MachineOptions mopts;
        mopts.zero_registers = true;
        mopts.zero_memory = true;
        base_.emplace(sem::to_archsem(Arch::X86_64), mopts);
        archsem::RegisterFile rf(sem::to_archsem(Arch::X86_64));
        theirs_.assign(file_.registers().size(), std::nullopt);
        for (archsem::RegisterInfo info : rf.parents()) {
            if (info.is_zero_register()) continue;
            if (auto idx = file_.index_of(sem::key_of(info.reg()))) theirs_[*idx] = info.reg();
        }
        for (const image::Segment &seg : image.segments())
            if (!seg.data.empty()) base_->write(seg.address, seg.data.data(), seg.data.size());
        auto host_fp = archsem::host_floating_point();
        base_->set_floating_point([host_fp = std::move(host_fp)](const archsem_fp_request &req)
                                      -> std::optional<archsem::FpResult> {
            if (auto r = host_fp(req)) {
                if (!r->status) r->status = 0;
                return r;
            }
            // x86-64 CVTTSS2SI / CVTTSD2SI out-of-range or NaN yields integer indefinite.
            if (req.kind == ARCHSEM_FP_TO_INTEGER && req.is_signed &&
                (req.result_bits == 32 || req.result_bits == 64)) {
                archsem::FpResult r;
                r.value[0] = req.result_bits == 32 ? 0x80000000ull : 0x8000000000000000ull;
                r.status = ARCHSEM_FP_STATUS_INVALID;
                return r;
            }
            return std::nullopt;
        });
        base_->set_choice([](const archsem_choice_request &req) {
            return std::optional(sem::canonical_choice(req));
        });
    }

    Result<std::uint64_t> run(std::uint64_t entry, std::uint64_t arg_rcx) const {
        archsem::Machine m = base_->clone();
        auto set_reg = [&](std::string_view name, std::uint64_t val) {
            auto idx = file_.find(name);
            if (!idx || !theirs_[*idx]) return;
            std::vector<std::uint64_t> limbs((file_.at(*idx).bits + 63) / 64, 0);
            limbs[0] = val;
            m.set(*theirs_[*idx], limbs);
        };
        set_reg("rsp", kEntryRsp);
        set_reg("rcx", arg_rcx);
        for (const arch::EnvironmentValue &env : arch::user_mode_environment(Arch::X86_64))
            set_reg(env.reg, env.value);
        std::uint8_t ret_bytes[8];
        for (unsigned i = 0; i < 8; ++i) ret_bytes[i] = static_cast<std::uint8_t>(kReturnAddress >> (8 * i));
        m.write(kEntryRsp, ret_bytes, 8);
        m.set_pc(entry);

        const archsem::ExecutionResult res = m.run(lifter_, 10000, {kReturnAddress});
        if (res.exit != archsem::Exit::Breakpoint || m.pc() != kReturnAddress)
            return make_error(ErrorCode::Incomplete, std::format("machine exit {}: {}",
                                                                 static_cast<unsigned>(res.exit), res.detail));
        auto rax_idx = file_.find("rax");
        auto limbs = m.get(*theirs_[*rax_idx]);
        return limbs.empty() ? 0 : limbs[0];
    }

private:
    const arch::RegisterFile &file_;
    archsem::Lifter lifter_;
    std::optional<archsem::Machine> base_;
    std::vector<std::optional<archsem::Register>> theirs_;
};

std::uint64_t expected_overlap(std::uint64_t a) {
    std::array<std::uint8_t, 16> buf{};
    for (unsigned i = 0; i < 16; ++i)
        buf[i] = static_cast<std::uint8_t>((a >> ((i & 7u) * 8u)) + i);
    std::array<std::uint8_t, 12> src{};
    std::copy_n(buf.begin(), 12, src.begin());
    std::copy(src.begin(), src.end(), buf.begin() + 2);
    std::uint64_t r = 0;
    for (std::uint8_t b : buf) r = r * 31 + b;
    return r;
}

} // namespace

TEST(DevirtRuntimeFeatures, ExternalCallsModelAndReplay) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto img = image::load_file(fixture_path("extcalls-x64.dll"));
    ASSERT_TRUE(img) << img.error().message;

    struct Case {
        const char *name;
        std::vector<std::string_view> expected_calls;
        std::uint64_t (*expected)(std::uint64_t);
    };
    const Case cases[] = {
        {"extcalls_fill", {"memset"}, [](std::uint64_t a) -> std::uint64_t { return 8 * (a & 0xffull) + a; }},
        {"extcalls_copy", {"memcpy", "memcmp"}, [](std::uint64_t a) -> std::uint64_t { return 2 * a; }},
        {"extcalls_overlap", {"memmove"}, &expected_overlap},
        {"extcalls_length", {"strlen"}, [](std::uint64_t a) -> std::uint64_t { return 8 * a; }},
        {"extcalls_opaque", {"GetSystemInfo", "TlsSetValue", "TlsGetValue"}, [](std::uint64_t a) -> std::uint64_t { return a + 4096; }},
    };

    std::mt19937_64 rng(11);
    std::vector<std::uint64_t> seeds = {0, 1, 0xff, 0x100, ~0ull, 0x0123456789abcdefull};
    for (int i = 0; i < 40; ++i) seeds.push_back(rng());

    for (const auto &c : cases) {
        SCOPED_TRACE(c.name);
        // Without model_external_calls, recovery must stop at the import.
        devirt::GuestRecoveryOptions disabled;
        auto without_flag = recover_program(*img, c.name, disabled, false, true);
        ASSERT_FALSE(without_flag);
        EXPECT_NE(without_flag.error().message.find("import "), std::string::npos) << without_flag.error().message;

        // With model_external_calls, recovery completes with exact call traces.
        devirt::GuestRecoveryOptions enabled;
        enabled.eval.model_external_calls = true;
        auto prog = recover_program(*img, c.name, enabled, false, true);
        ASSERT_TRUE(prog) << prog.error().message;
        for (std::string_view expected_fn : c.expected_calls) {
            const bool found = std::ranges::any_of(prog->call_functions, [&](const std::string &fn) {
                return fn.ends_with(std::format("!{}", expected_fn)) || fn == expected_fn;
            });
            EXPECT_TRUE(found) << "missing call event for " << expected_fn;
        }
        for (std::uint64_t seed : seeds) {
            auto res = prog->run(seed);
            ASSERT_TRUE(res) << res.error().message;
            EXPECT_EQ(res->rax, c.expected(seed)) << std::format("seed={:#x}", seed);
        }
    }
}

TEST(DevirtRuntimeFeatures, ThreadEnvironmentTebAndTls) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto img = image::load_file(fixture_path("thread_env-x64.dll"));
    ASSERT_TRUE(img) << img.error().message;

    std::mt19937_64 rng(5);
    std::vector<std::uint64_t> seeds = {0, 1, ~0ull, 0x0123456789abcdefull};
    for (int i = 0; i < 16; ++i) seeds.push_back(rng());

    for (const char *name : {"thread_stack", "thread_counter"}) {
        SCOPED_TRACE(name);
        devirt::GuestRecoveryOptions opts;
        auto without_env = recover_program(*img, name, opts, false, true);
        ASSERT_FALSE(without_env);
        EXPECT_NE(without_env.error().message.find("a guest address the path does not determine"), std::string::npos)
            << without_env.error().message;

        auto prog = recover_program(*img, name, opts, true, true);
        ASSERT_TRUE(prog) << prog.error().message;

        if (std::string_view(name) == "thread_stack") {
            for (std::uint64_t stack_base : {0x00000080'12340000ull, 0x00007fff'abcd0000ull}) {
                std::map<std::uint64_t, std::uint8_t> init;
                BlockProgram::write_u64(init, kThreadTeb + 0x08, stack_base);
                for (std::uint64_t seed : seeds) {
                    auto res = prog->run(seed, init);
                    ASSERT_TRUE(res) << res.error().message;
                    EXPECT_EQ(res->rax, (seed ^ stack_base) + (kThreadTeb & 0xfffull));
                }
            }
        } else {
            // Find the TLS slot address read from [kThreadTlsBlock, kThreadTlsBlock + kThreadRegionBytes).
            std::set<std::uint64_t> tls_addrs;
            for (const auto &[_, variants] : prog->blocks) {
                for (const auto &v : variants) {
                    for (const auto &out : v.outcomes) {
                        auto scan = [&](const devirt::SemanticExpression &e) {
                            for (const auto &in : e.inputs()) {
                                if (in.address && *in.address >= kThreadTlsBlock &&
                                    *in.address < kThreadTlsBlock + kThreadRegionBytes)
                                    tls_addrs.insert(*in.address);
                            }
                        };
                        for (const auto &g : out.guards) scan(g);
                        for (const auto &eff : out.effects) scan(eff.value);
                    }
                }
            }
            ASSERT_FALSE(tls_addrs.empty());
            const std::uint64_t tls_var = *tls_addrs.begin();
            for (std::uint64_t seed : seeds) {
                for (std::uint64_t current : {0ull, 5ull, 0xfedcba9876543210ull}) {
                    std::map<std::uint64_t, std::uint8_t> init;
                    BlockProgram::write_u64(init, tls_var, current);
                    auto res = prog->run(seed, init);
                    ASSERT_TRUE(res) << res.error().message;
                    EXPECT_EQ(res->rax, current + seed);
                    EXPECT_EQ(BlockProgram::read_u64(res->memory, tls_var), current * 3 + seed);
                }
            }
        }
    }
}

TEST(DevirtRuntimeFeatures, FloatingPointExactSemanticsMatchMachine) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto img = image::load_file(fixture_path("devirt_fp-x64.dll"));
    ASSERT_TRUE(img) << img.error().message;

    X64ReferenceMachine ref(*img);
    std::mt19937_64 rng(17);
    std::vector<std::uint64_t> seeds = {
        0ull, 1ull, ~0ull, 1ull << 63, 0x7ff0000000000000ull, 0x3ff0000000000000ull, 0xfff8000000000000ull,
    };
    for (int i = 0; i < 80; ++i) seeds.push_back(rng());

    for (const char *name : {"fp_arith", "fp_compare", "fp_convert"}) {
        SCOPED_TRACE(name);
        const std::uint64_t entry = find_export(*img, name);
        ASSERT_NE(entry, 0u);
        devirt::GuestRecoveryOptions opts;
        auto prog = recover_program(*img, name, opts, false, true);
        ASSERT_TRUE(prog) << prog.error().message;

        for (std::uint64_t seed : seeds) {
            auto expected = ref.run(entry, seed);
            ASSERT_TRUE(expected) << expected.error().message;
            auto actual = prog->run(seed);
            ASSERT_TRUE(actual) << actual.error().message;
            ASSERT_FALSE(actual->fault.has_value());
            EXPECT_EQ(actual->rax, *expected) << std::format("seed={:#x}", seed);
        }
    }
}

TEST(DevirtRuntimeFeatures, FaultExitsDivideByZeroAndSignedOverflow) {
    if (!devirt::symbolic_evaluation_available()) GTEST_SKIP();
    auto img = image::load_file(fixture_path("fault_exits-x64.dll"));
    ASSERT_TRUE(img) << img.error().message;

    X64ReferenceMachine ref(*img);
    std::mt19937_64 rng(23);

    struct FaultExpectation {
        std::uint64_t seed;
        bool divisor_zero; // true => divide-by-zero; false => signed overflow (INT64_MIN / -1)
    };
    struct Case {
        const char *name;
        std::vector<std::uint64_t> ok_seeds;
        std::vector<FaultExpectation> fault_seeds;
    };

    std::vector<std::uint64_t> div_ok = {1ull, ~0ull, 0x1234ull, 0xffull};
    for (int i = 0; i < 50; ++i) div_ok.push_back(rng() | 1ull);

    std::vector<std::uint64_t> sdiv_ok = {1ull, 0x7fffffffffffffffull, 0x8000000000000001ull};
    for (int i = 0; i < 50; ++i) sdiv_ok.push_back(rng() & 0xbfffffffffffffffull);

    const Case cases[] = {
        {"fault_divide", std::move(div_ok), {{0x100ull, true}, {~0xffull, true}}},
        {"fault_signed", std::move(sdiv_ok), {{0xc000000000000000ull, true}, {1ull << 63, false}}},
    };

    for (const auto &c : cases) {
        SCOPED_TRACE(c.name);
        const std::uint64_t entry = find_export(*img, c.name);
        ASSERT_NE(entry, 0u);

        devirt::GuestRecoveryOptions disabled;
        auto without_flag = recover_program(*img, c.name, disabled, false, true);
        ASSERT_FALSE(without_flag);
        EXPECT_NE(without_flag.error().message.find("fault"), std::string::npos) << without_flag.error().message;

        devirt::GuestRecoveryOptions enabled;
        enabled.fault_exits = true;
        auto prog = recover_program(*img, c.name, enabled, false, true);
        ASSERT_TRUE(prog) << prog.error().message;

        for (std::uint64_t seed : c.ok_seeds) {
            auto expected = ref.run(entry, seed);
            ASSERT_TRUE(expected) << expected.error().message;
            auto actual = prog->run(seed);
            ASSERT_TRUE(actual) << actual.error().message;
            ASSERT_FALSE(actual->fault.has_value());
            EXPECT_EQ(actual->rax, *expected) << std::format("seed={:#x}", seed);
        }
        for (const auto &f : c.fault_seeds) {
            auto actual = prog->run(f.seed);
            ASSERT_TRUE(actual) << actual.error().message;
            ASSERT_TRUE(actual->fault.has_value()) << std::format("seed={:#x} must fault", f.seed);
            EXPECT_EQ(*actual->fault, "#DE");
            ASSERT_TRUE(actual->fault_divisor_zero.has_value());
            EXPECT_EQ(*actual->fault_divisor_zero, f.divisor_zero) << std::format("seed={:#x}", f.seed);
        }
    }
}
