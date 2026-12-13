// Differential testing of the instruction translator (see difftest.hpp).
//
// Pipeline: a CandidateSource yields encodings; archsem lifts each one to a
// fragment (or, in function mode, recovers a whole CFG); filter() rejects
// what the two sides cannot compare; Runner::run_batch translates a batch of
// candidates into one LLVM module, JIT-compiles it against the host runtime
// (jit_runtime.hpp), and for every candidate runs archsem's reference
// machine and the JIT-compiled code from the same random state, then diffs
// registers, the PC and every byte either side wrote.

#include "taroo/testing/difftest.hpp"

#include "taroo/core/parallel.hpp"

#include "taroo/testing/jit_runtime.hpp"

#include "taroo/arch/abi.hpp"
#include "taroo/arch/register_file.hpp"
#include "taroo/discover/jump_tables.hpp"
#include "taroo/image/image.hpp"
#include "taroo/lift/function.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/lift/optimize.hpp"
#include "taroo/lift/state.hpp"
#include "taroo/lift/translator.hpp"
#include "taroo/sem/choice.hpp"
#include "taroo/sem/lifter.hpp"
#include "taroo/sem/registers.hpp"

#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <format>
#include <mutex>
#include <random>
#include <set>

namespace taroo::testing {

// ─── candidates ─────────────────────────────────────────────────────────────

void random_x86_encoding(std::mt19937_64 &rng, std::span<std::uint8_t, kMaxX86InstructionBytes> out) {
    // {prefix length, prefix bytes...}: none, the 0F / 0F38 / 0F3A escapes,
    // the 66 / F2 / F3 mandatory prefixes before 0F, VEX (C5, C4), EVEX
    // (62), x87 (D8..DF, picked below) and REX.W.
    static constexpr std::array<std::array<std::uint8_t, 4>, 12> templates{{
        {0, 0, 0, 0},       {1, 0x0f, 0, 0},    {2, 0x0f, 0x38, 0}, {2, 0x0f, 0x3a, 0},
        {2, 0x66, 0x0f, 0}, {2, 0xf2, 0x0f, 0}, {2, 0xf3, 0x0f, 0}, {1, 0xc5, 0, 0},
        {1, 0xc4, 0, 0},    {1, 0x62, 0, 0},    {1, 0xd9, 0, 0},    {1, 0x48, 0, 0},
    }};
    for (auto &byte : out) byte = static_cast<std::uint8_t>(rng());
    const auto &t = templates[rng() % templates.size()];
    for (std::uint8_t i = 0; i < t[0]; ++i) out[i] = t[1 + i];
    if (t[0] == 1 && t[1] == 0xd9) out[0] = static_cast<std::uint8_t>(0xd8 + rng() % 8);
}

CandidateSource random_candidates(Arch arch, std::uint64_t seed, std::uint64_t count) {
    auto rng = std::make_shared<std::mt19937_64>(seed);
    auto left = std::make_shared<std::uint64_t>(count);
    return [=](std::vector<std::uint8_t> &bytes) {
        if (*left == 0) return false;
        --*left;
        if (arch == Arch::AArch64) {
            auto word = static_cast<std::uint32_t>((*rng)());
            bytes.resize(4);
            std::memcpy(bytes.data(), &word, 4);
            return true;
        }
        bytes.resize(kMaxX86InstructionBytes);
        random_x86_encoding(*rng, std::span<std::uint8_t, kMaxX86InstructionBytes>(bytes.data(), bytes.size()));
        return true;
    };
}

CandidateSource fixed_candidates(std::vector<std::vector<std::uint8_t>> encodings) {
    auto list = std::make_shared<std::vector<std::vector<std::uint8_t>>>(std::move(encodings));
    auto next = std::make_shared<std::size_t>(0);
    return [=](std::vector<std::uint8_t> &bytes) {
        if (*next >= list->size()) return false;
        bytes = (*list)[(*next)++];
        return true;
    };
}

namespace {

// Mixed into DiffOptions::seed for the random states (the 64-bit golden
// ratio), so they do not repeat random_candidates' stream for the same seed.
constexpr std::uint64_t kStateSeedSalt = 0x9e3779b97f4a7c15ull;
// Bytes of random memory seeded on each side of every GPR value: enough for
// one instruction's displacement, more for a whole function's frame.
constexpr std::uint64_t kInstructionWindow = 128;
constexpr std::uint64_t kFunctionWindow = 1024;
// The lifted code's block budget, in multiples of the reference machine's
// (DiffOptions::block_budget): headroom so that, on a run the machine
// finishes, the lifted side is not the one that runs out.
constexpr std::uint64_t kTarooBudgetFactor = 2;
// Resumptions of the reference machine at jump-table targets inside the
// function (each one is a jump the machine reports as leaving it).
constexpr unsigned kMaxJumpTableHops = 64;
// Differing memory bytes listed per failure.
constexpr std::size_t kMemoryDiffsShown = 4;
// Jump-table resolution rounds per function in function mode (each round
// may reveal blocks holding further tables).
constexpr int kJumpTableRounds = 4;
// DiffOptions::batch counts instructions; a function weighs about this many.
constexpr std::size_t kInstructionsPerFunction = 16;
// Lines format_report prints per section.
constexpr std::size_t kSkipReasonsShown = 25;
constexpr std::size_t kFailedRowsShown = 40;

// Why an instruction is outside what the difftest can compare, or empty.
std::string filter(const sem::FragmentRef &fragment, bool in_function = false) {
    if (auto ok = lift::check_translatable(fragment, in_function); !ok)
        return "translate: " + ok.error().message;
    std::size_t index = 0;
    for (sem::Node node : fragment.nodes()) {
        std::size_t i = index++;
        if (node.kind() == sem::NodeKind::OpaqueValue) return "opaque value";
        if (node.kind() == sem::NodeKind::Intrinsic && !fragment.fp(i) &&
            !lift::is_inline_intrinsic(node.op_name()) && !has_opaque_model(node.op_name()))
            return std::format("opaque intrinsic {}", node.op_name());
        if (node.is_memory() && node.memory().space() != archsem::AddressSpace::Data)
            return "non-data address space";
    }
    return {};
}

std::string filter(const sem::Function &function) {
    for (sem::Block block : function.blocks())
        for (sem::FragmentRef fragment : block.fragments())
            if (std::string why = filter(fragment, true); !why.empty()) return why;
    return {};
}

// Registers whose low bits hold sticky IEEE exception flags, which taroo does
// not model yet: bits masked out of the comparison.
std::vector<std::uint64_t> compare_mask(const arch::Register &reg) {
    std::vector<std::uint64_t> mask((reg.bits + 63) / 64, ~0ull);
    if (reg.name == "mxcsr") mask[0] &= ~0x3full; // IE DE ZE OE UE PE
    if (reg.name == "fpsr") mask[0] &= ~0x9full;  // IOC DZC OFC UFC IXC, IDC
    if (reg.name == "fpsw") mask[0] &= ~0xffull;  // x87 exception + ES/SF bits
    return mask;
}

std::string hex_limbs(std::span<const std::uint64_t> limbs) {
    std::size_t top = limbs.size();
    while (top > 1 && limbs[top - 1] == 0) --top;
    std::string out = std::format("0x{:x}", limbs[top - 1]);
    for (std::size_t i = top - 1; i-- > 0;) out += std::format("{:016x}", limbs[i]);
    return out;
}

std::string clip(std::string_view text, std::size_t n) {
    return std::string(text.substr(0, std::min(text.size(), n)));
}

// One unit under test: an instruction or a whole function.
struct Candidate {
    std::vector<std::uint8_t> bytes;
    std::optional<archsem::Fragment> fragment;
    std::optional<archsem::Function> function;
    discover::JumpTargets jump_tables;
    std::string symbol; // JIT symbol
    std::string label;  // disassembly / function name
    std::string row;    // semantic row, or "function"
};

// Owns the reference machine every comparison clones (registers zeroed; in
// function mode, memory holds the image) and the map from taroo's register
// file to archsem's registers.
class Runner {
public:
    Runner(const DiffOptions &options, const arch::RegisterFile &file,
           const image::BinaryImage *image)
        : options_(options), file_(file), image_(image),
          rng_(options.seed ^ kStateSeedSalt) {
        archsem::MachineOptions machine_options;
        machine_options.zero_registers = true;
        machine_options.zero_memory = true;
        base_.emplace(sem::to_archsem(options.arch), machine_options);

        archsem::RegisterFile theirs(sem::to_archsem(options.arch));
        theirs_.assign(file.registers().size(), std::nullopt);
        for (archsem::RegisterInfo info : theirs.parents()) {
            if (info.is_zero_register()) continue;
            if (auto index = file.index_of(sem::key_of(info.reg()))) theirs_[*index] = info.reg();
        }
        // Drop registers the reference machine cannot hold (AMX tiles are
        // wider than its value limit).
        for (std::uint32_t i = 0; i < theirs_.size(); ++i) {
            if (!theirs_[i]) continue;
            try {
                base_->set(*theirs_[i], std::vector<std::uint64_t>((file.at(i).bits + 63) / 64, 0));
                (void)base_->get(*theirs_[i]);
            } catch (const archsem::Error &) {
                theirs_[i].reset();
            }
        }
        // Function mode: the image's contents back memory on both sides.
        if (image_ != nullptr) {
            for (const image::Segment &segment : image_->segments())
                if (!segment.data.empty())
                    base_->write(segment.address, segment.data.data(), segment.data.size());
            // Relocated pointer slots as a loader leaves them.
            for (const auto &[slot, value] : image_->pointers()) {
                std::uint8_t bytes[8];
                for (unsigned i = 0; i < 8; ++i) bytes[i] = static_cast<std::uint8_t>(value >> (8 * i));
                base_->write(slot, bytes, 8);
            }
        }
        base_->set_floating_point(archsem::host_floating_point());
        base_->set_choice([](const archsem_choice_request &request) {
            return std::optional(sem::canonical_choice(request));
        });
        // Hints do nothing; modelled intrinsics answer as the JIT runtime does.
        base_->set_opaque([](const archsem::OpaqueCall &call,
                             std::vector<std::vector<std::uint64_t>> &outputs) {
            if (lift::is_hint_intrinsic(call.name)) return true;
            // The opaque handler takes priority over guest bindings. Match
            // the translator's non-SVE guest for writes to Q aliases of Z.
            if (call.name == "aarch64.simd.write_extent" && call.arguments.empty() &&
                outputs.size() == 1 && !outputs[0].empty()) {
                outputs[0][0] = 128;
                return true;
            }
            // Inlined AArch64 FP markers only update sticky FPSR exception
            // bits, which compare_mask excludes under the default FPCR.
            if (outputs.empty() && call.name.ends_with(".effects") && lift::is_inline_intrinsic(call.name))
                return true;
            if (!has_opaque_model(call.name)) return false;
            std::vector<std::uint64_t> args, results(outputs.size(), 0);
            for (const auto &arg : call.arguments) args.push_back(arg.size() == 0 ? 0 : arg[0]);
            if (!emulate_opaque(call.name, args, results)) return false;
            for (std::size_t i = 0; i < outputs.size(); ++i)
                if (!outputs[i].empty()) outputs[i][0] = results[i];
            return true;
        });
    }

    // Translates `batch` into one module, JIT-compiles it and compares every
    // candidate that built from options_.states random states.
    void run_batch(std::vector<Candidate> &batch, DiffReport &report) {
        auto context = std::make_unique<llvm::LLVMContext>();
        auto module = lift::create_module(*context, "difftest", options_.arch);
        lift::StateLayout layout(*context, file_);
        lift::FunctionOptions fn_options;
        fn_options.stop_at_calls = true;
        fn_options.block_budget = true;
        fn_options.abi_flags_dead = options_.abi_flags_dead;

        std::vector<Candidate *> built;
        for (Candidate &c : batch) {
            fn_options.jump_targets = &c.jump_tables;
            auto fn = c.fragment
                          ? lift::build_instruction_function(*module, layout, *c.fragment, c.symbol)
                          : lift::translate_function(*module, layout, *c.function, fn_options,
                                                     c.symbol);
            if (!fn) {
                std::string message = fn.error().message;
                if (auto pos = message.find("): "); pos != std::string::npos)
                    message = message.substr(pos + 3);
                ++report.skipped["translate: " + clip(message, 70)];
                if (llvm::Function *partial = module->getFunction(c.symbol))
                    partial->eraseFromParent();
                continue;
            }
            std::string errors;
            llvm::raw_string_ostream stream(errors);
            if (llvm::verifyFunction(**fn, &stream)) {
                fail(report, c, "verifier: " + errors);
                (*fn)->eraseFromParent();
                continue;
            }
            built.push_back(&c);
        }
        if (built.empty()) return;

        if (options_.optimize_ir) {
            lift::optimize(*module);
            std::string errors;
            llvm::raw_string_ostream stream(errors);
            if (llvm::verifyModule(*module, &stream)) {
                for (Candidate *c : built) fail(report, *c, "verifier after -O2: " + errors);
                return;
            }
        }

        auto jit = llvm::orc::LLJITBuilder().create();
        if (!jit) {
            ++report.skipped["jit: " + llvm::toString(jit.takeError())];
            return;
        }
        module->setTargetTriple((*jit)->getTargetTriple());
        module->setDataLayout((*jit)->getDataLayout());
        if (auto error = define_runtime(**jit)) {
            ++report.skipped["jit runtime: " + llvm::toString(std::move(error))];
            return;
        }
        if (auto error = (*jit)->addIRModule(
                llvm::orc::ThreadSafeModule(std::move(module), std::move(context)))) {
            ++report.skipped["jit module: " + llvm::toString(std::move(error))];
            return;
        }

        for (Candidate *c : built) {
            auto symbol = (*jit)->lookup(c->symbol);
            if (!symbol) {
                fail(report, *c, "jit lookup: " + llvm::toString(symbol.takeError()));
                continue;
            }
            auto fn = symbol->toPtr<void *(*)(void *, void *)>();
            for (std::size_t s = 0; s < options_.states; ++s) compare(*c, fn, layout, report);
        }
    }

private:
    std::vector<std::uint64_t> random_value(const arch::Register &reg) {
        std::vector<std::uint64_t> limbs((reg.bits + 63) / 64);
        for (auto &limb : limbs) {
            switch (rng_() % 8) {
            case 0: limb = 0; break;
            case 1: limb = ~0ull; break;
            case 2: limb = rng_() % 64; break;
            case 3: limb = 0x8000000000000000ull >> (rng_() % 64); break;
            default: limb = rng_(); break;
            }
        }
        switch (reg.cls) {
        case arch::RegClass::Flag: limbs[0] &= 1; break;
        case arch::RegClass::FpControl:
            limbs[0] = reg.name == "mxcsr" ? 0x1f80 : 0; // round-to-nearest, masked
            break;
        case arch::RegClass::X87Control:
            if (reg.name == "fpcw") limbs[0] = 0x037f;
            else if (reg.name == "fptop") limbs[0] &= 7;
            else limbs[0] = 0;
            break;
        default: break;
        }
        // Control state a user thread starts with (CR0/CR4/XCR0 enabling SSE
        // and AVX): random values would fault most vector instructions.
        for (const arch::EnvironmentValue &env : arch::user_mode_environment(options_.arch))
            if (reg.name == env.reg) {
                std::ranges::fill(limbs, 0);
                limbs[0] = env.value;
            }
        if (reg.bits % 64 != 0) limbs.back() &= (1ull << (reg.bits % 64)) - 1;
        return limbs;
    }

    void fail(DiffReport &report, const Candidate &c, std::string message) {
        if (std::ranges::find(options_.known_divergent_rows, c.row) !=
            options_.known_divergent_rows.end()) {
            ++report.divergent;
            return;
        }
        ++report.failed;
        std::size_t &row_count = report.failed_rows[c.row];
        // One example per semantic row; every failing function.
        if ((row_count++ == 0 || c.function) && report.failures.size() < options_.max_failures)
            report.failures.push_back({c.label, c.row, c.bytes, std::move(message)});
    }

    void compare(Candidate &c, void *(*fn)(void *, void *), const lift::StateLayout &layout,
                 DiffReport &report) {
        try {
            compare_unguarded(c, fn, layout, report);
        } catch (const archsem::Error &error) {
            ++report.skipped["oracle setup: " + clip(error.what(), 70)];
        }
    }

    // One random state on both sides: seed, run the reference machine and
    // the JIT-compiled function, then diff registers, the PC and memory.
    void compare_unguarded(Candidate &c, void *(*fn)(void *, void *),
                           const lift::StateLayout &layout, DiffReport &report) {
        lift::StateBuffer buffer(layout);
        archsem::Machine machine = base_->clone();
        JitMemory memory;
        if (image_ != nullptr) memory.attach(*image_);
        memory.ticks_left = options_.block_budget * kTarooBudgetFactor;
        seed_state(c, buffer, machine, memory);

        archsem::ExecutionResult result{};
        try {
            result = run_oracle(c, machine);
        } catch (const archsem::Error &error) {
            ++report.skipped["oracle: " + clip(error.what(), 60)];
            return;
        }
        const bool machine_fault = result.exit == archsem::Exit::Fault;
        const bool at_boundary =
            result.exit == archsem::Exit::Return || result.exit == archsem::Exit::Call;
        if (!result.ok() && !machine_fault && !at_boundary) {
            ++report.skipped[std::format("oracle exit {} ({}: {})", archsem::to_string(result.exit),
                                         c.row, clip(result.detail, 50))];
            return;
        }

        fn(buffer.data(), &memory);

        if (memory.opaque) {
            ++report.skipped["opaque call at run time"];
            return;
        }
        if (memory.budget_out) {
            ++report.skipped["taroo block budget"];
            return;
        }
        // Judged from here on: every path ends in passed, failed or divergent.
        ++report.compared;
        if (machine_fault != memory.faulted) {
            fail(report, c,
                 std::format("fault mismatch: machine {} ({}), taroo {} ({})", machine_fault,
                             result.detail, memory.faulted, memory.reason));
            return;
        }
        if (machine_fault) {
            ++report.passed;
            return;
        }

        std::string diffs = diff_registers(c, machine, result, at_boundary, buffer) +
                            diff_memory(machine, memory);
        if (diffs.empty())
            ++report.passed;
        else
            fail(report, c, diffs);
    }

    // The same random registers in `buffer` and `machine`, the PC at the
    // candidate, and random memory around every GPR value, so accesses
    // through base registers see the same non-zero data on both sides.
    void seed_state(const Candidate &c, lift::StateBuffer &buffer, archsem::Machine &machine,
                    JitMemory &memory) {
        const std::uint64_t address = c.fragment ? c.fragment->address().value_or(0)
                                                  : c.function->entry().start_address();
        const std::uint64_t window = c.function ? kFunctionWindow : kInstructionWindow;
        for (std::uint32_t i = 0; i < file_.registers().size(); ++i) {
            if (!theirs_[i]) continue;
            std::vector<std::uint64_t> value = random_value(file_.at(i));
            buffer.set(i, value);
            try {
                machine.set(*theirs_[i], value);
            } catch (const archsem::Error &error) {
                throw archsem::Error(error.status(),
                                     std::format("set {}: {}", file_.at(i).name, error.what()));
            }
            if (file_.at(i).cls == arch::RegClass::Gpr) {
                std::uint64_t base = value[0] - window;
                std::vector<std::uint8_t> bytes(2 * window);
                for (auto &byte : bytes) byte = static_cast<std::uint8_t>(rng_());
                for (std::size_t k = 0; k < bytes.size(); ++k) memory.bytes[base + k] = bytes[k];
                machine.write(base, bytes);
            }
        }
        buffer.set64(file_.program_counter(), address);
        machine.set_pc(address);
    }

    // Runs the reference machine over the candidate (throws archsem::Error).
    archsem::ExecutionResult run_oracle(const Candidate &c, archsem::Machine &machine) {
        if (c.fragment) return machine.execute(*c.fragment);
        archsem::ExecutionResult result = machine.run(*c.function, std::nullopt, options_.block_budget);
        // An indirect jump the machine treats as leaving the function but
        // whose target is one of its blocks (a resolved jump table): resume
        // there, as the lifted function does.
        for (unsigned hops = 0; hops < kMaxJumpTableHops && result.exit == archsem::Exit::Next && result.address;
             ++hops) {
            std::optional<std::uint32_t> block;
            for (sem::Block b : c.function->blocks())
                if (b.start_address() == *result.address) block = b.id();
            if (!block) break;
            result = machine.run(*c.function, block, options_.block_budget);
        }
        return result;
    }

    // " reg: machine X taroo Y;" per differing register (sticky FP exception
    // bits masked), then the PC.
    std::string diff_registers(const Candidate &c, archsem::Machine &machine,
                               const archsem::ExecutionResult &result, bool at_boundary,
                               const lift::StateBuffer &buffer) {
        std::string diffs;
        for (std::uint32_t i = 0; i < file_.registers().size(); ++i) {
            if (!theirs_[i]) continue;
            const arch::Register &reg = file_.at(i);
            // With the ABI assumption, status flags are dead at calls and
            // returns and deliberately not written back.
            if (options_.abi_flags_dead && at_boundary && arch::is_abi_volatile_flag(file_, i))
                continue;
            std::vector<std::uint64_t> expected;
            try {
                expected = machine.get(*theirs_[i]);
            } catch (const archsem::Error &error) {
                throw archsem::Error(error.status(),
                                     std::format("get {}: {}", reg.name, error.what()));
            }
            std::vector<std::uint64_t> actual = buffer.get(i);
            expected.resize(actual.size(), 0);
            std::vector<std::uint64_t> mask = compare_mask(reg);
            bool equal = true;
            for (std::size_t k = 0; k < actual.size(); ++k)
                if ((expected[k] & mask[k]) != (actual[k] & mask[k])) equal = false;
            if (!equal)
                diffs += std::format(" {}: machine {} taroo {};", reg.name, hex_limbs(expected),
                                     hex_limbs(actual));
        }
        // A function stopping at a call: the machine reports the callee.
        std::uint64_t expected_pc = machine.pc();
        if (c.function && result.exit == archsem::Exit::Call && result.address)
            expected_pc = *result.address;
        std::uint64_t pc = buffer.get64(file_.program_counter());
        if (pc != expected_pc)
            diffs += std::format(" pc: machine 0x{:x} taroo 0x{:x};", expected_pc, pc);
        return diffs;
    }

    // " [address]: machine X taroo Y;" for the first differing bytes either
    // side wrote.
    static std::string diff_memory(archsem::Machine &machine, const JitMemory &memory) {
        std::set<std::uint64_t> touched = memory.written;
        for (archsem::MemoryWrite w : machine.memory_writes())
            for (std::size_t k = 0; k < w.bytes().size(); ++k) touched.insert(w.address() + k);
        std::string diffs;
        std::size_t memory_diffs = 0;
        for (std::uint64_t a : touched) {
            std::vector<std::uint8_t> theirs = machine.read(a, 1);
            std::uint8_t expected = theirs.empty() ? 0 : theirs[0];
            if (expected != memory.get(a) && memory_diffs++ < kMemoryDiffsShown)
                diffs += std::format(" [0x{:x}]: machine {:02x} taroo {:02x};", a, expected,
                                     memory.get(a));
        }
        return diffs;
    }

    const DiffOptions &options_;
    const arch::RegisterFile &file_;
    const image::BinaryImage *image_;
    std::mt19937_64 rng_;
    std::vector<std::optional<archsem::Register>> theirs_;
    std::optional<archsem::Machine> base_;
};

void init_native_target() {
    static std::once_flag once;
    std::call_once(once, [] {
        llvm::InitializeNativeTarget();
        llvm::InitializeNativeTargetAsmPrinter();
    });
}

} // namespace

Result<DiffReport> run_difftest(const DiffOptions &options, const CandidateSource &source) {
    init_native_target();
    auto lifter = sem::Lifter::create(options.arch, {.optimize = options.optimize});
    if (!lifter) return std::unexpected(lifter.error());
    const arch::RegisterFile &file = arch::RegisterFile::get(options.arch);

    DiffReport report;
    Runner runner(options, file, nullptr);
    std::vector<Candidate> batch;
    std::vector<std::uint8_t> bytes;
    const std::uint64_t address = 0x10000;

    while (source(bytes)) {
        ++report.candidates;
        auto fragment = lifter->lift_instruction(bytes, address);
        if (!fragment) continue;
        ++report.lifted;
        if (std::string why = filter(*fragment); !why.empty()) {
            ++report.skipped[why];
            continue;
        }
        bytes.resize(fragment->length());
        Candidate c;
        c.bytes = bytes;
        c.label = std::string(fragment->disassembly());
        c.row = std::string(fragment->semantic_row());
        c.symbol = std::format("insn_{}", report.lifted);
        c.fragment.emplace(std::move(*fragment));
        batch.push_back(std::move(c));
        if (batch.size() >= options.batch) {
            runner.run_batch(batch, report);
            batch.clear();
        }
    }
    if (!batch.empty()) runner.run_batch(batch, report);
    return report;
}

Result<DiffReport> run_function_difftest(const DiffOptions &options,
                                         const image::BinaryImage &image,
                                         std::span<const std::uint64_t> entries) {
    init_native_target();
    if (image.arch() != options.arch)
        return make_error(ErrorCode::InvalidArgument, "image architecture differs from options");
    auto lifter = sem::Lifter::create(options.arch, {.optimize = options.optimize});
    if (!lifter) return std::unexpected(lifter.error());
    const arch::RegisterFile &file = arch::RegisterFile::get(options.arch);

    // CFG recovery (with jump-table rounds, as program discovery does) runs
    // in parallel; comparison batches run in entry order.
    struct Recovered {
        std::optional<sem::Function> function;
        std::string skipped;
        discover::JumpTargets jump_tables;
    };
    std::vector<Recovered> recovered(entries.size());
    parallel_for(entries.size(), [&](std::size_t i) {
        Recovered &out = recovered[i];
        sem::DiscoverOptions discover;
        discover.keep_partial = false;
        auto function = lifter->discover(image, entries[i], discover);
        if (!function) {
            out.skipped = "discover: " + clip(function.error().message, 60);
            return;
        }
        if (!function->complete()) {
            out.skipped = "incomplete CFG";
            return;
        }
        if (options.resolve_jump_tables) {
            for (int round = 0; round < kJumpTableRounds; ++round) {
                auto resolved = discover::resolve_jump_tables(*function, image, out.jump_tables);
                if (!resolved || resolved->tables == out.jump_tables) break;
                out.jump_tables = resolved->tables;
                for (const auto &[site, targets] : out.jump_tables)
                    discover.additional_entries.insert(discover.additional_entries.end(),
                                                       targets.begin(), targets.end());
                auto again = lifter->discover(image, entries[i], discover);
                if (!again) break;
                function = std::move(again);
            }
        }
        out.function.emplace(std::move(*function));
    });

    DiffReport report;
    Runner runner(options, file, &image);
    std::vector<Candidate> batch;
    const std::size_t batch_limit = std::max<std::size_t>(1, options.batch / kInstructionsPerFunction);
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const std::uint64_t entry = entries[i];
        ++report.candidates;
        if (!recovered[i].function) {
            ++report.skipped[recovered[i].skipped];
            continue;
        }
        std::optional<sem::Function> &function = recovered[i].function;
        Candidate c;
        c.jump_tables = std::move(recovered[i].jump_tables);
        ++report.lifted;
        if (std::string why = filter(*function); !why.empty()) {
            ++report.skipped[why];
            continue;
        }
        c.label = image.name_for(entry).value_or(lift::function_name(entry));
        c.row = "function";
        c.symbol = lift::function_name(entry);
        c.function.emplace(std::move(*function));
        batch.push_back(std::move(c));
        if (batch.size() >= batch_limit) {
            runner.run_batch(batch, report);
            batch.clear();
        }
    }
    if (!batch.empty()) runner.run_batch(batch, report);
    return report;
}

std::string format_report(const DiffReport &report) {
    std::string out = std::format(
        "{} candidates, {} lifted, {} runs compared: {} passed, {} failed, {} known divergent\n",
        report.candidates, report.lifted, report.compared, report.passed, report.failed,
        report.divergent);
    std::vector<std::pair<std::size_t, std::string>> skipped;
    for (const auto &[why, n] : report.skipped) skipped.emplace_back(n, why);
    std::ranges::sort(skipped, std::greater{});
    out += "skipped:\n";
    for (std::size_t i = 0; i < skipped.size() && i < kSkipReasonsShown; ++i)
        out += std::format("  {:>7}  {}\n", skipped[i].first, skipped[i].second);
    if (!report.failed_rows.empty()) {
        std::vector<std::pair<std::size_t, std::string>> rows;
        for (const auto &[row, n] : report.failed_rows) rows.emplace_back(n, row);
        std::ranges::sort(rows, std::greater{});
        out += "failing semantic rows:\n";
        for (std::size_t i = 0; i < rows.size() && i < kFailedRowsShown; ++i)
            out += std::format("  {:>7}  {}\n", rows[i].first, rows[i].second);
        out += "first failures:\n";
        for (const DiffFailure &f : report.failures) {
            std::string hex;
            for (std::uint8_t b : f.bytes) hex += std::format("{:02x}", b);
            out += std::format("  {} [{}] ({}):{}\n", f.disassembly, f.semantic_row, hex,
                               f.message);
        }
    }
    return out;
}

} // namespace taroo::testing
