// Lifting, IR cleanup, C23 emission, and high-level recompilation subcommands
// for the taroo CLI: lift, lift-fn, lift-program, lift-clean, optstats,
// ir-clean, ir-to-c, and recompile.

#include "args.hpp"
#include "commands.hpp"

#include "taroo/analysis/clean.hpp"
#include "taroo/analysis/emit_c.hpp"
#include "taroo/analysis/facts.hpp"
#include "taroo/analysis/mba.hpp"
#include "taroo/analysis/program_module.hpp"
#include "taroo/arch/register_file.hpp"
#include "taroo/lift/function.hpp"
#include "taroo/lift/module.hpp"
#include "taroo/lift/optimize.hpp"
#include "taroo/lift/state.hpp"
#include "taroo/lift/translator.hpp"
#include "taroo/pipeline.hpp"
#include "taroo/sem/lifter.hpp"

#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <format>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace taroo::cli {

namespace {

// A bounded second round catches identities exposed by propagation through
// guest joins without turning ir-clean into an unbounded rewrite loop.
constexpr unsigned kMaxMbaRounds = 2;

// --unary: wrap every `i64 f(i64, ptr %initial)` as `i64 f(i64)`, passing a
// null state pointer. This is permitted only after optimization proves that
// the initial memory parameter is unused. Never fill an observable input
// with zero. Returns false (after printing why) if a function does not fit.
bool remove_unused_initial_state(llvm::Module &module, llvm::LLVMContext &context) {
    std::vector<llvm::Function *> functions;
    for (auto &fn : module)
        if (!fn.isDeclaration()) functions.push_back(&fn);
    for (auto *fn : functions) {
        if (fn->arg_size() != 2 || !fn->getReturnType()->isIntegerTy(64) ||
            !fn->getArg(0)->getType()->isIntegerTy(64) ||
            !fn->getArg(1)->getType()->isPointerTy() ||
            fn->getArg(1)->getName() != "initial" || !fn->getArg(1)->use_empty()) {
            std::println(stderr,
                         "{}: cannot remove an observable or unrecognized initial-state parameter",
                         fn->getName().str());
            return false;
        }
        const std::string name = fn->getName().str();
        fn->setName(name + ".state");
        fn->setLinkage(llvm::GlobalValue::InternalLinkage);
        fn->addFnAttr(llvm::Attribute::AlwaysInline);
        auto *type = llvm::FunctionType::get(fn->getReturnType(), {fn->getArg(0)->getType()}, false);
        auto *wrapper =
            llvm::Function::Create(type, llvm::GlobalValue::ExternalLinkage, name, module);
        wrapper->getArg(0)->setName("argument");
        llvm::IRBuilder<> builder(llvm::BasicBlock::Create(context, "entry", wrapper));
        builder.CreateRet(builder.CreateCall(
            fn, {wrapper->getArg(0),
                 llvm::ConstantPointerNull::get(
                     llvm::cast<llvm::PointerType>(fn->getArg(1)->getType()))}));
    }
    return true;
}

// Resolves `<input> <output>` or `<input> -o <output>` for IR transform tools.
bool resolve_io_paths(const ParseResult &parsed, std::string_view usage_text,
                      std::string &input_path, std::string &output_path, int &exit_code) {
    auto out_opt = parsed.value("-o");
    if (out_opt && out_opt->empty()) {
        exit_code = usage_error(usage_text, "output path cannot be empty");
        return false;
    }
    if (parsed.positionals.size() == 2 && !out_opt) {
        input_path = std::string(parsed.positionals[0]);
        output_path = std::string(parsed.positionals[1]);
        return true;
    }
    if (parsed.positionals.size() == 1 && out_opt) {
        input_path = std::string(parsed.positionals[0]);
        output_path = std::string(*out_opt);
        return true;
    }
    exit_code = usage_error(usage_text, "expected <input> and <output> (or -o <output>)");
    return false;
}

} // namespace

int cmd_lift(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo lift <x86-64|aarch64> <hex bytes...>\n"
        "\n"
        "Lift raw instruction bytes into a standalone state-passing LLVM IR function.";
    auto parsed = parse_args(raw_args);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.error.empty()) return usage_error(kUsage, parsed.error);
    if (parsed.positionals.size() < 2)
        return usage_error(kUsage, "architecture and hex bytes are required");

    auto arch = parse_arch(parsed.positionals[0]);
    if (!arch)
        return usage_error(kUsage, std::format("unknown architecture '{}'", parsed.positionals[0]));

    std::vector<std::uint8_t> bytes;
    for (std::size_t i = 1; i < parsed.positionals.size(); ++i)
        if (!append_bytes(parsed.positionals[i], bytes))
            return usage_error(kUsage, std::format("invalid hex bytes '{}'", parsed.positionals[i]));

    auto lifter = taroo::sem::Lifter::create(*arch);
    if (!lifter) {
        std::println(stderr, "error: {}", lifter.error().message);
        return 1;
    }
    auto fragment = lifter->lift_instruction(bytes, 0x1000);
    if (!fragment) {
        std::println(stderr, "error: {}", fragment.error().message);
        return 1;
    }
    llvm::LLVMContext context;
    auto module = taroo::lift::create_module(context, "lift", *arch);
    taroo::lift::StateLayout layout(context, taroo::arch::RegisterFile::get(*arch));
    auto fn = taroo::lift::build_instruction_function(*module, layout, *fragment, "insn");
    if (!fn) {
        std::println(stderr, "error: {}", fn.error().message);
        return 1;
    }
    std::string text;
    llvm::raw_string_ostream stream(text);
    (*fn)->print(stream);
    std::print("{}", text);
    return llvm::verifyFunction(**fn, &llvm::errs()) ? 1 : 0;
}

int cmd_lift_fn(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo lift-fn <file> [<hex address|symbol>] [--arch <arch>] [--no-eh-frame]\n"
        "                            [--opt] [--abi] [--raw] [--stats]\n"
        "\n"
        "Discover and lift a single native function into state-passing LLVM IR.";
    constexpr std::array<OptionSpec, 4> kOptions = {{
        {"--opt", OptionKind::Flag},
        {"--abi", OptionKind::Flag},
        {"--raw", OptionKind::Flag},
        {"--stats", OptionKind::Flag},
    }};
    auto parsed = parse_file_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.args) return usage_error(kUsage, parsed.error);
    if (parsed.args->rest.size() > 1)
        return usage_error(kUsage, std::format("unexpected argument '{}'", parsed.args->rest[1]));

    auto image = load_or_report(*parsed.args);
    if (!image) return 1;
    std::optional<std::uint64_t> entry = image->entry_point();
    if (!parsed.args->rest.empty()) entry = resolve_address(*image, parsed.args->rest.front());
    if (!entry) {
        std::println(stderr, "error: no such address or symbol");
        return 1;
    }
    auto lifter =
        taroo::sem::Lifter::create(image->arch(), {.optimize = !parsed.args->has("--raw")});
    if (!lifter) {
        std::println(stderr, "error: {}", lifter.error().message);
        return 1;
    }
    auto function = lifter->discover(*image, *entry);
    if (!function) {
        std::println(stderr, "error: {}", function.error().message);
        return 1;
    }

    llvm::LLVMContext context;
    auto module = taroo::lift::create_module(context, image->name(), image->arch());
    taroo::lift::StateLayout layout(context, taroo::arch::RegisterFile::get(image->arch()));
    taroo::lift::FunctionOptions options;
    options.abi_flags_dead = parsed.args->has("--abi");
    auto fn = taroo::lift::translate_function(*module, layout, *function, options);
    if (!fn) {
        std::println(stderr, "error: {}", fn.error().message);
        return 1;
    }
    if (llvm::verifyModule(*module, &llvm::errs())) return 1;
    auto before = taroo::lift::ir_stats(**fn);
    if (parsed.args->has("--opt")) {
        taroo::lift::optimize(*module);
        if (llvm::verifyModule(*module, &llvm::errs())) return 1;
    }
    llvm::Function *result = module->getFunction(taroo::lift::function_name(*entry));
    if (parsed.args->has("--stats")) {
        auto after = taroo::lift::ir_stats(*result);
        std::println("{}: {} blocks, {} instructions in archsem; LLVM {} -> {} instructions, "
                     "{} -> {} blocks, stores {} -> {}, loads {} -> {}",
                     result->getName().str(), function->blocks().size(),
                     [&] {
                         std::size_t n = 0;
                         for (auto block : function->blocks())
                             for ([[maybe_unused]] auto f : block.fragments()) ++n;
                         return n;
                     }(),
                     before.instructions, after.instructions, before.blocks, after.blocks,
                     before.stores, after.stores, before.loads, after.loads);
        return 0;
    }
    std::string text;
    llvm::raw_string_ostream stream(text);
    result->print(stream);
    std::print("{}", text);
    return 0;
}

// Discovers and lifts a whole program into one module (.ll or .bc).
int cmd_lift_program(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo lift-program <file> [-o <out.ll|out.bc>] [--arch <arch>] [--no-eh-frame]\n"
        "                                 [--no-opt] [--faithful] [--markers]\n"
        "                                 [--promote-stack] [--extent-scan]\n"
        "\n"
        "Discover and lift a whole binary into a single state-passing LLVM module.";
    constexpr std::array<OptionSpec, 6> kOptions = {{
        {"-o", OptionKind::Value, "--output"},
        {"--no-opt", OptionKind::Flag},
        {"--faithful", OptionKind::Flag},
        {"--markers", OptionKind::Flag},
        {"--promote-stack", OptionKind::Flag},
        {"--extent-scan", OptionKind::Flag},
    }};
    auto parsed = parse_file_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.args) return usage_error(kUsage, parsed.error);
    if (!parsed.args->rest.empty())
        return usage_error(kUsage, std::format("unexpected argument '{}'", parsed.args->rest.front()));

    std::string output;
    if (auto out_opt = parsed.args->value("-o")) {
        if (out_opt->empty()) return usage_error(kUsage, "output path cannot be empty");
        output = std::string(*out_opt);
    }

    auto image = load_or_report(*parsed.args);
    if (!image) return 1;
    auto program = discover_or_report(*image, *parsed.args);
    if (!program) return 1;

    llvm::LLVMContext context;
    taroo::analysis::ProgramLiftOptions options;
    options.optimize = !parsed.args->has("--no-opt");
    options.abi_flags_dead = !parsed.args->has("--faithful");
    options.analysis_markers = parsed.args->has("--markers");
    options.promote_stack = parsed.args->has("--promote-stack");
    auto lifted = taroo::analysis::lift_program(context, *program, options);
    if (!lifted) {
        std::println(stderr, "error: {}", lifted.error().message);
        return 1;
    }
    if (llvm::verifyModule(*lifted->module, &llvm::errs())) return 1;
    for (const auto &[entry, why] : lifted->failed)
        std::println(stderr, "warning: 0x{:x}: {}", entry, why);

    if (output.ends_with(".bc")) {
        std::error_code error;
        llvm::raw_fd_ostream out(output, error);
        if (error) {
            std::println(stderr, "error: {}: {}", output, error.message());
            return 1;
        }
        llvm::WriteBitcodeToFile(*lifted->module, out);
        out.flush();
        if (out.has_error()) {
            std::println(stderr, "error: {}: {}", output, out.error().message());
            out.clear_error();
            return 1;
        }
    } else {
        std::string text;
        llvm::raw_string_ostream stream(text);
        lifted->module->print(stream, nullptr);
        if (output.empty())
            std::print("{}", text);
        else if (!write_file(output, text))
            return 1;
    }
    std::println(stderr, "{}: {} functions lifted, {} failed, {} with promoted stack frames",
                 image->name(), lifted->lifted, lifted->failed.size(), lifted->stack_promoted);
    return 0;
}

// Clean LLVM IR: native functions, no State or memory token.
int cmd_lift_clean(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo lift-clean <file> [-o <out.ll>] [--arch <arch>] [--no-eh-frame]\n"
        "                               [--no-opt] [--no-deobfuscate] [--extent-scan]\n"
        "\n"
        "Discover, analyze, and lift a binary into clean native-signature LLVM IR.";
    constexpr std::array<OptionSpec, 4> kOptions = {{
        {"-o", OptionKind::Value, "--output"},
        {"--no-opt", OptionKind::Flag},
        {"--no-deobfuscate", OptionKind::Flag},
        {"--extent-scan", OptionKind::Flag},
    }};
    auto parsed = parse_file_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.args) return usage_error(kUsage, parsed.error);
    if (!parsed.args->rest.empty())
        return usage_error(kUsage, std::format("unexpected argument '{}'", parsed.args->rest.front()));

    std::string output;
    if (auto out_opt = parsed.args->value("-o")) {
        if (out_opt->empty()) return usage_error(kUsage, "output path cannot be empty");
        output = std::string(*out_opt);
    }

    auto image = load_or_report(*parsed.args);
    if (!image) return 1;
    auto program = discover_or_report(*image, *parsed.args);
    if (!program) return 1;

    llvm::LLVMContext analysis_context;
    taroo::analysis::ProgramLiftOptions options;
    options.analysis_markers = true;
    auto analysis = taroo::analysis::lift_program(analysis_context, *program, options);
    if (!analysis) {
        std::println(stderr, "error: {}", analysis.error().message);
        return 1;
    }
    auto facts = taroo::analysis::analyze(*program, *analysis->module);

    llvm::LLVMContext context;
    taroo::analysis::CleanOptions clean_options;
    clean_options.optimize = !parsed.args->has("--no-opt");
    clean_options.deobfuscate = !parsed.args->has("--no-deobfuscate");
    auto clean = taroo::analysis::lift_clean(context, *program, facts, clean_options);
    if (!clean) {
        std::println(stderr, "error: {}", clean.error().message);
        return 1;
    }

    std::string text;
    llvm::raw_string_ostream stream(text);
    clean->module->print(stream, nullptr);
    if (output.empty())
        std::print("{}", text);
    else if (!write_file(output, text))
        return 1;
    std::println(stderr, "{}: {} native functions, {} kept state-passing, {} failed", image->name(),
                 clean->native.size(), clean->state_kept.size(), clean->failed.size());
    return 0;
}

// Lifts many functions of a binary and reports IR size before and after
// -O2, faithful vs. ABI flag liveness. Flag writes are `store i1` (flags are
// the State's 1-bit fields).
int cmd_optstats(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo optstats <file> [--limit <n>] [--arch <arch>] [--no-eh-frame]\n"
        "\n"
        "Measure LLVM IR instruction and flag-store counts before and after -O2.";
    constexpr std::array<OptionSpec, 1> kOptions = {{
        {"--limit", OptionKind::Value},
    }};
    auto parsed = parse_file_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.args) return usage_error(kUsage, parsed.error);
    if (!parsed.args->rest.empty())
        return usage_error(kUsage, std::format("unexpected argument '{}'", parsed.args->rest.front()));

    std::size_t limit = 500;
    if (auto v = parsed.args->value("--limit")) {
        auto n = parse_decimal<std::size_t>(*v);
        if (!n) return usage_error(kUsage, std::format("invalid --limit value '{}'", *v));
        limit = *n;
    }

    auto image = load_or_report(*parsed.args);
    if (!image) return 1;

    auto lifter = taroo::sem::Lifter::create(image->arch());
    if (!lifter) {
        std::println(stderr, "error: {}", lifter.error().message);
        return 1;
    }
    std::vector<taroo::sem::Function> functions;
    std::size_t archsem_instructions = 0;
    for (const auto &seed : image->seeds()) {
        if (functions.size() >= limit) break;
        auto function = lifter->discover(*image, seed.address);
        if (!function || !function->complete()) continue;
        for (auto block : function->blocks())
            for ([[maybe_unused]] auto fragment : block.fragments()) ++archsem_instructions;
        functions.push_back(std::move(*function));
    }

    struct Totals {
        std::size_t translated = 0, instructions = 0, flag_stores = 0, calls = 0;
    };
    auto measure = [&](bool abi, bool opt) {
        llvm::LLVMContext context;
        auto module = taroo::lift::create_module(context, image->name(), image->arch());
        taroo::lift::StateLayout layout(context, taroo::arch::RegisterFile::get(image->arch()));
        taroo::lift::FunctionOptions options;
        options.abi_flags_dead = abi;
        Totals totals;
        for (const auto &function : functions)
            if (taroo::lift::translate_function(*module, layout, function, options))
                ++totals.translated;
        if (opt) taroo::lift::optimize(*module);
        for (llvm::Function &fn : *module) {
            if (fn.isDeclaration()) continue;
            for (llvm::BasicBlock &block : fn)
                for (llvm::Instruction &inst : block) {
                    ++totals.instructions;
                    if (auto *store = llvm::dyn_cast<llvm::StoreInst>(&inst))
                        if (store->getValueOperand()->getType()->isIntegerTy(1))
                            ++totals.flag_stores;
                    if (llvm::isa<llvm::CallInst>(inst)) ++totals.calls;
                }
        }
        return totals;
    };
    Totals raw = measure(false, false), faithful = measure(false, true), abi = measure(true, true);
    std::println("{}: {} functions ({} translated), {} instructions", image->name(),
                 functions.size(), raw.translated, archsem_instructions);
    std::println("  {:<16} {:>12} {:>12} {:>10}", "", "LLVM insts", "flag stores", "calls");
    std::println("  {:<16} {:>12} {:>12} {:>10}", "unoptimized", raw.instructions,
                 raw.flag_stores, raw.calls);
    std::println("  {:<16} {:>12} {:>12} {:>10}", "-O2 faithful", faithful.instructions,
                 faithful.flag_stores, faithful.calls);
    std::println("  {:<16} {:>12} {:>12} {:>10}", "-O2 ABI flags", abi.instructions,
                 abi.flag_stores, abi.calls);
    if (raw.flag_stores != 0)
        std::println("  ABI mode removes {:.1f}% of flag stores ({:.1f}% of instructions vs faithful)",
                     100.0 * (1.0 - double(abi.flag_stores) / double(raw.flag_stores)),
                     100.0 * (1.0 - double(abi.instructions) / double(faithful.instructions)));
    return 0;
}

// Cleanup stage for recovered LLVM IR: -O2, verified MBA simplification,
// predicate synthesis, and optional fail-closed --unary wrapping.
int cmd_ir_clean(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo ir-clean <input.ll> <output.ll> [--unary]\n"
        "       taroo ir-clean <input.ll> -o <output.ll> [--unary]\n"
        "\n"
        "Optimize recovered LLVM IR with -O2, MBA rewrites, and predicate simplification.";
    constexpr std::array<OptionSpec, 2> kOptions = {{
        {"--unary", OptionKind::Flag},
        {"-o", OptionKind::Value, "--output"},
    }};
    auto parsed = parse_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.error.empty()) return usage_error(kUsage, parsed.error);

    std::string input_path;
    std::string output_path;
    int exit_code = 0;
    if (!resolve_io_paths(parsed, kUsage, input_path, output_path, exit_code)) return exit_code;

    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseIRFile(input_path, diagnostic, context);
    if (!module) {
        diagnostic.print("taroo ir-clean", llvm::errs());
        return 1;
    }
    if (llvm::verifyModule(*module, &llvm::errs())) return 1;

    std::size_t before = 0, after = 0, rewrites = 0;
    for (const auto &fn : *module) before += taroo::lift::ir_stats(fn).instructions;
    taroo::lift::optimize(*module);
    for (unsigned round = 0; round < kMaxMbaRounds; ++round) {
        auto result = taroo::analysis::simplify_mba(*module);
        if (!result) {
            std::println(stderr, "{}", result.error().message);
            return 1;
        }
        rewrites += *result;
        if (!*result) break;
        taroo::lift::optimize(*module);
    }
    auto proofs = taroo::analysis::simplify_predicates(*module);
    if (!proofs) {
        std::println(stderr, "{}", proofs.error().message);
        return 1;
    }
    if (!proofs->empty()) taroo::lift::optimize(*module);
    if (parsed.has("--unary")) {
        if (!remove_unused_initial_state(*module, context)) return 1;
        taroo::lift::optimize(*module);
    }
    if (llvm::verifyModule(*module, &llvm::errs())) return 1;

    for (const auto &fn : *module) {
        if (fn.isDeclaration()) continue;
        auto stats = taroo::lift::ir_stats(fn);
        after += stats.instructions;
        std::println("{}: {} instructions, {} blocks, {} loads, {} stores",
                     fn.getName().str(), stats.instructions, stats.blocks, stats.loads,
                     stats.stores);
    }
    std::error_code error;
    llvm::raw_fd_ostream output(output_path, error);
    if (error) {
        std::println(stderr, "{}", error.message());
        return 1;
    }
    module->print(output, nullptr);
    output.flush();
    if (output.has_error()) {
        std::println(stderr, "LLVM output write failed");
        output.clear_error();
        return 1;
    }
    std::println("{} -> {} instructions; {} MBA rewrites; {} predicate replacements proved equivalent",
                 before, after, rewrites, proofs->size());
    return 0;
}

// C23 backend over taroo::analysis::emit_c().
int cmd_ir_to_c(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo ir-to-c <input.ll> <output.c>\n"
        "       taroo ir-to-c <input.ll> -o <output.c>\n"
        "\n"
        "Emit C23 source (Clang dialect) from LLVM IR; refuses what C cannot express faithfully.";
    constexpr std::array<OptionSpec, 1> kOptions = {{
        {"-o", OptionKind::Value, "--output"},
    }};
    auto parsed = parse_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.error.empty()) return usage_error(kUsage, parsed.error);

    std::string input_path;
    std::string output_path;
    int exit_code = 0;
    if (!resolve_io_paths(parsed, kUsage, input_path, output_path, exit_code)) return exit_code;

    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseIRFile(input_path, diagnostic, context);
    if (!module) {
        diagnostic.print("taroo ir-to-c", llvm::errs());
        return 1;
    }
    if (llvm::verifyModule(*module, &llvm::errs())) return 1;

    auto text = taroo::analysis::emit_c(*module);
    if (!text) {
        std::println(stderr, "{}", text.error().message);
        return 1;
    }
    if (!write_file(output_path, *text)) return 1;
    return 0;
}

// One-command end-to-end recompilation wrapper over taroo::recompile_file().
int cmd_recompile(std::span<char *const> raw_args) {
    constexpr std::string_view kUsage =
        "usage: taroo recompile <binary> [-o <out.ll|out.c>] [--c]\n"
        "                                [--no-opt] [--no-deobfuscate] [--extent-scan]\n"
        "                                [--arch <arch>] [--no-eh-frame]\n"
        "\n"
        "Recompile a binary to clean native LLVM IR (or C23 with --c) in one step.";
    constexpr std::array<OptionSpec, 5> kOptions = {{
        {"-o", OptionKind::Value, "--output"},
        {"--c", OptionKind::Flag},
        {"--no-opt", OptionKind::Flag},
        {"--no-deobfuscate", OptionKind::Flag},
        {"--extent-scan", OptionKind::Flag},
    }};
    auto parsed = parse_file_args(raw_args, kOptions);
    if (parsed.help_requested) return print_help(kUsage);
    if (!parsed.args) return usage_error(kUsage, parsed.error);
    if (!parsed.args->rest.empty())
        return usage_error(kUsage, std::format("unexpected argument '{}'", parsed.args->rest.front()));

    std::string output;
    if (auto out_opt = parsed.args->value("-o")) {
        if (out_opt->empty()) return usage_error(kUsage, "output path cannot be empty");
        output = std::string(*out_opt);
    }

    taroo::analysis::CleanOptions clean_options;
    clean_options.optimize = !parsed.args->has("--no-opt");
    clean_options.deobfuscate = !parsed.args->has("--no-deobfuscate");

    taroo::discover::DiscoveryOptions discover_options;
    discover_options.jump_tables.extent_scan = parsed.args->has("--extent-scan");

    auto pipe =
        taroo::recompile_file(parsed.args->path, clean_options, parsed.args->options, discover_options);
    if (!pipe) {
        std::println(stderr, "error: {}: {}", taroo::to_string(pipe.error().code),
                     pipe.error().message);
        return 1;
    }

    const bool emit_c = parsed.args->has("--c");
    auto text = emit_c ? pipe->emit_c(clean_options) : pipe->emit_ir(clean_options);
    if (!text) {
        std::println(stderr, "error: {}: {}", taroo::to_string(text.error().code),
                     text.error().message);
        return 1;
    }

    if (output.empty())
        std::print("{}", *text);
    else if (!write_file(output, *text))
        return 1;

    if (auto clean = pipe->lift_clean(clean_options)) {
        std::println(stderr, "{}: {} native functions, {} kept state-passing, {} failed",
                     pipe->image().name(), (*clean)->native.size(), (*clean)->state_kept.size(),
                     (*clean)->failed.size());
    }
    return 0;
}

} // namespace taroo::cli
