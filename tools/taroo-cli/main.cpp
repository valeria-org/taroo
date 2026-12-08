// Unified taroo command-line driver: prints grouped top-level help and
// dispatches every subcommand to its module under tools/taroo-cli/commands/.

#include "commands.hpp"

#include <llvm/ADT/StringRef.h>
#include <llvm/Support/Signals.h>

#include <cstddef>
#include <cstdio>
#include <print>
#include <span>
#include <string_view>

namespace {

struct Command {
    std::string_view group;
    std::string_view name;
    std::string_view summary;
    int (*run)(std::span<char *const>);
};

constexpr Command kCommands[] = {
    // Inspect
    {"Inspect", "version", "Show linked LLVM, archsem, and bitwright versions", taroo::cli::cmd_version},
    {"Inspect", "info", "Inspect binary format, segments, imports, exports, and seeds", taroo::cli::cmd_info},
    {"Inspect", "disasm", "Decode raw hex instruction bytes into semantic RTL", taroo::cli::cmd_disasm},
    {"Inspect", "cfg", "Discover and display one native function's CFG", taroo::cli::cmd_cfg},
    {"Inspect", "state", "Show the LLVM State struct register layout", taroo::cli::cmd_state},
    {"Inspect", "regcheck", "Audit lifted register accesses against the register file", taroo::cli::cmd_regcheck},
    {"Inspect", "simplify", "Simplify a bit-vector expression with bitwright", taroo::cli::cmd_simplify},

    // Discover & Analyze
    {"Discover & Analyze", "discover", "Discover all functions, jump tables, and unwind handlers", taroo::cli::cmd_discover},
    {"Discover & Analyze", "analyze", "Recover signatures, stack frames, xrefs, and call graphs", taroo::cli::cmd_analyze},

    // Lift & Recompile
    {"Lift & Recompile", "recompile", "Recompile a binary to clean LLVM IR or C23 in one step", taroo::cli::cmd_recompile},
    {"Lift & Recompile", "lift", "Lift raw hex instruction bytes to state-passing LLVM IR", taroo::cli::cmd_lift},
    {"Lift & Recompile", "lift-fn", "Lift one native function to state-passing LLVM IR", taroo::cli::cmd_lift_fn},
    {"Lift & Recompile", "lift-program", "Lift a whole binary to state-passing LLVM IR or bitcode", taroo::cli::cmd_lift_program},
    {"Lift & Recompile", "lift-clean", "Lift a whole binary to clean native-signature LLVM IR", taroo::cli::cmd_lift_clean},
    {"Lift & Recompile", "optstats", "Measure LLVM IR size before and after -O2 and ABI flags", taroo::cli::cmd_optstats},
    {"Lift & Recompile", "ir-clean", "Run -O2, MBA rewrites, and predicate proofs on an .ll file", taroo::cli::cmd_ir_clean},
    {"Lift & Recompile", "ir-to-c", "Emit fail-closed C23 source from clean scalar LLVM IR", taroo::cli::cmd_ir_to_c},

#if TAROO_HAS_DEVIRT
    // Devirtualize
    {"Devirtualize", "vmregion", "Recover the bounded static native CFG of a VM handler", taroo::cli::cmd_vmregion},
    {"Devirtualize", "vmlift", "Lift a VM handler region to LLVM IR with concrete state", taroo::cli::cmd_vmlift},
    {"Devirtualize", "vmeval", "Partially/symbolically evaluate VM handlers and explore paths", taroo::cli::cmd_vmeval},
    {"Devirtualize", "vmcfg", "Recover a virtualized function's guest CFG and block semantics", taroo::cli::cmd_vmcfg},
#endif

    // Differential Testing
    {"Differential Testing", "difftest", "Differential-test lifted instructions against archsem", taroo::cli::cmd_difftest},
    {"Differential Testing", "fndifftest", "Differential-test lifted functions against archsem", taroo::cli::cmd_fndifftest},
    {"Differential Testing", "cleantest", "Differential-test clean IR against the state-passing lift", taroo::cli::cmd_cleantest},
    {"Differential Testing", "analysis-difftest", "Run randomized C differential tests over analysis & lifting", taroo::cli::cmd_analysis_difftest},
};

const Command *find_command(std::string_view name) {
    for (const auto &cmd : kCommands)
        if (cmd.name == name) return &cmd;
    return nullptr;
}

void print_usage(std::FILE *out) {
    std::println(out, "taroo - binary lifter, deobfuscator, and devirtualizer");
    std::println(out, "");
    std::println(out, "usage: taroo <command> [options] [args...]");
    std::println(out, "       taroo <command> --help");
    std::println(out, "       taroo help [<command>]");
    std::string_view current_group;
    for (const auto &cmd : kCommands) {
        if (cmd.group != current_group) {
            current_group = cmd.group;
            std::println(out, "\n{}:", current_group);
        }
        std::println(out, "  {:<18} {}", cmd.name, cmd.summary);
    }
    std::println(out, "\nRun 'taroo <command> --help' for command-specific options.");
}

} // namespace

int main(int argc, char **argv) {
    llvm::sys::PrintStackTraceOnErrorSignal(argv[0]);
    if (argc < 2) {
        print_usage(stderr);
        return 2;
    }

    const std::string_view command = argv[1];
    std::span<char *const> rest(argv + 2, static_cast<std::size_t>(argc - 2));

    if (command == "--help" || command == "-h") {
        print_usage(stdout);
        return 0;
    }
    if (command == "help") {
        if (rest.empty()) {
            print_usage(stdout);
            return 0;
        }
        if (rest.size() == 1) {
            if (const auto *cmd = find_command(rest[0])) {
                char help_flag[] = "--help";
                char *const help_args[] = {help_flag};
                return cmd->run(help_args);
            }
            std::println(stderr, "error: unknown command '{}'\n", rest[0]);
        } else {
            std::println(stderr, "error: too many arguments to 'help'\n");
        }
        print_usage(stderr);
        return 2;
    }

    if (const auto *cmd = find_command(command)) return cmd->run(rest);

    std::println(stderr, "error: unknown command '{}'\n", command);
    print_usage(stderr);
    return 2;
}
