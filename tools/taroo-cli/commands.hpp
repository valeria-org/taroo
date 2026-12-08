#pragma once

// Subcommand entry-point declarations for the unified taroo CLI, grouped by
// implementation module under tools/taroo-cli/commands/.

#include <span>

namespace taroo::cli {

// Inspect (commands/inspect.cpp)
int cmd_version(std::span<char *const> args);
int cmd_info(std::span<char *const> args);
int cmd_disasm(std::span<char *const> args);
int cmd_cfg(std::span<char *const> args);
int cmd_state(std::span<char *const> args);
int cmd_regcheck(std::span<char *const> args);
int cmd_simplify(std::span<char *const> args);

// Discover & Analyze (commands/discover.cpp)
int cmd_discover(std::span<char *const> args);
int cmd_analyze(std::span<char *const> args);

// Lift & Recompile (commands/lift.cpp)
int cmd_lift(std::span<char *const> args);
int cmd_lift_fn(std::span<char *const> args);
int cmd_lift_program(std::span<char *const> args);
int cmd_lift_clean(std::span<char *const> args);
int cmd_optstats(std::span<char *const> args);
int cmd_ir_clean(std::span<char *const> args);
int cmd_ir_to_c(std::span<char *const> args);
int cmd_recompile(std::span<char *const> args);

// Differential Testing (commands/test.cpp)
int cmd_difftest(std::span<char *const> args);
int cmd_fndifftest(std::span<char *const> args);
int cmd_cleantest(std::span<char *const> args);
int cmd_analysis_difftest(std::span<char *const> args);

#if TAROO_HAS_DEVIRT
// Devirtualize (commands/devirt.cpp)
int cmd_vmregion(std::span<char *const> args);
int cmd_vmlift(std::span<char *const> args);
int cmd_vmeval(std::span<char *const> args);
int cmd_vmcfg(std::span<char *const> args);
#endif

} // namespace taroo::cli
