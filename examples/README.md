# Beginner C++ Examples & Showcase Applications

The `examples/` directory contains eight self-contained C++23 programs built automatically when `TAROO_BUILD_EXAMPLES=ON`:

- **Foundations (`01`–`04`)**: concise 40–85 line walkthroughs focused on one stage each.
- **End-to-End Applications (`05`–`08`)**: full multi-stage tools demonstrating MBA deobfuscation + JIT equivalence verification, static binary auditing with DOT/JSON export, cross-architecture ARM64 → host recompilation, and custom multi-tier differential testing.

---

## Overview

### Foundations (`01`–`04`)

| Target | Source | What you will learn | Arguments |
| --- | --- | --- | --- |
| `example_01_lift_instruction` | [01_lift_instruction.cpp](01_lift_instruction.cpp) | Decode raw bytes into Architectura RTL, query register bit facts (`BitDemand::drop_flags()`), and lift to LLVM IR. | *(none)* |
| `example_02_inspect_and_discover` | [02_inspect_and_discover.cpp](02_inspect_and_discover.cpp) | Open a binary with `taroo::Pipeline::load_file`, inspect segments/exports, discover functions, and print prototypes. | `<binary-path>` |
| `example_03_recompile_and_jit` | [03_recompile_and_jit.cpp](03_recompile_and_jit.cpp) | Run `taroo::recompile_file` in one call, move the cleaned LLVM module into ORC `LLJIT`, and call `sample_add(19, 23) = 42`. | `<binary-path> [export-name]` |
| `example_04_devirt_region` | [04_devirt_region.cpp](04_devirt_region.cpp) | Run `taroo::devirt::recover_guest_cfg` on a virtualized handler and export DOT + JSON *(built when `TAROO_BUILD_DEVIRT=ON`)*. | `<binary-path> [export-name]` |

### End-to-End Applications (`05`–`08`)

| Target | Source | What it demonstrates | Arguments |
| --- | --- | --- | --- |
| `example_05_deobfuscate_and_verify` | [05_deobfuscate_and_verify.cpp](05_deobfuscate_and_verify.cpp) | Measure per-function MBA/opaque-predicate IR reduction via bitwright, emit C23, and verify plain vs deobfuscated equality in ORC `LLJIT`. | `<binary-path>` |
| `example_06_binary_audit_report` | [06_binary_audit_report.cpp](06_binary_audit_report.cpp) | Produce a structured static audit report (provenance, ABI deviations, jump tables, string xrefs) + optional JSON/DOT export. | `<binary-path> [--out-dir <dir>]` |
| `example_07_cross_arch_recompile` | [07_cross_arch_recompile.cpp](07_cross_arch_recompile.cpp) | Lift an AArch64 binary (`sample-a64.dll`), inspect ARM64 disassembly, emit C23, and JIT-execute the functions natively on your host CPU. | `<foreign-binary-path>` |
| `example_08_custom_difftest_harness` | [08_custom_difftest_harness.cpp](08_custom_difftest_harness.cpp) | Combine instruction-level, whole-function, and clean-IR differential tests against Architectura's `archsem::Machine`. | `<binary-path>` |

---

## Building and running

Run all 8 examples automatically as CTest smoke tests:

```bash
# Linux (use `release` instead of `linux-release` on Windows)
cmake --preset linux-release
cmake --build --preset linux-release
ctest --preset linux-release -R "^Example\." --output-on-failure
```

Or run them directly against the compiled test fixtures:

**Linux (`build/linux-release/`)**

```bash
EX=build/linux-release/examples
FX=build/linux-release/tests/fixtures

$EX/example_01_lift_instruction
$EX/example_02_inspect_and_discover    $FX/sample-x64.dll
$EX/example_03_recompile_and_jit       $FX/sample-x64.dll sample_add
$EX/example_04_devirt_region           $FX/vmflow-x64.dll vmflow_branch
$EX/example_05_deobfuscate_and_verify  $FX/obf-x64.dll
$EX/example_06_binary_audit_report     $FX/program-x64.dll --out-dir out/audit
$EX/example_07_cross_arch_recompile    $FX/sample-a64.dll
$EX/example_08_custom_difftest_harness $FX/sample-x64.dll
```

**Windows (`build\release\`)**

```powershell
$ex = "build\release\examples"
$fx = "build\release\tests\fixtures"

& "$ex\example_01_lift_instruction.exe"
& "$ex\example_02_inspect_and_discover.exe"    "$fx\sample-x64.dll"
& "$ex\example_03_recompile_and_jit.exe"       "$fx\sample-x64.dll" sample_add
& "$ex\example_04_devirt_region.exe"           "$fx\vmflow-x64.dll" vmflow_branch
& "$ex\example_05_deobfuscate_and_verify.exe"  "$fx\obf-x64.dll"
& "$ex\example_06_binary_audit_report.exe"     "$fx\program-x64.dll" --out-dir out\audit
& "$ex\example_07_cross_arch_recompile.exe"    "$fx\sample-a64.dll"
& "$ex\example_08_custom_difftest_harness.exe" "$fx\sample-x64.dll"
```

---

## Sample Output Highlights

**`example_05_deobfuscate_and_verify obf-x64.dll`**

```text
=== Deobfuscation Instruction Count Reduction ===
function            before   after    delta
ob_add_mba               6       3       -3
ob_loop                 50      25      -25
ob_sub_mba               6       2       -4
...
=== ORC JIT Behavioral Verification ===
Verified all 5 input pairs across add/sub/xor/and/opaque/loop: 100% match.
```

**`example_07_cross_arch_recompile sample-a64.dll`**

```text
Guest binary: sample-a64.dll (pe aarch64)
Host target:  x86_64-pc-windows-msvc
...
=== Native Host Execution ===
  sample_add(19, 23)   = 42  (expected 42)
  sample_use_table(14) = 42  (expected 42)
  sample_nonleaf(7)    = 505 (expected 505)
```

---

## Ideas to try next

- **Examples 01–04**: Try adding `sub rsp, 0x28` (`48 83 ec 28`) to Example 01 to compare `BitDemand::all()` vs `BitDemand::drop_flags()`, or emit C23 directly with `pipe->emit_c()` in Example 03.
- **Example 05**: Compile your own `.c` file with MBA identities or opaque predicates (`clang -shared -O1`) and verify whether bitwright collapses every identity to the baseline instruction count.
- **Example 06**: Pass `--out-dir audit_out` and render `callgraph.dot` or `largest.cfg.dot` with `dot -Tsvg callgraph.dot -o callgraph.svg`.
- **Example 07**: Pass `sample-a64.so` (ELF AArch64) instead of `sample-a64.dll` and observe the shared-architecture C23 output.
- **Example 08**: Swap `taroo::testing::random_candidates(Arch::X86_64, ...)` seed/count to stress new instruction families.
