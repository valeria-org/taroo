# Examples & Applications Overview

`examples/` contains **eight progressive C++23 programs**:

- **Foundations (01–04):** focused single-stage walkthroughs showing how to call `taroo::sem`, `taroo::lift`, `taroo::Pipeline`, ORC `LLJIT`, and `taroo::devirt`.
- **End-to-End Applications (05–08):** complete standalone tools combining multiple stages — automated MBA deobfuscation + JIT equivalence checking, a static binary audit report generator, cross-architecture AArch64 → host execution, and a 3-tier differential test harness.

---

## Program Catalog

| # | Executable | Focus | Default Fixture |
| --- | --- | --- | --- |
| **01** | `example_01_lift_instruction` | Decode x86-64 & AArch64 bytes into RTL, bit facts, and LLVM IR | *(built-in bytes)* |
| **02** | `example_02_inspect_and_discover` | Inspect `BinaryImage`, discover CFGs, print recovered prototypes | `sample-x64.dll` |
| **03** | `example_03_recompile_and_jit` | One-call `taroo::recompile_file` → ORC `LLJIT` native execution | `sample-x64.dll` |
| **04** | `example_04_devirt_region` | Recover VM handler `GuestCfg` + Graphviz DOT & JSON *(devirt ON)* | `vmflow-x64.dll` |
| **05** | `example_05_deobfuscate_and_verify` | Measure MBA/opaque-predicate reduction + C23 + ORC JIT verification | `obf-x64.dll` |
| **06** | `example_06_binary_audit_report` | Full audit report: provenance, ABI deviations, strings, DOT/JSON export | `program-x64.dll` |
| **07** | `example_07_cross_arch_recompile` | Lift AArch64 binary, emit portable C23, and JIT-run on the host CPU | `sample-a64.dll` |
| **08** | `example_08_custom_difftest_harness` | Run instruction, whole-function, and clean-IR differential tests | `sample-x64.dll` |

---

## Building and running

All examples build automatically (`TAROO_BUILD_EXAMPLES=ON`) and have CTest smoke tests (`Example.*`):

=== "Linux (`linux-release`)"

    ```bash
    cmake --preset linux-release
    cmake --build --preset linux-release
    ctest --preset linux-release -R "^Example\." --output-on-failure
    ```

    Run manually:

    ```bash
    EX=build/linux-release/examples
    FX=build/linux-release/tests/fixtures

    $EX/example_05_deobfuscate_and_verify $FX/obf-x64.dll
    $EX/example_06_binary_audit_report    $FX/program-x64.dll --out-dir out/audit
    $EX/example_07_cross_arch_recompile  $FX/sample-a64.dll
    $EX/example_08_custom_difftest_harness $FX/sample-x64.dll
    ```

=== "Windows (`release`)"

    ```powershell
    cmake --preset release
    cmake --build --preset release
    ctest --preset release -R "^Example\." --output-on-failure
    ```

    Run manually:

    ```powershell
    $ex = "build\release\examples"
    $fx = "build\release\tests\fixtures"

    & "$ex\example_05_deobfuscate_and_verify.exe" "$fx\obf-x64.dll"
    & "$ex\example_06_binary_audit_report.exe"    "$fx\program-x64.dll" --out-dir out\audit
    & "$ex\example_07_cross_arch_recompile.exe"  "$fx\sample-a64.dll"
    & "$ex\example_08_custom_difftest_harness.exe" "$fx\sample-x64.dll"
    ```

Continue to [Foundations (01–04)](foundations.md) or jump straight to [End-to-End Applications (05–08)](applications.md).
