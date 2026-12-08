# Beginner C++ Examples

The `examples/` directory contains four short, self-contained C++23 programs that walk up taroo's pipeline one layer at a time. They are built by default (`TAROO_BUILD_EXAMPLES=ON`) into `build/<preset>/examples/`.

## Overview

| Program | Source | What you will learn | Arguments |
| --- | --- | --- | --- |
| `example_01_lift_instruction` | [01_lift_instruction.cpp](01_lift_instruction.cpp) | Decode raw instruction bytes into Architectura RTL, query register bit facts (`BitDemand::drop_flags()`), and lift to state-passing LLVM IR. | *(none)* |
| `example_02_inspect_and_discover` | [02_inspect_and_discover.cpp](02_inspect_and_discover.cpp) | Open a PE/ELF/Mach-O binary with `taroo::Pipeline::load_file`, inspect segments/exports, discover functions, and print recovered prototypes. | `<binary-path>` |
| `example_03_recompile_and_jit` | [03_recompile_and_jit.cpp](03_recompile_and_jit.cpp) | Run `taroo::recompile_file` in one call, move the cleaned LLVM module into ORC `LLJIT`, and call the recompiled function directly. | `<binary-path> [export-name]` |
| `example_04_devirt_region` | [04_devirt_region.cpp](04_devirt_region.cpp) | Run `taroo::devirt::recover_guest_cfg` on a virtualized handler and export DOT + JSON *(built when `TAROO_BUILD_DEVIRT=ON`)*. | `<binary-path> [export-name]` |

---

## Building and running

Run all four examples automatically as CTest smoke tests:

```bash
# Linux (use `release` instead of `linux-release` on Windows)
cmake --preset linux-release
cmake --build --preset linux-release
ctest --preset linux-release -R "^Example\." --output-on-failure
```

Or run each executable directly against the compiled test fixtures:

**Linux (`build/linux-release/`)**

```bash
EX=build/linux-release/examples
FX=build/linux-release/tests/fixtures

$EX/example_01_lift_instruction
$EX/example_02_inspect_and_discover $FX/sample-x64.dll
$EX/example_03_recompile_and_jit    $FX/sample-x64.dll sample_add
$EX/example_04_devirt_region        $FX/vmflow-x64.dll vmflow_branch
```

**Windows (`build\release\`)**

```powershell
$ex = "build\release\examples"
$fx = "build\release\tests\fixtures"

& "$ex\example_01_lift_instruction.exe"
& "$ex\example_02_inspect_and_discover.exe" "$fx\sample-x64.dll"
& "$ex\example_03_recompile_and_jit.exe"    "$fx\sample-x64.dll" sample_add
& "$ex\example_04_devirt_region.exe"        "$fx\vmflow-x64.dll" vmflow_branch
```

---

## Expected output

**`example_02_inspect_and_discover sample-x64.dll`**

```text
sample-x64.dll: pe x86-64 (base=0x180000000, 6 segments, 3 exports)
Discovered 4 functions, 10 strings:
  0x180001000  sub_180001000             insns=2     frame=0     i32 sub_180001000(i64 rcx)
  0x180001010  sample_add                insns=2     frame=0     i32 sample_add(i64 rcx, i64 rdx)
  0x180001020  sample_use_table          insns=1     frame=0     i32 sample_use_table(i64 rcx)
  0x180001030  sample_nonleaf            insns=15    frame=64    i32 sample_nonleaf(i32 rcx)
```

**`example_03_recompile_and_jit sample-x64.dll sample_add`**

```text
Recompiled 4 native functions (0 kept state-passing, 0 failed).
JIT sample_add(19, 23) = 42
```

---

## Ideas to try next

- **Example 01**: Add your own byte array (for example, `sub rsp, 0x28`: `48 83 ec 28`) and compare `BitDemand::all()` vs `BitDemand::drop_flags()` to see which register reads only exist for flags.
- **Example 02**: Run it on `sample-a64.so` or one of your own `.dll`/`.so` binaries and inspect how `frame_bytes` and recovered `prototype` strings differ between `-O0` and `-O2` builds.
- **Example 03**: Swap `pipe->take_clean()` for `pipe->emit_c()` to print C23 source code for `sample_add` and `sample_nonleaf` instead of JIT-compiling the LLVM IR.
- **Example 04**: Try changing `GuestRecoveryOptions` or running `taroo vmcfg` with `--tree-dot` / `--semantics` to inspect symbolic path expressions on `vmflow-x64.dll`.
