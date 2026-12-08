# taroo

> [!IMPORTANT]
> **Status: experimental / learning-focused.** taroo is a hands-on experimental
> binary lifting, recompilation, and devirtualization engine built to be read
> and learned from. Expect evolving APIs and unmodeled ISA corners as
> Architectura grows.

taroo turns **x86-64** and **AArch64** machine code (PE32+, ELF64, Mach-O, or
raw bytes) into LLVM 21 IR, recovers stack frames and calling conventions,
rewrites functions into clean native-signature IR (or C23), and can
symbolically devirtualize obfuscated VM handlers. It is written in C++23 and
built on three core projects:

- **[Architectura](https://github.com/valeria-org/architectura)**
  (`archsem-capi`, v0.2.0, C ABI 4.12): decodes each instruction into a typed
  register-transfer graph (RTL), computes per-instruction bit facts, and ships
  a reference interpreter (`archsem::Machine`) that taroo difftests against.
- **[bitwright](https://github.com/valeria-org/bitwright)** (`bitwright-ffi`,
  C ABI 2): simplifies bit-vector expressions, including mixed
  boolean-arithmetic (MBA) obfuscation, and verifies rewrites.
- **LLVM 21**: the IR, optimization pipeline, ELF/Mach-O object readers, and
  ORC `LLJIT` execution engine.

## Contents

- [Pipeline at a glance](#pipeline-at-a-glance)
- [Quickstart (5 minutes)](#quickstart-5-minutes)
- [Dependencies](#dependencies)
- [Building](#building)
- [Build options](#build-options)
- [Using taroo from C++ (`taroo::Pipeline`)](#using-taroo-from-c-taroopipeline)
- [Runnable beginner examples](#runnable-beginner-examples)
- [Running the tests and fuzzers](#running-the-tests-and-fuzzers)
- [Repository layout](#repository-layout)
- [Further reading](#further-reading)

---

## Pipeline at a glance

Each stage is a small static library under `src/` with public headers under
`include/taroo/` (see [ARCHITECTURE.md](ARCHITECTURE.md) for the full tour):

1. **Load (`taroo::image`)**: parse PE32+ (self-contained), ELF64, Mach-O (thin
   or universal), or raw bytes into an immutable, LLVM-free `BinaryImage`.
2. **Decode (`taroo::sem`, `taroo::arch`)**: lift instructions into Architectura
   RTL fragments and bit-level known/demanded facts, mapped onto a canonical
   `RegisterFile` and centralized `Abi` tables.
3. **Discover (`taroo::discover`)**: recover function CFGs in parallel,
   resolve jump tables, decode SEH / C++ / Itanium unwind handlers, and infer
   `noreturn` functions.
4. **Lift (`taroo::lift`)**: translate RTL fragments and CFGs into
   state-passing LLVM IR (`ptr @sub(ptr noalias %state, ptr %mem)`).
5. **Analyze & Clean (`taroo::analysis`)**: run stack-pointer analysis,
   non-escaping stack promotion, interprocedural ABI/signature recovery, and
   `lift_clean` to emit native-signature LLVM IR (plus optional C23 via
   `emit_c`).
6. **Devirtualize (`taroo::devirt`, optional)**: recover obfuscated/VM handler
   regions, partially/symbolically evaluate them over a byte-addressed
   `ByteStore`, and recover guest CFGs and block transfer functions.
7. **Verify (`taroo::testing`)**: ORC JIT differential tests comparing lifted
   instructions, functions, clean IR, and randomized generated C programs
   against `archsem::Machine`.

---

## Quickstart (5 minutes)

Everything lives behind one unified `taroo` CLI (`build/<preset>/tools/taroo`):

```bash
T=build/linux-release/tools/taroo   # on Windows: build\release\tools\taroo.exe

# Check linked versions and run an LLVM self-test
$T version

# Decode one x86-64 instruction into RTL + Architectura bit facts
$T disasm --bit-facts --drop-flags x86-64 31 c0   # xor eax, eax
$T disasm x86-64 48 01 d8                         # add rax, rbx
$T lift   x86-64 48 01 d8                         # state-passing LLVM IR

# Simplify an MBA expression with bitwright
$T simplify --width 64 --deobfuscate "(x ^ y) + 2 * (x & y)"

# Inspect, discover, analyze, and recompile a binary in one step
$T info target.so --all
$T discover target.so --list
$T analyze target.so --dot callgraph.dot
$T recompile target.so -o clean.ll                # clean native LLVM IR
$T recompile target.so --c -o clean.c             # scalar C23 output

# Differential-test against Architectura's reference machine
$T difftest x86-64 --random 10000 --states 4
$T cleantest target.so
$T analysis-difftest --seed 1 --cases 4
```

Every subcommand accepts `--help` (or `taroo help <command>`) and supports both
`--flag value` and `--flag=value`. See [docs/CLI.md](docs/CLI.md) for the
complete reference.

---

## Dependencies

| Dependency | Version | Notes |
| --- | --- | --- |
| CMake | 3.28+ | Uses the Ninja generator (configured by `CMakePresets.json`). |
| Ninja | recent | |
| Clang / LLD | 21 | `clang-cl` + `lld-link` on Windows; `clang`/`clang++` + `lld` on Linux. Tests also cross-compile fixtures with `clang` and LLD. |
| LLVM | 21.x | Development package (`LLVM_DIR`). Tests also use `llvm-lipo`, `llvm-objcopy`, and off Windows `llvm-dlltool`. |
| Rust & Cargo | 1.100+ | Builds `archsem-capi` and `bitwright-ffi`. |
| Git | any | CMake fetches Architectura, bitwright, and GoogleTest via `FetchContent`. |
| Z3 | optional | Solver-checked constant proofs (`-DTAROO_WITH_Z3=ON`). Without it, 4 solver tests skip. |
| MinGW GCC | optional | `x86_64-w64-mingw32-gcc` builds 1 optional loader fixture; skips when absent. |

CMake pins Architectura at v0.2.0 (`2cec6a58`, C ABI 4.12) and bitwright at
`v0.32.37` (C ABI 2). To build against local checkouts, pass
`-DARCHSEM_DIR=<path>` or `-DBITWRIGHT_DIR=<path>`.

---

## Building

### Windows (`clang-cl` + static `/MT`, no-RTTI LLVM 21)

From a Visual Studio Developer PowerShell with `clang-cl`, `lld-link`, `ninja`,
`cargo`, and `git` on `PATH` (pass `-DLLVM_DIR=<llvm>/lib/cmake/llvm` if LLVM
is not auto-discovered):

```powershell
cmake --preset release
cmake --build --preset release
ctest --preset release --output-on-failure
```

`release` builds `RelWithDebInfo` (matching the static `/MT`,
`_ITERATOR_DEBUG_LEVEL=0`, no-RTTI LLVM 21 build). The `debug` preset keeps the
same CRT settings with debug info and lower optimization.

### Linux (`clang-21` + LLD)

```bash
sudo apt install cmake ninja-build git clang-21 lld-21 llvm-21-dev
# Ensure rustc/cargo >= 1.100 (or pass -DTAROO_RUST_TOOLCHAIN=1.100.0)
cmake --preset linux-release
cmake --build --preset linux-release
ctest --preset linux-release --output-on-failure
```

If Clang is installed as unversioned `clang`/`clang++`, pass
`-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++`.

---

## Build options

| Option | Default | Effect |
| --- | --- | --- |
| `TAROO_BUILD_TESTS` | `ON` | Build `taroo-tests`, cross-compiled fixtures, and CTest checks. |
| `TAROO_BUILD_EXAMPLES` | `ON` | Build the runnable beginner examples in `examples/`. |
| `TAROO_BUILD_DEVIRT` | `ON` | Build `taroo_devirt`, devirt tests, and `vm*` CLI subcommands. Set `OFF` for a leaner core lifter/recompiler build. |
| `TAROO_BUILD_FUZZERS` | `OFF` | Build Clang + ASan libFuzzer harnesses (`fuzz_elf`, `fuzz_coff`, `fuzz_macho`) for `src/image/`. |
| `TAROO_WITH_BITWRIGHT` | `ON` | Link bitwright for MBA simplification and symbolic devirt evaluation. |
| `TAROO_WITH_Z3` | `OFF` | Link Z3 for solver-checked constant proofs (`taroo vmeval --prove-constants`). |
| `TAROO_RUST_TOOLCHAIN` | empty | Override rustup toolchain for Cargo builds (e.g. `1.100.0`). |
| `TAROO_CARGO_PROFILE` | `release` | Cargo build profile for `archsem-capi` and `bitwright-ffi`. |
| `ARCHSEM_DIR` / `BITWRIGHT_DIR` | empty | Use local checkouts instead of `FetchContent`. |
| `LLVM_DIR` | auto | Path to LLVM 21's `lib/cmake/llvm`. |

---

## Using taroo from C++ (`taroo::Pipeline`)

Every public API returns `taroo::Result<T>` (`std::expected<T, taroo::Error>`),
so no exception crosses into caller code or LLVM. For most workflows,
`taroo::Pipeline` (in `<taroo/pipeline.hpp>`) owns every stage in the right
lifetime order and satisfies prerequisites automatically:

```cpp
#include "taroo/pipeline.hpp"

#include <print>

int main() {
    auto pipe = taroo::recompile_file("sample.dll");
    if (!pipe) {
        std::println(stderr, "error: {}", pipe.error().message);
        return 1;
    }

    // Inspect recovered signatures or emit clean LLVM IR / C23:
    auto ir = pipe->emit_ir();
    if (ir) std::print("{}", *ir);
}
```

Lower-level stage headers (`taroo/image/loader.hpp`, `taroo/sem/lifter.hpp`,
`taroo/discover/program.hpp`, `taroo/lift/translator.hpp`,
`taroo/analysis/clean.hpp`, `taroo/devirt/guest_cfg.hpp`) remain directly
usable when you want fine-grained control. Link against the `taroo::*` CMake
targets in `src/CMakeLists.txt`.

---

## Runnable beginner examples

Built into `build/<preset>/examples/` when `TAROO_BUILD_EXAMPLES=ON` (and
verified as CTest smoke tests):

| Example | What it demonstrates |
| --- | --- |
| [01_lift_instruction.cpp](examples/01_lift_instruction.cpp) | Decode a single x86-64 instruction with Architectura, inspect its RTL and bit facts, and lift it to optimized LLVM IR. |
| [02_inspect_and_discover.cpp](examples/02_inspect_and_discover.cpp) | Load a binary into `BinaryImage`, print segments/exports/imports, run `discover_program`, and list recovered function signatures. |
| [03_recompile_and_jit.cpp](examples/03_recompile_and_jit.cpp) | Recompile a binary with `taroo::Pipeline`, move the clean LLVM module into an ORC `LLJIT`, and call the recompiled native function directly (`sample_add(19, 23) = 42`). |
| [04_devirt_region.cpp](examples/04_devirt_region.cpp) | Recover an obfuscated handler region, recover a guest CFG, and print its summary and Graphviz DOT output (`TAROO_BUILD_DEVIRT=ON`). |

---

## Running the tests and fuzzers

```bash
ctest --preset release --output-on-failure
ctest --preset release -R "^JumpTables|^Loader"      # jump-table matrix + loader tests
ctest --preset release -R "AnalysisDifftest"         # randomized C differential tests
ctest --preset release -R "^Example\.|^cli\."        # examples + CLI smoke tests
```

To build and run the libFuzzer + ASan harnesses for the ELF, PE, and Mach-O
loaders (Clang required):

```bash
cmake -B build/fuzz -G Ninja -DTAROO_BUILD_FUZZERS=ON -DTAROO_BUILD_TESTS=OFF -DTAROO_BUILD_EXAMPLES=OFF
cmake --build build/fuzz --target fuzz_elf fuzz_coff fuzz_macho
./build/fuzz/tests/image/fuzz/fuzz_elf corpus_elf/ -max_total_time=600
```

---

## Repository layout

```text
taroo/
├── cmake/            CMake modules (LLVM, Cargo, Architectura, bitwright, Z3, flags)
├── docs/
│   ├── CLI.md        complete reference for the unified `taroo` CLI
│   └── DEVIRT.md     VM region lifting, symbolic evaluation, and guest-CFG recovery
├── examples/         4 standalone beginner C++23 walkthroughs (01..04)
├── include/taroo/    public headers, one directory per library (+ pipeline.hpp)
├── src/              libraries: core, image, arch, sem, expr, lift, discover,
│                     analysis, devirt (optional), testing
├── tools/taroo-cli/  unified `taroo` CLI split by command group under commands/
├── tests/            GoogleTest suite grouped by subsystem (core, image, lift,
│                     discover, analysis, devirt) + image/fuzz/ + fixtures/
├── ARCHITECTURE.md   stage-by-stage walkthrough of the codebase
└── CMakePresets.json Windows (`debug`, `release`) and Linux (`linux-debug`, `linux-release`)
```

---

## Further reading

- [ARCHITECTURE.md](ARCHITECTURE.md) — stage-by-stage map of every library,
  data structure, and file.
- [docs/CLI.md](docs/CLI.md) — every `taroo` subcommand, flag, and default.
- [docs/DEVIRT.md](docs/DEVIRT.md) — how VM handler recovery, symbolic
  evaluation, and guest-CFG construction work.
