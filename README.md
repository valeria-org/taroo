# taroo

> [!IMPORTANT]
> **Status: proof of concept.** taroo is a research project. It explores how
> far [Architectura](https://github.com/valeria-org/architectura)'s formal
> machine-code semantics can drive LLVM 21 for binary lifting, deobfuscation
> and static devirtualization. Expect rough edges, unmodelled corner cases and
> breaking changes.

taroo turns x86-64 and AArch64 machine code into LLVM IR, cleans that IR up,
and recovers what obfuscated or virtualized code actually computes. It is
written in C++23 and built on three projects:

- **[Architectura](https://github.com/valeria-org/architectura)**
  (`archsem-capi`): decodes each instruction into a small typed dataflow graph
  (RTL) and provides a reference interpreter that taroo is tested against.
- **[bitwright](https://github.com/valeria-org/bitwright)** (`bitwright-ffi`):
  simplifies bit-vector expressions, including mixed boolean-arithmetic (MBA)
  obfuscation, and checks that two pieces of IR are equivalent.
- **LLVM 21**: the IR, the optimizer, the PE/ELF/Mach-O parsers and the JIT.

## Contents

- [What taroo does](#what-taroo-does)
- [Dependencies](#dependencies)
- [Building on Windows](#building-on-windows)
- [Building on Linux](#building-on-linux)
- [Build options](#build-options)
- [Running the tests](#running-the-tests)
- [First steps](#first-steps)
- [Using taroo as a library](#using-taroo-as-a-library)
- [Repository layout](#repository-layout)
- [Further reading](#further-reading)

---

## What taroo does

taroo works as a pipeline. Each stage is a library under `src/` with its
public header under `include/taroo/`.
[ARCHITECTURE.md](ARCHITECTURE.md) walks through the stages one at a time.

1. **Load** a PE, ELF or Mach-O file (or raw bytes) into a `BinaryImage`:
   segments, symbols, imports, exports, relocations and likely function starts.
2. **Decode** each instruction with Architectura into RTL.
3. **Discover** the functions of the program, their control-flow graphs, jump
   tables and exception handlers.
4. **Lift** each function to LLVM IR. Registers live in a `State` struct and
   guest memory is reached through runtime calls, so LLVM can optimize freely.
5. **Analyze** the lifted program: stack frames, calling conventions,
   prototypes. Then rewrite it into *clean* IR with native function
   signatures, which can be recompiled.
6. **Devirtualize** code protected by a virtualizing obfuscator: lift each VM
   handler as a region, evaluate it symbolically, and rebuild the guest
   program the VM runs.
7. **Test** every step against Architectura's reference interpreter by running
   the lifted IR under LLVM's ORC JIT.

The two main uses are whole-program lifting (stages 1 to 5) and
devirtualization (stages 1, 2 and 6). Stage 7 checks both.

---

## Dependencies

| Dependency | Version | Notes |
| --- | --- | --- |
| CMake | 3.28 or newer | Use the Ninja generator (the presets do). |
| Ninja | any recent | |
| Clang | 21 | `clang-cl` on Windows, `clang`/`clang++` on Linux. The tests also need `clang` to cross-compile their fixtures. |
| LLD | 21 | `lld-link`, `ld.lld` and `ld64.lld`, for the test fixtures. |
| LLVM | 21.x | The development package (CMake config files). The tests also use `llvm-lipo` and `llvm-objcopy`, and off Windows `llvm-dlltool`. |
| Rust and Cargo | 1.100 or newer | Builds Architectura and bitwright. CMake checks the version. |
| Git | any | CMake fetches Architectura, bitwright and GoogleTest. |
| Python 3 | 3.9 or newer | Only for the `devirt.*` tests and the scripts in `tools/`. Standard library only. |
| OpenSSL (`libcrypto`) | optional, Linux | Streaming SHA-256 for inputs of 512 MiB and more. Without it, one test skips. |
| Z3 | optional | Solver-checked constants (`-DTAROO_WITH_Z3=ON`). Without it, four tests skip. |
| MinGW GCC | optional, Linux | `x86_64-w64-mingw32-gcc` builds one extra loader fixture; without it that test skips. |

CMake fetches Architectura at a pinned commit (`e3642f337ab3`, C ABI 4.11)
and bitwright at a pinned release (`v0.32.37`, C ABI 2). It then builds both
with Cargo. To build against local checkouts, set `ARCHSEM_DIR` or
`BITWRIGHT_DIR`.

---

## Building on Windows

taroo on Windows uses `clang-cl` and `lld-link` with a **static (`/MT`),
Release, no-RTTI LLVM 21**. You also need Visual Studio's C++ build tools,
the Windows SDK and the DIA SDK; CMake finds `diaguids.lib` through
`vswhere`.

1. Put `clang-cl`, `lld-link`, `ninja`, `cargo` and `git` on `PATH`. If CMake
   cannot find LLVM, add `-DLLVM_DIR=<llvm>/lib/cmake/llvm` to the configure
   command.
2. From a Developer PowerShell, configure, build and test:

   ```powershell
   cmake --preset release
   cmake --build --preset release
   ctest --preset release
   ```

   `release` is `RelWithDebInfo`. The `debug` preset works the same way. It
   still links the static release C runtime (`/MT`, `_ITERATOR_DEBUG_LEVEL=0`)
   so that every library matches the prebuilt LLVM.

The programs end up in `build\release\tools\`.

---

## Building on Linux

These steps were tested on Ubuntu with the distribution's LLVM 21 packages.

1. Install the tools. On Debian or Ubuntu:

   ```bash
   sudo apt install cmake ninja-build git python3 clang-21 lld-21 llvm-21-dev libssl-dev
   ```

   Then install Rust with [rustup](https://rustup.rs).

2. Make sure Cargo is new enough:

   ```bash
   cargo --version
   ```

   If it is older than 1.100, update it with `rustup update`. You can also
   keep your default toolchain and point taroo at a newer one: run
   `rustup toolchain install 1.100.0`, then add
   `-DTAROO_RUST_TOOLCHAIN=1.100.0` to the configure command below.

3. Configure, build and test:

   ```bash
   cmake --preset linux-release
   cmake --build --preset linux-release
   ctest --preset linux-release
   ```

   The `linux-release` preset uses `clang-21`/`clang++-21`, links with LLD
   and builds into `build/linux-release`. `linux-debug` is the debug variant.
   If your compiler is installed as plain `clang`/`clang++`, override it:

   ```bash
   cmake --preset linux-release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++
   ```

The programs end up in `build/linux-release/tools/`. A full build from scratch
compiles Architectura's semantics with Cargo and takes a few minutes on a
many-core machine.

macOS has no preset. Configure it like Linux, but without a preset: pass
`-G Ninja`, the compilers and `-DLLVM_DIR` yourself.

---

## Build options

| Option | Default | Effect |
| --- | --- | --- |
| `TAROO_BUILD_TESTS` | `ON` | Build the test suite and its fixtures. |
| `TAROO_WITH_BITWRIGHT` | `ON` | Link bitwright. `OFF` builds without MBA simplification and symbolic evaluation. |
| `TAROO_WITH_Z3` | `OFF` | Link Z3 for solver-checked constants (`taroo vmeval --prove-constants`). |
| `TAROO_RUST_TOOLCHAIN` | empty | rustup toolchain for the Rust dependencies, for example `1.100.0`. Empty uses your default. |
| `TAROO_CARGO_PROFILE` | `release` | Cargo profile for the Rust dependencies. |
| `ARCHSEM_DIR` / `BITWRIGHT_DIR` | empty | Use a local Architectura / bitwright checkout instead of fetching one. |
| `LLVM_DIR` | found automatically | LLVM 21's `lib/cmake/llvm` directory. |
| `TAROO_Z3_INCLUDE_DIR` / `TAROO_Z3_LIBRARY` | found automatically | Z3 header and library, with `TAROO_WITH_Z3=ON`. |
| `TAROO_DIAGUIDS_LIB` | found automatically | Windows only: the DIA SDK's `diaguids.lib`. |

---

## Running the tests

`ctest --preset <preset>` runs everything. The suite has three parts:

- **`taroo-tests`**, a GoogleTest binary built from `tests/*.cpp`. It runs over
  fixtures that CMake cross-compiles from `tests/fixtures/` for every format
  and architecture (ELF, PE and Mach-O, x86-64 and AArch64). This is why the
  tests need `clang`, all three LLD drivers and `llvm-lipo` on every platform.
- **`cli.*`**, smoke tests of the `taroo` command line.
- **`devirt.*`**, Python end-to-end tests of the devirtualization tools.

Some tests only run on Windows, because they run Win64 code natively. PE
fixtures that import from `kernel32.dll` or the MSVC runtime link the Windows
SDK's import libraries on Windows; elsewhere `llvm-dlltool` builds stand-ins
from `tests/fixtures/implib/*.def`, so the tests that only analyze them run
everywhere. A few tests skip themselves when an optional piece is missing:
Z3, a Windows system DLL, a corpus named by an environment variable, or an
instruction Architectura cannot lift yet.

Run a subset with `-R`:

```bash
ctest --preset linux-release -R "^cli\."                      # command-line smoke tests
ctest --preset linux-release -R "^devirt\."                   # Python pipeline tests
ctest --preset linux-release -R "Translator\.|CleanDifftest"  # JIT difftests
```

---

## First steps

These examples use the Linux paths; on Windows use `build\release\tools\`.

```bash
T=build/linux-release/tools

# What did taroo link against?
$T/taroo version

# Decode one instruction into Architectura's RTL, then lift it to LLVM IR.
$T/taroo disasm x86-64 48 01 d8          # add rax, rbx
$T/taroo lift x86-64 48 01 d8

# Simplify an MBA expression with bitwright.
$T/taroo simplify --width 64 --deobfuscate "(x ^ y) + 2 * (x & y)"

# Inspect a binary, discover its functions, and lift it.
$T/taroo info target.so --all
$T/taroo discover target.so --list
$T/taroo analyze target.so --json=facts.json --dot=callgraph.dot
$T/taroo lift-program target.so --promote-stack -o=state.ll
$T/taroo lift-clean target.so -o=clean.ll

# Check the lifter against the reference interpreter.
$T/taroo difftest x86-64 --random 10000 --states 4
$T/taroo fndifftest target.so --limit=200
$T/taroo cleantest target.so
```

Commands that load a file take their valued options with `=`
(`--limit=200`); the others use a space (`--width 64`).
[docs/CLI.md](docs/CLI.md) lists every command and option. The
devirtualization workflow (`vmregion`, `vmlift`, `vmeval`, `taroo-vmcfg` and
the Python lowering and proof scripts) is described in
[docs/DEVIRT_AND_PROOFS.md](docs/DEVIRT_AND_PROOFS.md).

---

## Using taroo as a library

Every public function returns `taroo::Result<T>`, which is
`std::expected<T, taroo::Error>`, so no exception crosses into your code or
into LLVM.

```cpp
#include "taroo/analysis/clean.hpp"
#include "taroo/analysis/facts.hpp"
#include "taroo/analysis/program_module.hpp"
#include "taroo/discover/program.hpp"
#include "taroo/image/loader.hpp"

#include <llvm/IR/LLVMContext.h>

auto image = taroo::image::load_file("sample.dll");             // 1. load
auto program = taroo::discover::discover_program(*image);        // 3. discover

llvm::LLVMContext context;
taroo::analysis::ProgramLiftOptions options;
options.analysis_markers = true;
auto lifted = taroo::analysis::lift_program(context, *program, options);  // 4. lift
auto facts = taroo::analysis::analyze(*program, *lifted->module);       // 5. analyze
auto clean = taroo::analysis::lift_clean(context, *program, facts);     //    clean IR
// clean->module now holds native-signature LLVM IR.
```

Link against the `taroo::*` CMake targets defined in `src/CMakeLists.txt`.

---

## Repository layout

```text
taroo/
├── cmake/            CMake modules: LLVM, Cargo, Architectura, bitwright, Z3, compiler flags
├── docs/
│   ├── CLI.md                 every command-line program and option
│   └── DEVIRT_AND_PROOFS.md   devirtualization, lowering and proof workflow
├── include/taroo/    public headers, one directory per library
├── src/              the libraries: core, image, arch, sem, expr, lift, discover, analysis, devirt, testing
├── tools/            command-line programs (taroo, taroo-vmcfg, ...) and Python scripts
├── tests/            GoogleTest suite, Python tests, fixture sources
├── ARCHITECTURE.md   how the pipeline works, stage by stage
└── CMakePresets.json Windows (debug, release) and Linux (linux-debug, linux-release) presets
```

The C++ programs in `tools/` are:

| Program | Purpose |
| --- | --- |
| `taroo` | Main CLI: disassemble, inspect, discover, lift, analyze, difftest, and lift VM handlers. |
| `taroo-vmcfg` | Recover a virtualized function's guest CFG and per-block semantics. |
| `taroo-vm-memory` | Replay saved block states to record ordered memory traces. |
| `taroo-irclean` | Simplify lowered IR (MBA, predicates) with checked rewrites. |
| `taroo-ir-to-c` | Emit C23 from clean scalar IR. |
| `taroo-vmpcheck` | Check lifted VM handlers against reference implementations. |

---

## Further reading

- [ARCHITECTURE.md](ARCHITECTURE.md): the pipeline stage by stage, with the
  key files and types of each stage.
- [docs/CLI.md](docs/CLI.md): every command, option and default.
- [docs/DEVIRT_AND_PROOFS.md](docs/DEVIRT_AND_PROOFS.md): the
  devirtualization workflow, the Python lowering and proof scripts, and their
  file formats.
