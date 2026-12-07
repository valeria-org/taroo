# taroo

> [!IMPORTANT]
> **Status: Proof of Concept.** `taroo` is a research project exploring how far [Architectura](https://github.com/valeria-org/architectura)'s machine-code semantics can drive LLVM 21 for binary lifting, deobfuscation, and static devirtualization. It is not a maintained or production-ready product; expect rough edges, unmodeled corner cases, and breaking changes. Many subsystems also carry extensive structured export and diagnostic metadata intended for downstream verification/tooling, which can make parts of the implementation verbose or dense to read.

`taroo` is a C++23 static binary analysis, lifting, deobfuscation, and devirtualization framework for **x86-64** and **AArch64** machine code. It consumes formal typed RTL instruction semantics from [**Architectura**](https://github.com/valeria-org/architectura) (`archsem-capi`), algebraic bit-vector rewriting and translation validation from [**bitwright**](https://github.com/valeria-org/bitwright) (`bitwright-ffi`), and optimization/codegen infrastructure from **LLVM 21**.

---

## Contents

- [Overview & Pipelines](#overview--pipelines)
- [Capabilities](#capabilities)
- [Dependencies & Toolchain](#dependencies--toolchain)
- [Building & Testing](#building--testing)
  - [Windows (`clang-cl` + `lld-link`)](#windows-clang-cl--lld-link)
  - [Linux & macOS](#linux--macos)
  - [CMake Configuration Options](#cmake-configuration-options)
  - [Running the Test Suite](#running-the-test-suite)
- [Quickstart & Common Workflows](#quickstart--common-workflows)
  - [1. Instruction Disassembly, RTL Inspection & Simplification](#1-instruction-disassembly-rtl-inspection--simplification)
  - [2. Whole-Program Discovery, Analysis & Clean Native Lifting](#2-whole-program-discovery-analysis--clean-native-lifting)
  - [3. Differential Testing Against Reference Semantics](#3-differential-testing-against-reference-semantics)
  - [4. Static Devirtualization, Lowering & Formal Verification](#4-static-devirtualization-lowering--formal-verification)
- [Tools Inventory](#tools-inventory)
- [C++ Library Overview](#c-library-overview)
- [Repository Layout & Documentation](#repository-layout--documentation)

---

## Overview & Pipelines

`taroo` is organized around two complementary static pipelines sharing a common image loader, register model, and semantics translation layer:

1. **Whole-Program Binary Lifting (`taroo::discover` → `taroo::lift` → `taroo::analysis`)**
   Loads PE32+, ELF64, Mach-O (including fat/universal binaries), or raw buffers; discovers functions, jump tables, and exception/unwind handlers with CFG closure checks; translates instructions to state-passing LLVM 21 IR; infers stack frames, cross-references, and calling-convention prototypes (`Win64`, `SysV64`, `AAPCS64`); and lowers eligible functions into **clean, native-signature LLVM IR** without `State` structs or guest-memory tokens—capable of recompiling and executing Win64 programs natively.
2. **Bounded Native-Region Recovery & Static Devirtualization (`taroo::devirt` + `tools/*.py`)**
   Recovers bounded static native CFGs up to computed transfers across obfuscated `call`/`ret` chains and opaque predicates; lifts handlers or regions with optional concrete bookkeeping registers and private stack windows; and symbolically evaluates the IR over a copy-on-write byte-addressed store (`ByteStore`) backed by `bitwright` bit-vector/IEEE-754 expression DAGs. Higher-level drivers reconstruct bytecode-dispatched guest CFGs, extract exact per-block transfer DAGs, lower them to runtime-checked LLVM IR or Clang C23, and discharge whole-function return, loop-induction, and Windows x64 ABI memory proofs via `bitwright tv`.

```mermaid
flowchart TD
    Bin["Binary Image<br/>(PE32+ / ELF64 / Mach-O / Raw)"] --> Loader["taroo::image<br/>Segments, Symbols, Relocs, Imports, Unwind"]
    Archsem["Architectura (archsem-capi)<br/>Instruction Decode & Typed RTL"] --> Sem["taroo::sem & taroo::arch<br/>Register File & Error-Safe RTL Facade"]

    Loader --> Disc["taroo::discover<br/>Worklist CFG, Jump Tables, SEH/FH3/FH4/LSDA"]
    Sem --> Disc
    Disc --> Lift["taroo::lift<br/>State-Passing LLVM 21 IR + Runtime Callbacks"]
    Lift --> Facts["taroo::analysis<br/>SP Lattice, Stack Promotion, Win64/SysV/AAPCS64 ABI"]
    Facts --> Clean["Clean Native LLVM IR<br/>Native Wrappers, @image Globals, MBA Simplification"]

    Loader --> Region["taroo::devirt::recover_region<br/>Bounded Static Native CFG"]
    Sem --> Region
    Region --> RegLift["taroo::devirt::lift_region<br/>Handler Cache, Stack Window, Carry-Loop & MBA Folding"]
    RegLift --> Eval["taroo::devirt::evaluate<br/>ByteStore + KnownBits + bitwright DAGs + Z3 Constants"]
    Eval --> GuestCFG["Guest CFG & Block Semantics<br/>taroo-vmcfg / taroo-vm-memory"]
    GuestCFG --> Lower["Checked LLVM IR / C23 & SMT Proofs<br/>lower_block_semantics.py / taroo-irclean / prove_*.py"]

    Lift -. "ORC LLJIT" .-> Diff["taroo::testing<br/>Instruction, Function & Clean-IR Difftests"]
    Clean -. "ORC LLJIT" .-> Diff
```

---

## Capabilities

| Subsystem | Highlights | Key Headers |
| --- | --- | --- |
| **Image Loading** | LLVM-free `BinaryImage` populated via `llvm::object` for **PE32+** (`x86-64`, `ARM64`, `ARM64EC`, `ARM64X`; separate ILT name vs. IAT slot tracking, delay-load imports, chained `.pdata` function chunks, GuardCF, TLS callbacks), **ELF64** (`PT_LOAD`, PLT/GOT resolution, `.init_array`, `.eh_frame`), **Mach-O** (64-bit thin & universal slices, exports trie, dyld rebase/chained fixups, `LC_FUNCTION_STARTS`), and **Raw** buffers. | `include/taroo/image/` |
| **Architectures & Semantics** | **x86-64** (GPRs, flags, `zmm0..31`, AVX-512 `k0..7`, x87, MMX, AMX tiles, segment bases, control/system regs) and **AArch64** (`x0..30`, `sp`, `xzr`, NZCV, 2048-bit SVE `v0..31` & predicates, SME `za`/`zt0`, Apple AMX) with exact subregister merge vs. zero-extension rules. | `include/taroo/arch/`<br>`include/taroo/sem/` |
| **Function Discovery** | Parallel multi-wave worklist over entry/export/symbol/unwind/CFG seeds; SEH, `__CxxFrameHandler3`, `__CxxFrameHandler4`, and Itanium DWARF LSDA handler extraction; dominator-guarded backward slicing for jump tables and pointer-table tail calls with a soundness closure check that prunes stale bounds; tail-jump scope refinement; interprocedural `noreturn` fixpoint. | `include/taroo/discover/` |
| **State-Passing Lifting** | Total, poison-guarded translation of `archsem` RTL into `%taroo.state.<arch>` LLVM IR (`ptr @sub_<hex>(ptr noalias %state, ptr %mem)`), attaching per-instruction `!taroo.pc` provenance and `inaccessiblemem` alias contracts so LLVM SROA promotes registers across guest memory calls. | `include/taroo/lift/` |
| **ABI & Clean Native IR** | SCCP-style stack-pointer lattice (`SpValue`), escape-checked stack frame promotion (`promote_stack`), optimistic greatest-fixpoint callee-saved tracking, 32-round interprocedural prototype recovery (`Win64`, `SysV64`, `Aapcs64`), runtime helper recognition (`__chkstk`, CFG dispatch, delay-load thunks), and `lift_clean` generation of native-signature functions with host TEB (`gs:[0x30]`) seeding, `@image` globals, and Win64 foreign-call inline-assembly thunks. | `include/taroo/analysis/` |
| **Arithmetic Deobfuscation** | Opaque-leaf SSA lowering into `bitwright`'s linear/polynomial MBA and equality-saturation engine (`simplify_mba`), bounded single-input predicate synthesis (`simplify_predicates`), exact 64-bit `xor`/`and` carry-loop collapse (`simplify_carry_loops`), two-round LLVM `-O3` expression normalization, and optional universal Z3 `QF_BV` constant proving. | `include/taroo/expr/`<br>`include/taroo/analysis/mba.hpp`<br>`include/taroo/analysis/carry_loop.hpp` |
| **Static Devirtualization** | Bounded native-CFG region recovery across obfuscated `call`/`ret` trampolines; SHA-256-bound bitcode handler caches (`NativeHandlerCache`); copy-on-write 64-byte paged symbolic memory (`PagedByteMap` / `ByteStore`); poison-checked `bitwright` DAGs (including IEEE-754 `F16`/`BF16`/`F32`/`F64`/`F128` and certified magic-multiplier remainder bounds); monotone state widening with cross-word functional preservation; bytecode-dispatch detection; worklist guest CFG recovery; exact block-semantics extraction; and Win64 library/TEB/TLS environment modeling. | `include/taroo/devirt/` |
| **Verification & Proofs** | In-process LLVM ORC `LLJIT` differential testing of instructions and functions against `archsem::Machine`, differential testing of `lift_clean` against state-passing IR (`clean_difftest`), independent pure-Python block-DAG execution with exact rational IEEE-754 arithmetic, C23 emission, and bidirectional SMT equivalence / loop-induction / ABI-memory proofs via `bitwright tv`. | `include/taroo/testing/`<br>`tools/*.py` |

---

## Dependencies & Toolchain

| Dependency | Required | Version / ABI | Role & Resolution |
| --- | --- | --- | --- |
| **CMake** | Yes | `>= 3.28` | Build configuration (`Ninja` recommended; presets in `CMakePresets.json`). |
| **C++23 Compiler** | Yes | Clang 21 (`clang-cl` + `lld-link` on Windows) | Must support C++23 (`<expected>`, `<print>`, `<format>`) and 128-bit integers (`__int128`, used in `src/testing/jit_runtime.cpp`; pure `cl.exe` is not supported for tests). |
| **LLVM** | Yes | **`21.x`** (exact major version `21`) | Core IR, optimization pipelines, `llvm::object` binary parsers, MC, and ORC `LLJIT`. On Windows, must be a static `/MT`, no-RTTI Release build (`_ITERATOR_DEBUG_LEVEL=0`), accompanied by Visual Studio's Windows SDK and **DIA SDK** (`diaguids.lib`). Building tests also requires `clang`, `lld` (`ld.lld`, `lld-link`, `ld64.lld`), `llvm-lipo`, `opt`, and (on Windows) `llvm-lib` in LLVM's tool directory; `clang` and `lld` may instead come from `PATH` (on most Linux distributions `lld` is a separate package). |
| **[Architectura](https://github.com/valeria-org/architectura)** | Yes | C ABI `4.9` (or later `4.x`), pinned commit `e3642f337ab3...` (v0.1.1+) | Instruction decoding, typed RTL semantics, and reference interpreter (`archsem-capi`; compiles `.asem` semantics at build time via `build.rs`). Fetched via CMake `FetchContent` and built with Cargo unless `-DARCHSEM_DIR=<path>` is provided. |
| **Rust + Cargo** | Yes | `>= 1.100` with `bitwright`, else `>= 1.88` | Compiles the `archsem-capi` and `bitwright-ffi` Rust `staticlib` crates (`+crt-static` on Windows). |
| **[bitwright](https://github.com/valeria-org/bitwright)** | Optional (`ON` by default) | `v0.32.37`, C ABI `2` | Bit-vector simplification, MBA deobfuscation, symbolic expression arena, and translation validation (`bitwright-ffi`). Controlled by `-DTAROO_WITH_BITWRIGHT=ON/OFF` or local `-DBITWRIGHT_DIR=<path>`. Offline proof scripts in `tools/` also invoke the standalone `bitwright` CLI (`bitwright tv`). |
| **Z3** | Optional (`OFF` by default) | C++ API (`z3++.h` + `z3`/`libz3`) | Universal `QF_BV` constant proving in `src/devirt/prove_constants.cpp` (`-DTAROO_WITH_Z3=ON`). |
| **GoogleTest** | Test-only | `v1.17.0` | Fetched automatically by CMake when `TAROO_BUILD_TESTS=ON`. |
| **Python 3** | Test / Tools | `>= 3.9` (**standard library only**) | Runs the 13 `devirt.*` integration tests and all 15 verification/lowering/corpus scripts in `tools/`. Zero third-party PyPI packages are required. |

---

## Building & Testing

### Windows (`clang-cl` + `lld-link`)

Ensure `clang-cl`, `lld-link`, `ninja`, `cargo`, `git`, and an LLVM 21 static (`/MT`, no-RTTI) installation are on `PATH` (or pass `-DLLVM_DIR=<llvm-prefix>/lib/cmake/llvm`). Visual Studio's MSVC STL, Windows SDK, and DIA SDK must be installed (`cmake/TarooLLVM.cmake` locates `diaguids.lib` automatically via `vswhere`).

> [!NOTE]
> Even the `debug` preset links against the static release CRT (`CMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded`, `/MT`, `_ITERATOR_DEBUG_LEVEL=0`) and disables RTTI (`/GR-`) so all C++ targets, GoogleTest, and Rust `staticlib` crates match prebuilt Release LLVM 21 libraries.

```powershell
# Configure, build, and test (RelWithDebInfo)
cmake --preset release
cmake --build --preset release
ctest --preset release

# Or configure and build Debug
cmake --preset debug
cmake --build --preset debug
ctest --preset debug
```

Built executables are placed in `build/<preset>/tools/` (`taroo.exe`, `taroo-vmcfg.exe`, `taroo-vm-memory.exe`, `taroo-irclean.exe`, `taroo-ir-to-c.exe`, `taroo-vmpcheck.exe`).

### Linux & macOS

`CMakePresets.json` defines Windows `clang-cl` presets; on Linux or macOS, configure directly with Clang 21 and Ninja:

```bash
cmake -B build/release -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DLLVM_DIR=/path/to/llvm-21/lib/cmake/llvm

cmake --build build/release
ctest --test-dir build/release --output-on-failure
```

*(Optional on POSIX: install OpenSSL development headers so `taroo` links `OpenSSL::Crypto` for streaming SHA-256 frontier hashes on inputs `>= 512 MiB`.)*

### CMake Configuration Options

| Variable | Default | Description |
| --- | --- | --- |
| `TAROO_BUILD_TESTS` | `ON` | Build `taroo-tests`, cross-compiled binary fixtures (`taroo_fixtures`), and register CTest suites. |
| `TAROO_WITH_BITWRIGHT` | `ON` | Fetch/link `bitwright-ffi` (`TAROO_HAS_BITWRIGHT=1`). Set `OFF` to build without MBA simplification or symbolic DAG evaluation (`Rust >= 1.88`). |
| `TAROO_WITH_Z3` | `OFF` | Link Z3 (`TAROO_HAS_Z3=1`) to enable `--prove-constants` in `taroo vmeval` and `prove_expression_constants`. |
| `ARCHSEM_DIR` | `""` | Path to a local `architectura` checkout (skips `FetchContent` network clone; verifies ABI `4.9+`). |
| `BITWRIGHT_DIR` | `""` | Path to a local `bitwright` checkout (skips `FetchContent` network clone; verifies ABI `2`). |
| `LLVM_DIR` | *(auto)* | Path to LLVM 21's `lib/cmake/llvm` directory if not discoverable via `PATH`. |
| `TAROO_CARGO_PROFILE` | `"release"` | Cargo `--profile` used when compiling `archsem-capi` and `bitwright-ffi` (`"dev"` outputs to `debug/`). |
| `TAROO_Z3_INCLUDE_DIR` / `TAROO_Z3_LIBRARY` | *(auto)* | Explicit path to `z3++.h` and `z3`/`libz3` when `TAROO_WITH_Z3=ON`. |
| `TAROO_DIAGUIDS_LIB` | *(auto)* | Windows override for `DIA SDK/lib/amd64/diaguids.lib` if `vswhere` detection cannot locate Visual Studio. |
| `TAROO_LD_LLD` / `TAROO_LLD_LINK` / `TAROO_LD64_LLD` | *(auto)* | Explicit paths to lld's ELF, COFF, and Mach-O drivers used to link test fixtures (searched in LLVM's tool directory, next to `clang`, then `PATH`). |

### Running the Test Suite

When `TAROO_BUILD_TESTS=ON`, CMake cross-compiles 35 binary test fixtures (`.so`, `.dll`, `.dylib`, and universal `sample-fat.dylib`) via `clang -fuse-ld=lld` and `llvm-lipo`, builds the 60-file GoogleTest suite (`taroo-tests`), and registers CLI smoke tests plus Python `devirt.*` integration tests:

```powershell
# Run the full test suite
ctest --preset release

# Run only CLI smoke tests
ctest --preset release -R "^cli\."

# Run Python devirtualization & lowering integration tests
ctest --preset release -R "^devirt\."

# Run ORC JIT reference-machine & clean-IR differential test suites
ctest --preset release -R "Translator\.|FunctionFixtures\.|CleanDifftest\."
```

---

## Quickstart & Common Workflows

### 1. Instruction Disassembly, RTL Inspection & Simplification

```powershell
# Verify LLVM 21, archsem ABI, and bitwright linkage
build/release/tools/taroo version

# Decode raw x86-64 or AArch64 bytes into Architectura typed RTL
build/release/tools/taroo disasm x86-64 48 01 d8
build/release/tools/taroo disasm aarch64 200002ab

# Lift a single instruction to standalone state-passing LLVM 21 IR
build/release/tools/taroo lift x86-64 48 01 d8

# Simplify an algebraic or Mixed Boolean-Arithmetic (MBA) expression via bitwright
build/release/tools/taroo simplify --width 64 --deobfuscate "(x ^ y) + 2 * (x & y)"

# Inspect a PE, ELF, or Mach-O image (segments, imports, exports, unwind & discovery seeds)
build/release/tools/taroo info C:/Windows/System32/notepad.exe --all
```

### 2. Whole-Program Discovery, Analysis & Clean Native Lifting

```powershell
# Discover functions, jump tables, and exception handlers (and evaluate stripped recall)
build/release/tools/taroo discover target.dll --list
build/release/tools/taroo discover target.dll --stripped

# Recover stack frames, calling conventions, prototypes, string xrefs, and Graphviz call graph
build/release/tools/taroo analyze target.dll --json=facts.json --dot=callgraph.dot

# Lift the whole binary to state-passing LLVM IR (or bitcode with -o=program.bc)
build/release/tools/taroo lift-program target.dll --promote-stack -o=state.ll

# Lift the binary to clean, native-signature LLVM IR (with MBA deobfuscation & @image globals)
build/release/tools/taroo lift-clean target.dll -o=clean.ll
```

### 3. Differential Testing Against Reference Semantics

`taroo` includes built-in ORC `LLJIT` differential harnesses to validate lifted IR without trusting static inspection alone:

```powershell
# Fuzz 10,000 random x86-64 encodings in LLVM ORC JIT against archsem's reference machine
build/release/tools/taroo difftest x86-64 --random 10000 --states 4

# Differential-test discovered functions in a binary against archsem's reference machine
build/release/tools/taroo fndifftest target.dll --opt --abi --limit=200

# Differential-test clean native-signature IR against the state-passing lift
build/release/tools/taroo cleantest target.dll
```

### 4. Static Devirtualization, Lowering & Formal Verification

For virtualized functions (e.g., bytecode-dispatched VM handlers) or heavily obfuscated native regions:

```powershell
# 1. Inspect a bounded native handler region and lift it with concrete bookkeeping registers
build/release/tools/taroo vmregion protected.dll 0x140012340
build/release/tools/taroo vmlift protected.dll 0x140012340 --set=rsp=0x7ffe0008 --fold-carry-loops

# 2. Walk or explore VM handlers symbolically over ByteStore + bitwright DAGs
build/release/tools/taroo vmeval protected.dll ExportedVmFn --set=rsp=0x7ffe0008 --chain=64 --summary --program

# 3. Recover the complete guest CFG and exact per-block bit-vector/FP DAG semantics
build/release/tools/taroo-vmcfg protected.dll ExportedVmFn out/fn --memory-semantics --shared-expressions

# 4. Independently validate CFG invariants and execute the block DAG in pure Python
python tools/check_guest_cfg.py out/fn.cfg.json
python tools/check_block_semantics.py out/fn --random 500 --randomize-registers

# 5. Lower block DAGs to checked & return-projected LLVM IR, clean MBA/predicates, and emit C23
python tools/lower_block_semantics.py out/fn out/checked.ll --also-project out/projected.ll
opt -passes="function(mem2reg),default<O2>" -vectorize-loops=false -vectorize-slp=false -S out/projected.ll -o out/folded.ll
build/release/tools/taroo-irclean out/folded.ll out/clean.ll --unary
build/release/tools/taroo-ir-to-c out/clean.ll out/clean.c

# 6. Formally prove recovery contracts & bidirectional return equivalence against reference IR
python tools/prove_block_program.py out/fn reference.ll out/proof `
  --recovered-ir out/clean.ll --llvm-bin C:/llvm-21/bin --bitwright C:/bin/bitwright.exe --max-steps 64
```

See [docs/DEVIRT_AND_PROOFS.md](docs/DEVIRT_AND_PROOFS.md) for the complete devirtualization, interactive frontier/resume stepping, corpus sweeping, loop-induction, and Windows x64 ABI memory proof workflows.

---

## Tools Inventory

### C++ Executables (`tools/`)

| Binary | Source | Purpose |
| --- | --- | --- |
| `taroo` | `tools/taroo-cli/main.cpp` | Primary CLI driver with **20 subcommands** covering disassembly, image inspection, single-instruction/function/whole-program/clean lifting, ABI analysis, ORC JIT differential testing, and native-region/VM lifting & symbolic evaluation (`vmregion`, `vmlift`, `vmeval`). |
| `taroo-vmcfg` | `tools/vmcfg.cpp` | Worklist abstract-interpretation (and trace-projection) driver that recovers bytecode-dispatched guest CFGs (`.cfg.json`, `.cfg.dot`) and exact per-block DAG semantics (`.blocks.meta.json`, `.blocks.jsonl`). |
| `taroo-vm-memory` | `tools/vm_memory.cpp` | Replays native VM handlers from saved block-entry facts to attach complete execution-ordered native memory traces and optional symbolic caller-visible memory slots for ABI barrier proofs. |
| `taroo-irclean` | `tools/irclean.cpp` | Post-processes lowered LLVM IR with `-O2`, verified `simplify_mba` rounds, SMT-checked `simplify_predicates` (`.proofs.json`), and fail-closed `--unary` signature wrapping. |
| `taroo-ir-to-c` | `tools/ir_to_c.cpp` | Fail-closed Clang C23 backend for scalar integer SSA (`1..128`-bit integers via `_BitInt(128)`, parallel-copy `phi` lowering, funnel shifts, `goto` CFG). |
| `taroo-vmpcheck` | `tools/vmpcheck.cpp` | Standalone integration checker evaluating lifted VM handlers on concrete inputs against C++ reference oracles without loading or executing the protected DLL. |

### Python Verification, Lowering & Proof Scripts (`tools/*.py`)

| Script | Role |
| --- | --- |
| `lower_block_semantics.py` | Fail-closed compiler from `.cfg.json` + `.blocks.jsonl` to runtime-checked or return-projected LLVM IR (`.ll` + `.ll.json`). |
| `check_block_semantics.py` | Pure-Python independent block-DAG interpreter (with exact IEEE-754 via `ieee754.py`) and differential oracle tester. |
| `check_guest_cfg.py` | Validates guest CFG structural invariants, SCC loop counts, and trace-coverage inclusion. |
| `check_lowered_semantics.py` | Compiles/loads lowered `.dll`/`.so` exports via `ctypes` and tests them against reference oracles without touching the protected binary. |
| `check_light_cases.py` | Batch compiler and dense-grid + random differential validator across `sweep_vmcorpus.py` outputs. |
| `prove_block_program.py` | Proves bounded recovery contracts and bidirectional whole-function equivalence via `bitwright tv` (assisted by `proof_normalize.py`). |
| `prove_loop_steps.py` | Compositional single-step inductive equivalence and bounded-termination prover for `(accumulator, counter)` loops. |
| `complete_loop_proof.py` | Composes prior checked-DAG proofs with `prove_loop_steps.py` loop induction by transitivity. |
| `audit_memory_effects.py` | Inventories ordered guest memory accesses against mapped image sections vs. `outside-image`. |
| `prove_abi_memory.py` | Upgrades return proofs to full Windows x64 ABI + observable-memory certificates (assisted by `abi_memory.py` and PE/PDB RSDS binding). |
| `sweep_vmcorpus.py` | Parallel, CPU/wall-bounded cold-process recovery and LLVM lowering census across protected DLL exports. |
| `report_vmcorpus.py` | Generates searchable dark-mode HTML dashboards (`index.html`), `summary.json`, and `cases.csv` from a corpus sweep. |

Full CLI flags, defaults, and examples are documented in [docs/CLI.md](docs/CLI.md) and [docs/DEVIRT_AND_PROOFS.md](docs/DEVIRT_AND_PROOFS.md).

---

## C++ Library Overview

All public headers live under `include/taroo/` and expose C++23 `taroo::Result<T>` (`std::expected<T, taroo::Error>`) at subsystem boundaries so exceptions never cross LLVM frames:

```cpp
#include "taroo/analysis/clean.hpp"
#include "taroo/analysis/facts.hpp"
#include "taroo/analysis/program_module.hpp"
#include "taroo/discover/program.hpp"
#include "taroo/image/loader.hpp"

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>

auto image = taroo::image::load_file("sample.dll");
auto program = taroo::discover::discover_program(*image);

llvm::LLVMContext ctx;
auto analysis_ir = taroo::analysis::lift_program(
    ctx, *program, {.optimize = true, .analysis_markers = true});
auto facts = taroo::analysis::analyze(*program, *analysis_ir->module);
auto clean = taroo::analysis::lift_clean(ctx, *program, facts);
// clean->module holds verified, native-signature LLVM 21 IR
```

---

## Repository Layout & Documentation

```text
taroo/
├── cmake/                  # Modular CMake rules (LLVM 21, Cargo, Architectura, bitwright, Z3, flags)
├── docs/
│   ├── CLI.md              # Complete reference for all 6 C++ executables & 20 taroo subcommands
│   └── DEVIRT_AND_PROOFS.md# Guide to VM/region recovery, Python lowering, SMT proofs & JSON schemas
├── include/taroo/          # Public C++23 headers (core, image, arch, sem, expr, lift, discover, analysis, devirt, testing)
├── src/                    # Implementation of the 10 static taroo::* libraries
├── tools/                  # C++ CLI drivers (taroo-cli, vmcfg, irclean, ir_to_c, ...) & 15 Python tools
├── tests/                  # 60 GTest C++ suites, 13 Python integration tests & cross-compiled C/C++/ASM fixtures
├── ARCHITECTURE.md         # Deep-dive subsystem internals, library DAG, pass ordering & soundness contracts
└── README.md               # Project overview, build instructions & quickstart workflows
```

- **[ARCHITECTURE.md](ARCHITECTURE.md)** — Library dependency graph, internal data structures, exact IR conventions (`State`, `__taroo_*` callbacks, `!taroo.pc`), pass ordering, symbolic evaluator internals, and semantic pitfalls.
- **[docs/CLI.md](docs/CLI.md)** — Exhaustive command-line reference for `taroo`, `taroo-vmcfg`, `taroo-vm-memory`, `taroo-irclean`, `taroo-ir-to-c`, and `taroo-vmpcheck`, including debug environment variables.
- **[docs/DEVIRT_AND_PROOFS.md](docs/DEVIRT_AND_PROOFS.md)** — End-to-end static devirtualization workflow, coverage/soundness hierarchy, Python lowering/proof scripts reference, and JSON artifact schemas.
