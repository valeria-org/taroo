# taroo

[![C++23](https://img.shields.io/badge/C%2B%2B-23-00599C?style=flat-square&logo=cplusplus)](https://en.cppreference.com/w/cpp/23)
[![LLVM 21](https://img.shields.io/badge/LLVM-21-262D3A?style=flat-square&logo=llvm)](https://llvm.org/)
[![Targets](https://img.shields.io/badge/ISA-x86--64%20%7C%20AArch64-4C71F2?style=flat-square)](#what-is-taroo)
[![Architectura](https://img.shields.io/badge/Architectura-v0.6.0-8A2BE2?style=flat-square)](https://github.com/valeria-org/architectura)
[![bitwright](https://img.shields.io/badge/bitwright-FFI%20v2-2EA44F?style=flat-square)](https://github.com/valeria-org/bitwright)

**An educational, stage-by-stage LLVM 21 binary lifter, recompiler, and VM devirtualizer for x86-64 and AArch64.**

> [!IMPORTANT]
> **Status: experimental and built for learning.** taroo prioritizes readable
> stages, explicit invariants, and differential verification over hiding details
> behind magic passes. APIs continue to evolve, and obscure ISA corners are
> tracked upstream in [Architectura](https://github.com/valeria-org/architectura).

---

## Contents

- [What is taroo?](#what-is-taroo)
- [See it in action](#see-it-in-action)
- [How the pipeline fits together](#how-the-pipeline-fits-together)
- [New to binary lifting? Learning path](#new-to-binary-lifting-learning-path)
- [Quickstart (5 minutes)](#quickstart-5-minutes)
- [Building](#building)
- [Using taroo from C++ (`taroo::Pipeline`)](#using-taroo-from-c-taroopipeline)
- [Runnable beginner examples](#runnable-beginner-examples)
- [Repository layout](#repository-layout)
- [Documentation map](#documentation-map)
- [License](#license)

---

## What is taroo?

**Binary lifting** translates raw machine code (`48 01 d8`, PE `.dll`, ELF `.so`, Mach-O `.dylib`) into a structured compiler representation (LLVM IR) so standard compiler analyses can inspect, simplify, and even recompile it back into native machine code or C.

taroo implements the full lifting and recompilation stack from first principles in C++23 on top of three foundations:

| Component | Role in taroo |
| --- | --- |
| **[Architectura](https://github.com/valeria-org/architectura)** (`archsem-capi` v0.6.0, C ABI 4.12) | Decodes x86-64 and AArch64 instructions into a typed Register-Transfer Language (RTL), computes per-instruction bit facts (`RegisterBitAnalysis`), and provides the reference `archsem::Machine` interpreter used for differential testing. |
| **[bitwright](https://github.com/valeria-org/bitwright)** (`bitwright-ffi`, C ABI 2) | Simplifies bit-vector expressions — including mixed boolean-arithmetic (MBA) obfuscation such as `(x ^ y) + 2 * (x & y)` → `x + y` — and verifies equivalence. |
| **LLVM 21** | Hosts the lifted IR, runs `-O2` scalar promotion and dead-flag elimination, parses ELF/Mach-O objects, and executes recompiled functions via ORC `LLJIT`. |

---

## See it in action

Consider a two-instruction Win64 function `sample_add` inside `sample-x64.dll`:

```asm
0x180001010:  lea eax, [rcx + rdx]
0x180001013:  ret
```

Here is what happens as `sample_add` moves through taroo's pipeline:

1. **Discover & lift to state-passing IR (`taroo cfg` / `taroo lift-fn sample-x64.dll sample_add --opt --abi`)**

   Every register lives in an explicit `%state` struct and guest memory flows through `%mem`:

   ```llvm
   define ptr @sub_180001010(ptr noalias %state, ptr returned %mem) {
   entry:
     %rcx = getelementptr inbounds nuw i8, ptr %state, i64 8
     %0 = load i64, ptr %rcx, align 8
     %rdx = getelementptr inbounds nuw i8, ptr %state, i64 16
     %1 = load i64, ptr %rdx, align 8
     %rsp = getelementptr inbounds nuw i8, ptr %state, i64 32
     %2 = load i64, ptr %rsp, align 8
     %3 = add i64 %1, %0
     %4 = and i64 %3, 4294967295
     %5 = tail call i64 @__taroo_read_64(ptr %mem, i64 %2)
     %6 = add nuw i64 %2, 8
     store i64 %4, ptr %state, align 8         ; rax = (uint32_t)(rcx + rdx)
     store i64 %6, ptr %rsp, align 8           ; rsp += 8
     store i64 %5, ptr %rip, align 8           ; rip = *(uint64_t *)rsp
     ret ptr %mem
   }
   ```

2. **Analyze signatures & emit clean native IR (`taroo recompile sample-x64.dll`)**

   Stack-pointer analysis and ABI recovery figure out that `sample_add` takes two integer arguments (`rcx`, `rdx`) and returns an `i32` in `eax`:

   ```llvm
   define i32 @sample_add(i64 %0, i64 %1) local_unnamed_addr #0 {
   entry:
     %2 = add i64 %1, %0
     %3 = trunc i64 %2 to i32
     ret i32 %3
   }
   ```

3. **Emit C23 (`taroo recompile sample-x64.dll --c`) or JIT-execute (`example_03_recompile_and_jit`)**

   ```c
   u32 sample_add(u64 a0, u64 a1) {
       return (u32)(a1 + a0);
   }
   ```

   Running `example_03_recompile_and_jit` moves the clean module into LLVM ORC `LLJIT` and executes it natively:

   ```text
   Recompiled 4 native functions (0 kept state-passing, 0 failed).
   JIT sample_add(19, 23) = 42
   ```

> [!TIP]
> Want to see what Architectura knows about a single instruction before LLVM touches it?
> Run `taroo disasm --bit-facts --drop-flags x86-64 31 c0` (`xor eax, eax`):
>
> ```text
> bit-facts:
>   write rax[+0,64b] zero=0xffffffffffffffff one=0x0 range=[0x0, 0x0]
>   write zf[+0,1b]   zero=0x0 one=0x1 range=[0x1, 0x1]
>   ...
> ```
>
> No `read` lines are emitted at all — Architectura proves `xor eax, eax` has zero input demand and produces a known-zero 64-bit `rax`.

---

## How the pipeline fits together

```mermaid
flowchart LR
    Bin["PE / ELF / Mach-O / bytes"] --> Image["1. image<br/>BinaryImage"]
    Image --> Sem["2. sem + arch<br/>RTL & BitEffects"]
    Sem --> Discover["3. discover<br/>CFGs & Jump Tables"]
    Discover --> Lift["4. lift<br/>State-Passing IR"]
    Lift --> Analysis["5. analysis<br/>Signatures, Clean IR, C23"]
    Sem -. "optional" .-> Devirt["6. devirt<br/>ByteStore & Guest CFG"]
    Lift -. "ORC JIT" .-> Testing["7. testing<br/>vs archsem::Machine"]
    Analysis -. "ORC JIT" .-> Testing
```

Every stage lives in its own small library under `src/` with matching public headers under `include/taroo/`:

| Stage | Namespace | What it does |
| --- | --- | --- |
| 1. Load | `taroo::image` | Parses PE32+ (self-contained), ELF64, Mach-O (thin/universal), `.eh_frame`, or raw bytes into an immutable `BinaryImage`. |
| 2. Semantics & ABI | `taroo::sem`, `taroo::arch` | Wraps Architectura RTL lifting and bit-fact queries (`BitEffects`), mapped onto canonical `RegisterFile` and `Abi` tables. |
| 3. Discover | `taroo::discover` | Builds per-function CFGs in parallel, resolves switch jump tables, decodes PE SEH / C++ / Itanium unwind handlers, and infers `noreturn`. |
| 4. Lift | `taroo::lift` | Translates RTL fragments and CFGs into state-passing LLVM IR (`ptr @sub(ptr noalias %state, ptr %mem)`). |
| 5. Analyze & Clean | `taroo::analysis` | Runs stack-pointer lattice analysis, non-escaping stack promotion, interprocedural signature recovery, `lift_clean`, `simplify_mba`, and optional C23 (`emit_c`). |
| 6. Devirtualize *(optional)* | `taroo::devirt` | Recovers bounded VM handler regions, evaluates them over a byte-addressed `ByteStore`, and reconstructs guest CFGs and block semantics. |
| 7. Verify | `taroo::testing` | Runs ORC `LLJIT` differential tests comparing lifted instructions, functions, clean IR, and randomized generated C programs against `archsem::Machine`. |

---

## New to binary lifting? Learning path

If you are opening the codebase for the first time, follow these four steps in order:

1. **Start at one instruction.** Build the project (or the CLI), run `taroo disasm --bit-facts x86-64 48 01 d8` and `taroo lift x86-64 48 01 d8`, then read and run [examples/01_lift_instruction.cpp](examples/01_lift_instruction.cpp).
2. **Inspect and recompile a small binary.** Run `taroo info`, `taroo discover --list`, and `taroo recompile` on a test fixture (`build/<preset>/tests/fixtures/sample-x64.dll` or `.so`), then check [examples/02_inspect_and_discover.cpp](examples/02_inspect_and_discover.cpp) and [examples/03_recompile_and_jit.cpp](examples/03_recompile_and_jit.cpp).
3. **Read the architecture tour.** Follow the Suggested Reading Order in [ARCHITECTURE.md](ARCHITECTURE.md) to see how `%state`, `%mem`, `StackPointerAnalysis`, and `recover_signatures` fit together.
4. **Explore VM devirtualization *(optional)*.** Read [docs/DEVIRT.md](docs/DEVIRT.md) and run [examples/04_devirt_region.cpp](examples/04_devirt_region.cpp) to see why obfuscated handlers use byte-level symbolic evaluation instead of `lift_clean`.

---

## Quickstart (5 minutes)

All tools live inside a single `taroo` executable (`build/<preset>/tools/taroo`):

```bash
T=build/linux-release/tools/taroo   # Windows: build\release\tools\taroo.exe

$T version                                           # linked library versions + self-test
$T disasm --bit-facts --drop-flags x86-64 31 c0      # RTL + known/demanded bits for xor eax, eax
$T lift x86-64 48 01 d8                              # lift add rax, rbx to LLVM IR
$T simplify --width 64 --deobfuscate "(x ^ y) + 2 * (x & y)"

$T info target.so --all                              # format, segments, exports, imports, seeds
$T discover target.so --list                         # function CFGs and jump tables
$T analyze target.so --dot callgraph.dot             # signatures, stack frames, strings, call graph
$T recompile target.so -o clean.ll                   # native-signature LLVM IR
$T recompile target.so --c -o clean.c                # C23 output

$T difftest x86-64 --random 10000 --states 4         # instruction differential test
$T analysis-difftest --seed 1 --cases 4              # randomized C analysis differential test
```

Every command supports `--help` (`taroo help <command>`) and both `--flag value` and `--flag=value`. See [docs/CLI.md](docs/CLI.md) for all 23 subcommands.

---

## Building

### Dependencies

| Dependency | Version | Notes |
| --- | --- | --- |
| CMake & Ninja | CMake 3.28+ | `CMakePresets.json` configures Ninja builds on Windows and Linux. |
| Clang & LLD | 21.x | `clang-cl` + `lld-link` on Windows; `clang-21` + `lld` on Linux. |
| LLVM | 21.x | Development package (`LLVM_DIR`). Tests also use `llvm-lipo`, `llvm-objcopy`, and off Windows `llvm-dlltool`. |
| Rust & Cargo | 1.100+ | Builds `archsem-capi` (`v0.6.0`, C ABI `4.12`) and `bitwright-ffi` (`v0.32.45`, C ABI `2`). |
| Git | any | CMake fetches `architectura`, `bitwright`, and `googletest` via `FetchContent` (override with `-DARCHSEM_DIR` / `-DBITWRIGHT_DIR`). |
| Z3 *(optional)* | recent | Solver-checked constant proofs (`-DTAROO_WITH_Z3=ON`). Without Z3, 4 solver tests skip. |
| MinGW GCC *(optional)* | recent | Builds 1 optional static-symbol loader fixture (`x86_64-w64-mingw32-gcc`); skips when absent. |

### Windows (`clang-cl` + static `/MT`)

Run from a Visual Studio Developer PowerShell with `clang-cl`, `lld-link`, `ninja`, `cargo`, and `git` on `PATH` (pass `-DLLVM_DIR=<llvm>/lib/cmake/llvm` if LLVM 21 is not auto-discovered):

```powershell
cmake --preset release
cmake --build --preset release
ctest --preset release --output-on-failure
```

### Linux (`clang-21` + LLD)

```bash
sudo apt install cmake ninja-build git clang-21 lld-21 llvm-21-dev
cmake --preset linux-release
cmake --build --preset linux-release
ctest --preset linux-release --output-on-failure
```

> [!NOTE]
> If Clang is installed as unversioned `clang`/`clang++`, pass `-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++`. To select a specific rustup toolchain (e.g., `1.100.0`), pass `-DTAROO_RUST_TOOLCHAIN=1.100.0`.

<details>
<summary><strong>CMake build options &amp; test/fuzzer commands</strong></summary>

| Option | Default | Effect |
| --- | --- | --- |
| `TAROO_BUILD_TESTS` | `ON` | Build `taroo-tests`, cross-compiled fixtures, and CTest checks. |
| `TAROO_BUILD_EXAMPLES` | `ON` | Build the 4 beginner examples in `examples/`. |
| `TAROO_BUILD_DEVIRT` | `ON` | Build `taroo_devirt`, devirt tests, and `vm*` commands. Set `OFF` for a smaller core lifter/recompiler build. |
| `TAROO_BUILD_FUZZERS` | `OFF` | Build Clang + ASan libFuzzer harnesses (`fuzz_elf`, `fuzz_coff`, `fuzz_macho`) for `src/image/`. |
| `ARCHSEM_SYMEX` | `OFF` | Include Architectura's native symbolic reports and its internal Bitwright 0.34 dependency. |
| `TAROO_WITH_BITWRIGHT` | `ON` | Link the separate bitwright FFI for LLVM validation, MBA simplification and symbolic evaluation. |
| `TAROO_WITH_Z3` | `OFF` | Link Z3 for solver-checked constant proofs (`taroo vmeval --prove-constants`). |
| `TAROO_RUST_TOOLCHAIN` | empty | Override rustup toolchain for Cargo builds (e.g. `1.100.0`). |
| `TAROO_CARGO_PROFILE` | `release` | Cargo profile (`release` or `dev`). |
| `ARCHSEM_DIR` / `BITWRIGHT_DIR` | empty | Point to local checkouts instead of `FetchContent`. |
| `LLVM_DIR` | auto | Path to LLVM 21's `lib/cmake/llvm`. |

Running targeted test suites and libFuzzer loader harnesses:

```bash
ctest --preset release --output-on-failure
ctest --preset release -R "^JumpTables|^Loader"      # jump-table matrix + loader regressions
ctest --preset release -R "AnalysisDifftest"         # randomized C differential tests
ctest --preset release -R "^Example\.|^cli\."        # examples + CLI smoke tests

# LibFuzzer + ASan loader fuzzing (Clang required)
cmake -B build/fuzz -G Ninja -DTAROO_BUILD_FUZZERS=ON -DTAROO_BUILD_TESTS=OFF -DTAROO_BUILD_EXAMPLES=OFF
cmake --build build/fuzz --target fuzz_elf fuzz_coff fuzz_macho
./build/fuzz/tests/image/fuzz/fuzz_elf corpus_elf/ -max_total_time=600
```

</details>

---

## Using taroo from C++ (`taroo::Pipeline`)

Every public function returns `taroo::Result<T>` (`std::expected<T, taroo::Error>`) — no C++ exception crosses API or LLVM boundaries. For most projects, `taroo::Pipeline` ([include/taroo/pipeline.hpp](include/taroo/pipeline.hpp)) manages stage lifetimes automatically:

```cpp
#include "taroo/pipeline.hpp"

#include <print>

int main() {
    auto pipe = taroo::recompile_file("sample.dll");
    if (!pipe) {
        std::println(stderr, "error: {}", pipe.error().message);
        return 1;
    }

    if (auto ir = pipe->emit_ir()) std::print("{}", *ir);
}
```

When you want finer control over individual passes, include stage headers directly (`taroo/image/loader.hpp`, `taroo/sem/lifter.hpp`, `taroo/discover/program.hpp`, `taroo/lift/translator.hpp`, `taroo/analysis/clean.hpp`, `taroo/devirt/guest_cfg.hpp`) and link against the corresponding `taroo::*` CMake targets in [src/CMakeLists.txt](src/CMakeLists.txt).

---

## Runnable beginner examples & showcase apps

Built into `build/<preset>/examples/` when `TAROO_BUILD_EXAMPLES=ON` (and run automatically by `ctest -R "^Example\."`). See [examples/README.md](examples/README.md) for expected outputs and suggested experiments.

| Executable | Source | What it demonstrates |
| --- | --- | --- |
| `example_01_lift_instruction` | [examples/01_lift_instruction.cpp](examples/01_lift_instruction.cpp) | Decode x86-64 and AArch64 instructions into Architectura RTL, inspect bit facts, and translate to LLVM IR. |
| `example_02_inspect_and_discover` | [examples/02_inspect_and_discover.cpp](examples/02_inspect_and_discover.cpp) | Load a binary into `BinaryImage`, discover functions and jump tables, and print recovered native prototypes. |
| `example_03_recompile_and_jit` | [examples/03_recompile_and_jit.cpp](examples/03_recompile_and_jit.cpp) | Recompile a binary with `taroo::recompile_file`, load the clean IR into ORC `LLJIT`, and call `sample_add(19, 23) = 42`. |
| `example_04_devirt_region` | [examples/04_devirt_region.cpp](examples/04_devirt_region.cpp) | Recover a VM handler region's guest CFG with `taroo::devirt` and print Graphviz DOT and JSON (`TAROO_BUILD_DEVIRT=ON`). |
| `example_05_deobfuscate_and_verify` | [examples/05_deobfuscate_and_verify.cpp](examples/05_deobfuscate_and_verify.cpp) | Measure MBA and opaque-predicate IR reduction via bitwright, emit C23, and verify plain vs deobfuscated equality in ORC `LLJIT`. |
| `example_06_binary_audit_report` | [examples/06_binary_audit_report.cpp](examples/06_binary_audit_report.cpp) | Print a static audit report (provenance, ABI deviations, jump tables, strings/xrefs) and write optional JSON + Graphviz DOT files. |
| `example_07_cross_arch_recompile` | [examples/07_cross_arch_recompile.cpp](examples/07_cross_arch_recompile.cpp) | Lift an AArch64 PE binary (`sample-a64.dll`), emit portable C23, and JIT-execute the functions natively on your host CPU. |
| `example_08_custom_difftest_harness` | [examples/08_custom_difftest_harness.cpp](examples/08_custom_difftest_harness.cpp) | Run instruction-level, whole-function, and clean-IR differential tests against Architectura's `archsem::Machine`. |

---

## Repository layout

```text
taroo/
├── cmake/            CMake toolchains & dependency wiring (LLVM, Cargo, Architectura, bitwright, Z3)
├── docs/
│   ├── CLI.md        Unified `taroo` CLI reference and recipes
│   └── DEVIRT.md     VM handler regions, ByteStore evaluation, and guest-CFG recovery
├── examples/         4 standalone beginner C++23 examples + examples/README.md
├── include/taroo/    Public C++23 headers, one folder per stage + pipeline.hpp
├── src/              Stage libraries: core, image, arch, sem, expr, lift, discover,
│                     analysis, devirt (optional), testing
├── tools/taroo-cli/  Unified `taroo` CLI grouped under commands/
├── tests/            GoogleTest suites organized by subsystem + image/fuzz/ + fixtures/
├── ARCHITECTURE.md   Guided code tour, core mental models, glossary, and pitfalls
└── CMakePresets.json Windows (`debug`, `release`) and Linux (`linux-debug`, `linux-release`)
```

---

## Documentation map

| Document | Best for |
| --- | --- |
| **[Online Handbook (GitHub Pages)](https://valeria-org.github.io/taroo/)** *(source in `docs/`, built by MkDocs Material)* | Full interactive GitBook-style walkthrough with search, tabs, and Mermaid diagrams. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Reading order, core mental models, stage-by-stage file guide, glossary, and gotchas. |
| [examples/README.md](examples/README.md) | Building, running, and modifying all 8 beginner examples & applications. |
| [docs/CLI.md](docs/CLI.md) | Everyday CLI recipes and full flag documentation for all 23 commands. |
| [docs/DEVIRT.md](docs/DEVIRT.md) | Conceptual intro and workflow for VM handler devirtualization. |

## License

taroo is available under the [MIT License](LICENSE). Dependencies retain their own licenses and notices.
