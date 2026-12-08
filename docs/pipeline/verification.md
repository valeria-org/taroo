# Stage 7: Differential Verification & Loader Fuzzing

Compiler passes and instruction lifters are easy to get subtly wrong. taroo verifies itself automatically at **four levels** using LLVM ORC `LLJIT` side by side with Architectura's `archsem::Machine`, plus **libFuzzer + ASan** across every binary loader.

```mermaid
flowchart LR
    Bytes["Instruction bytes / Binary / Generated C"] --> Guest["archsem::Machine<br/>(reference interpreter)"]
    Bytes --> Taroo["taroo Lift / lift_clean<br/>(LLVM 21 IR + ORC LLJIT)"]
    Guest --> Cmp{"Exact match?<br/>regs, PC, flags, memory"}
    Taroo --> Cmp
```

---

## Four tiers of differential testing (`taroo::testing`)

| Tier | API / CLI | What it proves |
| --- | --- | --- |
| **1. Single instructions** | `run_difftest`<br/>`taroo difftest` | Encodes random or fixed x86-64/AArch64 instructions, JIT-compiles them, and asserts identical registers (masking sticky FP exceptions), PC, and written memory bytes against `archsem::Machine`. |
| **2. Whole functions** | `run_function_difftest`<br/>`taroo fndifftest` | Lifts real functions with CFGs and jump tables to state-passing IR (`-O2` + ABI flags), JIT-executes them over mapped image memory, and compares against `archsem::Machine::run`. |
| **3. Clean native IR** | `run_clean_difftest`<br/>`taroo cleantest` | Calls every recovered native function in `CleanProgram` alongside its state-passing counterpart with random scalar inputs and linked scratch pointer buffers. |
| **4. Randomized C programs** | `analysis_difftest`<br/>`taroo analysis-difftest` | Synthesizes deterministic freestanding C programs (mixed int/float args, stack arguments, local arrays, address-taken locals, calls, tail calls, frame pointers), cross-compiles them with Clang across **x86-64 SysV**, **x86-64 Win64**, and **AArch64** at `-O0`/`-O1`/`-O2`, verifies recovered signatures against the C prototypes, and JIT-tests both `lift_clean` and `promote_stack` against `archsem::Machine`. |

Explore all tiers together in C++ via [Example 08 (`08_custom_difftest_harness`)](../examples/applications.md).

---

## LibFuzzer + ASan loader hardening (`tests/image/fuzz/`)

Binary loaders touch untrusted headers, tables, ULEB128 tries, and DWARF unwind streams before lifting ever starts. Three fuzz targets verify that **ELF64**, **PE32+**, and **Mach-O** loaders never crash, hang, leak, or read out of bounds:

```bash
cmake -B build/fuzz -G Ninja -DTAROO_BUILD_FUZZERS=ON -DTAROO_BUILD_TESTS=OFF -DTAROO_BUILD_EXAMPLES=OFF
cmake --build build/fuzz --target fuzz_elf fuzz_coff fuzz_macho
./build/fuzz/tests/image/fuzz/fuzz_elf corpus_elf/ -max_total_time=600
```

Each harness has completed clean **10-minute** ASan fuzzing runs (`1,441,216` combined executions, zero crashes/hangs/OOBs), with all discovered edge cases captured in `LoaderFuzzRegressions` unit tests.
