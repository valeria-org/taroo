# Pipeline Overview

taroo translates x86-64 and AArch64 machine code into LLVM 21 IR using formal instruction semantics from Architectura, then recovers higher-level structure (functions, stacks, parameters, clean native functions, or devirtualized guest CFGs).

Two pipelines share the early layers:

1. **Whole-program lifting and recompilation (`taroo::Pipeline`):** Load a binary, discover functions and jump tables, lift to *state-passing* LLVM IR, recover stack frames and calling conventions, and rewrite into *clean* native LLVM IR (or scalar C23).
2. **VM devirtualization (`taroo::devirt`, optional):** For virtualized or obfuscated code, lift each handler as a bounded *region*, evaluate it over a byte-addressed `ByteStore`, and recover the guest CFG and block transfer functions.

```mermaid
flowchart TD
    File["PE / ELF / Mach-O / raw bytes"] --> Image["1. image<br/>BinaryImage"]
    Image --> Sem["2. sem + arch<br/>Fragment RTL, BitEffects, RegisterFile, Abi"]
    Sem --> Discover["3. discover<br/>Program: CFGs, jump tables, unwind handlers"]
    Discover --> Lift["4. lift<br/>state-passing LLVM IR"]
    Lift --> Analysis["5. analysis + Pipeline<br/>ProgramFacts, signatures, clean IR, emit_c"]
    Sem --> Region["6. devirt optional<br/>Region -> IR -> ByteStore evaluation"]
    Image --> Region
    Region --> Guest["GuestCfg + BlockSemantics + DOT/JSON export"]
    Lift -. "ORC JIT" .-> Testing["7. testing<br/>difftests vs archsem::Machine"]
    Analysis -. "ORC JIT" .-> Testing
```

---

## Core mental models

Three design choices explain almost everything in taroo:

### 1. Why lift to state-passing IR (`ptr @f(ptr noalias %state, ptr %mem)`) first?

When lifting an instruction or basic block in isolation, you do not yet know the function's true parameters, return value, or which flags future blocks read. State-passing IR keeps the translation faithful and reversible:

- `%state` holds the entire architectural register file (`%taroo.state.x86-64` or `%taroo.state.aarch64`), making sub-register updates (`al`/`eax`/`rax`, `w0`/`x0`), flags, and vectors explicit.
- Guest memory accesses go through `@__taroo_read_<bits>(%mem, addr)` and `@__taroo_write_<bits>(%mem, addr, val)` declared with LLVM's `memory(inaccessiblemem: ...)`. Because LLVM knows `%state` (`noalias`) cannot alias guest memory, `-O2` (`mem2reg`, `SROA`, `DSE`) promotes registers into SSA values across guest loads and stores and strips dead flag math automatically.

### 2. Why separate `lift_clean` from state-passing lifting?

Turning `ptr @sub(ptr %state, ptr %mem)` into native `i32 @add(i64, i64)` is *whole-program analysis*, not per-instruction translation:

1. [`StackPointerAnalysis`](analysis-and-recompilation.md) tracks every value's offset from entry `rsp`/`sp`.
2. [`promote_stack`](analysis-and-recompilation.md) converts private, non-escaping frame slots into local LLVM `alloca`s.
3. [`recover_signatures`](analysis-and-recompilation.md) infers live-in parameters and live-out returns across the call graph.
4. `clean` builds native wrappers, lowers constant reads to the embedded `@image` global when provenance is proven, and rewrites calls into native LLVM `call`s.

### 3. Why differential-test every stage against `archsem::Machine`?

Flag parity, signed shifts, partial register zeroing, and Win64 stack shadow slots are easy to get subtly wrong. `taroo::testing` JIT-compiles lifted and cleaned IR via LLVM ORC `LLJIT` and runs it side by side with Architectura's `archsem::Machine` on randomized states and generated C programs.

---

## Library dependency DAG

`src/CMakeLists.txt` builds one static library per stage with a strict directed acyclic graph:

```mermaid
flowchart BT
    core["core: Arch, Error, parallel_for"]
    arch["arch: RegisterFile, Abi"]
    expr["expr: bitwright facade"]
    image["image: BinaryImage, loaders"]
    sem["sem: archsem facade"]
    lift["lift: State, runtime, translator"]
    discover["discover: Program, jump tables"]
    analysis["analysis: facts, ABI, clean IR, emit_c, Pipeline"]
    devirt["devirt optional: regions, evaluator, guest CFG"]
    testing["testing: JIT runtime, difftests"]

    arch --> core
    expr --> core
    image --> core
    sem --> image & arch
    lift --> sem
    discover --> lift
    analysis --> discover & expr
    devirt --> analysis
    testing --> analysis
```

- **No RTTI, contained exceptions:** compiled with `-fno-rtti` / `/GR-` to match LLVM 21; exceptions are caught at the `sem` and Z3 boundaries and returned as `taroo::Result<T>` (`std::expected<T, taroo::Error>`).

---

## Suggested reading order in the source tree

| Step | Files | Why start here |
| --- | --- | --- |
| 1 | [`core/arch.hpp`](https://github.com/valeria-org/taroo/blob/main/include/taroo/core/arch.hpp), [`core/error.hpp`](https://github.com/valeria-org/taroo/blob/main/include/taroo/core/error.hpp), [`arch/abi.hpp`](https://github.com/valeria-org/taroo/blob/main/include/taroo/arch/abi.hpp) | Shared vocabulary: `Arch`, `Result<T>`, and centralized ABI register tables. |
| 2 | [`examples/01_lift_instruction.cpp`](https://github.com/valeria-org/taroo/blob/main/examples/01_lift_instruction.cpp), [`sem/lifter.hpp`](https://github.com/valeria-org/taroo/blob/main/include/taroo/sem/lifter.hpp) | Machine bytes → Architectura RTL + bit facts. |
| 3 | [`lift/state.hpp`](https://github.com/valeria-org/taroo/blob/main/include/taroo/lift/state.hpp), [`lift/runtime.hpp`](https://github.com/valeria-org/taroo/blob/main/include/taroo/lift/runtime.hpp), [`src/lift/translator.cpp`](https://github.com/valeria-org/taroo/blob/main/src/lift/translator.cpp) | How `%state`, `%mem`, sub-register writes, and RTL nodes lower to LLVM IR. |
| 4 | [`pipeline.hpp`](https://github.com/valeria-org/taroo/blob/main/include/taroo/pipeline.hpp), [`src/analysis/pipeline.cpp`](https://github.com/valeria-org/taroo/blob/main/src/analysis/pipeline.cpp), [`src/analysis/clean/native_entries.cpp`](https://github.com/valeria-org/taroo/blob/main/src/analysis/clean/native_entries.cpp) | Owning end-to-end recompilation pipeline (`taroo::Pipeline`). |
| 5 | [`discover/program.hpp`](https://github.com/valeria-org/taroo/blob/main/include/taroo/discover/program.hpp), [`src/discover/jump_tables.cpp`](https://github.com/valeria-org/taroo/blob/main/src/discover/jump_tables.cpp) | Parallel function discovery and bounded switch-table resolution. |
| 6 | [`docs/DEVIRT.md`](../DEVIRT.md), [`src/devirt/eval/byte_store.cpp`](https://github.com/valeria-org/taroo/blob/main/src/devirt/eval/byte_store.cpp), [`src/devirt/eval/evaluator.cpp`](https://github.com/valeria-org/taroo/blob/main/src/devirt/eval/evaluator.cpp) | Byte-addressed symbolic evaluation and guest-CFG recovery. |
