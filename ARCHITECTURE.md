# How taroo works

This document walks through taroo one pipeline stage at a time. For each
stage it says what goes in, what comes out, which files to read and which
data types carry the result to the next stage. Read it top to bottom the
first time; afterwards the stage sections work as a map of the source tree.

The [README](README.md) covers building and running taroo. The command-line
reference is in [docs/CLI.md](docs/CLI.md), and the devirtualization and
proof workflow is in [docs/DEVIRT_AND_PROOFS.md](docs/DEVIRT_AND_PROOFS.md).

## Contents

- [The big picture](#the-big-picture)
- [One instruction, end to end](#one-instruction-end-to-end)
- [Stage 1: Loading the image (`taroo::image`)](#stage-1-loading-the-image-tarooimage)
- [Stage 2: Instruction semantics (`taroo::sem`, `taroo::arch`)](#stage-2-instruction-semantics-taroosem-tarooarch)
- [Stage 3: Discovery (`taroo::discover`)](#stage-3-discovery-taroodiscover)
- [Stage 4: Lifting to LLVM IR (`taroo::lift`)](#stage-4-lifting-to-llvm-ir-taroolift)
- [Stage 5: Analysis and clean IR (`taroo::analysis`)](#stage-5-analysis-and-clean-ir-tarooanalysis)
- [Stage 6: Devirtualization (`taroo::devirt`)](#stage-6-devirtualization-taroodevirt)
- [Stage 7: Testing (`taroo::testing`)](#stage-7-testing-tarootesting)
- [Libraries and build rules](#libraries-and-build-rules)
- [Pitfalls worth knowing](#pitfalls-worth-knowing)
- [Debug environment variables](#debug-environment-variables)

---

## The big picture

taroo reads machine code (x86-64 or AArch64), turns every instruction into
LLVM IR using Architectura's formal instruction semantics, and then lets LLVM
and taroo's own analyses clean that IR up. Two pipelines share the first
stages:

1. **Whole-program lifting.** Load a binary, find its functions, lift them
   to *state-passing* IR, recover stack frames and calling conventions, and
   rewrite the result into *clean* IR with native function signatures.
2. **Devirtualization.** For code protected by a virtualizing obfuscator,
   lift one VM handler at a time as a *region*, evaluate it symbolically, and
   rebuild the guest program the VM interprets.

```mermaid
flowchart TD
    File["PE / ELF / Mach-O / raw bytes"] --> Image["1. image<br/>BinaryImage"]
    Image --> Sem["2. sem + arch<br/>Fragment (RTL), RegisterFile"]
    Sem --> Discover["3. discover<br/>Program (functions, CFGs, jump tables)"]
    Discover --> Lift["4. lift<br/>state-passing LLVM IR"]
    Lift --> Analysis["5. analysis<br/>ProgramFacts, signatures, clean IR"]
    Sem --> Region["6. devirt<br/>Region -> IR -> ByteStore evaluation"]
    Image --> Region
    Region --> Guest["guest CFG + block semantics"]
    Lift -. "ORC JIT" .-> Testing["7. testing<br/>difftests vs archsem::Machine"]
    Analysis -. "ORC JIT" .-> Testing
```

Three external pieces do much of the heavy lifting:

- **[Architectura](https://github.com/valeria-org/architectura)** (`archsem-capi`)
  decodes instructions and describes each one as a small typed dataflow graph
  (RTL). It also ships a reference interpreter, `archsem::Machine`, that the
  tests compare against.
- **[bitwright](https://github.com/valeria-org/bitwright)** (`bitwright-ffi`)
  simplifies bit-vector expressions (including mixed boolean-arithmetic
  obfuscation) and checks IR equivalence.
- **LLVM 21** provides the IR, the optimizer, the object-file parsers and the
  ORC JIT.

## One instruction, end to end

Run `taroo disasm x86-64 48 01 d8` and then `taroo lift x86-64 48 01 d8` on
a built tree to see this yourself.

1. `48 01 d8` is `add rax, rbx`. `sem::Lifter::lift_instruction` hands the
   bytes to Architectura and gets back a `sem::Fragment`: nodes such as
   `read_reg rax`, `read_reg rbx`, `add`, a few flag computations and
   `write_reg rax`, plus a `Control` that says "fall through to the next
   instruction".
2. `lift::FragmentTranslator::emit` walks those nodes in order. Each
   `read_reg` becomes a load from the State struct (`StateLayout::read`),
   `add` becomes an LLVM `add`, and each `write_reg` becomes a store
   (`StateLayout::write`, which applies the sub-register rules, for example a
   write to `eax` zero-extends into `rax`).
3. The result is a function of the form
   `ptr @f(ptr noalias %state, ptr %mem)`. Registers live in `%state`;
   guest memory is reached only through runtime calls such as
   `__taroo_read_64(%mem, addr)`. Because those calls are declared as touching
   only *inaccessible* memory, LLVM's optimizer can keep registers in SSA
   values across them.
4. `lift::optimize` runs LLVM's standard pipeline, which removes the flag
   computations nothing reads.

Every later stage builds on this one translation: a function is many
fragments wired by a CFG, and a VM handler is many fragments wired by the
handler's own jumps.

---

## Stage 1: Loading the image (`taroo::image`)

**In:** a file or a byte buffer. **Out:** a `BinaryImage`.

`BinaryImage` is how every later stage sees the binary. It holds the mapped
segments, symbols, imports and exports, relocated pointer slots, unwind
handlers and the *function seeds* (addresses believed to start a function,
each tagged with why). Its header contains no LLVM types, and it keeps the
file bytes alive itself, so it can be passed around freely.

| What | Where |
| --- | --- |
| The image model: `BinaryImage`, `Segment`, `Section`, `Symbol`, `Import`, `Export`, `FunctionSeed`, `SeedSource`, `UnwindHandler`, `FunctionChunk` | `include/taroo/image/image.hpp`, `src/image/image.cpp` |
| Entry points: `load_file`, `load_memory`, `load_raw`, `LoadOptions` | `include/taroo/image/loader.hpp`, `src/image/loader.cpp` |
| Builder shared by the loaders (`ImageBuilder`) | `src/image/loader_internal.hpp` |
| PE32+ (x86-64, ARM64, ARM64EC, ARM64X) | `src/image/coff.cpp` |
| ELF64 (x86-64, AArch64) | `src/image/elf.cpp` |
| Mach-O (thin and universal) | `src/image/macho.cpp` |

How the loaders work:

- Each loader parses the file with `llvm::object` and feeds an
  `ImageBuilder`. `ImageBuilder::build()` sorts segments, drops overlaps,
  merges duplicate seeds and drops seeds outside executable memory.
- **PE:** import names come from the Import Lookup Table, while
  `Import::slot` is the Import Address Table entry the loader fills in. Keeping
  the two apart matters for bound imports and stops later stages from
  constant-folding on-disk IAT bytes. Seeds come from exports, COFF symbols,
  `.pdata`, TLS callbacks and Control Flow Guard tables; chained unwind
  records become `FunctionChunk`s instead of false function starts.
- **ELF:** maps the `PT_LOAD` segments and reads RELATIVE, RELR, GLOB_DAT,
  JUMP_SLOT and ABS64 relocations. A file without relocation sections (for
  example one whose section headers were stripped) has them read from the
  tables the dynamic section names instead (`DT_RELA`, `DT_REL`, `DT_RELR`,
  `DT_JMPREL`, with symbols from `DT_SYMTAB`). GOT slots are paired with PLT
  stubs, and seeds come from `.symtab`, `.dynsym`, `DT_INIT`/`DT_FINI`, the
  init/fini arrays and `.eh_frame`.
- **Mach-O:** maps `LC_SEGMENT_64`, reads the exports trie, classic rebases
  and chained fixups, stubs and lazy pointers, `LC_FUNCTION_STARTS` and
  `__eh_frame`.

Tests: `tests/image_test.cpp`, `tests/loader_test.cpp` (against the fixtures
built from `tests/fixtures/`).

---

## Stage 2: Instruction semantics (`taroo::sem`, `taroo::arch`)

**In:** instruction bytes at an address. **Out:** a `sem::Fragment` per
instruction, and `sem::Function` CFGs.

`taroo::sem` is a thin layer over Architectura's C++ header `archsem.hpp`.
Architectura reports errors with exceptions; `sem` converts them to
`taroo::Result<T>` (`std::expected<T, taroo::Error>`) so no exception ever
crosses an LLVM frame.

| What | Where |
| --- | --- |
| `sem::Lifter` (`lift_instruction`, `discover`), `LiftOptions`, `DiscoverOptions` | `include/taroo/sem/lifter.hpp`, `src/sem/lifter.cpp` |
| Deterministic resolution of unspecified values (`canonical_choice`) | `include/taroo/sem/choice.hpp`, `src/sem/choice.cpp` |
| Readable fragment listings for `taroo lift` | `include/taroo/sem/dump.hpp`, `src/sem/dump.cpp` |
| Mapping archsem register accesses onto taroo's register file; drift checks | `include/taroo/sem/registers.hpp`, `src/sem/registers.cpp` |
| Register files: `arch::RegisterFile`, `Register`, `RegKey`, `Slice` | `include/taroo/arch/register_file.hpp`, `src/arch/{register_file,x86_64,aarch64}.cpp` |

Things to know:

- A **fragment** is one instruction's RTL: a list of typed nodes (register
  reads and writes, arithmetic, memory accesses, intrinsics, *choices*) plus
  a `Control` naming the successors (fall-through, branch target, call target,
  return, computed target).
- A **choice** is a value the architecture leaves unspecified, such as an
  undefined flag. `canonical_choice` always picks the same value, so the
  lifter and the reference machine agree. Environment and entropy choices
  (`rdtsc`, `rdrand`) go to the runtime instead (`__taroo_environment`).
- An **opaque intrinsic** is an operation Architectura names but does not
  describe as RTL (`x86.cpuid`, AArch64 FP control queries, and so on). The
  translator turns most of them into calls to typed `__taroo_op.*` wrappers
  (see stage 4).
- The **register file** lists one entry per *parent* register (`rax`, not
  `eax`) and the rules for writing a part of one: 32-bit GPR writes
  zero-extend, 8/16-bit writes merge, legacy SSE writes merge into `zmm`,
  VEX/EVEX and AArch64 vector writes zero the rest. `sem::check_registers` and
  `taroo regcheck` detect when Architectura and these tables drift apart.

Tests: `tests/sem_lifter_test.cpp`, `tests/arch_test.cpp`.

---

## Stage 3: Discovery (`taroo::discover`)

**In:** a `BinaryImage`. **Out:** a `discover::Program`, a map from entry
address to `FunctionInfo` (each with its CFG, jump tables, exception entries
and flags such as `noreturn`).

| What | Where |
| --- | --- |
| `discover_program`, `Program`, `FunctionInfo`, `DiscoveryOptions`, `FoundBy` | `include/taroo/discover/program.hpp`, `src/discover/program.cpp` |
| Jump-table resolution: `ResolvedJumps`, `JumpTableOptions` | `include/taroo/discover/jump_tables.hpp`, `src/discover/jump_tables.cpp` |
| Exception handlers from unwind data: `ExceptionHandler` | `include/taroo/discover/exceptions.hpp`, `src/discover/exceptions.cpp` |

`discover_program` is a worklist over function entries. Each wave recovers
CFGs in parallel (`core/parallel.hpp`):

1. **Exception pre-pass.** SEH scope tables, MSVC `__CxxFrameHandler3`/`4`
   tables and Itanium LSDA call-site tables name code that no normal edge
   reaches. Targets inside a function become extra block entries; funclets
   become functions of their own.
2. **Seeds, calls and tail jumps.** Start from `image.seeds()` and follow
   direct calls, calls through import slots and direct jumps out of a
   function.
3. **Code references.** 64-bit constants in lifted RTL and relocated pointer
   slots that land on executable code become new functions.
4. **Jump tables.** The function is lifted to optimized IR with a
   `__taroo_jump_site(site, target)` marker at each indirect jump. The target
   is sliced back to one index value, bounded by LLVM's range analysis and
   the dominating comparisons, and evaluated for every index against the
   image. Newly found targets are added to the CFG and the analysis repeats
   until the set of tables stops changing, because new blocks can invalidate
   an earlier bound.
5. **Clean-up.** Functions that run into a neighbour are cut back and
   re-discovered with a bounded scope (exposing tail calls), and a fixpoint
   marks `noreturn` functions, including a list of known noreturn imports.

Tests: `tests/discover_test.cpp`, `tests/function_test.cpp`.

---

## Stage 4: Lifting to LLVM IR (`taroo::lift`)

**In:** fragments and CFGs. **Out:** LLVM functions of the form
`ptr @sub_<hex>(ptr noalias %state, ptr %mem)`.

| What | Where |
| --- | --- |
| The module: target triple and fixed data layout (`create_module`) | `include/taroo/lift/module.hpp`, `src/lift/module.cpp` |
| The guest State struct `taroo.state.<arch>`: `StateLayout`, `StateBuffer` | `include/taroo/lift/state.hpp`, `src/lift/state.cpp` |
| The runtime interface (`__taroo_*` declarations and their memory effects) | `include/taroo/lift/runtime.hpp`, `src/lift/runtime.cpp` |
| Fragment to IR: `FragmentTranslator`, `PcInserter` | `include/taroo/lift/translator.hpp`, `src/lift/translator.cpp` |
| CFG to function: `translate_function`, `FunctionOptions` | `include/taroo/lift/function.hpp`, `src/lift/function.cpp` |
| Optimization and size counters: `optimize`, `IrStats` | `include/taroo/lift/optimize.hpp`, `src/lift/optimize.cpp` |

How a function is built (`src/lift/function.cpp`):

- The registers the function touches are copied from `%state` into a local
  State alloca on entry ("state promotion"), so SROA can turn them into SSA
  values. The copy is written back wherever control leaves the function:
  returns, calls, tail jumps, faults and block-budget exits.
- Identical guest blocks share one `alwaysinline` helper, which is inlined
  again after translation. This keeps the translator's work small for code
  with many repeated blocks.
- Every instruction carries `!taroo.pc` metadata with its guest address.

How a fragment is translated (`src/lift/translator.cpp`):

- Arithmetic is made *total*: shifts by the width or more, division by zero
  and `INT_MIN / -1` are guarded with `select`s, because LLVM gives those
  poison or undefined behaviour while the hardware defines them.
- Memory accesses become runtime calls. Architectura routes every AArch64
  address computation through the opaque intrinsic
  `aarch64.memory.address(base, raw, flags, delta, enabled)` (and the
  `unprivileged` and SIMD post-index variants); `address_intrinsic` lowers
  these inline to plain IR so stack accesses stay visible to the analyses.
- Other opaque intrinsics become calls to typed wrappers named
  `__taroo_op.<name>.<signature>`, which call `__taroo_opaque` with argument
  and result buffers.
- A fault branches to a block that stores the faulting PC, calls
  `__taroo_fault` and returns.

The runtime interface is the contract between lifted code and whoever runs
it (the JIT in tests, an emulator, the clean-IR lowering):

| Callback | Purpose |
| --- | --- |
| `__taroo_read_{8,16,32,64}`, `__taroo_write_{8,16,32,64}` | Scalar guest memory access. |
| `__taroo_read`, `__taroo_write` | Any-size access through a buffer (vectors, x87). |
| `__taroo_fault`, `__taroo_stop` | Architectural exception, or an unmodelled or unreachable point. |
| `__taroo_call_indirect`, `__taroo_unresolved` | Calls whose target is known only at run time. |
| `__taroo_monitor_arm`, `__taroo_monitor_check` | Exclusive-monitor reservations (`ldxr`/`stxr`). |
| `__taroo_environment` | `rdtsc`, `rdrand` and similar values. |
| `__taroo_opaque` (via `__taroo_op.*`) | Opaque intrinsics such as `cpuid`. |
| `__taroo_tick`, `__taroo_unwind` | Block budget, exception-edge selection. |
| `__taroo_jump_site`, `__taroo_return_site` | Analysis markers that survive `-O2`. |

The full signatures and memory effects are documented in
`include/taroo/lift/runtime.hpp`.

Tests: `tests/translator_test.cpp` (including difftests against the
reference machine), `tests/llvm_smoke_test.cpp`, `tests/mba_intrinsics_test.cpp`.

---

## Stage 5: Analysis and clean IR (`taroo::analysis`)

**In:** a `Program`. **Out:** a `ProgramModule` (all functions in one
module), `ProgramFacts`, and optionally a `CleanProgram` with native
signatures.

| What | Where |
| --- | --- |
| Whole-program lift: `lift_program`, `ProgramModule`, `ProgramLiftOptions` | `include/taroo/analysis/program_module.hpp`, `src/analysis/program_module.cpp` |
| Stack-pointer values: `StackPointerAnalysis`, `SpValue` | `include/taroo/analysis/stack_pointer.hpp`, `src/analysis/stack_pointer.cpp` |
| Stack frames to allocas: `promote_stack`, `StackPromotionStats` | `include/taroo/analysis/stack_promotion.hpp`, `src/analysis/stack_promotion.cpp` |
| Calling conventions and prototypes: `Signature`, `Param`, `FieldAccess`, `emit_native_wrapper` | `include/taroo/analysis/signature.hpp`, `src/analysis/signature.cpp` |
| Program facts: `analyze`, `ProgramFacts`, `FunctionFacts`, `Xref` | `include/taroo/analysis/facts.hpp`, `src/analysis/facts.cpp` |
| JSON / DOT export for `taroo analyze` | `include/taroo/analysis/export.hpp`, `src/analysis/export.cpp` |
| Clean IR: `lift_clean`, `CleanOptions`, `CleanProgram` | `include/taroo/analysis/clean.hpp`, `src/analysis/clean.cpp` |
| MBA simplification via bitwright: `simplify_mba`, `simplify_predicates` | `include/taroo/analysis/mba.hpp`, `src/analysis/mba.cpp` |
| Bitwise-addition loops to `add`: `simplify_carry_loops` | `include/taroo/analysis/carry_loop.hpp`, `src/analysis/carry_loop.cpp` |

The analyses run in this order:

1. **`lift_program`** lifts every function into one module, turns calls to
   import stubs into calls to `import.<name>` declarations and resolved jump
   tables into `switch`es, and optimizes with `-O2`.
2. **Stack-pointer analysis** answers "is this IR value the entry SP plus
   k?" with a small lattice (`Top`, a constant offset, not-SP, `Bottom`). The
   other analyses build on it.
3. **Stack promotion** rewrites accesses to the function's own frame into an
   alloca, but only when the frame provably does not escape. SROA then turns
   spills and saved registers into SSA values.
4. **Signature recovery** works out which argument registers a function
   reads, their widths, and whether it returns a value, for the Win64, SysV64
   and AAPCS64 conventions. It also recognizes callee-saved registers,
   pointer parameters and struct field accesses, and repeats across the call
   graph until the prototypes stop changing.
5. **`analyze`** collects all of that into `ProgramFacts`, together with
   cross-references, strings and recognized runtime helpers (`__chkstk`,
   CFG dispatch thunks, delay-load thunks).
6. **`lift_clean`** uses the facts to produce IR without the State struct
   or the memory token: functions that follow the calling convention get
   native definitions, calls become native calls, the image becomes an
   `@image` global, and guest memory accesses are lowered to the stack frame,
   pointer arguments or `@image` wherever provenance allows. It finishes with
   `-O2`, read-only load folding and named data aliases.

Tests: `tests/analysis_test.cpp`, `tests/native_test.cpp`,
`tests/carry_loop_test.cpp`, `tests/bitwright_test.cpp`.

---

## Stage 6: Devirtualization (`taroo::devirt`)

**In:** an image, an entry address and (optionally) concrete values for the
VM's bookkeeping registers. **Out:** lifted regions, evaluated states, and in
the end a guest CFG with per-block semantics.

A VM handler is not a function: it is a chain of jumps and `call`/`ret`
pairs used as jumps, padded with junk and opaque predicates, ending in a
computed jump to the next handler. taroo handles it in five steps.

| Step | Key types and functions | Files |
| --- | --- | --- |
| 1. Recover the handler's code | `Region`, `RegionStep`, `RegionExit`, `recover_region`, `recover_call_region`, `RegionFragmentCache` | `include/taroo/devirt/region.hpp`, `src/devirt/region.cpp` |
| 2. Lift it to IR | `lift_region`, `RegionLiftOptions`, `StackWindow` (internal) | `include/taroo/devirt/lift.hpp`, `src/devirt/lift.cpp` |
| 3. Evaluate it | `evaluate`, `ByteStore`, `EvalResult`, `PagedByteMap`, `SemanticExpression` | `include/taroo/devirt/{eval,paged_byte_map,expression}.hpp`, `src/devirt/{eval,expression,normalize,prove_constants}.cpp`, `src/devirt/symbolic.hpp` |
| 4. Walk the handlers | `explore_paths`, `NativeHandlerCache`, `recover_guest_cfg`, `GuestCfg`, `BytecodeDispatch` | `include/taroo/devirt/{explore,guest_cfg}.hpp`, `src/devirt/{explore,guest_cfg}.cpp` |
| 5. Describe each guest block | `recover_block_semantics`, `BlockSemantics`, `BlockOutcome`, `summarize_walk`, `HandlerSummary` | `include/taroo/devirt/{block_semantics,summary}.hpp`, `src/devirt/{block_semantics,summary,export}.cpp` |

**1. Regions.** `recover_region` collects every instruction reachable from
the entry through flow whose target is known statically (following `call`
targets when `obfuscated_flow` is set) and stops at computed transfers, which
become `RegionExit::Dispatch` exits.

**2. Region lifting.** `lift_region` builds one LLVM function over the State,
`i64 @name(ptr %state, ptr %mem)`, that returns the address control goes to
next. With concrete bookkeeping registers (`RegionLiftOptions::concrete`) the
optimizer can fold most of the handler away. Two helpers make that work:

- **Image folding** (`fold_image_reads`) replaces reads of read-only image
  bytes at constant addresses with their values.
- **The stack window** (`StackWindow` in `src/devirt/lift.cpp`) mirrors the
  guest stack around the concrete stack pointer in one alloca, `vm.stack`.
  Runtime reads and writes at constant addresses inside it become loads and
  stores on the alloca, so a value pushed and popped again folds. The window
  is seeded from runtime memory at entry (through a snapshot,
  `vm.stack.entry`) so slots the handler never wrote read their real value.
  Between optimization rounds, keep-alive calls stop LLVM from deleting the
  window before later rounds have rewritten every access onto it.
  `finish()` removes them, optimizes again and drops the seed read if nothing
  reads an unwritten slot.

**3. Evaluation.** LLVM cannot forward overlapping unaligned stack accesses
(`mov eax, [rsp+3]` across two pushes), but an evaluator that sees memory as
bytes can. `evaluate` interprets the region's IR over a `ByteStore`: layered
copy-on-write byte maps (`PagedByteMap`) for concrete bytes, unknown bytes
with their provenance, known bits and symbolic slices. Values are tracked at
three levels: concrete `APInt`s, `KnownBits`, and exact bitwright expressions
(also for IEEE-754 floating point). An instruction that could be poison in
LLVM gets a fresh opaque symbol instead of an unsound formula.

**4. Walking the VM.** `explore_paths` runs handler after handler, forking
where the evaluator stops on guest data. `recover_guest_cfg` does the same as
an abstract interpretation with widening at loops and identifies *bytecode
dispatches*: a guest instruction is one handler at one bytecode location.

**5. Block semantics.** `recover_block_semantics` replays each guest block
from a symbolic entry state and records, per path, the guards that select it,
every byte it writes and where it goes next. The tools in `tools/`
(`taroo-vmcfg`, `lower_block_semantics.py`, the `prove_*.py` scripts) turn
these into checked LLVM IR, C and proofs; see
[docs/DEVIRT_AND_PROOFS.md](docs/DEVIRT_AND_PROOFS.md).

Tests: `tests/devirt_*_test.cpp`, `tests/native_call_region_test.cpp`, and
the Python `devirt.*` tests (`tests/*.py`).

---

## Stage 7: Testing (`taroo::testing`)

**In:** lifted IR. **Out:** pass/fail reports comparing it with
Architectura's reference machine (or with another lift).

| What | Where |
| --- | --- |
| JIT runtime: `JitMemory`, `define_runtime`, opaque-intrinsic models (`has_opaque_model`, `emulate_opaque`) | `include/taroo/testing/jit_runtime.hpp`, `src/testing/jit_runtime.cpp` |
| Instruction and function difftests: `run_difftest`, `run_function_difftest`, `DiffOptions`, `DiffReport` | `include/taroo/testing/difftest.hpp`, `src/testing/difftest.cpp` |
| Clean IR vs state-passing IR: `run_clean_difftest`, `CleanDiffOptions`, `CleanDiffReport` | `include/taroo/testing/clean_difftest.hpp`, `src/testing/clean_difftest.cpp` |

- The **JIT runtime** implements every `__taroo_*` callback over a sparse
  byte memory backed by the image, and records faults, stops, wild reads and
  opaque calls so a run can be skipped when it cannot be compared. The
  opaque-intrinsic models (`x86.cpuid`, `x86.xgetbv`,
  `aarch64.fp.round.controls`) are shared with the reference machine so both
  sides agree.
- The **difftest** JIT-compiles a lifted instruction (or function), runs it
  from a random register and memory state, runs the same code on
  `archsem::Machine` from the same state, and compares registers, PC and
  every written byte. Cases it cannot compare are counted as skipped, with a
  reason, rather than passed.
- The **clean difftest** runs `lift_clean` output and the state-passing lift
  of the same functions on the same random arguments.

The GoogleTest suite (`tests/*.cpp`, built as `taroo-tests`) runs these over
fixtures that CMake cross-compiles from `tests/fixtures/` for every format and
architecture; see `tests/CMakeLists.txt`.

---

## Libraries and build rules

`src/CMakeLists.txt` builds one static library per stage. A library links
only the layers below it:

```mermaid
flowchart BT
    core["core<br/>Arch, Error, parallel_for"]
    arch["arch<br/>RegisterFile"]
    expr["expr<br/>bitwright facade"]
    image["image<br/>BinaryImage, loaders"]
    sem["sem<br/>archsem facade"]
    lift["lift<br/>State, runtime, translator"]
    discover["discover<br/>Program, jump tables"]
    analysis["analysis<br/>facts, ABI, clean IR, MBA"]
    devirt["devirt<br/>regions, evaluator, guest CFG"]
    testing["testing<br/>JIT runtime, difftests"]

    arch --> core
    expr --> core
    image --> core
    sem --> image & arch
    lift --> sem
    discover --> lift
    analysis --> discover
    devirt --> analysis
    testing --> analysis
```

Build rules that are easy to trip over:

- **No RTTI, contained exceptions** (`cmake/TarooOptions.cmake`). taroo
  compiles with `-fno-rtti` / `/GR-` so it can subclass LLVM types built
  without RTTI. Exceptions stay on only to catch `archsem::Error` and Z3
  errors at the facade; every public API returns `taroo::Result<T>`.
- **Static CRT on Windows** (`CMakeLists.txt`, `cmake/TarooCargo.cmake`).
  The prebuilt LLVM is a static `/MT` Release build, so every target, even in
  the Debug preset, uses `/MT` and `_ITERATOR_DEBUG_LEVEL=0`, and the Rust
  libraries are built with `+crt-static`.
- **Rust dependencies** are fetched with `FetchContent` and built by Cargo
  (`cmake/TarooCargo.cmake`, `TarooArchsem.cmake`, `TarooBitwright.cmake`).
  Configuration fails early if Cargo is older than 1.100.

---

## Pitfalls worth knowing

- **Undefined flags** vary between CPUs. Keep them as choices or dead
  values; never assume a value unless it was measured.
- **LLVM poison is not hardware behaviour.** Shifts, divisions,
  `ctlz`/`cttz` and `freeze` must be guarded before going to or coming from
  bitwright or Z3, whose operators are total.
- **Partial register writes** zero-extend or merge depending on the
  instruction encoding; `RegisterFile` and `StateLayout::write` encode the
  rules, so do not write State fields directly.
- **Guest addresses are not host pointers.** `lift_clean` lowers memory
  through stack, argument or `@image` provenance, never by casting an
  arbitrary integer to a pointer.
- **PE import tables:** keep the name lookup (ILT) apart from the slot (IAT),
  and never fold reads of IAT slots.
- **Concrete inputs are assumptions.** `--set`, replay choices and explored
  paths describe behaviour under specific entry values, not for all inputs,
  unless a proof script discharges them.

---

## Debug environment variables

| Variable | Where | Effect |
| --- | --- | --- |
| `TAROO_DEBUG_ABI` | `src/analysis/signature.cpp` | Traces signature and calling-convention inference. |
| `TAROO_DEBUG_PROMOTE` | `src/analysis/stack_promotion.cpp` | Prints stack promotion decisions and why a frame was rejected. |
| `TAROO_DEBUG_FOLD` | `src/analysis/clean.cpp` | Prints how many read-only `@image` loads were folded per round. |
| `TAROO_DEBUG_MBA` | `src/analysis/mba.cpp` | Prints MBA rewrite counts per function. |
| `TAROO_DUMP_JUMP_TABLES` | `src/discover/jump_tables.cpp` | Dumps the jump-table analysis IR and translation failures. |
| `TAROO_TRACE_JUMPS` | `src/discover/jump_tables.cpp` | Traces the jump-table slices and range bounds. |
