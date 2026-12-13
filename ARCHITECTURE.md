# How taroo works

This guide walks through taroo one stage at a time: what problem each stage solves, how data transforms along the way, and which files to open when reading the code.

See [README.md](README.md) for quickstart and building, [examples/README.md](examples/README.md) for runnable C++23 walkthroughs, [docs/CLI.md](docs/CLI.md) for all `taroo` commands, and [docs/DEVIRT.md](docs/DEVIRT.md) for VM devirtualization.

## Contents

- [The big picture](#the-big-picture)
- [Suggested reading order](#suggested-reading-order)
- [Core mental models](#core-mental-models)
- [One instruction, end to end](#one-instruction-end-to-end)
- [Stage 1: Loading the image (`taroo::image`)](#stage-1-loading-the-image-tarooimage)
- [Stage 2: Instruction semantics & ABI (`taroo::sem`, `taroo::arch`)](#stage-2-instruction-semantics--abi-taroosem-tarooarch)
- [Stage 3: Discovery (`taroo::discover`)](#stage-3-discovery-taroodiscover)
- [Stage 4: Lifting to LLVM IR (`taroo::lift`)](#stage-4-lifting-to-llvm-ir-taroolift)
- [Stage 5: Analysis, clean IR, and `Pipeline` (`taroo::analysis`)](#stage-5-analysis-clean-ir-and-pipeline-tarooanalysis)
- [Stage 6: Devirtualization (`taroo::devirt`, optional)](#stage-6-devirtualization-taroodevirt-optional)
- [Stage 7: Differential testing (`taroo::testing`)](#stage-7-differential-testing-tarootesting)
- [Libraries and build rules](#libraries-and-build-rules)
- [Glossary](#glossary)
- [Pitfalls worth knowing](#pitfalls-worth-knowing)
- [Debug environment variables](#debug-environment-variables)

---

## The big picture

taroo translates x86-64 and AArch64 machine code into LLVM 21 IR using formal instruction semantics from Architectura, then recovers higher-level structure (functions, stacks, parameters, clean native functions, or devirtualized guest CFGs). Two pipelines share the early stages:

1. **Whole-program lifting and recompilation (`taroo::Pipeline`).** Load a binary, discover functions and jump tables, lift to *state-passing* LLVM IR, recover stack frames and calling conventions, and rewrite into *clean* native LLVM IR (or scalar C23).
2. **Devirtualization (`taroo::devirt`, optional).** For virtualized or obfuscated code, lift each handler as a bounded *region*, evaluate it over a byte-addressed `ByteStore`, and recover the guest CFG and block transfer functions.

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

External foundations:

- **[Architectura](https://github.com/valeria-org/architectura)** (`archsem-capi` v0.6.0, C ABI 4.12) provides the instruction decoder, typed RTL lifter, bit-level known/demanded analysis (`RegisterBitAnalysis`), and `archsem::Machine`. taroo builds the wrapper without `symex` by default. Set `ARCHSEM_SYMEX=ON` to include the native symbolic report API. LLVM refinement and symbolic evaluation use the independent bitwright FFI.
- **[bitwright](https://github.com/valeria-org/bitwright)** (`bitwright-ffi`, C ABI 2): bit-vector simplification (including MBA deobfuscation) and equivalence verification.
- **LLVM 21**: IR, `-O2` optimization pipeline, ELF/Mach-O readers, and ORC `LLJIT`.

---

## Suggested reading order

If you are reading the source code to learn how everything fits together, read from small/foundational to large:

| Step | Files to open | Why start here |
| --- | --- | --- |
| 1 | [include/taroo/core/arch.hpp](include/taroo/core/arch.hpp), [include/taroo/core/error.hpp](include/taroo/core/error.hpp), [include/taroo/arch/abi.hpp](include/taroo/arch/abi.hpp) | See the tiny shared vocabulary: `Arch`, `Result<T>`, and the calling-convention tables. |
| 2 | [examples/01_lift_instruction.cpp](examples/01_lift_instruction.cpp), [include/taroo/sem/lifter.hpp](include/taroo/sem/lifter.hpp) | See how raw bytes turn into Architectura RTL nodes and register bit facts. |
| 3 | [include/taroo/lift/state.hpp](include/taroo/lift/state.hpp), [include/taroo/lift/runtime.hpp](include/taroo/lift/runtime.hpp), [src/lift/translator.cpp](src/lift/translator.cpp) | Understand how `%state`, `%mem`, sub-register writes, and RTL ops become LLVM instructions. |
| 4 | [include/taroo/pipeline.hpp](include/taroo/pipeline.hpp), [src/analysis/pipeline.cpp](src/analysis/pipeline.cpp), [src/analysis/clean/native_entries.cpp](src/analysis/clean/native_entries.cpp) | Trace how state-passing IR gets rewritten into clean native-signature functions (`taroo::Pipeline`). |
| 5 | [include/taroo/discover/program.hpp](include/taroo/discover/program.hpp), [src/discover/jump_tables.cpp](src/discover/jump_tables.cpp) | Learn how function boundaries and switch jump tables are discovered from stripped binaries. |
| 6 | [docs/DEVIRT.md](docs/DEVIRT.md), [src/devirt/eval/byte_store.cpp](src/devirt/eval/byte_store.cpp), [src/devirt/eval/evaluator.cpp](src/devirt/eval/evaluator.cpp) | Explore byte-granular symbolic evaluation and guest-CFG recovery for obfuscated handlers. |

---

## Core mental models

Three design choices explain almost everything else in taroo:

1. **Why lift to state-passing IR (`ptr @f(ptr noalias %state, ptr %mem)`) first?**
   When lifting a machine instruction or basic block in isolation, you do not yet know the function's true C parameters or return value, nor which flags future blocks will read. State-passing IR solves this cleanly:
   - `%state` holds the entire architectural register file (`%taroo.state.x86-64` or `%taroo.state.aarch64`), so partial register updates (`al`/`eax`/`rax`, `w0`/`x0`), condition flags, and vector registers are always unambiguous.
   - Guest memory accesses go through helper intrinsics `@__taroo_read_<bits>(%mem, addr)` and `@__taroo_write_<bits>(%mem, addr, val)` tagged with LLVM's `memory(inaccessiblemem: ...)` attribute. Because LLVM knows `%state` (`noalias`) cannot alias guest memory, standard `-O2` passes (`mem2reg`, `SROA`, `DSE`) promote register fields inside `%state` directly into SSA registers and drop dead flag updates automatically.

2. **How does `lift_clean` turn state-passing IR into native functions?**
   Suppose a binary contains `sample_add`: `lea eax, [rcx+rdx]; ret`. The clean pipeline runs four focused passes:
   - **`StackPointerAnalysis`** tracks how every instruction offsets `rsp`/`sp` relative to entry (`entry_sp - 8`, `entry_sp + 0`, etc.).
   - **`promote_stack`** turns accesses within a function's private, non-escaping stack frame into normal LLVM `alloca`s so LLVM optimizes local variables cleanly.
   - **`recover_signatures`** (3 phases: local scan → interprocedural fixpoint → ABI fitting) observes which registers/stack slots are read before written (parameters) and written before return (return values), deducing `i32 sample_add(i64 rcx, i64 rdx)`.
   - **`clean`** builds native-signature wrappers, lowers constant image reads to the embedded `@image` global when provenance is proven, and converts direct calls into direct LLVM calls — turning `sample_add` into a 2-instruction SSA function (`add` + `trunc`).

3. **Why test every stage against `archsem::Machine` with ORC JIT?**
   Instruction lifters and ABI heuristics can have subtle edge cases (flag parity, partial register masking, signed wrapping, Win64 vs SysV parameter slots). Instead of trusting eyeball inspection alone, `taroo::testing` compiles the lifted or cleaned LLVM IR into host machine code with ORC `LLJIT` and executes it on random states side by side with Architectura's reference interpreter (`archsem::Machine`).

---

## One instruction, end to end

Run `taroo disasm --bit-facts x86-64 48 01 d8` followed by `taroo lift x86-64 48 01 d8` (or build and run `example_01_lift_instruction`):

1. `48 01 d8` is `add rax, rbx`. `sem::Lifter::lift_instruction` decodes it via Architectura into a `sem::Fragment` (typed RTL nodes + `Control`). `sem::bit_effects` queries Architectura's `RegisterBitAnalysis` for exact known zero/one bits and read demand (e.g., `xor eax, eax` reports empty read demand and known-zero `rax`).
2. `lift::FragmentTranslator::emit` walks the RTL nodes: `read_reg` loads from `%state` (`StateLayout::read`), `add` emits LLVM `add`, and `write_reg` applies sub-register zero-extension/merging rules (`StateLayout::write`).
3. The lifted function has signature `ptr @insn(ptr %state, ptr %mem)`.
4. Running `-O2` (`lift::optimize` or `taroo lift-fn --opt --abi`) strips unobservable flag updates and collapses register traffic into SSA.

---

## Stage 1: Loading the image (`taroo::image`)

**In:** a file or byte buffer. **Out:** an immutable, LLVM-free `BinaryImage`.

| What | Where |
| --- | --- |
| `BinaryImage`, `ImageBuilder`, segments, symbols, imports, exports, seeds, unwind handlers, chunks | [include/taroo/image/image.hpp](include/taroo/image/image.hpp), [src/image/image.cpp](src/image/image.cpp) |
| Front end (`load_file`, `load_memory`, `load_raw`), symbol table pre-checks, self-contained `.eh_frame` parser | [include/taroo/image/loader.hpp](include/taroo/image/loader.hpp), [src/image/loader.cpp](src/image/loader.cpp), [src/image/loader_internal.hpp](src/image/loader_internal.hpp) |
| Self-contained PE32+ loader (x86-64, ARM64/EC/X) | [src/image/coff.cpp](src/image/coff.cpp) |
| ELF64 loader (x86-64, AArch64) | [src/image/elf.cpp](src/image/elf.cpp) |
| Mach-O 64-bit loader (thin & universal slices) | [src/image/macho.cpp](src/image/macho.cpp) |

Key loader properties (hardened by 10-minute ASan + libFuzzer campaigns per format under `tests/image/fuzz/`):

- **PE32+ (`coff.cpp`)** is completely self-contained and never instantiates `llvm::object::COFFObjectFile`. All header, section, export, import, delay-import, base-relocation, `.pdata`/`.xdata`, TLS, GuardCF, and optional MinGW COFF symbol walks are bounds-checked against file-backed bytes. Import names come from the Import Lookup Table (ILT) while `Import::slot` records the Import Address Table (IAT) slot.
- **ELF64 (`elf.cpp`)** parses `PT_DYNAMIC`/`SHT_DYNAMIC`, `SHT_DYNSYM`, `SHT_RELR`, and `SHT_REL`/`SHT_RELA` directly from bounded file spans, falls back to dynamic tables when section headers are stripped, clamps dynamic tables to file-backed segment tails, and validates invariants before calling LLVM's PLT stub decoder.
- **Mach-O (`macho.cpp`)** bounds load commands, indirect symbols, and symbol tables against the slice buffer and walks the exports trie and `LC_FUNCTION_STARTS` with cycle-safe, bounds-checked ULEB128 decoders.
- **`.eh_frame` / `__eh_frame` (`loader.cpp`)** uses a self-contained bounds-checked CIE/FDE parser rather than `llvm::DWARFContext::getEHFrame()`.

Tests: `tests/image/image_test.cpp`, `tests/image/loader_test.cpp`, `tests/image/fuzz/fuzz_{elf,coff,macho}.cpp`.

---

## Stage 2: Instruction semantics & ABI (`taroo::sem`, `taroo::arch`)

**In:** instruction bytes. **Out:** `sem::Fragment`, `sem::Function`, `sem::BitEffects`, and canonical register/ABI descriptions.

| What | Where |
| --- | --- |
| `arch::RegisterFile`, `Register`, `RegKey`, `Slice` | [include/taroo/arch/register_file.hpp](include/taroo/arch/register_file.hpp), `src/arch/{register_file,x86_64,aarch64}.cpp` |
| Single source of truth for calling conventions: `arch::Abi`, `CallingConv` (Win64, SysV64, AAPCS64), stack boundary layout, volatile flags | [include/taroo/arch/abi.hpp](include/taroo/arch/abi.hpp), [src/arch/abi.cpp](src/arch/abi.cpp) |
| `sem::Lifter`, `BitAnalysis`, `BitEffects`, `BitDemand`, `bit_effects`, `repeat_bit_effects` | [include/taroo/sem/lifter.hpp](include/taroo/sem/lifter.hpp), [src/sem/lifter.cpp](src/sem/lifter.cpp) |
| Deterministic `canonical_choice`, readable `dump` / `dump_bit_effects`, register-table drift checker | `include/taroo/sem/{choice,dump,registers}.hpp`, `src/sem/{choice,dump,registers}.cpp` |

`taroo::sem` catches all `archsem::Error` exceptions at the boundary and converts them into `taroo::Result<T>` (`std::expected<T, taroo::Error>`). `sem::Lifter::lift_instruction` retries without optimization on `LiftFailed`. Architectura's known-bit analysis now covers the full 2,048-bit SVE register width.

Tests: `tests/core/arch_test.cpp`, `tests/core/sem_lifter_test.cpp`.

---

## Stage 3: Discovery (`taroo::discover`)

**In:** `BinaryImage`. **Out:** `discover::Program` (per-function CFGs, jump tables, unwind handlers, call targets, `noreturn` flags).

| What | Where |
| --- | --- |
| Parallel worklist discovery: `discover_program`, `Program`, `FunctionInfo` | [include/taroo/discover/program.hpp](include/taroo/discover/program.hpp), [src/discover/program.cpp](src/discover/program.cpp) |
| Jump-table resolution: `resolve_jump_tables`, `ResolvedJumps`, `JumpTableOptions` | [include/taroo/discover/jump_tables.hpp](include/taroo/discover/jump_tables.hpp), [src/discover/jump_tables.cpp](src/discover/jump_tables.cpp) |
| Unwind handler decoding (PE SEH, C++ FH3/FH4, Itanium LSDA) | [include/taroo/discover/exceptions.hpp](include/taroo/discover/exceptions.hpp), [src/discover/exceptions.cpp](src/discover/exceptions.cpp) |

How `resolve_jump_tables` works:
1. Lifts the function with `__taroo_jump_site(site, target)` markers and `-O2`.
2. Slices `target` back to its input leaf and collects reaching branch guards as a DNF of predecessor guard clauses (`reaching_guard_clauses`), handling both single-path range checks and acyclic multi-path guards (e.g., MSVC `c == 'z' || c - 'a' < 5`).
3. Bounds candidate ranges through `condition_range` (handling direct `icmp`, `zext_of`, and boolean `and`/`or`/`xor` combinations such as AArch64 `cmp + b.hi`). Unpinned low-bits candidates must preserve every bit of the leaf demanded by the target (`demanded_leaf_bits`).
4. Concretely evaluates the target against `BinaryImage` for every feasible index and verifies every result points to executable code, iterating to a CFG fixed point so newly discovered blocks invalidate stale bounds.

Tests: `tests/discover/discover_test.cpp`, `tests/discover/jump_tables_test.cpp`.

---

## Stage 4: Lifting to LLVM IR (`taroo::lift`)

**In:** fragments and CFGs. **Out:** state-passing LLVM IR functions.

| What | Where |
| --- | --- |
| Module creation & data layout (`create_module`) | [include/taroo/lift/module.hpp](include/taroo/lift/module.hpp), [src/lift/module.cpp](src/lift/module.cpp) |
| Guest `State` struct (`StateLayout`, `StateBuffer`) | [include/taroo/lift/state.hpp](include/taroo/lift/state.hpp), [src/lift/state.cpp](src/lift/state.cpp) |
| Runtime declarations (`__taroo_*`) and zero-alloc IR matchers (`taroo::lift::runtime::match_*`) | [include/taroo/lift/runtime.hpp](include/taroo/lift/runtime.hpp), [src/lift/runtime.cpp](src/lift/runtime.cpp) |
| RTL-to-IR translator core and op/intrinsic lowering | [include/taroo/lift/translator.hpp](include/taroo/lift/translator.hpp), `src/lift/{translator_internal.hpp,translator.cpp,translator_ops.cpp}` |
| CFG-to-function translation with state promotion and block deduplication | [include/taroo/lift/function.hpp](include/taroo/lift/function.hpp), [src/lift/function.cpp](src/lift/function.cpp) |
| `-O2` optimization pipeline and IR stats | [include/taroo/lift/optimize.hpp](include/taroo/lift/optimize.hpp), [src/lift/optimize.cpp](src/lift/optimize.cpp) |

All runtime callback identification across `discover`, `analysis`, `devirt`, and `testing` goes through `taroo::lift::runtime` matchers rather than ad-hoc string comparisons.

Tests: `tests/lift/translator_test.cpp`, `tests/lift/function_test.cpp`, `tests/core/llvm_smoke_test.cpp`.

---

## Stage 5: Analysis, clean IR, and `Pipeline` (`taroo::analysis`)

**In:** `Program` (or a file path via `taroo::Pipeline`). **Out:** `ProgramModule`, `ProgramFacts`, `CleanProgram`, and optional C23 source.

| What | Where |
| --- | --- |
| High-level owning `taroo::Pipeline` and `taroo::recompile_file` | [include/taroo/pipeline.hpp](include/taroo/pipeline.hpp), [src/analysis/pipeline.cpp](src/analysis/pipeline.cpp) |
| Whole-program state-passing lift (`lift_program`) | [include/taroo/analysis/program_module.hpp](include/taroo/analysis/program_module.hpp), [src/analysis/program_module.cpp](src/analysis/program_module.cpp) |
| Stack-pointer lattice analysis (`StackPointerAnalysis`) | [include/taroo/analysis/stack_pointer.hpp](include/taroo/analysis/stack_pointer.hpp), [src/analysis/stack_pointer.cpp](src/analysis/stack_pointer.cpp) |
| Non-escaping stack frame promotion + rejection telemetry (`promote_stack`, `StackPromotionStats`) | [include/taroo/analysis/stack_promotion.hpp](include/taroo/analysis/stack_promotion.hpp), [src/analysis/stack_promotion.cpp](src/analysis/stack_promotion.cpp) |
| Signature & ABI recovery (local scan, interprocedural fixpoint, ABI fitting) | [include/taroo/analysis/signature.hpp](include/taroo/analysis/signature.hpp), `src/analysis/signature/{signature_internal.hpp,scanner_internal.hpp,local_scan.cpp,scanner_uses.cpp,interprocedural.cpp,abi_fit.cpp}` |
| Whole-program facts, xrefs, strings, and runtime helpers (`analyze`) | [include/taroo/analysis/facts.hpp](include/taroo/analysis/facts.hpp), [src/analysis/facts.cpp](src/analysis/facts.cpp) |
| Clean native-signature IR lowering (native entries, `@image` global, memory lowering) | [include/taroo/analysis/clean.hpp](include/taroo/analysis/clean.hpp), `src/analysis/clean/{clean_internal.hpp,native_entries.cpp,image_global.cpp,memory_lowering.cpp}` |
| LLVM IR to C23 backend (`emit_c`) | [include/taroo/analysis/emit_c.hpp](include/taroo/analysis/emit_c.hpp), [src/analysis/emit_c.cpp](src/analysis/emit_c.cpp) |
| MBA & predicate simplification (`simplify_mba`, `simplify_predicates`) and carry-loop folding | `include/taroo/analysis/{mba,carry_loop}.hpp`, `src/analysis/{mba,carry_loop}.cpp` |
| Analysis DOT / JSON export (`taroo analyze`) | [include/taroo/analysis/export.hpp](include/taroo/analysis/export.hpp), [src/analysis/export.cpp](src/analysis/export.cpp) |

Tests: `tests/analysis/{analysis_test,analysis_difftest_test,emit_c_test,native_test,mba_intrinsics_test,carry_loop_test}.cpp`.

---

## Stage 6: Devirtualization (`taroo::devirt`, optional)

Built when `TAROO_BUILD_DEVIRT=ON` (default). See [docs/DEVIRT.md](docs/DEVIRT.md) for the full walkthrough.

| Step | Key types and functions | Files |
| --- | --- | --- |
| 1. Region recovery | `Region`, `recover_region`, `recover_call_region`, `RegionFragmentCache` | [include/taroo/devirt/region.hpp](include/taroo/devirt/region.hpp), [src/devirt/region.cpp](src/devirt/region.cpp) |
| 2. Region lifting | `lift_region`, `RegionLiftOptions`, `fold_image_reads` | [include/taroo/devirt/lift.hpp](include/taroo/devirt/lift.hpp), [src/devirt/lift.cpp](src/devirt/lift.cpp) |
| 3. Partial / symbolic evaluation | `ByteStore`, `evaluate`, `EvalResult`, `PagedByteMap`, `SemanticExpression` | `include/taroo/devirt/{eval,paged_byte_map,expression}.hpp`, `src/devirt/eval/{eval_internal.hpp,byte_store.cpp,widen.cpp,external_models.cpp,definedness.cpp,symbolic_ops.cpp,instructions.cpp,evaluator.cpp}`, `src/devirt/{expression,normalize,prove_constants}.cpp` |
| 4. Exploration & guest CFG | `explore_paths`, `NativeHandlerCache`, `recover_guest_cfg`, `GuestCfg` | `include/taroo/devirt/{explore,guest_cfg}.hpp`, `src/devirt/{explore,guest_cfg}.cpp` |
| 5. Block semantics, summaries, export | `recover_block_semantics`, `summarize_walk`, `guest_cfg_{dot,json,summary}` | `include/taroo/devirt/{block_semantics,summary,export}.hpp`, `src/devirt/{block_semantics,summary,export}.cpp` |

Tests: `tests/devirt/*_test.cpp` (38 test files covering exactness, widening, byte-store semantics, external models, FP, TEB/TLS, fault exits, and Z3 proofs).

---

## Stage 7: Differential testing (`taroo::testing`)

**In:** lifted IR (or generated C programs). **Out:** pass/fail reports against `archsem::Machine` under LLVM ORC `LLJIT`.

| What | Where |
| --- | --- |
| JIT runtime (`JitMemory`, `define_runtime`, shared opaque models) | [include/taroo/testing/jit_runtime.hpp](include/taroo/testing/jit_runtime.hpp), [src/testing/jit_runtime.cpp](src/testing/jit_runtime.cpp) |
| Single-instruction & function difftests | [include/taroo/testing/difftest.hpp](include/taroo/testing/difftest.hpp), [src/testing/difftest.cpp](src/testing/difftest.cpp) |
| Clean IR vs state-passing difftests | [include/taroo/testing/clean_difftest.hpp](include/taroo/testing/clean_difftest.hpp), [src/testing/clean_difftest.cpp](src/testing/clean_difftest.cpp) |
| Randomized C differential tester across x86-64 SysV/Win64 & AArch64 (`-O0`..`-O2`) | [include/taroo/testing/analysis_difftest.hpp](include/taroo/testing/analysis_difftest.hpp), [src/testing/analysis_difftest.cpp](src/testing/analysis_difftest.cpp) |

---

## Libraries and build rules

[src/CMakeLists.txt](src/CMakeLists.txt) builds one static library per stage with a strict DAG:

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

Build conventions:

- **No RTTI, contained exceptions (`cmake/TarooOptions.cmake`)**: compiles with `-fno-rtti` / `/GR-` to match LLVM 21; exceptions are caught at the `sem` and Z3 boundaries so every public API returns `taroo::Result<T>`.
- **No C++20 module scanning (`CMakeLists.txt`)**: sets `CMAKE_CXX_SCAN_FOR_MODULES OFF` to skip redundant `clang-scan-deps` passes.
- **Static CRT on Windows**: every C++ and Cargo target links `/MT` with `_ITERATOR_DEBUG_LEVEL=0` (`+crt-static` for Rust) to match prebuilt LLVM 21.
- **Unified CLI (`tools/taroo-cli/`)**: single `taroo` binary split across `main.cpp`, `args.{hpp,cpp}`, and `commands/{inspect,discover,lift,test,devirt_region,devirt_eval,devirt_cfg}.cpp`.

---

## Glossary

| Term | Meaning in taroo |
| --- | --- |
| **RTL (Register-Transfer Language)** | Architectura's small expression/effect IR representing what a single machine instruction reads, computes, and writes. |
| **CFG (Control-Flow Graph)** | Directed graph of basic blocks connected by jumps, branches, and resolved jump tables. |
| **State-passing IR** | Lifted LLVM IR where every function has signature `ptr @fn(ptr %state, ptr %mem)` and manipulates explicit register fields. |
| **Clean IR** | Native-signature LLVM IR produced by `lift_clean` (e.g., `i32 @add(i64, i64)`) with promoted stack locals and resolved calls. |
| **Stack promotion** | Rewriting private `entry_sp + offset` memory accesses into local LLVM `alloca`s so `mem2reg` can turn stack slots into SSA values. |
| **Jump table** | An indirect branch driven by a bounded switch table; resolved cleanly in `taroo::discover` to recover complete switch CFGs. |
| **MBA (Mixed Boolean-Arithmetic)** | Obfuscated identities mixing bitwise and arithmetic ops (e.g., `(x ^ y) + 2*(x & y) == x + y`), simplified by bitwright. |
| **ByteStore & Widening** | Copy-on-write byte-level symbolic memory used in `taroo::devirt`, widened across loop/join points to keep analysis finite. |
| **Differential test (difftest)** | Executing lifted/clean LLVM IR via ORC `LLJIT` on random inputs and asserting bit-for-bit equality with `archsem::Machine`. |

---

## Pitfalls worth knowing

- **Undefined flags** vary between CPUs; keep them as choices or dead values.
- **LLVM poison is not hardware behavior.** Shifts, divisions, `ctlz`/`cttz`, and `freeze` are guarded when lowering to or from total bit-vector backends (bitwright, Z3).
- **Partial register writes** zero-extend or merge by encoding; always go through `RegisterFile` and `StateLayout::write`.
- **Guest addresses are not host pointers.** `lift_clean` only lowers memory through stack, argument, or `@image` provenance (never arbitrary int-to-ptr).
- **PE import tables**: keep ILT lookup separate from IAT slot addresses, and never constant-fold reads from IAT slots.
- **ORC JIT on Win64**: clean IR may contain `@taroo.call_foreign` inline assembly; call `llvm::InitializeNativeTargetAsmParser()` and align the module's `DataLayout` and `TargetTriple` with the JIT before adding it (see [examples/03_recompile_and_jit.cpp](examples/03_recompile_and_jit.cpp)).

---

## Debug environment variables

| Variable | Where | Effect |
| --- | --- | --- |
| `TAROO_DEBUG_ABI` | `src/analysis/signature/` | Traces signature and calling-convention inference. |
| `TAROO_DEBUG_PROMOTE` | `src/analysis/stack_promotion.cpp` | Prints stack promotion decisions and rejection reasons. |
| `TAROO_DEBUG_FOLD` | `src/analysis/clean/memory_lowering.cpp` | Prints read-only `@image` load folding counts per round. |
| `TAROO_DEBUG_MBA` | `src/analysis/mba.cpp` | Prints MBA rewrite counts per function. |
| `TAROO_DUMP_JUMP_TABLES` | `src/discover/jump_tables.cpp` | Dumps jump-table analysis IR and translation errors. |
| `TAROO_TRACE_JUMPS` | `src/discover/jump_tables.cpp` | Traces jump-table slices and range bounds. |
