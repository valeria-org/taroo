# taroo Architecture

`taroo` is structured around two static binary-recovery pipelines built over a shared foundation of LLVM-free image loading (`taroo::image`), canonical register layouts (`taroo::arch`), Architectura RTL semantics (`taroo::sem`), and UB-free RTL-to-LLVM-IR translation (`taroo::lift`):

1. **Whole-Program Lifting & Native Recovery (`taroo::discover` → `taroo::lift` → `taroo::analysis`)**
   Recovers closed-world or open-world function sets, jump tables, and exception funclets; translates functions to state-passing LLVM 21 IR; infers stack-pointer frames, cross-references, and calling-convention prototypes (`Win64`, `SysV64`, `Aapcs64`); and rewrites conforming functions into native-signature LLVM IR (`lift_clean`) with promoted SSA stack frames, `@image` segment globals, and Win64 foreign-call thunks.
2. **Bounded Native-Region Recovery & Static Devirtualization (`taroo::devirt`)**
   Recovers bounded static native control-flow graphs (`Region`) up to computed transfers across obfuscated `call`/`ret` pairs and opaque predicates; lifts regions with optional concrete bookkeeping registers, private stack windows, helper inlining, and MBA/carry-loop folding; and interprets the IR over a copy-on-write byte-addressed store (`ByteStore`) paired with `bitwright` expression DAGs, `KnownBits`, and bounded finite domains. Downstream stages (`explore`, `guest_cfg`, `block_semantics`, `summary`) reconstruct VM/obfuscated guest CFGs and exact local block transfer DAGs.

---

## Contents

- [Build & ABI Invariants](#build--abi-invariants)
- [Library Targets & Dependency Graph](#library-targets--dependency-graph)
- [1. Image Model & Format Loaders (`taroo::image`)](#1-image-model--format-loaders-tarooimage)
- [2. Register File & Machine Semantics (`taroo::arch`, `taroo::sem`)](#2-register-file--machine-semantics-tarooarch-taroosem)
- [3. Function, Jump-Table & Exception Discovery (`taroo::discover`)](#3-function-jump-table--exception-discovery-taroodiscover)
- [4. State-Passing RTL-to-IR Translation (`taroo::lift`)](#4-state-passing-rtl-to-ir-translation-taroolift)
- [5. Program Facts, Stack Lattice & ABI Inference (`taroo::analysis`)](#5-program-facts-stack-lattice--abi-inference-tarooanalysis)
- [6. Clean Native IR Generation (`lift_clean`)](#6-clean-native-ir-generation-lift_clean)
- [7. Arithmetic Deobfuscation & Constant Proving](#7-arithmetic-deobfuscation--constant-proving)
- [8. Static Devirtualization & Symbolic Recovery (`taroo::devirt`)](#8-static-devirtualization--symbolic-recovery-taroodevirt)
- [9. Differential Testing Infrastructure (`taroo::testing`)](#9-differential-testing-infrastructure-tarootesting)
- [10. Soundness Contracts & Semantic Pitfalls](#10-soundness-contracts--semantic-pitfalls)
- [11. Diagnostic Environment Variables](#11-diagnostic-environment-variables)

---

## Build & ABI Invariants

1. **No RTTI, Contained C++ Exceptions (`cmake/TarooOptions.cmake`, `include/taroo/core/error.hpp`)**
   - Prebuilt LLVM 21 libraries compile with RTTI disabled; `taroo` enforces `/GR-` (Windows) and `-fno-rtti` (POSIX) across all targets so subclassing LLVM types never emits unresolved `typeinfo` references.
   - C++ exceptions remain **enabled** (`/EHsc` on Windows) strictly to catch `archsem::Error` thrown by `archsem.hpp` (`taroo::sem`) and `z3::exception` (`src/devirt/prove_constants.cpp`). Every public `taroo` interface converts failures to `taroo::Result<T>` (`std::expected<T, taroo::Error>`); **no C++ exception may cross an LLVM stack frame**.
2. **Static Release CRT on Windows (`CMakeLists.txt`, `cmake/TarooCargo.cmake`)**
   - `CMAKE_MSVC_RUNTIME_LIBRARY` is pinned to `"MultiThreaded"` (`/MT`) and `_ITERATOR_DEBUG_LEVEL=0` is defined even in `Debug` builds so C++ targets, GoogleTest, and Rust `staticlib` crates (`RUSTFLAGS="-C target-feature=+crt-static"`) match `/MT` Release LLVM 21 libraries without heap or STL ABI mismatches.
   - `taroo-vmcfg.exe` embeds `tools/segment-heap.manifest` on Windows to opt the process heap (shared by `/MT` C++ and both Rust staticlibs) into the Windows Segment Heap.

---

## Library Targets & Dependency Graph

`src/CMakeLists.txt` partitions `taroo` into 10 static libraries layered as a strict DAG:

```mermaid
flowchart BT
    core["taroo::core<br/>Arch, Error, parallel_for"]
    arch["taroo::arch<br/>RegisterFile (x86-64, AArch64)"]
    expr["taroo::expr<br/>bitwright facade"]
    image["taroo::image<br/>BinaryImage & PE/ELF/Mach-O loaders"]
    sem["taroo::sem<br/>archsem RTL & CFG wrapper"]
    lift["taroo::lift<br/>StateLayout, Runtime, Translator, Function"]
    discover["taroo::discover<br/>Worklist, JumpTables, Exceptions"]
    analysis["taroo::analysis<br/>ProgramModule, Facts, ABI, Clean, MBA"]
    devirt["taroo::devirt<br/>Region, Lift, Eval, Explore, GuestCFG, Semantics"]
    testing["taroo::testing<br/>LLJIT Runtime, Difftest, CleanDifftest"]

    arch --> core
    expr --> core
    image --> core
    sem --> core & image & arch
    lift --> core & sem
    discover --> core & image & sem & lift
    analysis --> core & image & discover & arch & lift & sem
    devirt --> core & image & sem & lift & arch & analysis
    testing --> core & image & analysis & lift & sem & discover
```

| CMake Target | Public Headers | Key Sources | External Links |
| --- | --- | --- | --- |
| `taroo::core` | `include/taroo/core/{arch,error,parallel}.hpp` | `src/core/{arch,error}.cpp` | `taroo::options` |
| `taroo::image` | `include/taroo/image/{image,loader}.hpp` | `src/image/{image,loader,coff,elf,macho}.cpp` | `PRIVATE` `taroo::llvm` |
| `taroo::arch` | `include/taroo/arch/register_file.hpp` | `src/arch/{register_file,x86_64,aarch64}.cpp` | *(none)* |
| `taroo::sem` | `include/taroo/sem/{lifter,choice,dump,registers}.hpp` | `src/sem/{lifter,choice,dump,registers}.cpp` | `PUBLIC` `archsem::archsem` |
| `taroo::expr` | `include/taroo/expr/bitwright.hpp` | `src/expr/bitwright.cpp` | `PRIVATE` `taroo::bitwright` |
| `taroo::lift` | `include/taroo/lift/{module,state,runtime,translator,function,optimize}.hpp` | `src/lift/{module,state,runtime,translator,function,optimize}.cpp` | `PUBLIC` `taroo::llvm` |
| `taroo::discover` | `include/taroo/discover/{program,jump_tables,exceptions}.hpp` | `src/discover/{program,jump_tables,exceptions}.cpp` | `PRIVATE` `taroo::lift`, `taroo::llvm` |
| `taroo::analysis` | `include/taroo/analysis/{program_module,facts,stack_pointer,stack_promotion,signature,clean,mba,carry_loop,export}.hpp` | `src/analysis/{program_module,facts,stack_pointer,stack_promotion,signature,clean,mba,carry_loop,export}.cpp` | `PRIVATE` `taroo::lift`, `taroo::sem`, `taroo::llvm`, `taroo::bitwright` |
| `taroo::devirt` | `include/taroo/devirt/{region,lift,eval,paged_byte_map,expression,explore,guest_cfg,block_semantics,summary}.hpp` | `src/devirt/{region,lift,eval,expression,normalize,prove_constants,explore,guest_cfg,block_semantics,summary,export}.cpp` | `PRIVATE` `taroo::analysis`, `taroo::llvm`, `taroo::bitwright`, `taroo::z3` |
| `taroo::testing` | `include/taroo/testing/{jit_runtime,difftest,clean_difftest}.hpp` | `src/testing/{jit_runtime,difftest,clean_difftest}.cpp` | `PUBLIC` `taroo::llvm` (`orcjit`) |

---

## 1. Image Model & Format Loaders (`taroo::image`)

`BinaryImage` (`include/taroo/image/image.hpp`) decouples binary layout from `llvm::object`: its public interface contains zero LLVM headers and keeps backing file buffers alive via an opaque `std::shared_ptr<const void>` chain.

- **Segments & Memory Reads**: `ImageBuilder::index()` sorts segments, drops malformed overlapping ranges, strips non-executable seeds, and merges duplicate seed addresses (`SeedSource` bitmask). `BinaryImage::read()` spans adjacent mapped segments and zero-fills uninitialized BSS tails (`size - data.size()`).
- **PE32+ (`src/image/coff.cpp`)**: Supports `AMD64`, `ARM64`, `ARM64EC`, and `ARM64X`.
  - **ILT vs. IAT Separation**: Standard and delay-load import names/ordinals are resolved from the **Import Lookup Table (`OriginalFirstThunk` / INT)**, while `Import::slot` records the runtime **Import Address Table (IAT)** virtual address. On disk, IAT entries sit in `.rdata` holding Hint/Name RVAs or bound timestamps; separating the two prevents bound imports from corrupting symbol recovery and allows `lift_clean` to avoid constant-folding on-disk IAT bytes.
  - **Unwind, Chunks & Seeds**: Validates `.pdata` (`exception_table_reliable()`), follows chained x86-64 `UNW_FLAG_CHAININFO` records to register out-of-line `FunctionChunk`s rather than false function entries, parses ARM64 packed/`.xdata` records, and collects seeds from exports, COFF symbols, `.pdata`, `TLS_TABLE` callbacks, and `LoadConfig64` Control Flow Guard (`GuardCFFunctionTable`).
- **ELF64 (`src/image/elf.cpp`)**: Maps `PT_LOAD` segments (`ET_EXEC`/`ET_DYN` on `EM_X86_64`/`EM_AARCH64`), resolves `RELATIVE`/`JUMP_SLOT`/`GLOB_DAT`/`ABS64` relocations, pairs undefined GOT slots with PLT stub addresses via `getPltEntries`, and extracts seeds from `.symtab`, `.dynsym`, `DT_INIT`/`DT_FINI`/`DT_INIT_ARRAY`/`DT_FINI_ARRAY`, and `.eh_frame` FDEs/LSDAs.
- **Mach-O (`src/image/macho.cpp`)**: Supports thin 64-bit images and universal/fat archives (`x86_64` / `aarch64`), mapping `LC_SEGMENT_64`, parsing the dyld exports trie, classic rebase tables and `MachOChainedFixupEntry` slots, lazy/non-lazy symbol pointers and `__stubs`, `LC_FUNCTION_STARTS`, and `__eh_frame`.

---

## 2. Register File & Machine Semantics (`taroo::arch`, `taroo::sem`)

### Canonical Parent Register File (`include/taroo/arch/register_file.hpp`)
`RegisterFile::get(Arch)` defines one entry per **parent** architectural register in `State` struct order, keyed by `RegKey{bank, RegRole, cid}`:

- **x86-64 (`bank = 0`, `src/arch/x86_64.cpp`)**: 16 × 64-bit GPRs (`GprNested`), 7 × 1-bit flags (`cf, pf, af, zf, sf, of, df`), 64-bit `rip`, 32 × 512-bit `zmm0..31` (`VectorMerge`), 8 × 64-bit AVX-512 `k0..7`, 8 × 80-bit `st0..7` + `fpcw`/`fpsw`/`fptop`/`fptw`, 8 × 64-bit `mm0..7`, 8 × 8192-bit AMX `tmm0..7`, `mxcsr`, `cr0..15`, `dr0..15`, segment selectors & `fs_base`/`gs_base`/`kernel_gs_base`, CET `ssp`/`shstk_enabled`, descriptor caches, and VIA PadLock / Cyrix system registers.
- **AArch64 (`bank = 1`, `src/arch/aarch64.cpp`)**: `x0..x30` + `sp` (`GprNested`), zero register `xzr`/`wzr` (not stored in `State`; reads yield `0`, writes discard), 4 × 1-bit NZCV flags (`n, z, c, v`), 64-bit `pc`, 32 × 2048-bit SVE-width `v0..31` (`VectorZext`), `fpcr`/`fpsr`/`fpmr`, SVE predicates `p0..15` & `ffr`, SME `za_row0..255` & `zt0`, and Apple AMX registers.
- **Subregister Write Policies (`AliasRule` + `WritePolicy` → `WriteKind`)**:
  - `GprNested`: 32-bit offset-0 writes (`eax`, `w0`) `ZeroExtend` across the 64-bit parent; 8/16-bit writes (`al`, `ah`, `ax`) `Merge`.
  - `VectorMerge` (x86 `zmm`): legacy SSE 128-bit writes merge into `[0..128)` unless `archsem` specifies `WritePolicy::ZeroUpper` (VEX/EVEX).
  - `VectorZext` (AArch64 `v0..31`): narrower `B/H/S/D/Q` writes zero-extend across all 2048 bits by default.

### Architectura RTL Facade (`include/taroo/sem/`)
- `sem::Lifter` wraps `archsem::Lifter` (`try_*` C++ bindings over `archsem-capi`). When `LiftOptions::optimize == true`, `sem::Lifter` keeps an internal unoptimized `archsem::Lifter` fallback: if function-level RTL optimization rejects an open-world indirect jump during `discover()`, `taroo` transparently retries unoptimized.
- **Choices (`sem/choice.cpp`)**: `canonical_choice` deterministically picks the smallest permitted value (`values[0]` for finite sets, `min` for ranges, `known_one` for masked domains, `0` otherwise). During lifting, `Environment` and `Entropy` choices (`rdtsc`, `rdrand`) route to `__taroo_environment` instead of constant-folding, while `OpaqueValue` lowers to `freeze poison`.

---

## 3. Function, Jump-Table & Exception Discovery (`taroo::discover`)

`discover::discover_program` (`src/discover/program.cpp`) executes a deterministic multi-phase worklist whose per-wave CFG recovery runs in parallel (`parallel_for`):

1. **Exception Pre-Pass (`src/discover/exceptions.cpp`)**: Parses PE SEH scope tables, MSVC `__CxxFrameHandler3` (lifting `Catch` funclets upfront to scan returned `rax` continuation constants), compressed `__CxxFrameHandler4` tables, and ELF/Mach-O Itanium DWARF LSDAs. In-function targets (`Except`, `Continuation`, `LandingPad`) attach as `additional_entries` on their parent function; out-of-line funclets (`Filter`, `Finally`, `Catch`, `Cleanup`) enqueue as `FoundBy::ExceptionHandler`.
2. **Seed & Call/Tail Wave Drain**: Starts from `image.seeds()`, following direct calls (`FoundBy::Call`), import-slot calls (`call [__imp_X]`), direct out-of-function jumps (`FoundBy::TailJump`), and resolved function-pointer table jumps (`FoundBy::CodePointer`).
3. **Code Constants & Relocated Pointers**: Scans 64-bit `NodeKind::Const` operands in lifted RTL (`FoundBy::CodeReference`) and relocated pointer slots in `image.pointers()` (`FoundBy::CodePointer`) for unvisited executable addresses.
4. **Jump-Table Resolution & Soundness Closure Check (`src/discover/jump_tables.cpp`)**:
   - Lifts the candidate function to temporary `-O2` LLVM IR with `@__taroo_jump_site(site, target)` markers, backward-slices `target` to a single register/PHI leaf, intersects `computeConstantRange` with dominating conditional `ICmpInst` guards, and evaluates all feasible indices against `BinaryImage` (using a compiled straight-line `FastProgram` pre-filter when `1024 < domain <= 65536`). Sites reading exclusively relocated pointer slots become `tail_calls`; others become intra-procedural `tables`. An optional heuristic `extent_scan` mode (off by default) scans consecutive executable table entries when guards are opaque.
   - **Closure Verification**: Up to 4 **growth** rounds union newly discovered switch targets into the CFG. Because newly added blocks can introduce unguarded predecessors that invalidate an earlier dominator range bound ("stale bound"), `taroo` then runs up to 4 **replacement** rounds (`known = final->tables`) until `final->tables == known`, setting `closure_stable = true`.
5. **Tail-Jump Scope Refinement & `noreturn` Fixpoint**: Up to 4 rounds clip functions whose blocks spill past the next discovered function entry (respecting owned `FunctionChunk`s), re-discovering them with bounded `scope` to expose tail calls. Finally, an optimistic fixpoint computes `noreturn` across internal callees and 33 known noreturn runtime imports (plus self-terminating `TerminateProcess(-1)` slices).

---

## 4. State-Passing RTL-to-IR Translation (`taroo::lift`)

### IR Representation & Alias Contract
- **Data Layout**: `"e-m:e-p:64:64-i64:64-i128:128-n8:16:32:64-S128"` with target triples `x86_64-unknown-unknown` and `aarch64-unknown-unknown`.
- **Function Signature**: `ptr @sub_<hex>(ptr noalias %state, ptr %mem)` returning the `%mem` token, where `%state` points to `%taroo.state.x86-64` or `%taroo.state.aarch64`.
- **State Promotion & Block-Shape Deduplication (`src/lift/function.cpp`)**: `translate_function` allocates `%local = alloca %taroo.state.<arch>` in `entry`, loads only `touched_registers()` (attaching `!range !{i64 65536, i64 -65536}` to initial `sp` loads so `rsp + offset != 0` folds cleanly), deduplicates identical guest basic blocks via `internal alwaysinline` `@blk.<start>.<end>.<hash>` helpers, inlines them, and flushes `%local` back to `%state` at calls, returns, tail jumps, and faults (`abi_flags_dead` drops status flags other than x86 `df` at call/return boundaries).
- **Totalized Arithmetic**: Shifts guard `shift < width` via `select` to avoid LLVM shift poison; `udiv`/`sdiv`/`urem`/`srem` guard `divisor == 0` and `INT_MIN / -1` via `select` (after `archsem`'s explicit trap check); x86 float-to-int conversions emit `llvm.fptosi.sat`/`fptoui.sat` plus explicit integer-indefinite `select`s; instructions with static rounding modes use `strictfp` constrained FP intrinsics.

### Runtime Callbacks & Provenance Metadata (`include/taroo/lift/runtime.hpp`)

Scalar guest memory callbacks carry `memory(inaccessiblemem: read)` or `memory(inaccessiblemem: readwrite)` so LLVM's alias analysis proves they never alias `%local` or `%state`, keeping promoted registers in SSA across guest memory operations:

| Callback / Metadata | Signature / Format | Purpose |
| --- | --- | --- |
| `__taroo_read_{8,16,32,64}` | `iN (ptr %mem, i64 %addr)` | Little-endian scalar guest memory load. |
| `__taroo_write_{8,16,32,64}` | `void (ptr %mem, i64 %addr, iN %val)` | Little-endian scalar guest memory store. |
| `__taroo_read` / `__taroo_write` | `void (ptr %mem, i64 %addr, ptr %buf, i64 %size)` | Wide (e.g. 80/128/256/512-bit) guest memory transfer via entry alloca. |
| `__taroo_call_indirect` | `ptr (ptr %state, ptr %mem, i64 %target)` | Indirect call/jump; lowered by `emit_dispatcher` to a `switch` over lifted functions with `@__taroo_unresolved` fallback. |
| `__taroo_fault` / `__taroo_stop` | `void (ptr %state, ptr %mem, i64 %pc, ptr %msg)` | Architectural exception/trap (`#DE`, `#UD`, ...) or unmodeled/unreachable stop. |
| `__taroo_monitor_arm` / `check` | `(ptr %mem, i64 %addr, i64 %size)` | Exclusive monitor reservation (`ldxr` / `stxr` / `clrex`). |
| `__taroo_environment` | `i64 (ptr %mem, i32 %kind, i32 %id, i64 %fallback)` | Non-deterministic/environment reads (`rdtsc`, `rdrand`). |
| `__taroo_opaque` / `@__taroo_op.*` | `void (ptr %state, ptr %mem, ptr %name, ptr %args, ptr %res)` | Opaque hardware intrinsics (`cpuid`, `xgetbv`, ...); typed `@__taroo_op.*` wrappers pass `null` for `%state` when register side effects are absent. |
| `__taroo_unwind` / `__taroo_tick` | `i64 (ptr %mem, i64 %site)` / `i1 (ptr %mem)` | Guarded exception-edge selector and per-block execution budget check. |
| `__taroo_jump_site` / `__taroo_return_site` | `nomerge` analysis markers | Preserve indirect-jump SSA targets and pre-return `%state` stores during `-O2` analysis lifts. |
| `!taroo.pc` / `!taroo.exit` | `!{i64 <pc>}` / `!{!"return"}` | Per-instruction guest PC provenance (`PcInserter`) and genuine guest return tag. |

---

## 5. Program Facts, Stack Lattice & ABI Inference (`taroo::analysis`)

`analysis::lift_program` builds a whole-program module with `analysis_markers = true` (`noinline` functions + `@__taroo_return_site`), optimizes at `-O2`, resolves constant IAT/GOT/relocated indirect calls (`resolve_indirect_calls`), and feeds `analysis::analyze`:

1. **Stack-Pointer Lattice (`src/analysis/stack_pointer.cpp`)**: Evaluates a 4-point lattice (`Top`, `Const(entry_sp + delta)`, `NotSp`, `Bottom`) over `sp` and frame pointers (`rbp` / `x29`) across up to 64 RPO rounds, tracking intra-block constant register loads across register-preserving helpers (such as `__chkstk`) and applying post-call stack adjustments (`+8` on x86-64, `0` on AArch64).
2. **Escape-Checked Stack Promotion (`src/analysis/stack_promotion.cpp`)**: `promote_stack` rewrites constant-offset guest accesses inside `(floor, 0]` into loads/stores on `[frame_size x i8]` entry allocas if and only if no `Const` or `Bottom` SP-derived value escapes into a memory value operand, comparison, return, or dynamic index, and every call site has a `Const` SP respecting the ABI outgoing argument/red-zone area.
3. **Signature & Calling-Convention Recovery (`src/analysis/signature.cpp`)**:
   - Models **`Win64`**, **`SysV64`**, and **`Aapcs64`** parameter slots, callee-saved GPRs, low vector callee-saved lanes (`xmm6..15` on Win64, `d8..15` on AAPCS64), and variadic save patterns.
   - An intraprocedural RPO scanner runs two save-slot discovery passes plus an **optimistic greatest-fixpoint pass** so callee-saved registers spilled/reloaded around loops are recognized as preserved, while slicing address uses (`address_uses`) to infer `ptr` parameters and `FieldAccess` struct layouts.
   - Up to **32 interprocedural rounds** propagate prototypes across calls and tail calls, identify result-preserving `transparent` helpers (`__security_check_cookie`) and `undefined_result` functions, infer external `import_signatures` from call-site quorum (`>= 50%`, looking through `jmp [__imp_X]` thunks), and record untouched `forwarded` registers on indirect dispatchers.
4. **Runtime Helper Classification (`src/analysis/facts.cpp`)**: Recognizes `DispatchThunk` (`jmp rax` CFG dispatchers), `StackProbe` (`__chkstk` touching `gs:[0x10]`), and `DelayLoadThunk` (`__tailMerge_*`), marking them non-conforming so `lift_clean` lowers them semantically rather than wrapping them as ordinary functions.

---

## 6. Clean Native IR Generation (`lift_clean`)

`analysis::lift_clean` (`src/analysis/clean.cpp`) requires `ProgramFacts` computed from the **exact same** `discover::Program` and executes a 10-stage pipeline:

1. **Unoptimized State Lift**: Lifts all discovered functions unoptimized with `abi_flags_dead = true`.
2. **Native Declarations**: Renames `@sub_<entry>` to `internal @state.sub_<entry>`, expands Win64 variadic signatures, appends `forwarded` registers, and declares native `@<name>(<typed_params>)`.
3. **Indirect & Foreign Call Dispatcher (`@taroo.icall`)**: Emits an internal switch mapping guest function addresses (and `ptrtoint(@native_fn)` in host-domain binaries) to typed native calls. Unmatched foreign targets (OS callbacks, COM vtables, delay-loaded APIs) route on Win64 x86-64 through module inline-assembly thunk `@taroo.call_foreign`, which marshals `rcx, rdx, r8, r9`, `xmm0..3`, and 12 stack arguments with SEH unwind metadata and captures `{rax, xmm0}`.
4. **Native Entry Wrappers**: Allocates `%state` and a 16-byte-aligned `%stack` buffer (`frame_bytes + 512` slack), seeds Win64 `gs_base` from the host TEB self-pointer (`gs:[0x30]`, `addrspace(256)`), marshals typed parameters, invokes `@state.sub_<entry>(%state, null)`, and unboxes return values via `@taroo.ptr`. Conforming functions mark `@state.sub_<entry>` `alwaysinline`; non-conforming functions keep it `noinline` behind the native wrapper.
5. **Call Rewriting**: Drops `StackProbe` calls (`rsp += 8`), routes `DispatchThunk` calls to `@taroo.icall`, rewrites conforming calls to direct `@<callee>(...)` calls, and rewrites `@import.<X>` calls to external declarations.
6. **Stage-1 `-O1` Optimization**: Inlines `alwaysinline` state bodies and runs SROA, eliminating `%state` in conforming functions and exposing `ptrtoint(%stack) + offset` and `ptrtoint(%arg) + offset` address expressions.
7. **Segment Materialization & Conditional Memory Lowering**: Emits a 4096-byte-aligned packed internal global `@image` (`<= 2 GiB`) initialized with segment bytes and relocated pointers (rewriting relocated code/data constants to `ptrtoint(@native_fn)` / `ptrtoint(gep @image, off)` when `low_seg_addr >= 0x100000`, including folded `x + (-&global)` forms). Lowers `__taroo_read*`/`__taroo_write*` and `@taroo.ptr` to `gep %stack`, `gep %arg`, `gep @image`, or fallback `@taroo.guest` / `inttoptr`—never blindly casting guest integers to host pointers when base-0 PIE segments could collide.
8. **MBA Simplification**: Optionally runs `simplify_mba` across the module.
9. **Stage-2 `-O2` & Fixed-Point Rebasing/Folding**: Runs `-O2` (promoting `%stack` frames to SSA), then iterates up to **4 rounds** of `rebase_int_pointers` (`inttoptr(ptrtoint(%obj) +/- c)` → `gep`) + `fold_readonly_loads` (folding constant loads from immutable `@image` ranges while excluding `.00cfg` and IAT slots) + `-O2`.
10. **Data Aliasing & Verification**: Replaces constant `gep @image, offset` expressions with named private `GlobalAlias` symbols (`@str.*`, `@wstr.*`, exported/symbol names, `@data_<hex>`, `@rdata_<hex>`) and runs `llvm::verifyModule`.

---

## 7. Arithmetic Deobfuscation & Constant Proving

- **MBA Rewriting (`src/analysis/mba.cpp`)**: Lowers integer SSA DAGs (`1..128` bits, or up to `512` bits with inlined helpers, modeling `umin`/`umax`/`smin`/`smax` and funnel-shift rotations over opaque `#<id>` leaves) into `bitwright::Engine::deobfuscate()`, rewriting in place whenever node count shrinks by at least `min_savings`.
- **Bounded Predicate Synthesis (`simplify_predicates`)**: Synthesizes and proves universally equivalent compact single-input `i1` predicates (invoked standalone by `taroo-irclean`, emitting `taroo.predicate_proofs.v1` certificates).
- **Exact Carry-Loop Folding (`src/analysis/carry_loop.cpp`)**: Recognizes side-effect-free 7-instruction 64-bit `(value ^ carry, (value & carry) << 1)` self-loops (`carry == 0` exit). Because `value + carry (mod 2^64)` is loop-invariant and each step clears at least one low carry bit (terminating in `<= 64` iterations for all inputs), replaces the loop with `add i64 %initial_value, %initial_carry`.
- **Two-Round LLVM `-O3` Normalization (`src/devirt/normalize.cpp`)**: Lowers pure bit-vector DAGs (`<= 512` bits, nonzero constant divisors, totalized shifts) to a single-block temporary LLVM function, runs two rounds of vectorization-disabled `-O3` (allowing round 1's packed-lane scalarization to unlock algebraic folding in round 2), and lowers the verified single-block result back into the same `SymbolicArena`.
- **Universal Z3 `QF_BV` Constant Proving (`src/devirt/prove_constants.cpp`)**: When built with `TAROO_WITH_Z3=ON`, evaluates 4 deterministic 64-bit seed patterns bottom-up; nodes that agree on all 4 seeds are checked for `value != candidate` unsatisfiability in Z3 `QF_BV` with **zero path or `KnownBits` assumptions**, so every proved constant (`ConstantProof`) holds unconditionally across all bit-vector inputs.

---

## 8. Static Devirtualization & Symbolic Recovery (`taroo::devirt`)

### Bounded Native CFG Regions (`src/devirt/region.cpp`, `lift.cpp`)
Virtualizing protectors (e.g., VMProtect) and control-flow obfuscators interleave junk arithmetic, opaque predicates, and non-returning `call`/`ret` trampolines (`call` used as push+jump, `ret` jumping to a pushed/computed handler). Rather than decoding a single trace, `recover_region` recovers every instruction statically reachable from an entry (`obfuscated_flow = true` follows static `CallTarget`s and treats `Return` and indirect jumps as `RegionExit::Dispatch` exits).
- `recover_call_region` additionally queues static `call` fallthrough sites for obfuscated native helper closures.
- `RegionFragmentCache` (thread-local, 32,768 entries) caches decoded `archsem` fragments and target encounter order.
- `lift_region` lowers a `Region` to `i64 @<name>(ptr noalias %state, ptr %mem)`. In concrete lifting mode (`taroo vmlift`), it can seed `concrete` bookkeeping registers, inline bounded leaf helpers (`inline_small_calls`), fold read-only image loads, map `[sp - stack_below, sp + stack_above)` onto a private `%vm.stack` alloca across up to 8 fixed-point `-O2` rounds, and run MBA + carry-loop passes.
- In reusable symbolic mode (`NativeHandlerCache`, used by `explore_paths` and `recover_guest_cfg`), handlers are lifted unoptimized into a transactional shared `llvm::Module` (`detail::append_native_region`) without baking concrete state into the IR, and can be persisted to disk as SHA-256-bound bitcode snapshots (`taroo.prepared_handlers.v1`).

### Copy-On-Write `PagedByteMap`, `ByteStore` & Three-Tier `Evaluator` (`src/devirt/eval.cpp`, `symbolic.hpp`)
Protectors routinely emit overlapping, unaligned stack and context accesses (`mov eax, [rsp+3]`) that defeat LLVM SROA. `taroo::devirt::evaluate` interprets lifted region IR over `ByteStore`:

- **`PagedByteMap<T>` (`include/taroo/devirt/paged_byte_map.hpp`)**: Sparse 64-bit address map backed by `std::flat_map<uint64_t, std::shared_ptr<Page>>` (64-byte pages with 64-bit presence masks), cloning pages strictly on write (`use_count() != 1`) and diffing modified pages via `for_each_unshared_page`.
- **`ByteStore`**: Layers four `PagedByteMap`s (`written_` concrete bytes, `unknown_` interned `SourcePool` provenance IDs, `partial_` per-byte `KnownBits`, and `symbolic_bytes_` bit-slice references into `SymbolicArena`) over optional read-only `BinaryImage` bytes. Architectural registers live at `state_base` (`0xdead'0000'0000`); IR `AllocaInst`s live in an isolated `locals_` `ByteStore` that guest pointers cannot alias.
- **Three-Tier Value Domain & Poison Guards**:
  1. Concrete `llvm::APInt` constants.
  2. Non-relational `llvm::KnownBits` + structural `SymbolicArena::known` (including `x & (x - 1)` low-bit clearing).
  3. Exact `bitwright` DAGs (`<= 512` bits) plus IEEE-754 interchange floating-point (`F16`, `BF16`, `F32`, `F64`, `F128` via `bw::Kind::Fp`). Because `bitwright` operators are total whereas LLVM IR has poison, dedicated definedness verifiers (`division_nonpoison`, `signed_division_defined`, `count_zero_defined`, ...) guard `udiv`/`sdiv`/`urem`/`srem`/`ctlz`/`cttz`/`freeze`: any potentially poison instruction receives a fresh **opaque** symbol (`exact() == false`) rather than an unsound bit-vector formula.
- **Certified Finite Domains (`SymbolicArena::finite`)**: Computes sound finite value sets (never sampling) by certifying magic-multiplier Euclidean quotients (`reciprocal_quotient` in 256-bit arithmetic for `x % d` and affine `offset + c*x - c*d*q` switch patterns), propagating correlated pairs via exhaustive truth tables (`finite_function` for `<= 6` shared bits), and falling back to `KnownBits` cubes.
- **Indexed Memory, Immutable Tables & External Models**: Resolves symbolic memory addresses via finite `access_indexed` (up to `max_read_addresses`, either joining via `select` or forking via `indexed_choices`), folds `<= 6`-bit unknown reads from immutable image tables into `select` trees without forking (`immutable_table_read`), and optionally models `cpuid`/`xgetbv`/`rdtsc`, synthetic x86-64 `gs:` TEB/TLS chains, and contract-described Win64 imports (`memset`, `memcpy`, `memmove`, `memcmp`, string/TLS/system queries).
- **Monotone State Widening (`ByteStore::widen_with`)**: Merges 8-byte words across CFG joins, retaining finite domains up to `finite_word_values` (capped at `loop_data_word_values = 1` for non-pointers on loop back edges) and using `functional_choice` (`arena.finite_function`) to preserve exact deterministic inter-word correlations (`select` keyed on finite base words) before widening to `KnownBits`.

### Path Exploration, Guest CFG & Block Semantics (`explore.cpp`, `guest_cfg.cpp`, `block_semantics.cpp`, `summary.cpp`)
- **`explore_paths`**: Depth-first candidate path-tree explorer using pre-materialized `StateLayout` input symbols (`prepare_replay_inputs`) so sibling fork replays share identical leaf symbol IDs. Note: explored leaves are syntactic candidates; path feasibility is not SMT-checked during exploration.
- **`recover_guest_cfg`**: Uses dynamic dispatch read provenance (`DispatchProvenance` → `identify_bytecode_dispatch`) to distinguish bytecode-dispatched virtual instructions `(handler, BytecodeDispatch)` from shared native helper continuations (which inherit caller `context`). Runs either trace projection or an abstract-interpretation worklist partitioned by `(Key, concrete_rsp, PointerContext, ImageRvaContext)` with loop back-edge widening and PE `.pdata`/unwind verification when `fault_exits` is enabled.
- **`recover_block_semantics`**: Calls `begin_semantic_block` on each converged block-entry `ByteStore` (converting concrete bytes, `KnownBits`, and finite word domains into explicit entry guards over fresh 64-bit local input symbols) and replays the block's handler sequence to emit exact `BlockOutcome` guards, coalesced `1..8`-byte final `SemanticWrite`s, and optional execution-ordered `memory_accesses`.
- **`summarize_walk`**: Infers `vsp` and `vip` purely from memory-traffic clustering across a walk (without hardcoded handler patterns) and classifies handlers into stack-machine `GuestOp`s (`Decode`, `PushImm`, `Push`, `Pop`, `Unary`, `Binary`, `Load`, `Store`, `Other`).

---

## 9. Differential Testing Infrastructure (`taroo::testing`)

`taroo::testing` (`src/testing/`) validates lifting stages dynamically via LLVM ORC `LLJIT` (**test harness only**):

1. **`JitMemory` & Runtime Binding (`jit_runtime.cpp`)**: Implements all `__taroo_*` callbacks over a sparse byte map backed by `BinaryImage`, tracking written bytes, wild reads, exclusive monitors, and block tick budgets, while providing deterministic `cpuid`/`xgetbv` models and software 128-bit division/CRT symbols (`__udivti3`, `memcpy`, ...) missing from static `/MT` symbol exports.
2. **Reference-Machine Difftests (`difftest.cpp`)**: Compares JIT-compiled single instructions (`run_difftest`) and discovered functions (`run_function_difftest`, stepping across jump-table switches) against `archsem::Machine` from shared randomized register and GPR-window memory states (masking sticky IEEE/x87 status bits and tracking known reference divergences such as `SMSW` separately).
3. **Clean-IR vs. State-Lift Difftest (`clean_difftest.cpp`)**: Compiles `lift_clean` and `lift_program` + `emit_native_wrapper` in separate `LLJIT` instances, allocates 64 KiB scratch buffers (and 3-level pointer trees) for pointer arguments, isolates Win64 clean execution on worker threads with Vectored Exception Handling and a 2,000 ms timeout, normalizes returned host pointers back to guest addresses, and verifies return values and fault/stop sites agree.

---

## 10. Soundness Contracts & Semantic Pitfalls

- **Undefined Architectural Flags**: x86 undefined status flags vary by microarchitecture; keep them unknown/dead unless explicitly measured or masked at ABI boundaries.
- **LLVM Poison vs. Total Bit-Vectors**: LLVM `shl`/`lshr`/`ashr`, `udiv`/`sdiv`, `ctlz`/`cttz`, and `freeze` have poison/UB semantics that do **not** match total bit-vector algebra. Both `FragmentTranslator` and `devirt::Evaluator` must guard widths/divisors/zeros before lowering to or from `bitwright` / Z3.
- **Partial & Vector Register Aliasing**: 32-bit GPR writes zero-extend to 64 bits (`GprNested`), legacy x86 SSE writes preserve upper `YMM`/`ZMM` lanes (`VectorMerge`) whereas VEX/EVEX and AArch64 `B/H/S/D/Q` writes zero-extend (`ZeroUpper` / `VectorZext`).
- **Guest Addresses Are Not Host Pointers**: `lift_clean` lowers guest memory conditionally through stack provenance, pointer-parameter provenance, `@image` bounds, or `@taroo.guest`—never assuming an arbitrary 64-bit integer is dereferenceable in the host address space.
- **PE ILT vs. IAT Divergence**: Keep import name lookup (`OriginalFirstThunk`) separate from IAT slot identity (`FirstThunk`), and never fold read-only `.rdata` loads at `import_at_slot` addresses (`src/image/coff.cpp`, `src/analysis/clean.cpp`).
- **Case Assumptions vs. Universal Proofs**: Concrete bookkeeping registers (`--set`), replay choices (`--take`, `--dispatch-at`, `--memory-at`), and `explore_paths` candidate leaves describe behavior under specific entry assumptions—not universal theorems over all inputs unless discharged by `prove_block_program.py` / `prove_abi_memory.py`.

---

## 11. Diagnostic Environment Variables

Several core passes expose targeted `stderr` diagnostics controlled by environment variables at runtime:

| Environment Variable | Location | Effect |
| --- | --- | --- |
| `TAROO_DEBUG_ABI` | `src/analysis/signature.cpp` | Prints intraprocedural/interprocedural ABI and signature inference traces. |
| `TAROO_DEBUG_PROMOTE` | `src/analysis/stack_promotion.cpp` | Prints stack-frame promotion decisions and escape-check rejection reasons. |
| `TAROO_DEBUG_FOLD` | `src/analysis/clean.cpp` | Prints the number of constant-folded read-only `@image` loads per round. |
| `TAROO_DEBUG_MBA` | `src/analysis/mba.cpp` | Prints per-function MBA rewrite counts and node-saving diagnostics. |
| `TAROO_DUMP_JUMP_TABLES` | `src/discover/jump_tables.cpp` | When non-empty, dumps temporary jump-table analysis IR and translation failures. |
| `TAROO_TRACE_JUMPS` | `src/discover/jump_tables.cpp` | Traces backward jump-table slice collection and range bounds. |
