# C++ CLI Tools Reference

`tools/CMakeLists.txt` builds **6 C++ command-line executables** into `build/<preset>/tools/`:

| Executable | CMake Target | Source | Summary |
| --- | --- | --- | --- |
| [`taroo`](#1-taroo-main-multi-tool-driver) | `taroo-cli` | `tools/taroo-cli/main.cpp` | Primary driver with **20 subcommands** for disassembly, binary inspection, discovery, lifting, ABI analysis, ORC JIT differential testing, and native-region/VM recovery. |
| [`taroo-vmcfg`](#2-taroo-vmcfg-guest-cfg--block-semantics-driver) | `taroo-vmcfg` | `tools/vmcfg.cpp` | Worklist abstract-interpretation (and trace-projection) guest CFG and per-block DAG semantics exporter. |
| [`taroo-vm-memory`](#3-taroo-vm-memory-ordered-memory-trace-replayer) | `taroo-vm-memory` | `tools/vm_memory.cpp` | Replays saved block-entry states to capture ordered native memory traces and symbolic caller-visible memory slots. |
| [`taroo-irclean`](#4-taroo-irclean-mba--predicate-ir-post-processor) | `taroo-irclean` | `tools/irclean.cpp` | Runs `-O2`, verified `simplify_mba`, SMT-verified `simplify_predicates`, and optional fail-closed `--unary` wrapping. |
| [`taroo-ir-to-c`](#5-taroo-ir-to-c-clang-c23-backend) | `taroo-ir-to-c` | `tools/ir_to_c.cpp` | Fail-closed Clang C23 code generator for scalar integer SSA IR. |
| [`taroo-vmpcheck`](#6-taroo-vmpcheck-concrete-vm-handler-oracle-checker) | `taroo-vmpcheck` | `tools/vmpcheck.cpp` | Standalone concrete evaluator testing lifted VM exports against C++ reference oracles without loading the DLL. |

---

## 1. `taroo` (Main Multi-Tool Driver)

### Argument Parsing Conventions

> [!NOTE]
> `taroo` subcommands split into two argument-parsing families:
> 1. **Image-loading subcommands** (`info`, `cfg`, `lift-fn`, `optstats`, `discover`, `lift-program`, `lift-clean`, `cleantest`, `analyze`, `fndifftest`, `vmregion`, `vmlift`, `vmeval`):
>    - Accept two common loader flags anywhere in the argument list:
>      - `--arch <x86-64|aarch64>` — Override architecture (auto-detected for PE/ELF/Mach-O; required for raw images; aliases `x86_64`, `x64`, `amd64`, `arm64` also accepted).
>      - `--no-eh-frame` — Disable `.eh_frame` / unwind-table function seeds (`LoadOptions::unwind_seeds = false`).
>    - **All other valued options on file subcommands use `=` syntax** (e.g., `-o=out.ll`, `--limit=500`, `--set=rsp=0x7ffe0008`), because space-separated tokens after `<file>` are collected as positional arguments.
> 2. **Standalone subcommands** (`disasm`, `simplify`, `regcheck`, `difftest`):
>    - Use **space-separated** flag values (e.g., `--addr 0x1000`, `--width 64`, `--random 10000`).

---

### 1.1 Environment, Semantics & Register Inspection

#### `taroo version`
Prints `taroo` (`0.1.0`), LLVM 21, `archsem` header/library C ABI versions, and `bitwright` version, and runs an LLVM module verification self-check.
```powershell
taroo version
```

#### `taroo disasm`
Decodes raw instruction hex bytes sequentially into `archsem` semantic RTL dumps (`taroo::sem::dump`). Flags must precede `<arch>`.
```text
taroo disasm [--raw] [--addr <hex>] <x86-64|aarch64> <hex bytes...>
```
- `--raw` — Disable `archsem` instruction-local RTL optimization (default: optimized).
- `--addr <hex>` — Starting guest PC in hex (default: `0x1000`).

```powershell
taroo disasm x86-64 48 01 d8
taroo disasm --raw --addr 0x140001000 aarch64 200002ab
```

#### `taroo state`
Prints the LLVM `State` struct layout (`%taroo.state.<arch>`): total parent register count, byte size, and every register's field index, byte offset, name, bitwidth, `RegClass`, bank, `RegRole`, and canonical ID.
```text
taroo state <x86-64|aarch64>
```

#### `taroo regcheck`
Audits lifted instructions against `taroo::arch::RegisterFile` to verify every `ReadReg`, `WriteReg`, `WriteRegCond`, and indexed register lane resolves cleanly. Flags must follow `<arch>`.
```text
taroo regcheck <x86-64|aarch64> [--random <n>] [--seed <s>] [--file <path>] [--raw]
```
- `--random <n>` — Random instruction encodings to test (default: `100000` when `--file` is omitted, else `0`).
- `--seed <s>` — RNG seed (default: `1`).
- `--file <path>` — Also sweep instructions across all seed ranges in `<path>`.
- `--raw` — Disable `archsem` RTL optimization.

#### `taroo simplify`
Simplifies a bit-vector expression string through `bitwright`.
```text
taroo simplify [--width <bits>] [--deobfuscate] <expression...>
```
- `--width <bits>` — Bitwidth in decimal (default: `64`).
- `--deobfuscate` — Run `SimplifyPreset::Deobfuscate` (MBA & equality-saturation passes) instead of `Standard`.

```powershell
taroo simplify --width 64 --deobfuscate "(x & y) + (x | y)"
```

---

### 1.2 Image Inspection, CFG & Whole-Program Discovery

#### `taroo info`
Inspects a PE32+, ELF64, or Mach-O binary image, summarizing format, architecture, image base, entry point, mapped segments/permissions, symbol/import/export/relocation/unwind/chunk counts, needed libraries, and seed sources.
```text
taroo info <file> [--imports] [--exports] [--seeds] [--all] [--arch <a>] [--no-eh-frame]
```
- `--imports` — List all imports (IAT/GOT slot, PLT/stub address, `module!name`, delay-load flag).
- `--exports` — List all exports (address, name, forwarder target).
- `--seeds` — List every function discovery seed with address, size, `SeedSource` mask, and symbol name.
- `--all` — Enable `--imports`, `--exports`, `--seeds`, and print all needed libraries without truncation.

#### `taroo cfg`
Discovers a single native function's CFG starting at `<hex address|symbol>` (defaults to image entry point) and prints basic blocks, disassembly, and completeness.
```text
taroo cfg <file> [<hex address|symbol>] [--raw] [--nodes] [--arch <a>] [--no-eh-frame]
```
- `--raw` — Disable `archsem` RTL optimization.
- `--nodes` — Dump full per-instruction `archsem` RTL nodes instead of one-line disassembly.

#### `taroo discover`
Runs parallel whole-program function, jump-table, code-pointer, and exception-handler discovery.
```text
taroo discover <file> [--stripped] [--list] [--no-jump-tables] [--extent-scan] [--arch <a>] [--no-eh-frame]
```
- `--stripped` — Withhold symbol, `.pdata`, and `.eh_frame` seeds during discovery, then score recall/precision against them as ground truth.
- `--list` — Print per-function details (`FoundBy` source, block/callee/table counts, unresolved indirect jumps, jump tables, pointer tail calls, exception handlers).
- `--no-jump-tables` — Skip jump-table resolution.
- `--extent-scan` — Enable heuristic consecutive-slot table extent scanning when range guards are opaque.

---

### 1.3 Lifting, Optimization Stats & Program Analysis

#### `taroo lift`
Lifts raw hex instruction bytes (at `0x1000`) into a standalone state-passing LLVM IR function `@insn`, verifies it, and prints `.ll` text to `stdout`.
```text
taroo lift <x86-64|aarch64> <hex bytes...>
```

#### `taroo lift-fn`
Discovers and translates one native function (default: entry point) into state-passing LLVM IR.
```text
taroo lift-fn <file> [<hex address|symbol>] [--opt] [--abi] [--raw] [--stats] [--arch <a>] [--no-eh-frame]
```
- `--opt` — Run `taroo::lift::optimize` (`-O2` module pipeline).
- `--abi` — Drop non-`df` CPU status flags at call/return boundaries (`abi_flags_dead = true`).
- `--raw` — Disable `archsem` RTL optimization.
- `--stats` — Print before/after instruction, block, load, and store counts instead of LLVM IR.

#### `taroo optstats`
Compares total LLVM IR instructions, `i1` flag stores, and calls across up to `--limit` complete seed functions under three configurations: unoptimized, `-O2` faithful flags, and `-O2` ABI-dead flags.
```text
taroo optstats <file> [--limit=<n>] [--arch <a>] [--no-eh-frame]
```
- `--limit=<n>` — Maximum complete functions to benchmark (default: `500`).

#### `taroo lift-program`
Discovers and lifts an entire binary into a single state-passing LLVM module.
```text
taroo lift-program <file> [-o=<out.ll|out.bc>] [--no-opt] [--faithful] [--promote-stack] [--markers] [--extent-scan] [--arch <a>] [--no-eh-frame]
```
- `-o=<path>` — Output path (writes LLVM bitcode if ending in `.bc`, otherwise `.ll` text; defaults to `stdout`).
- `--no-opt` — Disable `-O2` optimization (default: optimized).
- `--faithful` — Preserve full flag liveness across calls (`abi_flags_dead = false`; default: `true`).
- `--promote-stack` — Promote non-escaping stack frames to entry allocas/SSA.
- `--markers` — Retain `noinline` and `@__taroo_return_site` analysis markers.
- `--extent-scan` — Enable jump-table extent scanning during discovery.

#### `taroo analyze`
Recovers whole-program facts: stack deltas, frame sizes, calling conventions, parameter/return signatures, struct `FieldAccess` layouts, ABI conformance/deviations, import prototypes, and ASCII/UTF-16LE string cross-references.
```text
taroo analyze <file> [--json=<path>] [--dot=<path>] [--cfg=<fn>@<path>] [--extent-scan] [--arch <a>] [--no-eh-frame]
```
- `--json=<path>` — Write full structured analysis report as JSON.
- `--dot=<path>` — Write whole-program call graph in Graphviz DOT format.
- `--cfg=<fn>@<path>` — Write per-function CFG in Graphviz DOT format (`<fn>` = hex address or symbol).
- `--extent-scan` — Enable jump-table extent scanning.

#### `taroo lift-clean`
Discovers, analyzes ABI/stack facts, and lifts `<file>` into **clean, native-signature LLVM IR** (native entry wrappers, `@image` globals, host TEB `gs:[0x30]` seeding on Win64, foreign-call thunks, and MBA simplification).
```text
taroo lift-clean <file> [-o=<out.ll>] [--no-opt] [--no-deobfuscate] [--extent-scan] [--arch <a>] [--no-eh-frame]
```
- `-o=<out.ll>` — Output `.ll` path (default: `stdout`).
- `--no-opt` — Disable Stage-2 `-O2` optimization and iterative pointer/load folding.
- `--no-deobfuscate` — Disable `simplify_mba`.
- `--extent-scan` — Enable jump-table extent scanning.

---

### 1.4 ORC JIT Differential Testing

#### `taroo difftest`
Differential-tests single-instruction lifting in LLVM ORC `LLJIT` against `archsem::Machine`. Flags must follow `<arch>` with space-separated arguments.
```text
taroo difftest <x86-64|aarch64> [--random <n>] [--seed <s>] [--raw] [--states <n>] [<hex bytes>...]
```
- `--random <n>` — Random instruction candidates when no `<hex bytes>` are given (default: `10000`).
- `--seed <s>` — RNG seed (default: `1`).
- `--states <n>` — Random initial register/memory states per instruction (default: `2`).
- `--raw` — Disable `archsem` RTL optimization.

#### `taroo fndifftest`
Differential-tests translated functions in `<file>` against `archsem::Machine`.
```text
taroo fndifftest <file> [<address|symbol>...] [--opt] [--abi] [--raw] [--limit=<n>] [--states=<n>] [--arch <a>] [--no-eh-frame]
```
- `--opt` — Run `-O2` on lifted IR before JIT execution.
- `--abi` — Enable `abi_flags_dead` (skips non-`df` flags on return comparison).
- `--raw` — Disable `archsem` RTL optimization.
- `--limit=<n>` — Max seed functions when no explicit entries are listed (default: `200`).
- `--states=<n>` — Random initial states per function (default: `2`).

#### `taroo cleantest`
Differential-tests `lift_clean` native-signature IR against the state-passing lift across eligible discovered functions in `<file>` (`run_clean_difftest`).
```text
taroo cleantest <file> [--extent-scan] [--arch <a>] [--no-eh-frame]
```

---

### 1.5 Native-Region & VM Handler Recovery

#### `taroo vmregion`
Recovers the bounded static native CFG (`Region`) starting at `<hex address|symbol>` across obfuscated `call`/`ret` and conditional branches up to computed dispatch exits.
```text
taroo vmregion <file> <hex address|symbol> [<max-instructions-hex>] [--no-calls] [--summary] [--raw] [--arch <a>] [--no-eh-frame]
```
- `<max-instructions-hex>` — Optional hex instruction budget override (default: `0x2000` / `8192`).
- `--no-calls` — Treat `call`/`ret` as ordinary calls/returns (`obfuscated_flow = false`; default: `true`).
- `--summary` — Print instruction/exit counts and dispatch addresses without per-instruction disassembly.
- `--raw` — Disable `archsem` RTL optimization.

#### `taroo vmlift`
Recovers a native/VM handler region and lifts it to LLVM IR (`@region_<hex>`), optionally seeding concrete bookkeeping registers so bytecode fetch arithmetic, private stack slots, and opaque predicates fold away.
```text
taroo vmlift <file> <hex address|symbol> [--set=<reg>=<hex>[,...]] [--no-opt] [--no-deobfuscate] [--stats] [--module] [--close-calls|--inline-helpers] [--fold-carry-loops] [--arch <a>] [--no-eh-frame]
```
- `--set=<reg>=<hex>[,<reg2>=<hex>...]` — Seed concrete entry register values (repeatable; e.g., `--set=rsp=0x7ffe0008,rsi=0x140020000`).
- `--no-opt` — Disable `-O2`, image-read folding, and private stack window lowering.
- `--no-deobfuscate` — Disable `simplify_mba`.
- `--stats` — Print region and LLVM instruction/block/load/store counts instead of IR.
- `--module` — Print the complete LLVM module instead of only `@region_<hex>`.
- `--close-calls` — Recover native call closure (`recover_call_region`), inline bounded leaf helpers, preserve static budget frontiers, and wire synthetic call return sites as internal dispatch targets.
- `--inline-helpers` — Recover call closure, inline bounded leaf helpers, and preserve static frontiers.
- `--fold-carry-loops` — Collapse pure 64-bit `xor`/`and` carry-propagation loops to `add`.

#### `taroo vmeval`
Symbolically/partially evaluates lifted native/VM regions over a persistent byte-addressed `ByteStore` + `bitwright` arena. Supports single-handler evaluation, multi-handler linear walks, interactive frontier/resume stepping, full JSON semantic snapshots, walk-level VM op classification, and bounded path-tree exploration.
```text
taroo vmeval <file> <hex address|symbol> [flags...]
```

| Category | Flag | Default | Description |
| --- | --- | --- | --- |
| **State & Memory** | `--set=<reg>=<hex>[,...]` | *(unknown)* | Seed concrete initial register values in hex (repeatable). |
| | `--unknown-memory=<hex>:<bytes>` | *(none)* | Mark `1..4096` bytes at `<hex>` as explicit symbolic memory input (repeatable). |
| | `--observe-memory=<hex>:<bytes>` | *(none)* | Include `1..64` bytes at `<hex>` in `--semantics-json` output (repeatable). |
| | `--observe-each-region` | `false` | Capture normalized `region_snapshots` after every region (requires `--semantics-json`). |
| **Walk & Choices** | `--chain=<N>` | `1` (`4096` w/ `--explore`) | Max regions/handlers walked per path. |
| | `--take=<01...>` | *(none)* | Positional guest data-branch choices (`0`/`1` string; repeatable). |
| | `--take-at=<hex_pc>:<0\|1>` | *(none)* | Native branch PC polarity choice (repeatable; linear mode). |
| | `--branch-to=<hex_pc>:<hex_succ>` | *(none)* | Native branch PC to native successor address choice (repeatable; linear mode). |
| | `--fork-reads` | `false` (`true` w/ `--explore`) | Fork/stop on finite indexed reads/writes/dispatches instead of joining with `select`. |
| | `--pick=<i,j,...>` | *(none)* | Positional candidate indices for indexed reads/dispatches (implies `--fork-reads`). |
| | `--dispatch-at=<hex_pc>:<hex_dst>` | *(none)* | Replay assumption for unresolved indirect dispatch at `<hex_pc>` (linear mode). |
| | `--memory-at=<hex_pc>:<hex_addr>` | *(none)* | Replay assumption for unresolved scalar memory address at `<hex_pc>` (linear mode). |
| **Simplification & Z3** | `--inline-helpers` | `false` | Inline bounded leaf helper calls and enable LLVM expression normalization (linear mode). |
| | `--fold-carry-loops` | `false` | Optimize region IR and fold pure 64-bit carry loops for all regions. |
| | `--fold-carry-loops-at=<hex_entry>` | *(none)* | Fold carry loops only for specific region entry `<hex_entry>` (repeatable; linear mode). |
| | `--normalize-state` | `false` | Normalize carried register expressions at region boundaries. |
| | `--arena-nodes=<N>` | `1048576` (`2^20`) | `bitwright` symbolic arena node limit (`1024..268435456`). |
| | `--prove-constants` | `false` | Prove unconditional constant subexpressions via Z3 (`TAROO_WITH_Z3=ON`). |
| | `--constant-proof-rounds=<N>` | `1` | Alternating LLVM `-O3` + Z3 constant-proof rounds (`1..4`). |
| | `--constant-root-timeout-ms=<N>` | `5000` | Per-root Z3 `QF_BV` timeout in ms (`1..300000`). |
| | `--constant-proofs-from=<path>` | *(none)* | Preload and re-verify cached SMT-LIB2 constant proof queries from JSON. |
| **Outputs & Interactive** | `--summary` | `false` | Infer `vsp`/`vip` and summarize walked handlers (`summarize_walk`). |
| | `--program` | `false` | With `--summary`, print decoded stack-machine pseudo-instructions (`GuestOp`). |
| | `--semantics-json=<path>` | *(none)* | Export full linear walk snapshot (`taroo.vmeval.snapshot.v1`). |
| | `--frontier-json=<path>` | *(none)* | Export terminal/waiting frontier (`taroo.vmeval.frontier.v1` with SHA-256 binding). |
| | `--resume-file=<path>` | *(none)* | Poll `<path>` (100 ms) for `taroo.vmeval.resume.v1` commands bound to `frontier_sha256`. |
| | `--trace-branch-at=<hex_pc>` | *(none)* | Record `conditional_branch_trace` for `<hex_pc>` in JSON output (repeatable). |
| **Tree Exploration** | `--explore` | `false` | Enumerate bounded path tree (`explore_paths`). Exits `0` if all returned, `2` if unresolved. |
| | `--max-paths=<N>` | `64` | Max explored path leaves (`--explore`). |
| | `--max-evals=<N>` | `20000` | Max total handler evaluations (`--explore`). |
| | `--max-cache=<N>` | `512` | Max cached lifted handlers (`--explore`). |
| | `--tree-json=<path>` / `--tree-dot=<path>` | *(none)* | Export exploration tree as JSON (`taroo.exploration.v1`) or Graphviz DOT. |

---

## 2. `taroo-vmcfg` (Guest CFG & Block-Semantics Driver)

Recovers virtualized or obfuscated guest CFGs and exact per-block DAG transfer functions, distinguishing bytecode-dispatched virtual instructions from shared native helpers via bytecode-fetch provenance.

```text
taroo-vmcfg <image> <export|0xHEX> <output-prefix> [options...]
```
*(Note: `<export|0xHEX>` must be an exact export symbol name or an explicit `0x`-prefixed executable virtual address.)*

| Category | Flag | Default | Description |
| --- | --- | --- | --- |
| **Modes** | *(default)* | worklist CFG | Writes `<prefix>.cfg.json`, `<prefix>.cfg.dot`, and `<prefix>.timing.json`. |
| | `--semantics` | `false` | When CFG is complete, also writes `<prefix>.blocks.meta.json` and `<prefix>.blocks.jsonl`. |
| | `--memory-semantics` | `false` | Implies `--semantics` and records ordered runtime memory accesses (`ordered_memory_accesses: true`). |
| | `--trace` | `false` | Exploration-tree trace projection mode (`.trace.jsonl`, `.tree.json`, `.cfg.json`, `.cfg.dot`, `.timing.json`). Refuses (exit 1) the worklist-only options: `--watch-join-address`, `--profile-states`, `--profile-handler-allocations`, `--profile-join-allocations`, `--finite-word-values`, `--partition-image-rvas`, `--failure-diagnostics`, `--split-indexed-forks`, `--max-pointer-contexts`, `--thread-environment`, `--external-calls`, `--fault-exits`, `--max-states`, `--loop-data-word-values`, `--semantics`. |
| **Domain & Budgets** | `--entry-rsp=<N\|0xHEX>` | `0x7ffe0008` | Concrete initial `rsp` (Windows x64 post-`CALL` alignment). |
| | `--max-evals=<N>` | `30000` | Maximum handler evaluations. |
| | `--max-states=<N>` | `16384` | Maximum abstract worklist states. |
| | `--max-paths=<N>` | `64` | Maximum paths per handler replay / semantic block. |
| | `--max-read-addresses=<N>` | `16` | Maximum finite indexed read/write/dispatch candidates. |
| | `--finite-word-values=<1..256>` | `16` | Maximum retained alternatives per joined/replayed 64-bit word. |
| | `--loop-data-word-values=<0..256>` | `1` | Maximum retained non-pointer alternatives on loop back edges (`0` disables cap). |
| | `--max-pointer-contexts=<N>` | `0` (exact) | Exact pointer contexts per `(location, rsp)` before overflow bucket. |
| | `--partition-image-rvas` | `false` | Partition states by aligned 32-bit mapped image RVAs. |
| | `--split-indexed-forks` | `false` | Split basic blocks immediately after indexed-choice handlers. |
| | `--arena-nodes=<N>` | `1048576` | Symbolic arena capacity (`1..2^26`). |
| | `--max-cached-handlers=<N>` | `1024` | `NativeHandlerCache` capacity. |
| **Models** | `--external-calls` | `false` | Model contract-described Win64 library imports (`memset`, `memcpy`, `memcmp`, string/TLS/system APIs). |
| | `--thread-environment` | `false` | Seed synthetic x86-64 `gs:` TEB/TLS pointers (`0x7ff000000000`..) for real `gs:`/TLS lowering. |
| | `--fault-exits` | `false` | Retain architectural faults (`#DE`, ...) as terminal outcomes (verified against `.pdata`/unwind). |
| **Caching & Format** | `--save-handler-cache=<NEW_DIR>` | *(none)* | Save SHA-256-bound prepared native handler bitcode snapshot (`taroo.prepared_handlers.v1`). |
| | `--load-handler-cache=<DIR>` | *(none)* | Load SHA-256-bound prepared native handler snapshot. |
| | `--raw-native-fragments` | `false` | Disable `archsem` instruction-local RTL optimization. |
| | `--shared-expressions` | `false` | Emit compact `taroo.block_semantics.v2` with row-local `expression_table`. |
| **Diagnostics** | `--profile-states` | `false` | Emit per-location state partition counts in `.cfg.json`. |
| | `--profile-handler-allocations` | `false` | Record symbolic node growth per handler/instruction stage. |
| | `--profile-join-allocations` | `false` | Record symbolic node growth across `widen_with` join stages. |
| | `--failure-diagnostics` | `false` | Capture bounded failure-local DAG/address snapshots (`taroo.guest_failure.v1`). |
| | `--watch-join-address=<N\|0xHEX>` | *(none)* | Record causal loss diagnostics (`taroo.guest_join.v1`) for joins at `<addr>`. |
| | `--watch-join-bytes=<1..64>` | `8` | Byte span for `--watch-join-address`. |
| | `--watch-join-related-address=<N\|0xHEX>` | *(none)* | Companion aligned 8-byte word captured before joins (repeatable, up to 16). |

**Exit Codes**: `0` = complete CFG (and complete block semantics if requested); `2` = incomplete recovery; `1` = usage/I/O error.

---

## 3. `taroo-vm-memory` (Ordered Memory-Trace Replayer)

Replays native VM handlers from `<image>` under previously saved block-entry constants and intersected `KnownBits` facts to produce complete ordered native memory traces (`ordered_memory_accesses: true`), optionally forgetting one mapped 8-byte global slot as `"arbitrary caller-visible memory"` for formal ABI barrier proofs.

```text
taroo-vm-memory <image> <saved-prefix> <output-prefix> [symbolic-read-address-8bytes]
```
- `<saved-prefix>` and `<output-prefix>` must differ.
- Reads `<saved-prefix>.cfg.json`, `.blocks.meta.json`, and `.blocks.jsonl` (`v1` or `v2`) and writes enriched exports under `<output-prefix>.*`.

---

## 4. `taroo-irclean` (MBA & Predicate IR Post-Processor)

Optimizes standalone lowered LLVM IR (`.ll`) with `-O2`, up to 2 rounds of `simplify_mba`, and SMT-checked `simplify_predicates`, writing predicate equivalence proofs to `<output.ll>.proofs.json` (`taroo.predicate_proofs.v1`).

```text
taroo-irclean <input.ll> <output.ll> [--unary]
```
- `--unary` — Fails closed unless every defined function has signature `i64(i64, ptr %initial)` where `%initial` has **zero uses** after optimization; internalizes `@fn` as `@fn.state` and emits `define i64 @fn(i64 %argument)` passing `null` for `%initial`.

---

## 5. `taroo-ir-to-c` (Clang C23 Backend)

Fail-closed scalar integer SSA-to-C23 translator. Lowers verified LLVM IR basic blocks to `goto` labels, `phi` nodes to parallel copy variables, `i128` arithmetic to `unsigned _BitInt(128)` / `_BitInt(128)`, and `llvm.fshl`/`llvm.fshr` + `llvm.trap` to portable C23 helpers, rejecting any remaining memory, vector, or floating-point instructions.

```text
taroo-ir-to-c <input.ll> <output.c>
```

---

## 6. `taroo-vmpcheck` (Concrete VM Handler Oracle Checker)

Evaluates lifted VM handlers directly from `VmCorpus.compact.dll` (never loading or executing the DLL) across concrete `rcx` seeds (`rsp = 0x7ffe0000`) and compares returned `rax` against built-in C++ reference oracles.

```text
taroo-vmpcheck <VmCorpus.compact.dll> [--case=<export>] [--trace-prefix=<path>] [decimal seed ...]
```
- `--case=<export>` — `VmcCfIfLadder` (default), `VmcLoopConstTrip`, or `VmcLoopDoWhile`.
- `--trace-prefix=<path>` — Write per-seed trace CFGs to `<trace-prefix>-<seed>.cfg.json`.
- **Exit Codes**: `0` = all seeds match; `2` = oracle mismatch; `1` = setup error.
