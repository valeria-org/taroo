# `taroo` CLI Reference

`tools/taroo-cli/` builds a single unified executable, `taroo`, into
`build/<preset>/tools/`:

```text
taroo <command> [options] [args...]
taroo <command> --help
taroo help [<command>]
```

All subcommands use a shared option parser (`tools/taroo-cli/args.cpp`) that
accepts both space-separated (`--opt value`) and equals-separated
(`--opt=value`) syntax, plus `--` to terminate option parsing.

Every file-loading subcommand accepts two common loader flags anywhere in the
argument list:

- `--arch <x86-64|aarch64>` — Override/check architecture (auto-detected for
  PE/ELF/Mach-O; aliases `x86_64`, `x64`, `amd64`, `arm64` accepted).
- `--no-eh-frame` — Disable `.eh_frame` / `__eh_frame` unwind-table function
  seeds (`LoadOptions::unwind_seeds = false`).

---

## Common Recipes

| Goal | Command |
| --- | --- |
| Decode hex bytes into RTL + Architectura bit facts | `taroo disasm --bit-facts --drop-flags x86-64 31 c0` |
| Inspect a binary's headers, segments, imports, exports | `taroo info target.dll --all` |
| Recompile a binary to clean LLVM IR (or C23) | `taroo recompile target.dll -o clean.ll` *(add `--c` for C23)* |
| Deobfuscate an MBA expression with bitwright | `taroo simplify --width 64 --deobfuscate "(x ^ y) + 2 * (x & y)"` |
| Recover a VM handler's guest CFG as DOT + JSON | `taroo vmcfg target.dll my_export out/my_export --semantics` |
| Differential-test random instructions or C functions | `taroo difftest x86-64 --random 10000` / `taroo analysis-difftest --seed 1 --cases 4` |

---

## Command Summary

| Group | Command | Purpose |
| --- | --- | --- |
| **Inspect** | [`version`](#version) | Show linked LLVM, Architectura, and bitwright versions + self-check. |
| | [`info`](#info) | Inspect binary format, segments, imports, exports, and seeds. |
| | [`disasm`](#disasm) | Decode raw hex bytes into RTL (with optional Architectura bit facts). |
| | [`cfg`](#cfg) | Discover and print one native function's CFG. |
| | [`state`](#state) | Print the LLVM `State` struct register layout. |
| | [`regcheck`](#regcheck) | Audit lifted register accesses against `RegisterFile`. |
| | [`simplify`](#simplify) | Simplify a bit-vector expression with bitwright. |
| **Discover & Analyze** | [`discover`](#discover) | Discover functions, CFGs, jump tables, and unwind handlers. |
| | [`analyze`](#analyze) | Recover signatures, stack frames, xrefs, strings, and call graphs. |
| **Lift & Recompile** | [`recompile`](#recompile) | One-step binary-to-clean-IR (or C23) recompilation via `taroo::Pipeline`. |
| | [`lift`](#lift) | Lift raw hex bytes to a standalone state-passing LLVM IR function. |
| | [`lift-fn`](#lift-fn) | Lift one native function to state-passing LLVM IR. |
| | [`lift-program`](#lift-program) | Lift a whole binary to state-passing LLVM IR or bitcode. |
| | [`lift-clean`](#lift-clean) | Lift a whole binary to clean native-signature LLVM IR. |
| | [`optstats`](#optstats) | Measure IR size and flag stores before/after `-O2` and ABI flags. |
| | [`ir-clean`](#ir-clean) | Run `-O2`, MBA rewrites, and predicate simplification on an `.ll` file. |
| | [`ir-to-c`](#ir-to-c) | Emit fail-closed C23 from clean scalar LLVM IR. |
| **Devirtualize** *(when `TAROO_BUILD_DEVIRT=ON`)* | [`vmregion`](#vmregion) | Recover the bounded static native CFG of a VM handler. |
| | [`vmlift`](#vmlift) | Lift a VM handler region to LLVM IR with concrete entry state. |
| | [`vmeval`](#vmeval) | Partially/symbolically evaluate VM handlers and explore path trees. |
| | [`vmcfg`](#vmcfg) | Recover a virtualized function's guest CFG and optional block semantics. |
| **Differential Testing** | [`difftest`](#difftest) | Differential-test single instructions against `archsem::Machine`. |
| | [`fndifftest`](#fndifftest) | Differential-test lifted functions against `archsem::Machine`. |
| | [`cleantest`](#cleantest) | Differential-test clean native IR against the state-passing lift. |
| | [`analysis-difftest`](#analysis-difftest) | Run randomized C differential tests over analysis, clean IR, and stack promotion. |

---

## 1. Inspect (`commands/inspect.cpp`)

### `version`
Prints taroo, LLVM 21, `archsem` header/library C ABI versions, and `bitwright`
version, then runs an LLVM module verification self-check.
```text
taroo version
```

### `info`
Summarizes format, architecture, image base, entry point, segments, sections,
counts, needed libraries, and seed sources.
```text
taroo info <file> [--arch <arch>] [--no-eh-frame] [--seeds] [--imports] [--exports] [--all]
```
- `--seeds` — List every function discovery seed with address, size, sources, and name.
- `--imports` — List all imports (slot, stub, `module!name`, delay-load flag).
- `--exports` — List all exports (address, name, forwarder).
- `--all` — Enable `--seeds`, `--imports`, `--exports`, and full needed-library list.

### `disasm`
Decodes raw instruction hex bytes sequentially into Architectura RTL dumps.
```text
taroo disasm [--raw] [--addr <hex>] [--bit-facts] [--drop-flags] <x86-64|aarch64> <hex bytes...>
```
- `--raw` — Disable `archsem` instruction-local RTL optimization.
- `--addr <hex>` — Starting guest PC in hex (default: `0x1000`).
- `--bit-facts` — Also print per-instruction known zero/one bits and register
  read demand from Architectura's `RegisterBitAnalysis` (C ABI >= 4.12).
- `--drop-flags` — With `--bit-facts`, compute read demand assuming status
  flags are dead after the instruction.

### `cfg`
Discovers and prints one native function's control-flow graph (default: entry point).
```text
taroo cfg <file> [<hex address|symbol>] [--arch <arch>] [--no-eh-frame] [--raw] [--nodes]
```
- `--raw` — Disable `archsem` RTL optimization.
- `--nodes` — Print full per-instruction RTL nodes instead of disassembly lines.

### `state`
Prints the `%taroo.state.<arch>` LLVM struct layout (field index, byte offset,
register name, width, class, bank, role, and canonical ID).
```text
taroo state <x86-64|aarch64>
```

### `regcheck`
Sweeps random or file instructions to verify every `archsem` register access
maps cleanly onto `taroo::arch::RegisterFile`.
```text
taroo regcheck <x86-64|aarch64> [--random <n>] [--seed <s>] [--file <path>] [--raw]
```
- `--random <n>` — Random encodings to test (default: `100000` if `--file` omitted, else `0`).
- `--seed <s>` — RNG seed (default: `1`).
- `--file <path>` — Sweep decoded instructions in `<path>`.
- `--raw` — Disable `archsem` RTL optimization.

### `simplify`
Simplifies a bit-vector expression string with bitwright.
```text
taroo simplify [--width <bits>] [--deobfuscate] <expression...>
```
- `--width <bits>` — Bitwidth in decimal (default: `64`).
- `--deobfuscate` — Use `SimplifyPreset::Deobfuscate` (MBA/e-graph passes).

---

## 2. Discover & Analyze (`commands/discover.cpp`)

### `discover`
Runs parallel whole-program function, jump-table, code-pointer, and
exception-handler discovery.
```text
taroo discover <file> [--arch <arch>] [--no-eh-frame]
                      [--stripped] [--list] [--no-jump-tables] [--extent-scan]
```
- `--stripped` — Withhold symbol, `.pdata`, and `.eh_frame` seeds during
  discovery and report recall/precision against them.
- `--list` — Print per-function block counts, jump tables, tail calls, and handlers.
- `--no-jump-tables` — Skip jump-table resolution.
- `--extent-scan` — Enable opt-in heuristic consecutive-slot table extent scanning.

### `analyze`
Recovers stack deltas, frame sizes, calling conventions, parameter/return
signatures, struct `FieldAccess` layouts, ABI conformance, import prototypes,
and ASCII/UTF-16LE string cross-references.
```text
taroo analyze <file> [--arch <arch>] [--no-eh-frame] [--extent-scan]
                     [--json <path>] [--dot <path>] [--cfg <fn>@<path>]
```
- `--json <path>` — Write structured analysis report as JSON.
- `--dot <path>` — Write whole-program call graph in Graphviz DOT format.
- `--cfg <fn>@<path>` — Write one function's CFG in DOT format (`<fn>` = hex address or symbol).
- `--extent-scan` — Enable jump-table extent scanning.

---

## 3. Lift & Recompile (`commands/lift.cpp`)

### `recompile`
One-step beginner driver built on `taroo::Pipeline`: loads `<binary>`, runs
discovery, signature/stack analysis, and `lift_clean`, then emits clean LLVM IR
(or C23 with `--c`).
```text
taroo recompile <binary> [-o <out.ll|out.c>] [--c]
                         [--no-opt] [--no-deobfuscate] [--extent-scan]
                         [--arch <arch>] [--no-eh-frame]
```
- `-o <path>` — Write output to `<path>` (default: `stdout`).
- `--c` — Emit C23 (Clang dialect) via `taroo::analysis::emit_c` instead of LLVM IR. Refuses (exit 1) a module with constructs C cannot express faithfully.
- `--no-opt` — Disable Stage-2 `-O2` and iterative load folding.
- `--no-deobfuscate` — Disable `simplify_mba`.
- `--extent-scan` — Enable jump-table extent scanning.

### `lift`
Lifts raw hex instruction bytes (at PC `0x1000`) into a standalone state-passing
LLVM IR function `@insn` and prints `.ll` to `stdout`.
```text
taroo lift <x86-64|aarch64> <hex bytes...>
```

### `lift-fn`
Discovers and translates one native function (default: entry point) into
state-passing LLVM IR.
```text
taroo lift-fn <file> [<hex address|symbol>] [--arch <arch>] [--no-eh-frame]
                     [--opt] [--abi] [--raw] [--stats]
```
- `--opt` — Run `-O2` optimization.
- `--abi` — Mark ABI-volatile status flags dead at call/return boundaries.
- `--raw` — Disable `archsem` RTL optimization.
- `--stats` — Print before/after IR counts instead of `.ll` text.

### `lift-program`
Lifts an entire binary into one state-passing LLVM module.
```text
taroo lift-program <file> [-o <out.ll|out.bc>] [--arch <arch>] [--no-eh-frame]
                          [--no-opt] [--faithful] [--markers]
                          [--promote-stack] [--extent-scan]
```
- `-o <path>` — Output `.bc` (bitcode) or `.ll` (text); defaults to `stdout`.
- `--no-opt` — Skip `-O2`.
- `--faithful` — Preserve all status flags across calls (`abi_flags_dead = false`).
- `--markers` — Keep `noinline` and `@__taroo_return_site` analysis markers.
- `--promote-stack` — Promote non-escaping stack frames to entry allocas/SSA.

### `lift-clean`
Lifts an entire binary into clean native-signature LLVM IR.
```text
taroo lift-clean <file> [-o <out.ll>] [--arch <arch>] [--no-eh-frame]
                        [--no-opt] [--no-deobfuscate] [--extent-scan]
```

### `optstats`
Benchmarks IR instruction, `i1` flag store, and call counts across up to
`--limit` complete seed functions (default `500`) under unoptimized, `-O2`
faithful, and `-O2` ABI-dead settings.
```text
taroo optstats <file> [--limit <n>] [--arch <arch>] [--no-eh-frame]
```

### `ir-clean`
Runs `-O2`, up to 2 rounds of verified `simplify_mba`, and `simplify_predicates`
on a standalone `.ll` file.
```text
taroo ir-clean <input.ll> <output.ll> [--unary]
taroo ir-clean <input.ll> -o <output.ll> [--unary]
```
- `--unary` — Fails closed unless every defined function is
  `i64(i64, ptr %initial)` with zero uses of `%initial`, wrapping it as
  `i64(i64)`.

### `ir-to-c`
LLVM IR to C23 backend (`taroo::analysis::emit_c`); refuses constructs C cannot express faithfully.
```text
taroo ir-to-c <input.ll> <output.c>
taroo ir-to-c <input.ll> -o <output.c>
```

---

## 4. Devirtualize (`commands/devirt_{region,eval,cfg}.cpp`, `TAROO_BUILD_DEVIRT=ON`)

See [DEVIRT.md](DEVIRT.md) for conceptual background and workflow examples.

### `vmregion`
Recovers the bounded static native CFG (`Region`) of a VM handler.
```text
taroo vmregion <file> <hex address|symbol> [<hex instruction budget>]
               [--arch <arch>] [--no-eh-frame] [--no-calls] [--summary] [--raw]
```
- `--no-calls` — Treat `call`/`ret` as standard calls/returns instead of obfuscated flow.
- `--summary` — Print instruction/exit counts and dispatch addresses only.
- `--raw` — Disable `archsem` RTL optimization.

### `vmlift`
Recovers and lifts a native/VM handler region to LLVM IR (`@region_<hex>`).
```text
taroo vmlift <file> <hex address|symbol> [--arch <arch>] [--no-eh-frame]
             [--set <reg>=<hex>[,...]] [--no-opt] [--no-deobfuscate]
             [--stats] [--module] [--close-calls|--inline-helpers]
             [--fold-carry-loops]
```
- `--set <reg>=<hex>[,...]` — Seed concrete entry register values (repeatable).
- `--close-calls` / `--inline-helpers` — Recover direct-call closure and inline bounded leaf helpers.
- `--fold-carry-loops` — Collapse pure 64-bit carry-propagation loops into `add`.

### `vmeval`
Partially/symbolically evaluates lifted VM handler regions over a persistent
`ByteStore` (linear multi-handler walks or bounded path-tree exploration).
```text
taroo vmeval <file> <hex address|symbol> [--arch <arch>] [--no-eh-frame]
             [--set <reg>=<hex>[,...]] [--unknown-memory <hex>:<bytes>]
             [--chain <N>] [--take <01...>] [--take-at <hex>:<0|1>]
             [--branch-to <hex>:<hex>] [--fork-reads] [--pick <i,j,...>]
             [--dispatch-at <hex>:<hex>] [--memory-at <hex>:<hex>]
             [--inline-helpers] [--fold-carry-loops] [--fold-carry-loops-at <hex>]
             [--normalize-state] [--arena-nodes <N>]
             [--prove-constants] [--constant-proof-rounds <N>] [--constant-root-timeout-ms <N>]
             [--summary [--program]]
             [--explore] [--max-paths <N>] [--max-evals <N>] [--max-cache <N>]
             [--tree-dot <path>]
```

### `vmcfg`
Recovers a VM-protected function's guest CFG and optional per-block symbolic
transfer functions, writing lightweight `<output-prefix>.cfg.dot` and
`<output-prefix>.cfg.json` outputs (exit `0` if complete, `2` if incomplete,
`1` on error).
```text
taroo vmcfg <image> <export|0xADDR> <output-prefix> [--arch <arch>] [--no-eh-frame]
            [--semantics|--memory-semantics] [--entry-rsp <N|0xHEX>]
            [--max-evals <N>] [--max-states <N>] [--max-paths <N>]
            [--max-read-addresses <N>] [--max-cached-handlers <N>]
            [--finite-word-values <1..256>] [--loop-data-word-values <0..256>]
            [--max-pointer-contexts <N>] [--partition-image-rvas]
            [--split-indexed-forks] [--arena-nodes <N>]
            [--external-calls] [--thread-environment] [--fault-exits]
            [--raw-native-fragments]
```

---

## 5. Differential Testing (`commands/test.cpp`)

### `difftest`
Differential-tests single-instruction lifting in ORC `LLJIT` against
`archsem::Machine`.
```text
taroo difftest <x86-64|aarch64> [--random <n>] [--seed <s>] [--raw] [--states <n>] [<hex bytes>...]
```

### `fndifftest`
Differential-tests translated functions from `<file>` against `archsem::Machine`.
```text
taroo fndifftest <file> [<address|symbol>...] [--arch <arch>] [--no-eh-frame]
                        [--opt] [--abi] [--raw] [--limit <n>] [--states <n>]
```

### `cleantest`
Differential-tests `lift_clean` native-signature IR against the state-passing
lift across discovered functions in `<file>`.
```text
taroo cleantest <file> [--arch <arch>] [--no-eh-frame] [--extent-scan]
                       [--c [--clang <path>] [--keep-c <out.c>]]
```
- `--c` — Test the clean IR's C translation (`recompile --c`) instead: the C is
  compiled back to LLVM IR by clang (`-O2`) and compared the same way.
- `--clang <path>` — The clang to use (default: `clang` on `PATH`).
- `--keep-c <out.c>` — Also write the C that was tested.

### `analysis-difftest`
Generates deterministic freestanding C programs (varied argument counts, stack
arguments, int/float returns, local arrays, address-taken locals, calls, tail
calls, frame-pointer and leaf functions), cross-compiles them across
`x86-64` (SysV & Win64) and `AArch64` at `-O0`/`-O1`/`-O2`, verifies recovered
signatures against the C prototypes, differential-tests `lift_clean` and
`promote_stack` against `archsem::Machine`, and reports stack-promotion
rejection counts.
```text
taroo analysis-difftest [--seed <s>] [--cases <n>] [--runs <n>]
                        [--target <x64-sysv|x64-win64|a64-sysv|all>]
                        [--opt <0,1,2>] [--clang <path>] [--lld-dir <dir>]
                        [--keep <dir>]
```
