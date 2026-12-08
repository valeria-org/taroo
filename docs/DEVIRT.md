# Devirtualization (`taroo::devirt`)

`taroo::devirt` recovers the behavior of obfuscated and VM-protected native
code by lifting one handler region at a time, simplifying VM bookkeeping via
partial/symbolic byte-level evaluation, and reconstructing the guest CFG and
per-block transfer functions.

Building `taroo::devirt` is optional (`-DTAROO_BUILD_DEVIRT=ON`, enabled by
default). Turn it `OFF` if you only need binary lifting and recompilation.

---

## What is VM devirtualization?

A **VM protector** compiles parts of a native program into custom bytecode and
interprets that bytecode at runtime with native **VM handlers** connected by a
dispatcher loop. Standard function recovery (`taroo::discover` + `lift_clean`)
sees only an indirect-jump tangle where virtual stack pushes (`sub rsp, ...`)
straddle unaligned widths and every handler writes into VM bookkeeping state.

Instead of trying to reconstruct C types up front, `taroo::devirt` treats the
native handlers as a tiny interpreter:

```mermaid
flowchart LR
    BC["Encrypted / encoded<br/>VM bytecode in image"] --> Disp["Native dispatcher<br/>+ VM handlers"]
    Disp --> Eval["taroo::devirt<br/>ByteStore evaluation"]
    Eval --> CFG["Recovered GuestCfg<br/>& BlockSemantics"]
```

By seeding concrete bookkeeping registers (such as `--set rsp=0x7ffe0008`),
holding bytecode immutable in the image, and keeping symbolic input values in a
byte-addressed `ByteStore`, constant VM dispatch collapses away and only the
underlying guest program remains.

---

## Five-Stage Devirtualization Pipeline

```mermaid
flowchart TD
    Img["BinaryImage + Entry"] --> Reg["1. Region<br/>recover_region"]
    Reg --> Lift["2. Lift<br/>lift_region"]
    Lift --> Eval["3. Evaluate<br/>evaluate + ByteStore"]
    Eval --> Walk["4. Walk / Join<br/>explore_paths / recover_guest_cfg"]
    Walk --> Sem["5. Summarize & Export<br/>recover_block_semantics / export"]
```

### 1. Region recovery (`include/taroo/devirt/region.hpp`, `src/devirt/region.cpp`)
VM handlers rarely look like normal functions: obfuscators use `call`/`ret` as
computed jumps, weave junk arithmetic, and insert opaque predicates.
`recover_region` walks every statically reachable instruction (following both
arms of conditional branches and treating `call` as a jump when
`obfuscated_flow = true`) until it reaches a computed transfer
(`RegionExit::Dispatch`), a VM leave, a trap, or a budget limit.
`RegionFragmentCache` reuses immutable lifted fragments across walks.

### 2. Region lifting (`include/taroo/devirt/lift.hpp`, `src/devirt/lift.cpp`)
`lift_region` translates a `Region` into a single LLVM IR function
`i64 @region_<hex>(ptr %state, ptr %mem)` returning the next guest address.
When concrete bookkeeping registers are supplied (`--set`), `lift_region`
combines `-O2`, read-only image folding (`fold_image_reads`), a private stack
window (`StackWindow`), and optional MBA / carry-loop simplification to strip
away obfuscation before evaluation.

### 3. Partial & symbolic evaluation (`include/taroo/devirt/eval.hpp`, `src/devirt/eval/`)
LLVM cannot easily forward overlapping, unaligned stack traffic (such as
`mov eax, [rsp+3]` straddling two 64-bit pushes). The evaluator executes
unoptimized region IR directly over a layered, copy-on-write byte store
(`ByteStore`, backed by `PagedByteMap`):

- **`byte_store.cpp`** — Concrete bytes, unknown provenance tracking, known-bit
  slices, and symbolic block-entry rebasing.
- **`widen.cpp`** — Monotone widening (`ByteStore::widen_with`) at revisited
  guest locations, preserving bit facts and bounded finite word alternatives
  (capped on loop back-edges so loop data widens without losing pointer sets).
- **`external_models.cpp`** — Opt-in Win64 library contracts (`memset`,
  `memcpy`, `memmove`, `memcmp`, string/TLS helpers) and `cpuid`/`rdtsc`
  models.
- **`definedness.cpp` / `symbolic_ops.cpp` / `instructions.cpp` / `evaluator.cpp`** —
  IR interpreter split by concern: LLVM poison/definedness & known-bits
  transfer (`definedness.cpp`), `bitwright` symbolic expressions, IEEE-754 FP
  math & optional Z3 constant proofs (`symbolic_ops.cpp`), local-alloca / call /
  instruction visitors (`instructions.cpp`), and the block-stepping loop
  (`evaluator.cpp`).

When the evaluator reaches a branch or finite indexed access that depends on
symbolic guest data, it stops cleanly (`EvalStop::DataBranch` /
`EvalStop::IndexedRead`) so the caller can fork or replay each arm.

### 4. Path exploration & guest CFG recovery (`explore.hpp`, `guest_cfg.hpp`)
- **`explore_paths`** builds a bounded depth-first path tree across handlers,
  replaying only the forking handler from its saved entry snapshot and caching
  immutable lifted handlers in `NativeHandlerCache`.
- **`recover_guest_cfg`** runs an abstract-interpretation worklist over guest
  locations `(handler, bytecode_location, context)`, joining states on revisits
  with `ByteStore::widen_with`, partitioning by pointer-like words, and
  grouping maximal straight-line runs into `GuestBlock`s.

### 5. Block semantics & lightweight export (`block_semantics.hpp`, `summary.hpp`, `export.hpp`)
- **`recover_block_semantics`** replays each recovered guest block from a
  symbolic entry state and collects per-path guards, written byte expressions,
  ordered memory accesses, and exit targets.
- **`summarize_walk`** infers virtual stack/instruction pointers (`vsp`/`vip`)
  and decodes stack-machine pseudo-instructions (`GuestOp`).
- **`export.hpp` (`src/devirt/export.cpp`)** provides compact, schema-free
  exporters for Graphviz DOT (`guest_cfg_dot`, `explore_tree_dot`), readable
  summaries (`guest_cfg_summary`), and lightweight JSON (`guest_cfg_json`).

---

## CLI Workflow Examples

```bash
# 1. Inspect a single obfuscated region's static native CFG
taroo vmregion target.dll my_export

# 2. Lift a handler with concrete bookkeeping registers (e.g. rsp)
taroo vmlift target.dll my_export --set rsp=0x7ffe0008

# 3. Walk handlers symbolically and summarize inferred VM ops
taroo vmeval target.dll my_export --set rsp=0x7ffe0008 --chain 200 --summary --program

# 4. Explore a bounded path tree and render DOT
taroo vmeval target.dll my_export --set rsp=0x7ffe0008 --explore --tree-dot tree.dot

# 5. Recover a complete guest CFG (+ optional block semantics)
taroo vmcfg target.dll my_export out/my_export --semantics
# Writes out/my_export.cfg.dot and out/my_export.cfg.json
```

For a minimal C++ walkthrough using `taroo::devirt` directly, see
[`examples/04_devirt_region.cpp`](https://github.com/valeria-org/taroo/blob/main/examples/04_devirt_region.cpp).
