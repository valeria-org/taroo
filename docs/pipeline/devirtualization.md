# Stage 6: VM Devirtualization (`taroo::devirt`)

`taroo::devirt` *(optional, built when `TAROO_BUILD_DEVIRT=ON`)* targets **VM-protected and heavily obfuscated binaries** where whole-program C signature recovery cannot apply directly.

For complete implementation details, see [Devirtualizer Deep Dive](../DEVIRT.md).

---

## Why VM handlers need a different pipeline

A VM protector compiles functions into custom bytecode interpreted by small native **VM handlers** wired together through computed jumps and an obfuscated virtual stack (`sub rsp, ...`, unaligned overlapping pushes/pops):

```mermaid
flowchart LR
    BC["Encoded VM bytecode<br/>in image"] --> Disp["Native handlers +<br/>obfuscated control flow"]
    Disp --> Devirt["taroo::devirt<br/>Region -> Lift -> ByteStore"]
    Devirt --> CFG["Recovered GuestCfg<br/>& BlockSemantics"]
```

Instead of lifting the whole binary at once, `taroo::devirt`:

1. **Recovers bounded regions (`Region`):** follows obfuscated flow (treating `call`/`ret` as jumps when `obfuscated_flow = true`) up to the next indirect dispatch.
2. **Lifts with concrete bookkeeping (`lift_region`):** seeds concrete VM registers (`--set rsp=0x7ffe0008`), folds constant image reads, isolates a private stack window, and runs MBA/carry-loop simplification.
3. **Evaluates over `ByteStore` (`src/devirt/eval/`):** interprets region IR directly on a copy-on-write byte-addressed store (`byte_store.cpp`) so overlapping unaligned stack reads forward accurately, widens revisited states (`widen.cpp`), models external Win64/TLS/CPUID helpers (`external_models.cpp`), and stops cleanly on symbolic branches (`EvalStop::DataBranch`).
4. **Explores paths & builds the guest CFG (`explore_paths`, `recover_guest_cfg`):** joins revisited guest locations via monotone widening and splits maximal straight-line runs into `GuestBlock`s.
5. **Extracts block semantics & exports (`BlockSemantics`, `export.hpp`):** outputs schema-free Graphviz DOT, flat JSON (`guest_cfg_json`), and inferred virtual stack-machine pseudo-instructions (`GuestOp`).

See [Example 04](../examples/foundations.md) for a runnable walkthrough.
