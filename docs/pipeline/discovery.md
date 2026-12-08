# Stage 3: Function Discovery & Jump Tables

**Input:** `BinaryImage`.  
**Output:** [`discover::Program`](https://github.com/valeria-org/taroo/blob/main/include/taroo/discover/program.hpp) — per-function CFGs, resolved jump tables, unwind handlers, call targets, and `noreturn` annotations.

Even on stripped binaries without symbols or debug info, static recompilation needs to know *where functions start* and *where indirect `switch` jumps can land*.

---

## Parallel worklist discovery (`discover_program`)

[`discover_program`](https://github.com/valeria-org/taroo/blob/main/src/discover/program.cpp) seeds a parallel worklist from image exports, entry points, optional unwind tables (`.pdata` / `.eh_frame`), and symbol tables, then iteratively expands the program:

```mermaid
flowchart LR
    Seeds["Image seeds<br/>(exports, entry, unwind, syms)"] --> WL["Parallel CFG worklist"]
    WL --> Calls["Follow direct calls<br/>& tail jumps"]
    WL --> JT["Resolve switch<br/>jump tables"]
    WL --> Ptrs["Follow relocated code ptrs<br/>& LEA code refs"]
    Calls --> WL
    JT --> WL
    Ptrs --> WL
    WL --> Bound["Bound neighbor overlaps<br/>& propagate noreturn"]
```

Try it on `program-x64.dll` (which mixes a 9-case switch table, a callback pointer table, recursion, a tail call, and a `noreturn` helper):

```bash
taroo discover build/<preset>/tests/fixtures/program-x64.dll --list
```

```text
  0x180001040 program_dispatch         [seed|tail] blocks=58 callees=0 tables=1
      jump table at 0x180001059: 9 targets
      pointer tail call at 0x1800010dd: 4 targets
  0x1800010f0 program_checked          [seed|call] blocks=8 callees=1 tables=0
  0x180001110                          [call] blocks=4 callees=0 tables=0 noreturn
program-x64.dll: 11 functions (11 lifted, 0 failed), 1 jump tables, 0 unresolved indirect jumps, 1 noreturn, 0 exception handlers
```

---

## How jump-table resolution works (`resolve_jump_tables`)

A `switch (op)` compiles down to a range guard followed by an indirect jump (`jmp rax` on x86-64 or `br x8` on AArch64). [`resolve_jump_tables`](https://github.com/valeria-org/taroo/blob/main/src/discover/jump_tables.cpp) recovers exact target sets in four steps:

1. **Lift with jump-site markers & `-O2`:** inserts `__taroo_jump_site(site, target)` calls so LLVM simplifies the address arithmetic down to its core index expression.
2. **Collect DNF reaching guard clauses (`reaching_guard_clauses`):** slices `target` back to its input leaf and walks predecessor branches in disjunctive normal form — handling both single-path bounds (`cmp eax, 8; ja default`) and acyclic multi-path checks (e.g., MSVC `c == 'z' || c - 'a' < 5`).
3. **Compute index candidate intervals (`condition_range` & `demanded_leaf_bits`):** recursively evaluates `icmp`, `zext`, and boolean `and`/`or`/`xor` combinations (crucial for AArch64 `cmp + b.hi`, which lowers to `xor i1 (icmp eq), (icmp ugt)` when flags stay live). Unpinned low-bits masks are only accepted when contiguous (`APInt::isMask`) and covering every bit of the leaf demanded by the target computation.
4. **Concretely evaluate against `BinaryImage`:** reads each jump-table entry from the image, checks that every computed target falls in executable code, adds the edges to the CFG, and re-runs until fixed point (so newly discovered blocks drop any stale bounds).

---

## Exception & unwind handlers (`exceptions.hpp`)

[`src/discover/exceptions.cpp`](https://github.com/valeria-org/taroo/blob/main/src/discover/exceptions.cpp) decodes:

- **Windows PE:** Structured Exception Handling (SEH), C++ `__CxxFrameHandler3` (FH3), and FH4 compressed tables from `.pdata`/`.xdata`.
- **ELF / Mach-O:** Itanium C++ LSDA landing pads parsed alongside `.eh_frame`.

In-function handlers become additional block entries inside the enclosing function's CFG; external filters and funclets become discovery seeds of their own.
