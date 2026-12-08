# End-to-End Applications (05–08)

These four complete C++23 applications combine multiple stages of taroo to solve realistic binary-analysis and recompilation problems.

---

## Example 05 — MBA Deobfuscation & JIT Equivalence (`05_deobfuscate_and_verify.cpp`)

**Source:** [`examples/05_deobfuscate_and_verify.cpp`](https://github.com/valeria-org/taroo/blob/main/examples/05_deobfuscate_and_verify.cpp)

Recompiles `obf-x64.dll` twice — first with `deobfuscate = false`, then with `deobfuscate = true` (which invokes **bitwright** via `simplify_mba` and `simplify_predicates`) — measures the LLVM instruction reduction per function, emits scalar C23, and verifies via ORC `LLJIT` that every obfuscated function still computes the exact same result as its plain counterpart.

```text
=== Deobfuscation Instruction Count Reduction ===
function            before   after    delta
ob_add_mba               6       3       -3
ob_add_plain             3       3       +0
ob_and_mba               3       3       +0
ob_and_plain             3       3       +0
ob_loop                 50      25      -25
ob_opaque                3       3       +0
ob_opaque2               2       2       +0
ob_sub_mba               6       2       -4
ob_sub_plain             3       3       +0
ob_xor_mba               3       3       +0
ob_xor_plain             3       3       +0

=== Recovered C23 Excerpt ===
uint32_t ob_add_mba(uint64_t argument0, uint64_t argument1) {
  uint64_t v0;
  uint32_t v1;

block0:
  v0 = argument1 + argument0;
  v1 = v0;
  return v1;
}

=== ORC JIT Behavioral Verification ===
Verified all 5 input pairs across add/sub/xor/and/opaque/loop: 100% match.
```

---

## Example 06 — Static Binary Audit Report (`06_binary_audit_report.cpp`)

**Source:** [`examples/06_binary_audit_report.cpp`](https://github.com/valeria-org/taroo/blob/main/examples/06_binary_audit_report.cpp)

Uses `taroo::Pipeline::load_file`, `discover()`, `analyze()`, and [`taroo/analysis/export.hpp`](https://github.com/valeria-org/taroo/blob/main/include/taroo/analysis/export.hpp) to inspect `program-x64.dll` — summarizing discovery provenance (`seed`, `call`, `tail`, `ptr`), stack frame sizes, jump tables, `noreturn` functions, ABI conformance, and strings with cross-references, and optionally writing `report.json`, `callgraph.dot`, and `largest.cfg.dot` when `--out-dir <dir>` is passed:

```text
=== Image Header ===
name=program-x64.dll format=pe arch=x86-64 base=0x180000000 entry=0x0 segments=6 exports=4 imports=0

=== Discovery Metrics ===
functions=11 jump_tables=1 pointer_tail_calls=1 handlers=0 noreturn=1 unresolved_jumps=0

=== Function Inventory ===
entry         name                found_by      blks  insns  frame  jtbl  abi      prototype
0x180001000    sub_180001000       ptr              2      2      0     0  ok       i32 sub_180001000(i64 rcx, i64 rdx)
...
0x180001040    program_dispatch    seed|tail       58     58      0     1  ok       i64 program_dispatch(i64 rcx, i64 rdx, i64 r8)
0x1800010f0    program_checked     seed|call        8      8     48     0  ok       i32 program_checked(i32 rcx)
0x180001110    sub_180001110       call             4      4      0     0  ok       void sub_180001110(i32 rcx)
...
```

---

## Example 07 — Cross-Architecture Recompilation (`07_cross_arch_recompile.cpp`)

**Source:** [`examples/07_cross_arch_recompile.cpp`](https://github.com/valeria-org/taroo/blob/main/examples/07_cross_arch_recompile.cpp)

Loads a **PE AArch64 binary** (`sample-a64.dll`) on your host CPU, prints the recovered ARM64 instructions (`stp`, `str`, `bl`, `madd`, `ldp`, `ret`), emits architecture-independent **C23**, then swaps the LLVM `DataLayout` and `TargetTriple` to the host `LLJIT` and executes the recovered ARM64 functions natively on an x86-64 host:

```text
Guest binary: sample-a64.dll (pe aarch64)
Host target:  x86_64-pc-windows-msvc

=== Guest Assembly Excerpt ===
sample_nonleaf (0x18000101c) [i32 sample_nonleaf(i32 x0)]:
  0x18000101c  stp     x19, x20, [sp, #-0x20]!
  0x180001020  str     x30, [sp, #0x10]
  ...
  0x18000103c  madd    w0, w0, w20, w8
  ...

=== Native Host Execution ===
  sample_add(19, 23)   = 42  (expected 42)
  sample_use_table(14) = 42  (expected 42)
  sample_nonleaf(7)    = 505 (expected 505)
```

---

## Example 08 — Multi-Tier Differential Test Harness (`08_custom_difftest_harness.cpp`)

**Source:** [`examples/08_custom_difftest_harness.cpp`](https://github.com/valeria-org/taroo/blob/main/examples/08_custom_difftest_harness.cpp)

Demonstrates how to combine fixed encodings, random ISA sweeps (`x86-64` and `AArch64`), whole-function state-passing verification (`run_function_difftest`), and clean-IR vs state-passing differential checks (`run_clean_difftest`) inside your own custom C++ verifier:

```text
=== Tier 1a: x86-64 Instructions ===
103 candidates, 103 lifted, 196 runs compared: 196 passed, 0 failed, 0 known divergent
...
=== Tier 1b: AArch64 Instructions ===
52 candidates, 24 lifted, 32 runs compared: 32 passed, 0 failed, 0 known divergent
...
=== Tier 2: Whole Functions (3 exports) ===
3 candidates, 3 lifted, 6 runs compared: 6 passed, 0 failed, 0 known divergent

=== Tier 3: Clean Native IR vs State-Passing IR ===
4 candidates, 16 runs compared: 16 passed, 0 failed
```
