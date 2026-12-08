# Foundations (Examples 01–04)

Each foundation example isolates one core layer of taroo so you can read its 40–85 lines in one sitting.

---

## Example 01 — Lift one instruction (`01_lift_instruction.cpp`)

**Source:** [`examples/01_lift_instruction.cpp`](https://github.com/valeria-org/taroo/blob/main/examples/01_lift_instruction.cpp)

Lifts three built-in instructions — x86-64 `add rax, rbx`, x86-64 `xor eax, eax`, and AArch64 `add x0, x0, x1` — showing three layers side by side:

1. Architectura's RTL fragment (`taroo::sem::dump`).
2. Architectura's `RegisterBitAnalysis` (`taroo::sem::bit_effects` with `BitDemand::drop_flags()`).
3. The translated LLVM IR function (`taroo::lift::build_instruction_function`).

**Try modifying next:** add an instruction encoding of your choice (e.g., `48 83 ec 28` for `sub rsp, 0x28`) and compare `BitDemand::all()` vs `BitDemand::drop_flags()`.

---

## Example 02 — Inspect & discover (`02_inspect_and_discover.cpp`)

**Source:** [`examples/02_inspect_and_discover.cpp`](https://github.com/valeria-org/taroo/blob/main/examples/02_inspect_and_discover.cpp)

Uses `taroo::Pipeline::load_file`, `pipe->discover()`, and `pipe->analyze()` to summarize segments, exports, string counts, stack frame sizes, and recovered C signatures:

```text
sample-x64.dll: pe x86-64 (base=0x180000000, 6 segments, 3 exports)
Discovered 4 functions, 10 strings:
  0x180001000  sub_180001000             insns=2     frame=0     i32 sub_180001000(i64 rcx)
  0x180001010  sample_add                insns=2     frame=0     i32 sample_add(i64 rcx, i64 rdx)
  0x180001020  sample_use_table          insns=1     frame=0     i32 sample_use_table(i64 rcx)
  0x180001030  sample_nonleaf            insns=15    frame=64    i32 sample_nonleaf(i32 rcx)
```

---

## Example 03 — Recompile & JIT (`03_recompile_and_jit.cpp`)

**Source:** [`examples/03_recompile_and_jit.cpp`](https://github.com/valeria-org/taroo/blob/main/examples/03_recompile_and_jit.cpp)

Runs `taroo::recompile_file` in one call, calls `pipe->take_clean()` to transfer ownership of both `LLVMContext` and `CleanProgram`, retargets `DataLayout` and `TargetTriple` to LLVM ORC `LLJIT`, and executes the recompiled function directly in process:

```text
Recompiled 4 native functions (0 kept state-passing, 0 failed).
JIT sample_add(19, 23) = 42
```

---

## Example 04 — Recover a VM guest CFG (`04_devirt_region.cpp`)

**Source:** [`examples/04_devirt_region.cpp`](https://github.com/valeria-org/taroo/blob/main/examples/04_devirt_region.cpp)

Constructs a `NativeHandlerCache`, seeds concrete entry stack `rsp=0x7ffe0008`, calls `taroo::devirt::recover_guest_cfg`, and prints Graphviz DOT and compact JSON (`TAROO_BUILD_DEVIRT=ON`):

```text
Recovered guest CFG for 'vmflow_branch' (0x18000102b): 1 instructions, 1 blocks, complete=yes

=== DOT ===
digraph guest_cfg {
  node [shape=box];
  b0 [label="block 0\nnative 0x18000102b\n1 instructions\nreturn"];
}
```
