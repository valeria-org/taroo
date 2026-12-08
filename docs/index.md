# taroo Handbook

**taroo** is an experimental, beginner-friendly C++23 **binary lifting, recompilation, and VM devirtualization engine** for **x86-64** and **AArch64**, built on **Architectura**, **bitwright**, and **LLVM 21**.

!!! info "Built to be read and learned from"
    Real compilers keep their IR clean by hiding messy hardware details in black-box passes. **taroo** keeps every stage separate — binary loading, RTL lifting, CFG discovery, state-passing IR, stack & ABI recovery, deobfuscation, and differential testing — so you can inspect every step on the command line or step through small C++ libraries.

---

## What happens when you recompile a binary?

Take a tiny two-instruction Win64 function inside `sample-x64.dll`:

```asm
0x180001010:  lea eax, [rcx + rdx]
0x180001013:  ret
```

Watch how taroo transforms it step by step:

=== "1. State-Passing IR (`taroo lift-fn`)"

    Every guest register lives inside a `%state` struct and guest memory flows through `%mem`:

    ```llvm
    define ptr @sub_180001010(ptr noalias %state, ptr returned %mem) {
    entry:
      %rcx = getelementptr inbounds nuw i8, ptr %state, i64 8
      %0 = load i64, ptr %rcx, align 8
      %rdx = getelementptr inbounds nuw i8, ptr %state, i64 16
      %1 = load i64, ptr %rdx, align 8
      %rsp = getelementptr inbounds nuw i8, ptr %state, i64 32
      %2 = load i64, ptr %rsp, align 8
      %3 = add i64 %1, %0
      %4 = and i64 %3, 4294967295
      %5 = tail call i64 @__taroo_read_64(ptr %mem, i64 %2)
      %6 = add nuw i64 %2, 8
      store i64 %4, ptr %state, align 8         ; rax = (uint32_t)(rcx + rdx)
      store i64 %6, ptr %rsp, align 8           ; rsp += 8
      store i64 %5, ptr %rip, align 8           ; rip = *(uint64_t *)rsp
      ret ptr %mem
    }
    ```

=== "2. Clean Native IR (`taroo recompile`)"

    Stack analysis + signature recovery deduce two integer arguments and an `i32` return value:

    ```llvm
    define i32 @sample_add(i64 %0, i64 %1) local_unnamed_addr #0 {
    entry:
      %2 = add i64 %1, %0, !taroo.pc !0
      %3 = trunc i64 %2 to i32
      ret i32 %3
    }
    ```

=== "3. Portable C23 (`taroo recompile --c`)"

    Fail-closed scalar SSA lowers back to clean, standard C23:

    ```c
    uint32_t sample_add(uint64_t argument0, uint64_t argument1) {
      uint64_t v0;
      uint32_t v1;

    block0:
      v0 = argument1 + argument0;
      v1 = v0;
      return v1;
    }
    ```

=== "4. ORC JIT (`example_03_recompile_and_jit`)"

    Move the cleaned module into LLVM ORC `LLJIT` and run it natively on your CPU — even if the original binary came from another ISA (see [Cross-Arch Recompilation](examples/applications.md)):

    ```text
    Recompiled 4 native functions (0 kept state-passing, 0 failed).
    JIT sample_add(19, 23) = 42
    ```

---

## The whole pipeline on one map

```mermaid
flowchart TD
    Bin["PE / ELF / Mach-O / bytes"] --> Image["1. image<br/>BinaryImage"]
    Image --> Sem["2. sem + arch<br/>RTL & BitEffects"]
    Sem --> Discover["3. discover<br/>CFGs & Jump Tables"]
    Discover --> Lift["4. lift<br/>State-Passing IR"]
    Lift --> Analysis["5. analysis<br/>Signatures, Clean IR, C23"]
    Sem -. "optional" .-> Devirt["6. devirt<br/>ByteStore & Guest CFG"]
    Lift -. "ORC JIT" .-> Testing["7. testing<br/>vs archsem::Machine"]
    Analysis -. "ORC JIT" .-> Testing
```

---

## Choose your starting point

<div class="grid cards" markdown>

-   :material-hammer-wrench:{ .lg .middle } **Build & Run in 5 Minutes**

    ---

    Install LLVM 21, Clang 21, and Rust, compile `taroo`, and run your first disassembly, MBA simplification, and recompilation commands.

    [:octicons-arrow-right-24: Getting Started](getting-started/installation.md)

-   :material-map-marker-path:{ .lg .middle } **Walk Every Stage**

    ---

    Follow the seven pipeline stages from raw file bytes to `lift_clean`, `emit_c`, `taroo::devirt`, and differential testing against `archsem::Machine`.

    [:octicons-arrow-right-24: Pipeline Overview](pipeline/overview.md)

-   :material-code-braces:{ .lg .middle } **Learn from 8 Runnable Apps**

    ---

    Start with single instructions (`01`) and build up to MBA deobfuscation (`05`), binary auditing (`06`), cross-ISA JIT (`07`), and differential testing (`08`).

    [:octicons-arrow-right-24: Examples & Applications](examples/overview.md)

-   :material-console:{ .lg .middle } **Unified CLI Reference**

    ---

    Copy everyday `taroo` recipes or inspect every flag across all 23 subcommands.

    [:octicons-arrow-right-24: CLI Reference](CLI.md)

</div>
