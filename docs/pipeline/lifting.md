# Stage 4: Lifting to State-Passing LLVM IR

**Input:** `sem::Fragment`s and discovered CFGs.  
**Output:** LLVM 21 IR functions with signature `ptr @fn(ptr noalias %state, ptr %mem)`.

---

## The `%state` struct (`StateLayout`)

Before emitting a single instruction, [`StateLayout`](https://github.com/valeria-org/taroo/blob/main/include/taroo/lift/state.hpp) builds `%taroo.state.<arch>` from `arch::RegisterFile`:

- Every architectural register (general purpose, vector/SIMD, status flags, PC, and system registers) gets a fixed field offset.
- Run `taroo state x86-64` or `taroo state aarch64` to print the exact field index, byte offset, width, bank, and Architectura CID.
- **`StateLayout::write`** applies architectural sub-register rules cleanly (e.g., on x86-64 writing `eax` zero-extends into 64-bit `rax`, whereas writing `al` or `ah` inserts into the existing `rax` bits; same for AArch64 `w0` zero-extending into `x0`).

---

## Translating RTL & runtime intrinsics (`FragmentTranslator`)

[`src/lift/translator.cpp`](https://github.com/valeria-org/taroo/blob/main/src/lift/translator.cpp) and [`src/lift/translator_ops.cpp`](https://github.com/valeria-org/taroo/blob/main/src/lift/translator_ops.cpp) walk each Architectura RTL node:

- `read_reg` / `write_reg` emit `getelementptr` + `load`/`store` on `%state`.
- Integer, shift, bitwise, multiply/divide, FP, and vector RTL ops map to total, poison-safe LLVM IR (or intrinsics such as `@llvm.ctpop`).
- Guest memory reads and writes emit calls to [`taroo::lift::runtime`](https://github.com/valeria-org/taroo/blob/main/include/taroo/lift/runtime.hpp) helpers such as `@__taroo_read_64(ptr %mem, i64 %addr)` and `@__taroo_write_64(ptr %mem, i64 %addr, i64 %val)`.
- Undefined flag choices become `freeze i1 undef` (or canonical constants when determinism is enabled).

---

## Why LLVM `-O2` cleans up `%state` automatically

Runtime memory helpers carry `memory(inaccessiblemem: readwrite)`. Since `%state` is tagged `noalias`, LLVM's scalar promotion passes (`SROA`, `DSE`, `InstCombine`) prove that guest memory reads/writes never alias registers in `%state`.

Look at the difference on `sample_add` (`lea eax, [rcx+rdx]; ret`):

=== "Unoptimized state-passing (`taroo lift-fn sample-x64.dll sample_add`)"

    Emits full `%state` loads/stores plus all `lea`/`ret` bookkeeping instructions verbatim at `!taroo.pc` source locations.

=== "Optimized + ABI dead flags (`taroo lift-fn sample-x64.dll sample_add --opt --abi`)"

    ```llvm
    define ptr @sub_180001010(ptr noalias captures(none) initializes((0, 8), (136, 144)) %state, ptr returned %mem) local_unnamed_addr #0 {
    entry:
      %rcx = getelementptr inbounds nuw i8, ptr %state, i64 8
      %0 = load i64, ptr %rcx, align 8
      %rdx = getelementptr inbounds nuw i8, ptr %state, i64 16
      %1 = load i64, ptr %rdx, align 8
      %rsp = getelementptr inbounds nuw i8, ptr %state, i64 32
      %2 = load i64, ptr %rsp, align 8, !range !0
      %rip = getelementptr inbounds nuw i8, ptr %state, i64 136
      %3 = add i64 %1, %0, !taroo.pc !1
      %4 = and i64 %3, 4294967295
      %5 = tail call i64 @__taroo_read_64(ptr %mem, i64 %2), !noalias !2, !taroo.pc !5
      %6 = add nuw i64 %2, 8, !taroo.pc !5
      store i64 %4, ptr %state, align 8
      store i64 %6, ptr %rsp, align 8
      store i64 %5, ptr %rip, align 8
      ret ptr %mem, !taroo.exit !6
    }
    ```

Notice what remains: **just two register reads (`rcx`, `rdx`), one 32-bit masked add, popping the return address off `rsp`, and storing `rax`/`rsp`/`rip`.** Everything redundant is already gone.
