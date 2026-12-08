# Glossary, Pitfalls & Debug Env Vars

## Glossary

| Term | Meaning in taroo |
| --- | --- |
| **RTL (Register-Transfer Language)** | Architectura's small expression/effect IR representing what a single machine instruction reads, computes, and writes. |
| **CFG (Control-Flow Graph)** | Directed graph of basic blocks connected by jumps, conditional branches, and resolved switch jump tables. |
| **State-passing IR** | Lifted LLVM IR where every function has signature `ptr @fn(ptr %state, ptr %mem)` and updates explicit `%state` fields. |
| **Clean IR** | Native-signature LLVM IR produced by `lift_clean` (e.g., `i32 @add(i64, i64)`) with promoted stack locals and resolved calls. |
| **Stack promotion** | Rewriting private `entry_sp + offset` memory accesses into local LLVM `alloca`s so `mem2reg` can promote stack slots into SSA values. |
| **Jump table** | An indirect branch driven by a bounded switch table; resolved in `taroo::discover` to recover complete switch CFGs. |
| **MBA (Mixed Boolean-Arithmetic)** | Obfuscated identities mixing bitwise and arithmetic ops (e.g., `(x ^ y) + 2*(x & y) == x + y`), simplified by bitwright. |
| **ByteStore & Widening** | Copy-on-write byte-level symbolic memory used in `taroo::devirt`, widened across loop/join points to keep analysis finite. |
| **Differential test (difftest)** | Executing lifted or clean LLVM IR via ORC `LLJIT` on random inputs and asserting bit-for-bit equality with `archsem::Machine`. |

---

## Pitfalls worth knowing

- **Undefined flags** vary between CPUs; keep them as choices or dead values.
- **LLVM poison is not hardware behavior.** Shifts, divisions, `ctlz`/`cttz`, and `freeze` are guarded when lowering to or from total bit-vector backends (bitwright, Z3).
- **Partial register writes** zero-extend or merge by encoding; always go through `RegisterFile` and `StateLayout::write`.
- **Guest addresses are not host pointers.** `lift_clean` only lowers memory through stack, argument, or `@image` provenance (never arbitrary int-to-ptr).
- **PE import tables:** keep ILT lookup separate from IAT slot addresses, and never constant-fold reads from IAT slots.
- **ORC JIT on Win64:** clean IR may contain `@taroo.call_foreign` inline assembly; strip it when unused or call `llvm::InitializeNativeTargetAsmParser()`, and align the module's `DataLayout` and `TargetTriple` with `LLJIT` before adding it.

---

## Debug environment variables

| Variable | Where | Effect |
| --- | --- | --- |
| `TAROO_DEBUG_ABI` | `src/analysis/signature/` | Traces signature and calling-convention inference. |
| `TAROO_DEBUG_PROMOTE` | `src/analysis/stack_promotion.cpp` | Prints stack promotion decisions and rejection reasons. |
| `TAROO_DEBUG_FOLD` | `src/analysis/clean/memory_lowering.cpp` | Prints read-only `@image` load folding counts per round. |
| `TAROO_DEBUG_MBA` | `src/analysis/mba.cpp` | Prints MBA rewrite counts per function. |
| `TAROO_DUMP_JUMP_TABLES` | `src/discover/jump_tables.cpp` | Dumps jump-table analysis IR and translation errors. |
| `TAROO_TRACE_JUMPS` | `src/discover/jump_tables.cpp` | Traces jump-table slices and range bounds. |
