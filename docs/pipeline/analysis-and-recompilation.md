# Stage 5: Analysis, Clean IR, and C23

**Input:** `discover::Program` (or a file path directly via [`taroo::Pipeline`](https://github.com/valeria-org/taroo/blob/main/include/taroo/pipeline.hpp)).  
**Output:** `ProgramFacts`, native-signature LLVM IR (`CleanProgram`), and optional portable C23 (`emit_c`).

This stage turns `ptr @sub_...(ptr %state, ptr %mem)` into readable, native LLVM functions like `i32 @sample_add(i64, i64)`:

```mermaid
flowchart TD
    StateIR["State-passing LLVM IR"] --> SP["1. StackPointerAnalysis<br/>SP-relative offsets"]
    SP --> Prom["2. promote_stack<br/>private frames -> alloca"]
    Prom --> Sig["3. recover_signatures<br/>local_scan -> interprocedural -> abi_fit"]
    Sig --> Clean["4. lift_clean<br/>native entries, @image, memory lowering"]
    Clean --> MBA["5. simplify_mba + simplify_predicates<br/>bitwright verified rewrites"]
    MBA --> Out["Native LLVM IR or emit_c (C23)"]
```

---

## Step by step

### 1. Stack-pointer lattice & stack promotion
- [`StackPointerAnalysis`](https://github.com/valeria-org/taroo/blob/main/include/taroo/analysis/stack_pointer.hpp) tracks every pointer/integer value relative to the function's entry stack pointer (`entry_sp + offset`, handling signed wraparound and `State`-writing callees).
- [`promote_stack`](https://github.com/valeria-org/taroo/blob/main/include/taroo/analysis/stack_promotion.hpp) moves memory accesses inside a function's private, non-escaping frame into normal LLVM `alloca`s so `mem2reg` promotes local variables to SSA registers. Rejections (e.g., frame escapes or callees with unknown stack reach) are tracked cleanly in `StackPromotionStats`.

### 2. Three-phase signature & ABI recovery (`src/analysis/signature/`)
Split into three modular source files:
1. **`local_scan.cpp` + `scanner_uses.cpp`** — Inspects which ABI registers and stack slots each function reads before writing (candidate inputs) and defines before return (candidate outputs, distinguishing int vs float registers, vector vs scalar spills, and saved callee-saved pairs).
2. **`interprocedural.cpp`** — Iterates across the call graph until fixed point: propagating argument widths/kinds from callers, return usage back into callees, and tail-call constraints.
3. **`abi_fit.cpp`** — Fits the recovered parameters/returns to `arch::Abi` (Win64, SysV64, AAPCS64), formats readable prototypes (`i32 sample_add(i64 rcx, i64 rdx)`), and verifies ABI conformance.

### 3. Clean IR lowering (`src/analysis/clean/`)
Split into three focused modules:
- **`native_entries.cpp`** — Creates native `@<name>(params)` wrappers (keeping state-passing wrappers only for non-conforming functions), converts direct/tail calls into native calls, and builds `@taroo.icall` switch tables for indirect calls.
- **`image_global.cpp`** — Packs mapped binary segments into one `@image` global with relocated pointers fixed up.
- **`memory_lowering.cpp`** — Lowers guest memory accesses to loads/stores off the local stack `alloca`, `@image` (when provenance is verified), pointer parameters, or fallback `@taroo.guest`.

### 4. MBA deobfuscation & C23 (`mba.cpp`, `emit_c.cpp`)
- [`simplify_mba`](https://github.com/valeria-org/taroo/blob/main/include/taroo/analysis/mba.hpp) and `simplify_predicates` hand LLVM integer expressions to **bitwright**, folding OLLVM-style MBA expressions (`(a ^ b) + 2*(a & b)` → `a + b`) and opaque predicates (`7*y*y + 1 != 0`) using total bit-vector semantics that never introduce LLVM poison/UB.
- [`emit_c`](https://github.com/valeria-org/taroo/blob/main/include/taroo/analysis/emit_c.hpp) translates the clean module into **C23** (Clang dialect) that compiles on its own: the `@image` global as a byte array (relocated words as address-sized fields), memory through `LOAD`/`STORE`, integers as `unsigned _BitInt(N)` (`u8`, `u16`, `u24`, ...) or `u32`/`u64` so arithmetic wraps at the IR width, floating point, vectors, aggregates, atomics, direct and indirect calls, and the recovered control flow as `if`/`else`, `for (;;)` loops with `break` and `continue`, and `switch` (labels and `goto` remain only where the control flow is irreducible or one branch jumps to a shared tail). Single-use values fold into the expression that uses them. It refuses, rather than guesses, what has no faithful C form (inline asm calls, exception handling, `indirectbr`, ...). `taroo cleantest --c` runs the C, compiled by clang, against the state-passing lift.

---

## Using `taroo::Pipeline` in 10 lines of C++

Beginners do not need to wire `LLVMContext`, `ProgramLiftOptions`, or stage lifetimes manually — [`taroo::Pipeline`](https://github.com/valeria-org/taroo/blob/main/include/taroo/pipeline.hpp) owns every stage automatically:

```cpp
#include "taroo/pipeline.hpp"
#include <print>

int main() {
    auto pipe = taroo::recompile_file("sample-x64.dll");
    if (!pipe) {
        std::println(stderr, "error: {}", pipe.error().message);
        return 1;
    }
    if (auto c23 = pipe->emit_c()) std::print("{}", *c23);
}
```
