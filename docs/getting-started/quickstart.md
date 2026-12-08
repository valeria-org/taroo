# 5-Minute CLI Quickstart

All CLI functionality lives in one binary: `build/<preset>/tools/taroo`. Every command accepts `--help` (`taroo help <command>`) and supports both `--flag value` and `--flag=value`.

=== "Linux"

    ```bash
    export T=build/linux-release/tools/taroo
    export FX=build/linux-release/tests/fixtures
    ```

=== "Windows PowerShell"

    ```powershell
    $t = "build\release\tools\taroo.exe"
    $fx = "build\release\tests\fixtures"
    ```

---

## 1. Check versions & LLVM self-test

```bash
$T version
```

Prints linked LLVM, Architectura C ABI, and bitwright versions and runs an internal IR verification check.

---

## 2. Inspect one instruction's semantics and bit facts

Decode x86-64 `xor eax, eax` (`31 c0`) with Architectura's `RegisterBitAnalysis`:

```bash
$T disasm --bit-facts --drop-flags x86-64 31 c0
```

```text
0x1000  xor eax,eax   [XOR, len=2]
    v7:i64 = const i64 0x0
    write_reg.Default i64 rax{cid=0,off=0,bits=64} v7
    v9:i1 = const i1 0x1
    write_reg.Default i1 zf{cid=4,off=0,bits=1,flag} v9
    ...
  control: fallthrough -> 0x1002
bit-facts:
  write rax[+0,64b] zero=0xffffffffffffffff one=0x0 range=[0x0, 0x0]
  write zf[+0,1b] zero=0x0 one=0x1 range=[0x1, 0x1]
  ...
```

Notice that **no `read` lines appear**: Architectura knows `xor eax, eax` zeros `rax` without demanding any old value of `eax`!

---

## 3. Lift raw bytes to LLVM IR

```bash
$T lift x86-64 48 01 d8    # add rax, rbx
```

This emits a standalone `ptr @insn(ptr %state, ptr %mem)` LLVM IR function reading `rax`/`rbx` from `%state`, adding them, updating `rax` + status flags (`zf`, `sf`, `pf`, `cf`, `of`, `af`), and advancing `rip` by 3 bytes.

---

## 4. Deobfuscate MBA with bitwright

```bash
$T simplify --width 64 --deobfuscate "(x ^ y) + 2 * (x & y)"
```

Output:

```text
x + y
```

---

## 5. Inspect, discover, analyze, and recompile a binary

Try running the whole pipeline on `program-x64.dll` and `sample-x64.dll`:

```bash
$T info $FX/sample-x64.dll --all
$T discover $FX/program-x64.dll --list
$T analyze $FX/program-x64.dll --dot callgraph.dot
$T recompile $FX/sample-x64.dll -o clean.ll
$T recompile $FX/sample-x64.dll --c -o clean.c
```

`program-x64.dll` demonstrates switch jump-table discovery (`9 targets`), indirect callback-table tail calls (`4 targets`), `noreturn` propagation, string xrefs, and calling-convention recovery:

```text
program-x64.dll: 11 functions (11 lifted, 0 failed), 1 jump tables, 0 unresolved indirect jumps, 1 noreturn, 0 exception handlers
```

---

## 6. Differential-test against Architectura

```bash
$T difftest x86-64 --random 10000 --states 4
$T cleantest $FX/sample-x64.dll
$T analysis-difftest --seed 1 --cases 4
```

See [CLI Reference](../CLI.md) for all 23 commands, or move on to the [Pipeline Overview](../pipeline/overview.md) to see how every stage works under the hood.
