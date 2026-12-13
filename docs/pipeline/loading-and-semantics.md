# Stage 1 & 2: Loading Images & Semantics

## Stage 1 — Loading the image (`taroo::image`)

**Input:** a file path or raw byte buffer.  
**Output:** an immutable, LLVM-free [`BinaryImage`](https://github.com/valeria-org/taroo/blob/main/include/taroo/image/image.hpp).

Real binaries come in different container formats (PE32+ `.dll`/`.exe`, ELF64 `.so`, Mach-O `.dylib`, or fat/universal Mach-O slices). Stage 1 normalizes all of them into one read-only virtual address space with segments, symbols, imports, exports, relocations, unwind handlers, and initial discovery seeds.

### What each loader guarantees

Every loader was hardened with **10-minute Clang + ASan libFuzzer campaigns** ([`tests/image/fuzz/`](https://github.com/valeria-org/taroo/tree/main/tests/image/fuzz)) totaling over 1.44 million executions with zero crashes, hangs, or out-of-bounds reads:

| Format | Files | Design highlights |
| --- | --- | --- |
| **PE32+** | [`src/image/coff.cpp`](https://github.com/valeria-org/taroo/blob/main/src/image/coff.cpp) | **100% self-contained** (never instantiates `llvm::object::COFFObjectFile`). Bounds-checks headers, sections, exports, imports (reading ILT names separately from IAT slots), delay-imports, base relocations, `.pdata`/`.xdata`, TLS, GuardCF, and optional MinGW symbol tables. |
| **ELF64** | [`src/image/elf.cpp`](https://github.com/valeria-org/taroo/blob/main/src/image/elf.cpp) | Parses `PT_DYNAMIC`/`SHT_DYNAMIC`, `SHT_DYNSYM`, `SHT_RELR`, and `SHT_REL`/`SHT_RELA` from file-bounded spans; falls back cleanly on stripped binaries without section headers; clamps tables to file-backed tails; validates invariants before decoding PLT stubs. |
| **Mach-O 64-bit** | [`src/image/macho.cpp`](https://github.com/valeria-org/taroo/blob/main/src/image/macho.cpp) | Handles thin and universal slices; bounds load commands and symbol/indirect tables; walks exports tries and `LC_FUNCTION_STARTS` with cycle-safe ULEB128 decoders. |
| **Unwind `.eh_frame`** | [`src/image/loader.cpp`](https://github.com/valeria-org/taroo/blob/main/src/image/loader.cpp) | Self-contained bounds-checked CIE/FDE parser replacing `llvm::DWARFContext::getEHFrame()`. |

---

## Stage 2 — Instruction semantics & ABI (`taroo::sem`, `taroo::arch`)

**Input:** machine instruction bytes + guest PC.  
**Output:** typed RTL `Fragment`s, `BitEffects`, and canonical register/ABI metadata.

### Decoding & bit facts (`taroo::sem`)

[`sem::Lifter`](https://github.com/valeria-org/taroo/blob/main/include/taroo/sem/lifter.hpp) wraps Architectura (`archsem-capi` v0.6.0, C ABI 4.12) and converts any `archsem::Error` into `taroo::Result<T>`.

- **RTL fragments (`sem::Fragment`):** explicit graph of `read_reg`, arithmetic/bitwise ops, `write_reg`, memory accesses, choices for undefined flags, and `Control` terminators (`Fallthrough`, `Branch`, `Call`, `Return`, `IndirectJump`, `Trap`, `Stop`).
- **Register bit analysis (`sem::bit_effects`):** queries Architectura's `RegisterBitAnalysis` for demanded input bits and known zero/one output bits. Passing `BitDemand::drop_flags()` tells Architectura that status flags are dead after the instruction:

```bash
taroo disasm --bit-facts --drop-flags x86-64 31 c0   # xor eax, eax
```

```text
0x1000  xor eax,eax   [XOR, len=2]
    v7:i64 = const i64 0x0
    write_reg.Default i64 rax{cid=0,off=0,bits=64} v7
    ...
bit-facts:
  write rax[+0,64b] zero=0xffffffffffffffff one=0x0 range=[0x0, 0x0]
  write zf[+0,1b] zero=0x0 one=0x1 range=[0x1, 0x1]
  write af[+0,1b] zero=0x0 one=0x0 choice
```

!!! note "Wide register facts"
    Known-bit masks and ranges cover up to 2,048 bits. Use each result's `limb_count` when reading the C API arrays. The separate `ExactBitVec` type still has a 512-bit limit.

taroo's generic AArch64 profile leaves GCS, Apple extensions and range prefetch disabled. Ordinary calls, returns, flag updates and scalar FP operations need no guarded-stack or Apple guest state. Scalar SIMD writes that replace Q clear the inactive upper bits, while explicit lane inserts preserve the other lanes.

For a custom Apple reference guest, `archsem::Machine::bind_apple_amx` accepts generations 1 through 5. taroo does not infer a CPU generation from the image format.

On x86-64, standalone execution uses [`arch::user_mode_environment`](https://github.com/valeria-org/taroo/blob/main/src/arch/abi.cpp) to initialize CR0, CR4 and XCR0. Apply the same settings to a standalone reference machine before running SSE or AVX instructions, including string comparisons such as `PCMPISTRI` and `VPCMPISTRI`.

### Canonical registers & ABI tables (`taroo::arch`)

- [`arch::RegisterFile`](https://github.com/valeria-org/taroo/blob/main/include/taroo/arch/register_file.hpp): maps every Architectura register key (`cid`, offset, width, bank, role) to a fixed slot in the LLVM `%state` struct.
- [`arch::Abi`](https://github.com/valeria-org/taroo/blob/main/include/taroo/arch/abi.hpp): single source of truth for **Win64**, **SysV64**, and **AAPCS64** integer/FP parameter registers, return registers, volatile flags, callee-saved sets, home/shadow space sizes, and stack return alignment.
