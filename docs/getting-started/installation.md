# Installation & Building

taroo is written in C++23 and links two Rust libraries built automatically via Cargo during CMake configuration:

| Dependency | Version | Purpose |
| --- | --- | --- |
| **CMake & Ninja** | CMake 3.28+ | Configure and drive the parallel Ninja build. |
| **Clang & LLD** | 21.x | Host compiler (`clang-cl` + `lld-link` on Windows; `clang-21` + `lld` on Linux) and cross-compiler for test fixtures. |
| **LLVM** | 21.x | Development package (`LLVM_DIR`). Tests also use `llvm-lipo`, `llvm-objcopy`, and off Windows `llvm-dlltool`. |
| **Rust & Cargo** | 1.100+ | Builds [Architectura](https://github.com/valeria-org/architectura) (`archsem-capi` v0.6.0, C ABI `4.12`) and [bitwright](https://github.com/valeria-org/bitwright) (`bitwright-ffi` v0.32.45, C ABI `2`). |
| **Git** | any | Fetches `architectura`, `bitwright`, and `googletest` via `FetchContent` (override with `-DARCHSEM_DIR` / `-DBITWRIGHT_DIR`). |
| **Z3** *(optional)* | recent | Enables solver-checked constant proofs (`-DTAROO_WITH_Z3=ON`). |
| **MinGW GCC** *(optional)* | recent | Builds one optional static-symbol PE fixture (`x86_64-w64-mingw32-gcc`); skipped if absent. |

---

## Configure, build, and test

=== "Linux (`clang-21` + LLD)"

    ```bash
    sudo apt install cmake ninja-build git clang-21 lld-21 llvm-21-dev
    # Ensure rustc/cargo >= 1.100 (or pass -DTAROO_RUST_TOOLCHAIN=1.100.0)

    cmake --preset linux-release
    cmake --build --preset linux-release
    ctest --preset linux-release --output-on-failure
    ```

    !!! tip "Unversioned Clang"
        If your distribution installs Clang as `clang` / `clang++` instead of `clang-21` / `clang++-21`, pass `-DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++`.

=== "Windows (`clang-cl` + static `/MT`)"

    Open a **Visual Studio Developer PowerShell** with `clang-cl`, `lld-link`, `ninja`, `cargo`, and `git` on `PATH` (pass `-DLLVM_DIR=<llvm>\lib\cmake\llvm` if LLVM 21 is not auto-discovered):

    ```powershell
    cmake --preset release
    cmake --build --preset release
    ctest --preset release --output-on-failure
    ```

    !!! note "Why `RelWithDebInfo` & `/MT`?"
        Prebuilt Windows LLVM 21 ships with static CRT (`/MT`), `_ITERATOR_DEBUG_LEVEL=0`, and no RTTI (`/GR-`). Both `release` and `debug` presets match those flags across C++ and Cargo (`+crt-static`).

---

## CMake build options

| Option | Default | Effect |
| --- | --- | --- |
| `TAROO_BUILD_TESTS` | `ON` | Build `taroo-tests`, cross-compiled fixtures, and CTest checks. |
| `TAROO_BUILD_EXAMPLES` | `ON` | Build all 8 beginner examples & showcase apps in `examples/`. |
| `TAROO_BUILD_DEVIRT` | `ON` | Build `taroo_devirt`, devirt tests, and `vm*` commands. Set `OFF` for a leaner core lifter/recompiler build. |
| `TAROO_BUILD_FUZZERS` | `OFF` | Build Clang + ASan libFuzzer harnesses (`fuzz_elf`, `fuzz_coff`, `fuzz_macho`) for loader fuzzing. |
| `ARCHSEM_SYMEX` | `OFF` | Include Architectura's native symbolic reports and its internal Bitwright 0.34 dependency. |
| `TAROO_WITH_BITWRIGHT` | `ON` | Link the separate bitwright FFI for LLVM validation, MBA simplification and symbolic evaluation. |
| `TAROO_WITH_Z3` | `OFF` | Link Z3 for solver-checked constant proofs (`taroo vmeval --prove-constants`). |
| `TAROO_RUST_TOOLCHAIN` | empty | Override rustup toolchain for Cargo builds (e.g. `1.100.0`). |
| `TAROO_CARGO_PROFILE` | `release` | Cargo profile (`release` or `dev`). |
| `ARCHSEM_DIR` / `BITWRIGHT_DIR` | empty | Point to local checkouts instead of `FetchContent`. |
| `LLVM_DIR` | auto | Path to LLVM 21's `lib/cmake/llvm`. |

Taroo invokes Cargo directly for `archsem-capi`. It passes `--no-default-features`
and adds `--features symex` only when `ARCHSEM_SYMEX=ON`. The decoder, lifter,
simplifier and reference machine are available in either mode.

To omit both Bitwright dependencies, configure with `-DARCHSEM_SYMEX=OFF` and
`-DTAROO_WITH_BITWRIGHT=OFF`. The LLVM validation and expression simplification
APIs then return `ErrorCode::Unsupported`. Concrete evaluation remains
available when `TAROO_BUILD_DEVIRT=ON`. Symbolic memory traces and the
guest control-flow recovery example require `TAROO_WITH_BITWRIGHT=ON`.
