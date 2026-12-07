# Command-line drivers built on the taroo libraries in src/:
#   taroo            general CLI (lift, clean, discover, live replay, ...)
#   taroo-vmcfg      guest-CFG recovery and per-block semantic export
#   taroo-vm-memory  re-replay of a saved export with ordered memory traces
#   taroo-irclean    MBA/predicate cleanup of recovered LLVM IR
#   taroo-ir-to-c    fail-closed C23 emission from clean scalar IR
#   taroo-vmpcheck   manual corpus smoke test against source oracles
# The Python pipeline scripts in this directory need no build step.
add_executable(taroo-cli taroo-cli/main.cpp)
# System SHA-256 (BCrypt on Windows, OpenSSL elsewhere when found) for
# frontier_hash.hpp; LLVM 21's SHA256 is wrong for inputs of 512 MiB or more.
add_library(taroo-cli-hash INTERFACE)
if(WIN32)
    target_link_libraries(taroo-cli-hash INTERFACE bcrypt)
else()
    find_package(OpenSSL QUIET COMPONENTS Crypto)
    if(TARGET OpenSSL::Crypto)
        target_link_libraries(taroo-cli-hash INTERFACE OpenSSL::Crypto)
        target_compile_definitions(taroo-cli-hash INTERFACE TAROO_CLI_HASH_OPENSSL=1)
    endif()
endif()
set_target_properties(taroo-cli PROPERTIES OUTPUT_NAME taroo)
target_link_libraries(taroo-cli PRIVATE taroo::sem taroo::lift taroo::expr taroo::testing taroo::discover taroo::analysis taroo::devirt taroo-cli-hash)

# Manual integration validation; the protected corpus is not a CTest fixture.
add_executable(taroo-vmpcheck vmpcheck.cpp)
target_link_libraries(taroo-vmpcheck PRIVATE taroo::devirt)

add_executable(taroo-vmcfg vmcfg.cpp)
target_link_libraries(taroo-vmcfg PRIVATE taroo::devirt)
# The C++ CRT and both Rust staticlibs allocate through the process heap. The
# segment heap cut MbaDeep recovery CPU by about 8% against the NT heap, with
# byte-identical exports.
if(MSVC)
    target_sources(taroo-vmcfg PRIVATE segment-heap.manifest)
endif()

add_executable(taroo-vm-memory vm_memory.cpp)
# Fingerprints use taroo-cli's system SHA-256 provider (see frontier_hash.hpp).
target_link_libraries(taroo-vm-memory PRIVATE taroo::devirt taroo-cli-hash)

add_executable(taroo-irclean irclean.cpp)
target_link_libraries(taroo-irclean PRIVATE taroo::analysis taroo::lift)
# Match the standalone LLVM tools' stack reserve. LLVM optimization of long
# recovered expression chains can exceed the MSVC default one-megabyte stack.
if(MSVC)
    target_link_options(taroo-irclean PRIVATE /STACK:10000000)
endif()

add_executable(taroo-ir-to-c ir_to_c.cpp)
target_link_libraries(taroo-ir-to-c PRIVATE taroo::core taroo::llvm)

# /DEBUG changes the COFF linker default to keeping unreferenced COMDATs.
# Retain symbols for optimized debugging without shipping unused LLVM/Rust
# code in every tool. Keep function identity (no identical-code folding).
if(MSVC)
    foreach(_tool taroo-cli taroo-vmpcheck taroo-vmcfg taroo-vm-memory taroo-irclean taroo-ir-to-c)
        target_link_options(${_tool} PRIVATE
            "$<$<CONFIG:RelWithDebInfo>:/OPT:REF;/OPT:NOICF;/INCREMENTAL:NO>")
    endforeach()
endif()
