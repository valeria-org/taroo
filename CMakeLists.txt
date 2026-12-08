# taroo: binary lifter, deobfuscator and devirtualizer built on Architectura's
# archsem-capi (instruction semantics) and bitwright (bit-vector reasoning).
# cmake/ holds the dependency and option modules, src/ the libraries, tools/
# the command-line drivers and pipeline scripts, tests/ the test suite.
cmake_minimum_required(VERSION 3.28)

# On MSVC, taroo expects a static /MT, no-RTTI LLVM 21 build. Everything linked
# into taroo (including the Rust archsem and bitwright staticlibs) must
# therefore use the static release CRT.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded" CACHE STRING "MSVC runtime library")

project(taroo VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# taroo uses standard headers rather than C++20 modules; skipping module
# dependency scanning avoids a redundant clang-scan-deps pass over every TU.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(TAROO_BUILD_TESTS "Build taroo tests" ON)
option(TAROO_BUILD_EXAMPLES "Build runnable beginner examples" ON)
option(TAROO_BUILD_DEVIRT "Build VM devirtualization library and tools" ON)
option(TAROO_BUILD_FUZZERS "Build libFuzzer harnesses for image loaders (Clang only)" OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(TarooOptions)
include(TarooLLVM)
include(TarooCargo)
include(TarooArchsem)
include(TarooBitwright)
include(TarooZ3)

add_subdirectory(src)
add_subdirectory(tools)

if(TAROO_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

if(TAROO_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(TAROO_BUILD_FUZZERS)
    add_subdirectory(tests/image/fuzz)
endif()
