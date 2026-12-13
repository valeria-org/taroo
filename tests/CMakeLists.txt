# taroo's test suite:
#  - cross-compiled C/asm fixtures (ELF, PE, Mach-O; x86-64 and arm64) built
#    with clang and lld into ${_fixture_dir};
#  - one GoogleTest binary, taroo-tests, over the libraries in src/;
#  - CLI smoke tests.
include(FetchContent)

set(gtest_force_shared_crt OFF CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
FetchContent_Declare(googletest
    URL https://github.com/google/googletest/releases/download/v1.17.0/googletest-1.17.0.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP ON)
FetchContent_MakeAvailable(googletest)
# googletest builds with -Werror; clang 21 adds -Wcharacter-conversion hits.
if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    target_compile_options(gtest PRIVATE -Wno-error)
    target_compile_options(gtest_main PRIVATE -Wno-error)
endif()

# Loader fixtures: tests/fixtures/sample.c cross-compiled with the LLVM
# toolchain for every supported format x arch.
find_program(TAROO_CLANG clang HINTS "${LLVM_TOOLS_BINARY_DIR}" REQUIRED)
find_program(TAROO_LIPO llvm-lipo HINTS "${LLVM_TOOLS_BINARY_DIR}" REQUIRED)
# Fixtures link with lld's ELF, COFF and Mach-O drivers. The clang found above
# need not sit next to lld (e.g. a distro /usr/bin/clang with lld only under
# LLVM's tool directory), so locate the drivers here and point clang at them
# with -B rather than relying on its own search.
cmake_path(GET TAROO_CLANG PARENT_PATH _clang_dir)
find_program(TAROO_LD_LLD ld.lld HINTS "${LLVM_TOOLS_BINARY_DIR}" "${_clang_dir}" REQUIRED)
find_program(TAROO_LLD_LINK lld-link HINTS "${LLVM_TOOLS_BINARY_DIR}" "${_clang_dir}" REQUIRED)
find_program(TAROO_LD64_LLD ld64.lld HINTS "${LLVM_TOOLS_BINARY_DIR}" "${_clang_dir}" REQUIRED)
set(_lld_dirs)
foreach(lld IN ITEMS "${TAROO_LD_LLD}" "${TAROO_LLD_LINK}" "${TAROO_LD64_LLD}")
    cmake_path(GET lld PARENT_PATH dir)
    list(APPEND _lld_dirs "${dir}")
endforeach()
list(REMOVE_DUPLICATES _lld_dirs)
list(TRANSFORM _lld_dirs PREPEND "-B" OUTPUT_VARIABLE _fixture_link)
list(PREPEND _fixture_link -fuse-ld=lld)
set(_fixture_dir "${CMAKE_CURRENT_BINARY_DIR}/fixtures")
file(MAKE_DIRECTORY "${_fixture_dir}")
set(_fixtures)
# Cross-compile tests/fixtures/<source> at -O<opt> for <triple> into
# ${_fixture_dir}/<output> and append it to _fixtures. Remaining arguments
# are extra clang flags (link mode, exports, libraries); files in
# _fixture_deps, when set, are extra dependencies (import libraries).
function(taroo_fixture_from output triple opt source)
    set(out "${_fixture_dir}/${output}")
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/${source}")
    add_custom_command(OUTPUT "${out}"
        COMMAND "${TAROO_CLANG}" --target=${triple} -O${opt} -nostdlib ${_fixture_link} ${ARGN}
                -o "${out}" "${src}"
        DEPENDS "${src}" ${_fixture_deps}
        COMMENT "Building fixture ${output}"
        VERBATIM)
    set(_fixtures ${_fixtures} "${out}" PARENT_SCOPE)
endfunction()
# Shorthands. Macros, so taroo_fixture_from's PARENT_SCOPE update of
# _fixtures reaches this directory scope.
macro(taroo_fixture output triple)                 # sample.c at -O1
    taroo_fixture_from(${output} ${triple} 1 sample.c ${ARGN})
endmacro()
macro(taroo_program_fixture output triple)         # program.c at -O2
    taroo_fixture_from(${output} ${triple} 2 program.c ${ARGN})
endmacro()
macro(taroo_eh_fixture output triple source)       # any source at -O2
    taroo_fixture_from(${output} ${triple} 2 ${source} ${ARGN})
endmacro()
taroo_fixture(sample-x64.so x86_64-linux-gnu -fPIC -shared)
# IBT: lld splits the PLT into .plt and .plt.sec (endbr64; bnd jmp [GOT]).
taroo_fixture(sample-x64-ibt.so x86_64-linux-gnu -fPIC -shared -fcf-protection=full)
taroo_fixture(sample-a64.so aarch64-linux-gnu -fPIC -shared)
taroo_fixture(sample-x64.dll x86_64-pc-windows-msvc -shared -Wl,-noentry)
taroo_fixture(sample-a64.dll aarch64-pc-windows-msvc -shared -Wl,-noentry)
taroo_fixture(sample-x64.dylib x86_64-apple-macos11 -shared -Wl,-undefined,dynamic_lookup)
taroo_fixture(sample-a64.dylib arm64-apple-macos11 -shared -Wl,-undefined,dynamic_lookup)
# program.c: switch tables, function pointers, noreturn, recursion (-O2).
taroo_program_fixture(program-x64.so x86_64-linux-gnu -fPIC -shared)
taroo_program_fixture(program-a64.so aarch64-linux-gnu -fPIC -shared)
taroo_program_fixture(program-x64.dll x86_64-pc-windows-msvc -shared -Wl,-noentry)
taroo_program_fixture(program-a64.dll aarch64-pc-windows-msvc -shared -Wl,-noentry)
# callbacks.c: function pointers in registers (dispatcher).
foreach(fixture IN ITEMS "callbacks-x64.so;x86_64-linux-gnu;-fPIC;-shared"
                         "callbacks-x64.dll;x86_64-pc-windows-msvc;-shared;-Wl,-noentry")
    list(POP_FRONT fixture output triple)
    taroo_fixture_from(${output} ${triple} 2 callbacks.c ${fixture})
endforeach()
# PE fixtures that import from system DLLs (imports.c, seh.c, cxx_eh.cpp,
# args.c) link the Windows SDK's import libraries on Windows. Elsewhere they
# link stubs llvm-dlltool builds from tests/fixtures/implib/*.def, which is
# enough: off Windows these fixtures are only analyzed, never run.
set(_pe_import_libs)
set(_pe_import_deps)
if(WIN32)
    set(_pe_cxx_libs -lvcruntime -lmsvcrt -lucrt)
else()
    find_program(TAROO_DLLTOOL llvm-dlltool HINTS "${LLVM_TOOLS_BINARY_DIR}" "${_clang_dir}" REQUIRED)
    set(_implib_dir "${CMAKE_CURRENT_BINARY_DIR}/implib")
    file(MAKE_DIRECTORY "${_implib_dir}")
    foreach(lib IN ITEMS kernel32 vcruntime)
        set(def "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/implib/${lib}.def")
        add_custom_command(OUTPUT "${_implib_dir}/${lib}.lib"
            COMMAND "${TAROO_DLLTOOL}" -m i386:x86-64 -d "${def}" -l "${_implib_dir}/${lib}.lib"
            DEPENDS "${def}"
            COMMENT "Building import stubs ${lib}.lib"
            VERBATIM)
        list(APPEND _pe_import_deps "${_implib_dir}/${lib}.lib")
    endforeach()
    set(_pe_import_libs "-L${_implib_dir}")
    set(_pe_cxx_libs -lvcruntime)
endif()
# imports.c: IAT calls and tail calls.
# seh.c / cxx_eh.cpp: handlers only unwind data reaches (x86-64); the PE
# builds import __C_specific_handler / __CxxFrameHandler3.
taroo_eh_fixture(cxx_eh-x64.so x86_64-linux-gnu cxx_eh.cpp -fPIC -shared)
set(_fixture_deps ${_pe_import_deps})
taroo_eh_fixture(imports-x64.dll x86_64-pc-windows-msvc imports.c -shared -Wl,-noentry
                 ${_pe_import_libs} -lkernel32)
taroo_eh_fixture(seh-x64.dll x86_64-pc-windows-msvc seh.c -shared -Wl,-noentry
                 ${_pe_import_libs} -lvcruntime)
taroo_eh_fixture(cxx_eh-x64.dll x86_64-pc-windows-msvc cxx_eh.cpp -shared -Wl,-noentry
                 ${_pe_import_libs} ${_pe_cxx_libs})
set(_fixture_deps)
# floats.c: FP arguments and results (signature recovery).
taroo_eh_fixture(floats-x64.so x86_64-linux-gnu floats.c -fPIC -shared)
taroo_eh_fixture(floats-x64.dll x86_64-pc-windows-msvc floats.c -shared -Wl,-noentry)
# types.c: pointer parameters, field accesses, pointer results.
taroo_eh_fixture(types-x64.so x86_64-linux-gnu types.c -fPIC -shared)
taroo_eh_fixture(types-x64.dll x86_64-pc-windows-msvc types.c -shared -Wl,-noentry)
# args.c: stack parameters, variadics, import prototypes from call sites.
taroo_eh_fixture(args-x64.so x86_64-linux-gnu args.c -fPIC -shared)
set(_fixture_deps ${_pe_import_deps})
taroo_eh_fixture(args-x64.dll x86_64-pc-windows-msvc args.c -shared -Wl,-noentry
                 ${_pe_import_libs} -lkernel32)
set(_fixture_deps)
# stale_bound.s: a jump-table bound invalidated by an edge found later.
taroo_eh_fixture(stale_bound-x64.dll x86_64-pc-windows-msvc stale_bound.s -shared -Wl,-noentry
                 -Wl,-export:stale)
# abi.s: calling-convention conformance.
taroo_eh_fixture(abi-x64.dll x86_64-pc-windows-msvc abi.s -shared -Wl,-noentry -Wl,-export:abi_ok -Wl,-export:abi_xmm_ok -Wl,-export:abi_xmm_clobber -Wl,-export:abi_xmm_volatile
                 -Wl,-export:abi_clobber -Wl,-export:abi_r10
                 -Wl,-export:abi_ret_helper -Wl,-export:abi_maybe_call -Wl,-export:abi_pass_on -Wl,-export:abi_always -Wl,-export:abi_merge
                 -Wl,-export:abi_read_rdx -Wl,-export:abi_moved_ptr
                 -Wl,-export:abi_kept_ptr -Wl,-export:abi_copy16 -Wl,-export:abi_valist -Wl,-export:abi_long_run)
# vmflow.s: a protector's obfuscated flow (call-as-jump, opaque predicate,
# computed dispatch) for devirt::recover_region.
taroo_eh_fixture(vmflow-x64.dll x86_64-pc-windows-msvc vmflow.s -shared -Wl,-noentry
                 -Wl,-export:vmflow_entry -Wl,-export:vmflow_plain -Wl,-export:vmflow_branch)
# rva.s: image-base-relative addressing across sections.
taroo_eh_fixture(rva-x64.dll x86_64-pc-windows-msvc rva.s -shared -Wl,-noentry -Wl,-export:rva_lookup -Wl,-export:rva_indirect)
# chunks.s: a function with an out-of-line chunk (PE chained unwind).
taroo_eh_fixture(chunks-x64.dll x86_64-pc-windows-msvc chunks.s -shared -Wl,-noentry
                 -Wl,-export:chunky -Wl,-export:other_fn)
# obf.c: OLLVM-style MBA and opaque predicates (bitwright deobfuscation).
taroo_eh_fixture(obf-x64.so x86_64-linux-gnu obf.c -fPIC -shared)
taroo_eh_fixture(obf-x64.dll x86_64-pc-windows-msvc obf.c -shared -Wl,-noentry)
# switches.s: MSVC switch tables (zero-extended index, byte map + RVA table).
taroo_eh_fixture(switches-x64.dll x86_64-pc-windows-msvc switches.s -shared -Wl,-noentry
                 -Wl,-export:sw_rva -Wl,-export:sw_two)
# ipa_ra.s: gcc -fipa-ra results kept across local calls.
taroo_eh_fixture(ipa_ra-x64.so x86_64-linux-gnu ipa_ra.s -fPIC -shared)
# helpers.s: __chkstk, a CFG dispatch thunk and calls through it (MSVC shapes).
taroo_eh_fixture(helpers-x64.dll x86_64-pc-windows-msvc helpers.s -shared -Wl,-noentry
                 -Wl,-export:__chkstk -Wl,-export:big_frame -Wl,-export:dispatch_nop -Wl,-export:callee_double
                 -Wl,-export:cfg_call -Wl,-export:cfg_thunk -Wl,-export:cfg_call2
                 -Wl,-export:cfg_thunk2 -Wl,-export:cfg_call3 -Wl,-export:callee_keep -Wl,-export:cfg_keep)
# globals.c: string literals, a constant table, mutable globals (named data).
taroo_eh_fixture(globals-x64.so x86_64-linux-gnu globals.c -fPIC -shared)
taroo_eh_fixture(globals-x64.dll x86_64-pc-windows-msvc globals.c -shared -Wl,-noentry)
# flatten.c: control-flow flattening (dispatcher loops) and related tricks.
taroo_eh_fixture(flatten-x64.so x86_64-linux-gnu flatten.c -fPIC -shared)
taroo_eh_fixture(flatten-x64.dll x86_64-pc-windows-msvc flatten.c -shared -Wl,-noentry)
# strings.c: REP string instructions (x86-64 only).
foreach(fixture IN ITEMS "strings-x64.so;x86_64-linux-gnu;-fPIC;-shared"
                         "strings-x64.dll;x86_64-pc-windows-msvc;-shared;-Wl,-noentry")
    list(POP_FRONT fixture output triple)
    taroo_fixture_from(${output} ${triple} 2 strings.c ${fixture})
endforeach()
# Devirt runtime feature fixtures (external calls, TEB/TLS, FP, #DE fault exits).
set(_fixture_deps ${_pe_import_deps})
taroo_eh_fixture(extcalls-x64.dll x86_64-pc-windows-msvc extcalls.c -fno-builtin -shared -Wl,-noentry
                 ${_pe_import_libs} -lkernel32 ${_pe_cxx_libs})
set(_fixture_deps)
taroo_eh_fixture(thread_env-x64.dll x86_64-pc-windows-msvc thread_env.c -fno-builtin -shared -Wl,-noentry)
taroo_eh_fixture(devirt_fp-x64.dll x86_64-pc-windows-msvc devirt_fp.c -fno-builtin -fno-math-errno -shared -Wl,-noentry)
taroo_eh_fixture(fault_exits-x64.dll x86_64-pc-windows-msvc fault_exits.c -shared -Wl,-noentry)
# sample.c packed with RELR, and copies of the ELF builds without section
# headers: the loader then reads relocations from the dynamic table.
taroo_fixture(sample-x64-relr.so x86_64-linux-gnu -fPIC -shared -Wl,-z,pack-relative-relocs)
# Without llvm-objcopy, ElfWithoutSections skips itself.
find_program(TAROO_OBJCOPY llvm-objcopy HINTS "${LLVM_TOOLS_BINARY_DIR}" "${_clang_dir}")
if(TAROO_OBJCOPY)
    foreach(elf IN ITEMS sample-x64 sample-a64 sample-x64-relr)
        add_custom_command(OUTPUT "${_fixture_dir}/${elf}-nosections.so"
            COMMAND "${TAROO_OBJCOPY}" --strip-sections "${_fixture_dir}/${elf}.so"
                    "${_fixture_dir}/${elf}-nosections.so"
            DEPENDS "${_fixture_dir}/${elf}.so"
            COMMENT "Building fixture ${elf}-nosections.so"
            VERBATIM)
        list(APPEND _fixtures "${_fixture_dir}/${elf}-nosections.so")
    endforeach()
endif()
# mingw_static.c: GNU toolchain symbol table shapes, only when MinGW GCC is
# installed (Loader.MingwStaticFunctionsAreSymbols skips otherwise).
find_program(TAROO_MINGW_GCC x86_64-w64-mingw32-gcc)
if(TAROO_MINGW_GCC)
    add_custom_command(OUTPUT "${_fixture_dir}/mingw_static-x64.dll"
        COMMAND "${TAROO_MINGW_GCC}" -O1 -shared -nostdlib -o "${_fixture_dir}/mingw_static-x64.dll"
                "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/mingw_static.c"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/fixtures/mingw_static.c"
        COMMENT "Building fixture mingw_static-x64.dll"
        VERBATIM)
    list(APPEND _fixtures "${_fixture_dir}/mingw_static-x64.dll")
endif()
add_custom_command(OUTPUT "${_fixture_dir}/sample-fat.dylib"
    COMMAND "${TAROO_LIPO}" -create "${_fixture_dir}/sample-x64.dylib"
            "${_fixture_dir}/sample-a64.dylib" -output "${_fixture_dir}/sample-fat.dylib"
    DEPENDS "${_fixture_dir}/sample-x64.dylib" "${_fixture_dir}/sample-a64.dylib"
    VERBATIM)
list(APPEND _fixtures "${_fixture_dir}/sample-fat.dylib")
add_custom_target(taroo_fixtures DEPENDS ${_fixtures})

add_executable(taroo-tests
    core/llvm_smoke_test.cpp
    core/bitwright_test.cpp
    core/arch_test.cpp
    core/sem_lifter_test.cpp
    image/image_test.cpp
    image/loader_test.cpp
    lift/translator_test.cpp
    lift/function_test.cpp
    discover/discover_test.cpp
    discover/jump_tables_test.cpp
    analysis/analysis_test.cpp
    analysis/emit_c_test.cpp
    analysis/analysis_difftest_test.cpp
    analysis/mba_intrinsics_test.cpp
    analysis/carry_loop_test.cpp
    analysis/native_test.cpp)
target_link_libraries(taroo-tests PRIVATE
    taroo::sem taroo::image taroo::arch taroo::lift taroo::expr taroo::testing taroo::discover
    taroo::analysis taroo::bitwright GTest::gtest_main)
if(TAROO_BUILD_DEVIRT)
    target_sources(taroo-tests PRIVATE
        devirt/native_call_region_test.cpp
        devirt/devirt_test.cpp
        devirt/devirt_exactness_test.cpp
        devirt/devirt_runtime_failure_test.cpp
        devirt/devirt_indexed_store_test.cpp
        devirt/devirt_region_fragment_test.cpp
        devirt/devirt_region_cache_test.cpp
        devirt/devirt_raw_fragments_test.cpp
        devirt/devirt_source_pool_test.cpp
        devirt/devirt_bytestore_read_test.cpp
        devirt/devirt_paged_byte_map_test.cpp
        devirt/devirt_register_capture_test.cpp
        devirt/devirt_replay_materialization_test.cpp
        devirt/devirt_provenance_test.cpp
        devirt/devirt_worklist_scheduling_test.cpp
        devirt/devirt_join_finite_test.cpp
        devirt/devirt_finite_word_limit_test.cpp
        devirt/devirt_rva_context_test.cpp
        devirt/devirt_balanced_choice_test.cpp
        devirt/devirt_stored_domain_test.cpp
        devirt/devirt_specialization_shield_test.cpp
        devirt/devirt_specialization_reachability_test.cpp
        devirt/devirt_branch_equality_test.cpp
        devirt/devirt_join_word_root_test.cpp
        devirt/devirt_float_gap_test.cpp
        devirt/devirt_context_cap_test.cpp
        devirt/devirt_dispatch_choice_test.cpp
        devirt/devirt_ir_comparison_test.cpp
        devirt/devirt_memory_intrinsic_test.cpp
        devirt/devirt_branch_fact_test.cpp
        devirt/devirt_indexed_block_test.cpp
        devirt/devirt_reciprocal_numerator_test.cpp
        devirt/devirt_minmax_test.cpp
        devirt/devirt_count_zero_test.cpp
        devirt/devirt_quotient_fit_test.cpp
        devirt/devirt_signed_division_test.cpp
        devirt/devirt_instruction_fetch_test.cpp
        devirt/devirt_runtime_features_test.cpp)
    target_link_libraries(taroo-tests PRIVATE taroo::devirt)
endif()
string(JOIN ";" _lld_dirs_joined ${_lld_dirs})
set_property(SOURCE core/sem_lifter_test.cpp APPEND PROPERTY COMPILE_DEFINITIONS
    TAROO_EXPECT_ARCHSEM_SYMEX=$<BOOL:${ARCHSEM_SYMEX}>)
set_property(SOURCE analysis/carry_loop_test.cpp APPEND PROPERTY COMPILE_DEFINITIONS
    TAROO_HAS_DEVIRT=$<BOOL:${TAROO_BUILD_DEVIRT}>)
target_compile_definitions(taroo-tests PRIVATE
    TAROO_FIXTURE_DIR="${_fixture_dir}"
    TAROO_CLANG_PATH="${TAROO_CLANG}"
    TAROO_LLD_DIRS="${_lld_dirs_joined}")
add_dependencies(taroo-tests taroo_fixtures)

include(GoogleTest)
gtest_discover_tests(taroo-tests DISCOVERY_MODE PRE_TEST)

add_test(NAME cli.version COMMAND taroo-cli version)
add_test(NAME cli.help COMMAND taroo-cli --help)
set_tests_properties(cli.help PROPERTIES PASS_REGULAR_EXPRESSION "disasm")
add_test(NAME cli.disasm.x64 COMMAND taroo-cli disasm x86-64 48 01 d8)
set_tests_properties(cli.disasm.x64 PROPERTIES PASS_REGULAR_EXPRESSION "write_reg.*rax")
add_test(NAME cli.disasm.arm64 COMMAND taroo-cli disasm aarch64 200002ab)
set_tests_properties(cli.disasm.arm64 PROPERTIES PASS_REGULAR_EXPRESSION "flag")
add_test(NAME cli.disasm.bitfacts COMMAND taroo-cli disasm --bit-facts --drop-flags x86-64 31 c0)
set_tests_properties(cli.disasm.bitfacts PROPERTIES
    PASS_REGULAR_EXPRESSION "bit-facts:"
    FAIL_REGULAR_EXPRESSION "unavailable")
