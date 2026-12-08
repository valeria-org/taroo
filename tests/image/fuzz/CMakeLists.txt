# libFuzzer harnesses for the ELF, PE/COFF, and Mach-O loaders (src/image/).
# Gated on -DTAROO_BUILD_FUZZERS=ON and requires Clang.

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(FATAL_ERROR "TAROO_BUILD_FUZZERS requires Clang (found ${CMAKE_CXX_COMPILER_ID})")
endif()

# Instrument core + image loader sources directly with libFuzzer coverage and
# AddressSanitizer without rebuilding the uninstrumented main libraries.
add_library(taroo_image_fuzz STATIC
    "${PROJECT_SOURCE_DIR}/src/core/error.cpp"
    "${PROJECT_SOURCE_DIR}/src/core/arch.cpp"
    "${PROJECT_SOURCE_DIR}/src/image/image.cpp"
    "${PROJECT_SOURCE_DIR}/src/image/loader.cpp"
    "${PROJECT_SOURCE_DIR}/src/image/coff.cpp"
    "${PROJECT_SOURCE_DIR}/src/image/elf.cpp"
    "${PROJECT_SOURCE_DIR}/src/image/macho.cpp")
target_include_directories(taroo_image_fuzz PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(taroo_image_fuzz PUBLIC taroo::options PRIVATE taroo::llvm)

set(_fuzz_compile_flags -fsanitize=fuzzer-no-link,address)
set(_fuzz_link_flags -fsanitize=fuzzer,address)
set(_fuzz_extra_libs)
set(_fuzz_asan_dll)

if(MSVC)
    # CMake invokes lld-link directly on Windows rather than driving the link
    # through clang-cl, so pass the compiler-rt fuzzer and ASan libraries
    # explicitly alongside /wholearchive for the static CRT thunk.
    set(_fuzz_compile_flags -fsanitize=fuzzer-no-link,address -fno-sanitize-recover=address)
    set(_fuzz_link_flags)
    execute_process(
        COMMAND "${CMAKE_CXX_COMPILER}" --print-resource-dir
        OUTPUT_VARIABLE _clang_resource_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    set(_rt_hints "${_clang_resource_dir}/lib/windows" "${_clang_resource_dir}/lib/x86_64-pc-windows-msvc")
    find_library(_fuzzer_lib NAMES clang_rt.fuzzer-x86_64 HINTS ${_rt_hints} REQUIRED)
    find_library(_fuzzer_int_lib NAMES clang_rt.fuzzer_interceptors-x86_64 HINTS ${_rt_hints})
    find_library(_asan_dyn_lib NAMES clang_rt.asan_dynamic-x86_64 HINTS ${_rt_hints} REQUIRED)
    find_library(_asan_thunk_lib NAMES clang_rt.asan_static_runtime_thunk-x86_64 HINTS ${_rt_hints} REQUIRED)
    find_file(_fuzz_asan_dll NAMES clang_rt.asan_dynamic-x86_64.dll HINTS ${_rt_hints})
    list(APPEND _fuzz_extra_libs "${_fuzzer_lib}" "${_asan_dyn_lib}" "${_asan_thunk_lib}")
    if(_fuzzer_int_lib)
        list(APPEND _fuzz_extra_libs "${_fuzzer_int_lib}")
    endif()
    list(APPEND _fuzz_link_flags "/wholearchive:${_asan_thunk_lib}" "/INCREMENTAL:NO")
endif()

target_compile_options(taroo_image_fuzz PRIVATE ${_fuzz_compile_flags})

foreach(_target elf coff macho)
    add_executable(fuzz_${_target} "fuzz_${_target}.cpp")
    target_link_libraries(fuzz_${_target} PRIVATE taroo_image_fuzz ${_fuzz_extra_libs})
    target_compile_options(fuzz_${_target} PRIVATE ${_fuzz_compile_flags})
    target_link_options(fuzz_${_target} PRIVATE ${_fuzz_link_flags})
    if(_fuzz_asan_dll)
        add_custom_command(TARGET fuzz_${_target} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                    "${_fuzz_asan_dll}" "$<TARGET_FILE_DIR:fuzz_${_target}>")
    endif()
endforeach()
