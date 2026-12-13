# Build a Rust staticlib with Cargo and import it as an INTERFACE target.
#
#   taroo_cargo_staticlib(<target> MANIFEST <Cargo.toml> PACKAGE <pkg> LIB <libname>
#                         INCLUDE <dir> [NO_DEFAULT_FEATURES] [FEATURES <f>...])
#
# Every Rust library is built with the static CRT (+crt-static on MSVC) to
# match LLVM's /MT build.

set(TAROO_CARGO_PROFILE "release" CACHE STRING "Cargo profile for Rust dependencies")
# Architectura and bitwright declare rust-version 1.100. With rustup, a newer
# toolchain than the default one can be selected here (e.g. "1.100.0" or
# "stable"); it is passed to every Cargo build as RUSTUP_TOOLCHAIN.
set(TAROO_RUST_TOOLCHAIN "" CACHE STRING "rustup toolchain for the Rust dependencies; empty uses the default")
set(TAROO_RUST_MIN_VERSION 1.100)
find_program(TAROO_CARGO cargo REQUIRED)

set(_taroo_cargo_env)
if(TAROO_RUST_TOOLCHAIN)
    set(_taroo_cargo_env "RUSTUP_TOOLCHAIN=${TAROO_RUST_TOOLCHAIN}")
endif()
# Fail at configure time, not halfway through the build, on a too-old Rust.
execute_process(COMMAND "${CMAKE_COMMAND}" -E env ${_taroo_cargo_env} "${TAROO_CARGO}" --version
    OUTPUT_VARIABLE _cargo_version OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _cargo_result)
string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" _cargo_version_number "${_cargo_version}")
if(NOT _cargo_result EQUAL 0 OR _cargo_version_number VERSION_LESS TAROO_RUST_MIN_VERSION)
    message(FATAL_ERROR "taroo needs Rust/Cargo ${TAROO_RUST_MIN_VERSION} or newer, found "
        "'${_cargo_version}'. Update Rust, or with rustup install a newer toolchain and pass "
        "-DTAROO_RUST_TOOLCHAIN=<toolchain> (e.g. 1.100.0).")
endif()
message(STATUS "Cargo: ${_cargo_version}")

function(taroo_cargo_staticlib target)
    cmake_parse_arguments(ARG "NO_DEFAULT_FEATURES" "MANIFEST;PACKAGE;LIB;INCLUDE" "FEATURES" ${ARGN})

    if(TAROO_CARGO_PROFILE STREQUAL "dev")
        set(profile_dir "debug")
    else()
        set(profile_dir "${TAROO_CARGO_PROFILE}")
    endif()
    set(target_dir "${CMAKE_BINARY_DIR}/cargo/${target}")
    set(out "${target_dir}/${profile_dir}")

    if(WIN32)
        set(lib "${out}/${ARG_LIB}.lib")
        set(rustflags "-C target-feature=+crt-static")
    else()
        set(lib "${out}/lib${ARG_LIB}.a")
        set(rustflags "")
    endif()

    set(features)
    if(ARG_NO_DEFAULT_FEATURES)
        list(APPEND features --no-default-features)
    endif()
    if(ARG_FEATURES)
        list(JOIN ARG_FEATURES "," joined)
        list(APPEND features --features "${joined}")
    endif()

    get_filename_component(manifest_dir "${ARG_MANIFEST}" DIRECTORY)
    # Cargo tracks its own inputs, so invoking it on every build is cheap.
    # Optimize build scripts/build-dependencies (`opt-level = 1`) so Architectura's
    # parallel `.asem` build.rs compiler runs ~4x faster on cold release builds too.
    add_custom_target(${target}_cargo
        COMMAND "${CMAKE_COMMAND}" -E env "RUSTFLAGS=${rustflags}" ${_taroo_cargo_env}
                "${TAROO_CARGO}" build ${features}
                --config "profile.${TAROO_CARGO_PROFILE}.build-override.opt-level=1"
                --manifest-path "${ARG_MANIFEST}"
                --package "${ARG_PACKAGE}"
                --profile "${TAROO_CARGO_PROFILE}"
                --target-dir "${target_dir}"
        BYPRODUCTS "${lib}"
        WORKING_DIRECTORY "${manifest_dir}"
        COMMENT "Building ${ARG_PACKAGE} with Cargo (${TAROO_CARGO_PROFILE}, static CRT)"
        USES_TERMINAL
        VERBATIM)

    add_library(${target}_native STATIC IMPORTED GLOBAL)
    set_target_properties(${target}_native PROPERTIES IMPORTED_LOCATION "${lib}")

    add_library(${target} INTERFACE)
    add_dependencies(${target} ${target}_cargo)
    target_include_directories(${target} SYSTEM INTERFACE "${ARG_INCLUDE}")
    target_link_libraries(${target} INTERFACE ${target}_native)
    if(WIN32)
        # `rustc --print native-static-libs` for a std staticlib.
        target_link_libraries(${target} INTERFACE
            kernel32 advapi32 ntdll userenv ws2_32 bcrypt dbghelp synchronization)
    else()
        find_package(Threads REQUIRED)
        target_link_libraries(${target} INTERFACE Threads::Threads ${CMAKE_DL_LIBS} m)
    endif()
endfunction()
