# bitwright's C API (bitwright-ffi), imported as bitwright::bitwright.
#
# bitwright (https://github.com/valeria-org/bitwright, MIT) is fetched at the
# pinned release below; set BITWRIGHT_DIR to build against a local checkout
# instead. TAROO_WITH_BITWRIGHT=OFF builds taroo without it (TAROO_HAS_BITWRIGHT
# is then 0).

option(TAROO_WITH_BITWRIGHT "Link bitwright for bit-vector simplification" ON)
set(TAROO_BITWRIGHT_REPOSITORY "https://github.com/valeria-org/bitwright.git")
set(TAROO_BITWRIGHT_TAG "v0.32.43")
set(BITWRIGHT_DIR "" CACHE PATH "Local bitwright checkout; empty fetches the pinned release")

add_library(taroo_bitwright INTERFACE)
add_library(taroo::bitwright ALIAS taroo_bitwright)

if(TAROO_WITH_BITWRIGHT)
    include(FetchContent)
    if(BITWRIGHT_DIR)
        set(FETCHCONTENT_SOURCE_DIR_BITWRIGHT "${BITWRIGHT_DIR}")
    endif()
    FetchContent_Declare(bitwright
        GIT_REPOSITORY "${TAROO_BITWRIGHT_REPOSITORY}"
        GIT_TAG "${TAROO_BITWRIGHT_TAG}"
        GIT_SHALLOW TRUE)
    # A Cargo workspace without a CMakeLists.txt: this only populates the sources.
    FetchContent_MakeAvailable(bitwright)
    set(_bitwright_dir "${bitwright_SOURCE_DIR}")

    set(_bitwright_header "${_bitwright_dir}/bitwright-ffi/include/bitwright.h")
    if(NOT EXISTS "${_bitwright_dir}/bitwright-ffi/include/bitwright.hpp")
        message(FATAL_ERROR "${_bitwright_dir} does not contain bitwright-ffi "
                            "(or configure with -DTAROO_WITH_BITWRIGHT=OFF)")
    endif()
    file(STRINGS "${_bitwright_header}" _line REGEX "^#define BW_ABI_VERSION +[0-9]+")
    string(REGEX MATCH "[0-9]+" _bitwright_abi "${_line}")
    if(NOT _bitwright_abi STREQUAL "2")
        message(FATAL_ERROR "${_bitwright_dir}: taroo requires bitwright C ABI 2, found '${_bitwright_abi}'")
    endif()

    taroo_cargo_staticlib(bitwright
        MANIFEST "${_bitwright_dir}/Cargo.toml"
        PACKAGE bitwright-ffi
        LIB bitwright
        INCLUDE "${_bitwright_dir}/bitwright-ffi/include")
    target_link_libraries(taroo_bitwright INTERFACE bitwright)
    target_compile_definitions(taroo_bitwright INTERFACE TAROO_HAS_BITWRIGHT=1)
    message(STATUS "bitwright: ${_bitwright_dir} (C ABI ${_bitwright_abi})")
else()
    target_compile_definitions(taroo_bitwright INTERFACE TAROO_HAS_BITWRIGHT=0)
    message(STATUS "bitwright: disabled")
endif()
