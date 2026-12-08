# Architectura's C API (archsem-capi), imported as archsem::archsem.
#
# Architectura (https://github.com/valeria-org/architectura) is fetched at the
# pinned commit below. Set ARCHSEM_DIR to build against a local checkout
# instead; it must provide C ABI 4.12 or a later 4.x minor.

include(FetchContent)

set(TAROO_ARCHSEM_REPOSITORY "https://github.com/valeria-org/architectura.git")
set(TAROO_ARCHSEM_TAG "2cec6a58b469831091438845a9ae133ef71ad746")
set(ARCHSEM_DIR "" CACHE PATH "Local Architectura checkout; empty fetches the pinned commit")

if(ARCHSEM_DIR)
    set(FETCHCONTENT_SOURCE_DIR_ARCHITECTURA "${ARCHSEM_DIR}")
endif()
FetchContent_Declare(architectura
    GIT_REPOSITORY "${TAROO_ARCHSEM_REPOSITORY}"
    GIT_TAG "${TAROO_ARCHSEM_TAG}")
# Architectura is a Cargo workspace without a CMakeLists.txt, so this only
# populates the sources.
FetchContent_MakeAvailable(architectura)
set(_archsem_dir "${architectura_SOURCE_DIR}")

if(NOT EXISTS "${_archsem_dir}/archsem-capi/include/archsem.hpp")
    message(FATAL_ERROR "${_archsem_dir} does not contain archsem-capi")
endif()

set(_archsem_header "${_archsem_dir}/archsem-capi/include/archsem.h")
foreach(_part VERSION MINOR_VERSION)
    file(STRINGS "${_archsem_header}" _line REGEX "^#define ARCHSEM_ABI_${_part} +[0-9]+")
    string(REGEX MATCH "[0-9]+" _archsem_${_part} "${_line}")
endforeach()
if(NOT _archsem_VERSION STREQUAL "4" OR NOT _archsem_MINOR_VERSION OR _archsem_MINOR_VERSION LESS 12)
    message(FATAL_ERROR "${_archsem_dir}: taroo requires archsem C ABI 4.12 or a later 4.x minor, "
                        "found ${_archsem_VERSION}.${_archsem_MINOR_VERSION}")
endif()
message(STATUS "Architectura: ${_archsem_dir} (C ABI ${_archsem_VERSION}.${_archsem_MINOR_VERSION})")

taroo_cargo_staticlib(archsem
    MANIFEST "${_archsem_dir}/Cargo.toml"
    PACKAGE archsem-capi
    LIB archsem
    INCLUDE "${_archsem_dir}/archsem-capi/include")
add_library(archsem::archsem ALIAS archsem)
