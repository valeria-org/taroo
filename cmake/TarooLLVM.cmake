# Locate LLVM 21 and expose the components taroo uses as taroo::llvm.

# LLVMConfigVersion.cmake only accepts exact major.minor requests, so check the
# major version by hand.
find_package(LLVM REQUIRED CONFIG)
if(NOT LLVM_VERSION_MAJOR EQUAL 21)
    message(FATAL_ERROR "taroo needs LLVM 21, found ${LLVM_PACKAGE_VERSION} at ${LLVM_DIR}")
endif()
message(STATUS "LLVM ${LLVM_PACKAGE_VERSION} at ${LLVM_DIR} (RTTI=${LLVM_ENABLE_RTTI})")

if(LLVM_ENABLE_RTTI)
    message(WARNING "LLVM was built with RTTI; taroo still compiles with RTTI off")
endif()

# Prebuilt LLVM on Windows bakes the build machine's absolute diaguids.lib path
# into LLVMDebugInfoPDB. Re-point it at the local Visual Studio DIA SDK.
if(WIN32 AND TARGET LLVMDebugInfoPDB)
    get_target_property(_pdb_libs LLVMDebugInfoPDB INTERFACE_LINK_LIBRARIES)
    set(_dia_lib "")
    foreach(_lib IN LISTS _pdb_libs)
        if(_lib MATCHES "diaguids\\.lib$" AND NOT EXISTS "${_lib}")
            set(_dia_lib "${_lib}")
        endif()
    endforeach()
    if(_dia_lib)
        find_program(_vswhere vswhere
            PATHS "$ENV{ProgramFiles\(x86\)}/Microsoft Visual Studio/Installer")
        if(_vswhere)
            execute_process(COMMAND "${_vswhere}" -latest -property installationPath
                OUTPUT_VARIABLE _vs_path OUTPUT_STRIP_TRAILING_WHITESPACE)
        endif()
        find_file(TAROO_DIAGUIDS_LIB diaguids.lib
            PATHS "${_vs_path}/DIA SDK/lib/amd64" "$ENV{VSINSTALLDIR}/DIA SDK/lib/amd64"
            NO_DEFAULT_PATH)
        if(NOT TAROO_DIAGUIDS_LIB)
            message(FATAL_ERROR "LLVM needs diaguids.lib; set TAROO_DIAGUIDS_LIB")
        endif()
        list(TRANSFORM _pdb_libs REPLACE ".*diaguids\\.lib$" "${TAROO_DIAGUIDS_LIB}")
        set_target_properties(LLVMDebugInfoPDB PROPERTIES INTERFACE_LINK_LIBRARIES "${_pdb_libs}")
    endif()
endif()

llvm_map_components_to_libnames(TAROO_LLVM_LIBS
    core support analysis passes transformutils ipo scalaropts instcombine
    irreader bitreader bitwriter object binaryformat debuginfodwarf mc
    x86desc x86info x86asmparser aarch64desc aarch64info
    orcjit executionengine native)

add_library(taroo_llvm INTERFACE)
add_library(taroo::llvm ALIAS taroo_llvm)
target_include_directories(taroo_llvm SYSTEM INTERFACE ${LLVM_INCLUDE_DIRS})
separate_arguments(_taroo_llvm_defs NATIVE_COMMAND "${LLVM_DEFINITIONS}")
target_compile_definitions(taroo_llvm INTERFACE ${_taroo_llvm_defs})
# Enable use of the monolithic library when building taroo
if (LLVM_BUILD_LLVM_DYLIB)
    target_link_libraries(taroo_llvm INTERFACE LLVM)
else()
    target_link_libraries(taroo_llvm INTERFACE ${TAROO_LLVM_LIBS})
endif()
