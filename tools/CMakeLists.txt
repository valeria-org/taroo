# Command-line drivers built on the taroo libraries in src/:
#   taroo          general CLI (lift, clean, discover, devirt, ...)
#   taroo-vmcfg    guest-CFG recovery and block-semantics verification
#   taroo-irclean  MBA/predicate cleanup of recovered LLVM IR
#   taroo-ir-to-c  fail-closed C23 emission from clean scalar IR
add_executable(taroo-cli taroo-cli/main.cpp)
set_target_properties(taroo-cli PROPERTIES OUTPUT_NAME taroo)
target_link_libraries(taroo-cli PRIVATE taroo::sem taroo::lift taroo::expr taroo::testing taroo::discover taroo::analysis)
if(TAROO_BUILD_DEVIRT)
    target_link_libraries(taroo-cli PRIVATE taroo::devirt)
    target_compile_definitions(taroo-cli PRIVATE TAROO_HAS_DEVIRT=1)
else()
    target_compile_definitions(taroo-cli PRIVATE TAROO_HAS_DEVIRT=0)
endif()

set(_taroo_tools taroo-cli taroo-irclean taroo-ir-to-c)

if(TAROO_BUILD_DEVIRT)
    add_executable(taroo-vmcfg vmcfg.cpp)
    target_link_libraries(taroo-vmcfg PRIVATE taroo::devirt)
    if(MSVC)
        target_sources(taroo-vmcfg PRIVATE segment-heap.manifest)
    endif()
    list(APPEND _taroo_tools taroo-vmcfg)
endif()

add_executable(taroo-irclean irclean.cpp)
target_link_libraries(taroo-irclean PRIVATE taroo::analysis taroo::lift)
# Match the standalone LLVM tools' stack reserve. LLVM optimization of long
# recovered expression chains can exceed the MSVC default one-megabyte stack.
if(MSVC)
    target_link_options(taroo-irclean PRIVATE /STACK:10000000)
endif()

add_executable(taroo-ir-to-c ir_to_c.cpp)
target_link_libraries(taroo-ir-to-c PRIVATE taroo::analysis taroo::llvm)

# /DEBUG changes the COFF linker default to keeping unreferenced COMDATs.
# Retain symbols for optimized debugging without shipping unused LLVM/Rust
# code in every tool. Keep function identity (no identical-code folding).
if(MSVC)
    foreach(_tool ${_taroo_tools})
        target_link_options(${_tool} PRIVATE
            "$<$<CONFIG:RelWithDebInfo>:/OPT:REF;/OPT:NOICF;/INCREMENTAL:NO>")
    endforeach()
endif()
