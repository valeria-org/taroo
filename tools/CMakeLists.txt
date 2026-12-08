# Unified taroo command-line executable built on the taroo libraries in src/.
add_executable(taroo-cli
    taroo-cli/main.cpp
    taroo-cli/args.cpp
    taroo-cli/commands/inspect.cpp
    taroo-cli/commands/discover.cpp
    taroo-cli/commands/lift.cpp
    taroo-cli/commands/test.cpp)
set_target_properties(taroo-cli PROPERTIES OUTPUT_NAME taroo)
target_include_directories(taroo-cli PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/taroo-cli")
target_link_libraries(taroo-cli PRIVATE
    taroo::sem taroo::lift taroo::expr taroo::testing taroo::discover taroo::analysis taroo::llvm)

if(TAROO_BUILD_DEVIRT)
    target_sources(taroo-cli PRIVATE
        taroo-cli/commands/devirt_region.cpp
        taroo-cli/commands/devirt_eval.cpp
        taroo-cli/commands/devirt_cfg.cpp)
    target_link_libraries(taroo-cli PRIVATE taroo::devirt)
    target_compile_definitions(taroo-cli PRIVATE TAROO_HAS_DEVIRT=1)
else()
    target_compile_definitions(taroo-cli PRIVATE TAROO_HAS_DEVIRT=0)
endif()

# Match standalone LLVM tools' stack reserve (LLVM optimization of long
# recovered expression chains can exceed MSVC's default one-megabyte stack),
# enable the Windows segment heap for heavy symbolic workloads, and drop
# unreferenced COMDATs under RelWithDebInfo while keeping function identity.
if(MSVC)
    target_sources(taroo-cli PRIVATE segment-heap.manifest)
    target_link_options(taroo-cli PRIVATE
        /STACK:10000000
        "$<$<CONFIG:RelWithDebInfo>:/OPT:REF;/OPT:NOICF;/INCREMENTAL:NO>")
endif()
