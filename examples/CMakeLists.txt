# Runnable beginner examples illustrating each layer of taroo.

add_executable(example_01_lift_instruction 01_lift_instruction.cpp)
target_link_libraries(example_01_lift_instruction PRIVATE taroo::sem taroo::lift)

add_executable(example_02_inspect_and_discover 02_inspect_and_discover.cpp)
target_link_libraries(example_02_inspect_and_discover PRIVATE taroo::analysis)

add_executable(example_03_recompile_and_jit 03_recompile_and_jit.cpp)
target_link_libraries(example_03_recompile_and_jit PRIVATE taroo::analysis taroo::llvm)

set(_taroo_examples
    example_01_lift_instruction
    example_02_inspect_and_discover
    example_03_recompile_and_jit)

if(TAROO_BUILD_DEVIRT)
    add_executable(example_04_devirt_region 04_devirt_region.cpp)
    target_link_libraries(example_04_devirt_region PRIVATE taroo::devirt taroo::llvm)
    list(APPEND _taroo_examples example_04_devirt_region)
endif()

if(MSVC)
    foreach(_ex ${_taroo_examples})
        target_link_options(${_ex} PRIVATE
            "$<$<CONFIG:RelWithDebInfo>:/OPT:REF;/OPT:NOICF;/INCREMENTAL:NO>")
    endforeach()
endif()

if(TAROO_BUILD_TESTS)
    add_test(NAME Example.01LiftInstruction COMMAND example_01_lift_instruction)
    add_test(NAME Example.02InspectAndDiscover
        COMMAND example_02_inspect_and_discover "${CMAKE_BINARY_DIR}/tests/fixtures/sample-x64.dll")
    add_test(NAME Example.03RecompileAndJit
        COMMAND example_03_recompile_and_jit "${CMAKE_BINARY_DIR}/tests/fixtures/sample-x64.dll" sample_add)
    if(TAROO_BUILD_DEVIRT)
        add_test(NAME Example.04DevirtRegion
            COMMAND example_04_devirt_region "${CMAKE_BINARY_DIR}/tests/fixtures/vmflow-x64.dll" vmflow_branch)
    endif()
endif()
