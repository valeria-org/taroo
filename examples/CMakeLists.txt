# Runnable beginner examples and end-to-end showcase applications.

add_executable(example_01_lift_instruction 01_lift_instruction.cpp)
target_link_libraries(example_01_lift_instruction PRIVATE taroo::sem taroo::lift)

add_executable(example_02_inspect_and_discover 02_inspect_and_discover.cpp)
target_link_libraries(example_02_inspect_and_discover PRIVATE taroo::analysis)

add_executable(example_03_recompile_and_jit 03_recompile_and_jit.cpp)
target_link_libraries(example_03_recompile_and_jit PRIVATE taroo::analysis taroo::llvm)

add_executable(example_05_deobfuscate_and_verify 05_deobfuscate_and_verify.cpp)
target_link_libraries(example_05_deobfuscate_and_verify PRIVATE taroo::analysis taroo::llvm)

add_executable(example_06_binary_audit_report 06_binary_audit_report.cpp)
target_link_libraries(example_06_binary_audit_report PRIVATE taroo::analysis)

add_executable(example_07_cross_arch_recompile 07_cross_arch_recompile.cpp)
target_link_libraries(example_07_cross_arch_recompile PRIVATE taroo::analysis taroo::sem taroo::llvm)

add_executable(example_08_custom_difftest_harness 08_custom_difftest_harness.cpp)
target_link_libraries(example_08_custom_difftest_harness PRIVATE taroo::testing)

set(_taroo_examples
    example_01_lift_instruction
    example_02_inspect_and_discover
    example_03_recompile_and_jit
    example_05_deobfuscate_and_verify
    example_06_binary_audit_report
    example_07_cross_arch_recompile
    example_08_custom_difftest_harness)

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
        if(NOT TAROO_WITH_BITWRIGHT)
            set_tests_properties(Example.04DevirtRegion PROPERTIES SKIP_RETURN_CODE 77)
        endif()
    endif()
    add_test(NAME Example.05DeobfuscateAndVerify
        COMMAND example_05_deobfuscate_and_verify "${CMAKE_BINARY_DIR}/tests/fixtures/obf-x64.dll")
    add_test(NAME Example.06BinaryAuditReport
        COMMAND example_06_binary_audit_report "${CMAKE_BINARY_DIR}/tests/fixtures/program-x64.dll")
    add_test(NAME Example.07CrossArchRecompile
        COMMAND example_07_cross_arch_recompile "${CMAKE_BINARY_DIR}/tests/fixtures/sample-a64.dll")
    add_test(NAME Example.08CustomDifftestHarness
        COMMAND example_08_custom_difftest_harness "${CMAKE_BINARY_DIR}/tests/fixtures/sample-x64.dll")
endif()
