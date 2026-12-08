# taroo's layered static libraries, each exported as a taroo::<name> alias:
#   core -> image, arch -> sem (archsem lifting) -> lift (LLVM IR)
#        -> discover -> analysis -> devirt, plus testing (differential tests).
# A library links only layers below it; LLVM and the Rust libraries are kept
# PRIVATE wherever the public headers do not need them.

# Errors, Result<T> and the Arch enumeration shared by every layer.
add_library(taroo_core STATIC
    core/error.cpp
    core/arch.cpp)
add_library(taroo::core ALIAS taroo_core)
target_include_directories(taroo_core PUBLIC "${PROJECT_SOURCE_DIR}/include")
target_link_libraries(taroo_core PUBLIC taroo::options)

# The image model is LLVM-free; the loaders use llvm::object.
add_library(taroo_image STATIC
    image/image.cpp
    image/loader.cpp
    image/coff.cpp
    image/elf.cpp
    image/macho.cpp)
add_library(taroo::image ALIAS taroo_image)
target_link_libraries(taroo_image PUBLIC taroo::core PRIVATE taroo::llvm)

# Register files and calling-convention tables of the supported architectures.
add_library(taroo_arch STATIC
    arch/abi.cpp
    arch/register_file.cpp
    arch/x86_64.cpp
    arch/aarch64.cpp)
add_library(taroo::arch ALIAS taroo_arch)
target_link_libraries(taroo_arch PUBLIC taroo::core)

# Instruction semantics from Architectura (archsem-capi).
add_library(taroo_sem STATIC
    sem/lifter.cpp
    sem/dump.cpp
    sem/registers.cpp
    sem/choice.cpp)
add_library(taroo::sem ALIAS taroo_sem)
target_link_libraries(taroo_sem PUBLIC taroo::core taroo::image taroo::arch archsem::archsem)

# Bit-vector expression simplification through bitwright.
add_library(taroo_expr STATIC
    expr/bitwright.cpp)
add_library(taroo::expr ALIAS taroo_expr)
target_link_libraries(taroo_expr PUBLIC taroo::core PRIVATE taroo::bitwright)

# Translation of instruction semantics to LLVM IR, and its optimization.
add_library(taroo_lift STATIC
    lift/module.cpp
    lift/state.cpp
    lift/runtime.cpp
    lift/translator.cpp
    lift/translator_ops.cpp
    lift/function.cpp
    lift/optimize.cpp)
add_library(taroo::lift ALIAS taroo_lift)
target_link_libraries(taroo_lift PUBLIC taroo::core taroo::sem taroo::llvm)

# Program-wide function discovery and jump-table resolution.
add_library(taroo_discover STATIC
    discover/exceptions.cpp
    discover/jump_tables.cpp
    discover/program.cpp)
add_library(taroo::discover ALIAS taroo_discover)
target_link_libraries(taroo_discover PUBLIC taroo::core taroo::image taroo::sem PRIVATE taroo::lift taroo::llvm)

# Whole-program lifting, facts (xrefs, stack), export (JSON, DOT).
add_library(taroo_analysis STATIC
    analysis/program_module.cpp
    analysis/facts.cpp
    analysis/signature/local_scan.cpp
    analysis/signature/scanner_uses.cpp
    analysis/signature/interprocedural.cpp
    analysis/signature/abi_fit.cpp
    analysis/stack_pointer.cpp
    analysis/stack_promotion.cpp
    analysis/export.cpp
    analysis/clean/native_entries.cpp
    analysis/clean/image_global.cpp
    analysis/clean/memory_lowering.cpp
    analysis/emit_c.cpp
    analysis/pipeline.cpp
    analysis/mba.cpp
    analysis/carry_loop.cpp)
add_library(taroo::analysis ALIAS taroo_analysis)
target_link_libraries(taroo_analysis PUBLIC taroo::core taroo::image taroo::discover taroo::arch
    PRIVATE taroo::lift taroo::sem taroo::llvm taroo::bitwright)

if(TAROO_BUILD_DEVIRT)
    # Static devirtualization of VM-protected code.
    add_library(taroo_devirt STATIC
        devirt/region.cpp
        devirt/lift.cpp
        devirt/eval/byte_store.cpp
        devirt/eval/definedness.cpp
        devirt/eval/symbolic_ops.cpp
        devirt/eval/instructions.cpp
        devirt/eval/widen.cpp
        devirt/eval/external_models.cpp
        devirt/eval/evaluator.cpp
        devirt/expression.cpp
        devirt/normalize.cpp
        devirt/prove_constants.cpp
        devirt/block_semantics.cpp
        devirt/explore.cpp
        devirt/export.cpp
        devirt/guest_cfg.cpp
        devirt/summary.cpp)
    add_library(taroo::devirt ALIAS taroo_devirt)
    target_link_libraries(taroo_devirt PUBLIC taroo::core taroo::image taroo::sem taroo::lift
        PRIVATE taroo::arch taroo::analysis taroo::llvm taroo::bitwright taroo::z3)
endif()

# Differential testing against archsem's reference machine (JIT-executed).
add_library(taroo_testing STATIC
    testing/analysis_difftest.cpp
    testing/clean_difftest.cpp
    testing/difftest.cpp
    testing/jit_runtime.cpp)
add_library(taroo::testing ALIAS taroo_testing)
target_link_libraries(taroo_testing PUBLIC taroo::core taroo::image taroo::llvm taroo::analysis
    PRIVATE taroo::lift taroo::sem taroo::discover)
