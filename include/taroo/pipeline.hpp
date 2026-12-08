#pragma once

// High-level, owning C++23 entry point to the taroo recompilation pipeline.
//
// Using the lower-level libraries directly requires keeping a BinaryImage alive
// behind a discover::Program, keeping an LLVMContext alive behind each Module,
// and remembering to lift with ProgramLiftOptions::analysis_markers before
// calling analysis::analyze(). taroo::Pipeline owns every stage in strict
// destruction order, caches intermediate results lazily, and satisfies stage
// prerequisites automatically.
//
// Typical beginner workflow:
//
//   auto pipe = taroo::recompile_file("sample.dll");
//   if (!pipe) { ... }
//   auto ir = pipe->emit_ir();

#include "taroo/analysis/clean.hpp"
#include "taroo/analysis/facts.hpp"
#include "taroo/analysis/program_module.hpp"
#include "taroo/core/error.hpp"
#include "taroo/discover/program.hpp"
#include "taroo/image/loader.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace llvm {
class LLVMContext;
class Module;
} // namespace llvm

namespace taroo {

// Owns both the LLVMContext and the CleanProgram produced by lift_clean(),
// ready to hand off directly to an LLVM ORC JIT (ThreadSafeModule).
struct OwnedCleanProgram {
    std::unique_ptr<llvm::LLVMContext> context;
    analysis::CleanProgram program;

    OwnedCleanProgram();
    ~OwnedCleanProgram();
    OwnedCleanProgram(OwnedCleanProgram &&) noexcept;
    OwnedCleanProgram &operator=(OwnedCleanProgram &&) noexcept;
    OwnedCleanProgram(const OwnedCleanProgram &) = delete;
    OwnedCleanProgram &operator=(const OwnedCleanProgram &) = delete;
};

// Owning end-to-end recompilation pipeline:
//   BinaryImage -> discover::Program -> state-passing LLVM IR ->
//   analysis::ProgramFacts -> clean native LLVM IR -> IR text / C23 / JIT.
class Pipeline {
public:
    static Result<Pipeline> load_file(const std::filesystem::path &path,
                                      const image::LoadOptions &options = {});
    static Result<Pipeline> load_memory(std::vector<std::uint8_t> bytes, std::string name,
                                        const image::LoadOptions &options = {});
    static Pipeline from_image(image::BinaryImage image);

    ~Pipeline();
    Pipeline(Pipeline &&) noexcept;
    Pipeline &operator=(Pipeline &&) noexcept;
    Pipeline(const Pipeline &) = delete;
    Pipeline &operator=(const Pipeline &) = delete;

    const image::BinaryImage &image() const noexcept;

    // Stage 1: discover functions, CFGs, exception handlers, and jump tables.
    Result<const discover::Program *> discover(const discover::DiscoveryOptions &options = {});

    // Stage 2: lift discovered functions into state-passing LLVM IR.
    Result<const analysis::ProgramModule *> lift_state(const analysis::ProgramLiftOptions &options = {});

    // Stage 3: recover signatures, stack frames, xrefs, and strings.
    // Automatically discovers and lifts with analysis_markers enabled.
    Result<const analysis::ProgramFacts *> analyze(const discover::DiscoveryOptions &discover_options = {});

    // Stage 4: lower to clean native-signature LLVM IR (no State/mem token).
    // Automatically runs discover() and analyze() if not already cached.
    Result<const analysis::CleanProgram *> lift_clean(const analysis::CleanOptions &options = {});

    // Convenience emitters built on lift_clean().
    Result<std::string> emit_ir(const analysis::CleanOptions &options = {});
    Result<std::string> emit_c(const analysis::CleanOptions &options = {});

    // Runs lift_clean() and transfers ownership of the clean LLVMContext and
    // CleanProgram out of the pipeline (e.g. for ORC JIT execution).
    Result<OwnedCleanProgram> take_clean(const analysis::CleanOptions &options = {});

private:
    struct Impl;
    explicit Pipeline(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

// One-call convenience: loads `path`, runs discovery + analysis + clean lift,
// and returns the populated Pipeline ready to inspect, emit IR/C, or JIT.
Result<Pipeline> recompile_file(const std::filesystem::path &path,
                                const analysis::CleanOptions &clean_options = {},
                                const image::LoadOptions &load_options = {},
                                const discover::DiscoveryOptions &discover_options = {});

} // namespace taroo
