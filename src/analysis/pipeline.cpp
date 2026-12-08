// Owning end-to-end recompilation pipeline (see taroo/pipeline.hpp).

#include "taroo/pipeline.hpp"

#include "taroo/analysis/emit_c.hpp"

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/raw_ostream.h>

#include <optional>
#include <utility>

namespace taroo {

OwnedCleanProgram::OwnedCleanProgram() = default;
OwnedCleanProgram::~OwnedCleanProgram() = default;
OwnedCleanProgram::OwnedCleanProgram(OwnedCleanProgram &&) noexcept = default;
OwnedCleanProgram &OwnedCleanProgram::operator=(OwnedCleanProgram &&) noexcept = default;

struct Pipeline::Impl {
    // Members are ordered so dependents are destroyed before their owners:
    //   1. clean_program destroyed before clean_ctx
    //   2. state_module destroyed before state_ctx
    //   3. program destroyed before image
    image::BinaryImage image;
    std::optional<discover::Program> program;

    std::unique_ptr<llvm::LLVMContext> state_ctx;
    std::optional<analysis::ProgramModule> state_module;
    bool state_has_markers = false;

    std::optional<analysis::ProgramFacts> facts;

    std::unique_ptr<llvm::LLVMContext> clean_ctx;
    std::optional<analysis::CleanProgram> clean_program;

    explicit Impl(image::BinaryImage img) : image(std::move(img)) {}
};

Pipeline::Pipeline(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
Pipeline::~Pipeline() = default;
Pipeline::Pipeline(Pipeline &&) noexcept = default;
Pipeline &Pipeline::operator=(Pipeline &&) noexcept = default;

Result<Pipeline> Pipeline::load_file(const std::filesystem::path &path,
                                     const image::LoadOptions &options) {
    auto img = image::load_file(path, options);
    if (!img) return std::unexpected(img.error());
    return from_image(std::move(*img));
}

Result<Pipeline> Pipeline::load_memory(std::vector<std::uint8_t> bytes, std::string name,
                                       const image::LoadOptions &options) {
    auto img = image::load_memory(std::move(bytes), std::move(name), options);
    if (!img) return std::unexpected(img.error());
    return from_image(std::move(*img));
}

Pipeline Pipeline::from_image(image::BinaryImage image) {
    return Pipeline(std::make_unique<Impl>(std::move(image)));
}

const image::BinaryImage &Pipeline::image() const noexcept { return impl_->image; }

Result<const discover::Program *> Pipeline::discover(const discover::DiscoveryOptions &options) {
    if (!impl_->program) {
        auto discovered = discover::discover_program(impl_->image, options);
        if (!discovered) return std::unexpected(discovered.error());
        impl_->program.emplace(std::move(*discovered));
    }
    return &*impl_->program;
}

Result<const analysis::ProgramModule *> Pipeline::lift_state(const analysis::ProgramLiftOptions &options) {
    if (!impl_->program) {
        auto discovered = discover();
        if (!discovered) return std::unexpected(discovered.error());
    }
    if (!impl_->state_module || (options.analysis_markers && !impl_->state_has_markers)) {
        impl_->state_module.reset();
        impl_->state_ctx = std::make_unique<llvm::LLVMContext>();
        auto lifted = analysis::lift_program(*impl_->state_ctx, *impl_->program, options);
        if (!lifted) {
            impl_->state_ctx.reset();
            return std::unexpected(lifted.error());
        }
        impl_->state_module.emplace(std::move(*lifted));
        impl_->state_has_markers = options.analysis_markers;
    }
    return &*impl_->state_module;
}

Result<const analysis::ProgramFacts *> Pipeline::analyze(const discover::DiscoveryOptions &discover_options) {
    if (!impl_->facts) {
        auto discovered = discover(discover_options);
        if (!discovered) return std::unexpected(discovered.error());
        analysis::ProgramLiftOptions lift_opts;
        lift_opts.optimize = true;
        lift_opts.analysis_markers = true;
        auto lifted = lift_state(lift_opts);
        if (!lifted) return std::unexpected(lifted.error());
        impl_->facts.emplace(analysis::analyze(**discovered, *(*lifted)->module));
    }
    return &*impl_->facts;
}

Result<const analysis::CleanProgram *> Pipeline::lift_clean(const analysis::CleanOptions &options) {
    if (!impl_->clean_program) {
        auto facts = analyze();
        if (!facts) return std::unexpected(facts.error());
        impl_->clean_ctx = std::make_unique<llvm::LLVMContext>();
        auto cleaned = analysis::lift_clean(*impl_->clean_ctx, *impl_->program, **facts, options);
        if (!cleaned) {
            impl_->clean_ctx.reset();
            return std::unexpected(cleaned.error());
        }
        impl_->clean_program.emplace(std::move(*cleaned));
    }
    return &*impl_->clean_program;
}

Result<std::string> Pipeline::emit_ir(const analysis::CleanOptions &options) {
    auto cleaned = lift_clean(options);
    if (!cleaned) return std::unexpected(cleaned.error());
    std::string out;
    llvm::raw_string_ostream stream(out);
    (*cleaned)->module->print(stream, nullptr);
    stream.flush();
    return out;
}

Result<std::string> Pipeline::emit_c(const analysis::CleanOptions &options) {
    auto cleaned = lift_clean(options);
    if (!cleaned) return std::unexpected(cleaned.error());
    return analysis::emit_c(*(*cleaned)->module);
}

Result<OwnedCleanProgram> Pipeline::take_clean(const analysis::CleanOptions &options) {
    auto cleaned = lift_clean(options);
    if (!cleaned) return std::unexpected(cleaned.error());
    OwnedCleanProgram owned;
    owned.context = std::move(impl_->clean_ctx);
    owned.program = std::move(*impl_->clean_program);
    impl_->clean_program.reset();
    return owned;
}

Result<Pipeline> recompile_file(const std::filesystem::path &path,
                                const analysis::CleanOptions &clean_options,
                                const image::LoadOptions &load_options,
                                const discover::DiscoveryOptions &discover_options) {
    auto pipe = Pipeline::load_file(path, load_options);
    if (!pipe) return std::unexpected(pipe.error());
    if (auto discovered = pipe->discover(discover_options); !discovered)
        return std::unexpected(discovered.error());
    if (auto cleaned = pipe->lift_clean(clean_options); !cleaned)
        return std::unexpected(cleaned.error());
    return pipe;
}

} // namespace taroo
