// taroo::expr facade over bitwright: runs bitwright's simplifier and LLVM IR
// translation validator and turns its exceptions into taroo::Result. Compiled
// to stubs returning ErrorCode::Unsupported when TAROO_HAS_BITWRIGHT is 0
// (see cmake/TarooBitwright.cmake).

#include "taroo/expr/bitwright.hpp"

#if TAROO_HAS_BITWRIGHT
#include <bitwright.hpp>
#endif

namespace taroo::expr {

#if TAROO_HAS_BITWRIGHT

namespace {

// Parse, width and value errors are the caller's input; a panic is ours.
ErrorCode to_error_code(bw_status status) {
    return status == BW_ERR_PANIC ? ErrorCode::Internal : ErrorCode::InvalidArgument;
}

// Runs `body`, converting a thrown bitwright::Error into an error Result.
template <class F>
auto guarded(F &&body) -> Result<decltype(body())> {
    try {
        return body();
    } catch (const bitwright::Error &error) {
        return make_error(to_error_code(error.status()), error.what());
    }
}

} // namespace

bool bitwright_available() noexcept { return true; }

std::string bitwright_version() { return bitwright::version(); }

Result<std::string> simplify(std::string_view text, std::uint16_t width, SimplifyPreset preset) {
    return guarded([&] {
        bitwright::Context cx;
        bitwright::Expr parsed = cx.parse(std::string(text), width);
        bitwright::Engine engine = preset == SimplifyPreset::Deobfuscate
                                       ? bitwright::Engine::deobfuscate()
                                       : bitwright::Engine::standard();
        return engine.simplify(parsed).str();
    });
}

Result<ValidationReport> validate_llvm(std::string_view source, std::string_view target) {
    return guarded([&] {
        bitwright::TransformReport report =
            bitwright::validate_functions(std::string(source), std::string(target));
        return ValidationReport{std::move(report.text), report.valid, report.invalid,
                                report.undecided};
    });
}

#else

bool bitwright_available() noexcept { return false; }

std::string bitwright_version() { return "disabled"; }

Result<std::string> simplify(std::string_view, std::uint16_t, SimplifyPreset) {
    return make_error(ErrorCode::Unsupported, "taroo was built without bitwright");
}

Result<ValidationReport> validate_llvm(std::string_view, std::string_view) {
    return make_error(ErrorCode::Unsupported, "taroo was built without bitwright");
}

#endif

} // namespace taroo::expr
