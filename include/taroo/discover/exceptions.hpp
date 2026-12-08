#pragma once

// Exception handlers from unwind data: code that no normal control-flow edge
// reaches. Interprets the language-specific data of image::UnwindHandler
// records:
//   - PE __C_specific_handler scope tables (SEH): __except blocks, filter
//     functions, __finally termination handlers;
//   - PE __CxxFrameHandler3 / 4 FuncInfo (C++): catch and cleanup funclets,
//     catch continuations (FH4 records them; FH3 funclets return them);
//   - ELF / Mach-O LSDA call-site tables: landing pads.

#include <cstdint>
#include <string_view>
#include <vector>

namespace taroo::image {
class BinaryImage;
}

namespace taroo::discover {

enum class HandlerKind : std::uint8_t {
    Except,       // SEH __except block: entered by the unwinder (in function)
    Filter,       // SEH exception filter (a function)
    Finally,      // SEH __finally termination handler (a function)
    Catch,        // C++ catch funclet (a function)
    Cleanup,      // C++ unwind-map action: destructor funclet (a function)
    Continuation, // where control resumes after a catch funclet (in function)
    LandingPad,   // Itanium landing pad (in function)
};
std::string_view to_string(HandlerKind kind) noexcept;

// Which runtime interprets the data.
enum class HandlerScheme : std::uint8_t { Seh, CxxFH3, CxxFH4, Lsda };
std::string_view to_string(HandlerScheme scheme) noexcept;

struct ExceptionHandler {
    std::uint64_t function = 0; // start of the unwind entry that names it
    std::uint64_t function_end = 0;
    std::uint64_t try_begin = 0; // guarded range; both 0 when not known
    std::uint64_t try_end = 0;
    std::uint64_t target = 0; // handler code
    HandlerKind kind = HandlerKind::Except;
    HandlerScheme scheme = HandlerScheme::Seh;

    // A block of `function` (entered by the unwinder or a catch return)
    // rather than a function of its own.
    bool in_function() const noexcept {
        return kind == HandlerKind::Except || kind == HandlerKind::Continuation ||
               kind == HandlerKind::LandingPad;
    }
};

// Handlers named by `image.unwind_handlers()`. Handler routines are
// identified by name (import or symbol) when possible, otherwise by the
// shape of their data. FH3 continuations are not included: they are only
// known by lifting the catch funclet (see discover_program).
std::vector<ExceptionHandler> exception_handlers(const image::BinaryImage &image);

} // namespace taroo::discover
