// Display names for ErrorCode (see taroo/core/error.hpp).

#include "taroo/core/error.hpp"

namespace taroo {

std::string_view to_string(ErrorCode code) noexcept {
    switch (code) {
    case ErrorCode::InvalidArgument: return "invalid-argument";
    case ErrorCode::DecodeFailed: return "decode-failed";
    case ErrorCode::Unsupported: return "unsupported";
    case ErrorCode::LiftFailed: return "lift-failed";
    case ErrorCode::Incomplete: return "incomplete";
    case ErrorCode::Internal: return "internal";
    case ErrorCode::Io: return "io";
    }
    return "unknown";
}

} // namespace taroo
