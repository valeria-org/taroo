#pragma once

// The project-wide error type. Every fallible taroo API returns Result<T>
// (std::expected<T, Error>) instead of throwing; an Error carries a coarse
// ErrorCode for callers to branch on and a human-readable message.

#include <expected>
#include <string>
#include <string_view>
#include <utility>

namespace taroo {

enum class ErrorCode {
    InvalidArgument, // the caller passed something unusable (bad option, wrong arch, ...)
    DecodeFailed,    // input bytes do not parse (malformed file, undecodable instruction)
    Unsupported,     // valid input that taroo does not handle (format, machine, instruction)
    LiftFailed,      // the input decoded but could not be translated to IR
    Incomplete,      // work stopped early: a budget ran out or a required input is missing
    Internal,        // a taroo bug or broken invariant
    Io,              // reading or writing a file failed
};

// Stable kebab-case name, e.g. "decode-failed".
std::string_view to_string(ErrorCode code) noexcept;

// An error code plus a message meant for the user.
struct Error {
    ErrorCode code = ErrorCode::Internal;
    std::string message;

    Error() = default;
    Error(ErrorCode c, std::string msg) : code(c), message(std::move(msg)) {}
};

// The return type of every fallible API.
template <class T>
using Result = std::expected<T, Error>;

// Builds the error alternative of a Result: `return make_error(ErrorCode::Io, "...");`.
inline std::unexpected<Error> make_error(ErrorCode code, std::string message) {
    return std::unexpected<Error>(std::in_place, code, std::move(message));
}

} // namespace taroo
