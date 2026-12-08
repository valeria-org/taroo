#pragma once

// Shared command-line option parsing, numeric/byte helpers, and binary image
// loading utilities used across all taroo CLI subcommands.

#include "taroo/core/arch.hpp"
#include "taroo/discover/program.hpp"
#include "taroo/image/loader.hpp"

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace taroo::cli {

enum class OptionKind {
    Flag,  // standalone boolean option (e.g. --raw)
    Value, // option taking a value (--opt val or --opt=val)
};

struct OptionSpec {
    std::string_view name = {};
    OptionKind kind = OptionKind::Flag;
    std::string_view alias = {};
};

struct ParseResult {
    bool help_requested = false;
    std::vector<std::string_view> positionals;
    std::vector<std::pair<std::string_view, std::string_view>> options;
    std::string error;

    bool has(std::string_view name) const;
    std::optional<std::string_view> value(std::string_view name) const;
    std::vector<std::string_view> values(std::string_view name) const;
};

// Parses options (--opt val, --opt=val, and boolean flags) in any order along
// with positional arguments. Recognizes --help / -h and '--' end-of-options.
ParseResult parse_args(std::span<char *const> raw_args,
                       std::span<const OptionSpec> specs = {},
                       bool unknown_as_positional = false);

// Prints command help to stdout and returns 0.
int print_help(std::string_view usage_text);

// Prints an optional error message and command usage to stderr and returns 2.
int usage_error(std::string_view usage_text, std::string_view message = {});

// Parses a hexadecimal uint64 with optional 0x/0X prefix.
std::optional<std::uint64_t> parse_hex(std::string_view text);

// Parses an unsigned 64-bit integer in decimal, or in hex when allow_hex is
// true and `text` starts with 0x/0X.
std::optional<std::uint64_t> parse_u64(std::string_view text, bool allow_hex = true);

// Parses a whole token in decimal; rejects empty tokens, signs, trailing
// characters, and out-of-range values.
template <class T>
std::optional<T> parse_decimal(std::string_view text) {
    if (text.empty() || text.front() == '+' || text.front() == '-') return std::nullopt;
    T value{};
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{} || end != text.data() + text.size()) return std::nullopt;
    return value;
}

// Parses a decimal unsigned integer constrained to [low, high].
bool parse_bounded_unsigned(std::string_view opt_name, std::string_view text, unsigned low,
                            unsigned high, unsigned &out, std::string &error);

// Appends one or more hex-encoded bytes ("48" or "4801d8") to `out`.
bool append_bytes(std::string_view token, std::vector<std::uint8_t> &out);

// Parses a CLI architecture name (delegates to taroo::parse_arch).
std::optional<taroo::Arch> parse_arch(std::string_view text);

// Parsed arguments for commands whose primary input is a binary image file.
struct FileArgs {
    std::string path;
    taroo::image::LoadOptions options;
    std::vector<std::string_view> rest;
    ParseResult parsed;

    bool has(std::string_view flag) const { return parsed.has(flag); }
    std::optional<std::string_view> value(std::string_view name) const { return parsed.value(name); }
    std::vector<std::string_view> values(std::string_view name) const { return parsed.values(name); }
};

struct FileParseOutcome {
    bool help_requested = false;
    std::optional<FileArgs> args = std::nullopt;
    std::string error = {};
};

// Parses arguments for image-loading commands, automatically supporting
// --arch <arch> and --no-eh-frame in addition to `extra_specs`.
FileParseOutcome parse_file_args(std::span<char *const> raw_args,
                                 std::span<const OptionSpec> extra_specs = {});

// Loads the binary image described by `args`, printing diagnostics to stderr on failure.
std::optional<taroo::image::BinaryImage> load_or_report(const FileArgs &args);

// Runs program discovery on `image` (honoring --extent-scan), reporting errors to stderr.
std::optional<taroo::discover::Program> discover_or_report(const taroo::image::BinaryImage &image,
                                                           const FileArgs &args);

// Resolves a 0x-prefixed hex address, symbol/export name, or bare hex address.
std::optional<std::uint64_t> resolve_address(const taroo::image::BinaryImage &image,
                                             std::string_view text);

// Parses a single `<reg>=<hex>` assignment.
std::optional<std::pair<std::string, std::uint64_t>>
parse_register_assignment(std::string_view item);

// Collects register values from every `--set <reg>=<hex>[,...]` option in
// `args`. Malformed items are ignored; the first value for a register wins.
std::map<std::string, std::uint64_t> parse_register_assignments(const FileArgs &args);

// Writes `contents` to `path` ("-" writes to stdout), reporting I/O errors to stderr.
bool write_file(const std::string &path, std::string_view contents);

} // namespace taroo::cli
