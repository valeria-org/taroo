// Implementation of shared taroo CLI option parsing, value parsing, image
// loading, and file-writing helpers.

#include "args.hpp"

#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <cstdio>
#include <format>
#include <print>
#include <system_error>

namespace taroo::cli {

bool ParseResult::has(std::string_view name) const {
    return std::ranges::any_of(options, [&](const auto &entry) { return entry.first == name; });
}

std::optional<std::string_view> ParseResult::value(std::string_view name) const {
    for (auto it = options.rbegin(); it != options.rend(); ++it)
        if (it->first == name) return it->second;
    return std::nullopt;
}

std::vector<std::string_view> ParseResult::values(std::string_view name) const {
    std::vector<std::string_view> result;
    for (const auto &[opt, val] : options)
        if (opt == name) result.push_back(val);
    return result;
}

ParseResult parse_args(std::span<char *const> raw_args,
                       std::span<const OptionSpec> specs,
                       bool unknown_as_positional) {
    ParseResult out;
    bool after_double_dash = false;
    for (std::size_t i = 0; i < raw_args.size(); ++i) {
        std::string_view arg = raw_args[i];
        if (after_double_dash) {
            out.positionals.push_back(arg);
            continue;
        }
        if (arg == "--") {
            after_double_dash = true;
            continue;
        }
        if (arg == "--help" || arg == "-h") {
            out.help_requested = true;
            return out;
        }
        if (arg.starts_with('-') && arg.size() > 1) {
            const std::size_t eq = arg.find('=');
            const std::string_view name = arg.substr(0, eq);
            const OptionSpec *matched = nullptr;
            for (const auto &spec : specs) {
                if (spec.name == name || (!spec.alias.empty() && spec.alias == name)) {
                    matched = &spec;
                    break;
                }
            }
            if (!matched) {
                if (unknown_as_positional) {
                    out.positionals.push_back(arg);
                    continue;
                }
                out.error = std::format("unknown option '{}'", name);
                return out;
            }
            if (matched->kind == OptionKind::Flag) {
                if (eq != std::string_view::npos) {
                    out.error = std::format("option '{}' does not take a value", name);
                    return out;
                }
                out.options.emplace_back(matched->name, std::string_view{});
            } else {
                if (eq != std::string_view::npos) {
                    out.options.emplace_back(matched->name, arg.substr(eq + 1));
                } else {
                    if (i + 1 >= raw_args.size()) {
                        out.error = std::format("option '{}' requires a value", name);
                        return out;
                    }
                    out.options.emplace_back(matched->name, std::string_view(raw_args[++i]));
                }
            }
            continue;
        }
        out.positionals.push_back(arg);
    }
    return out;
}

int print_help(std::string_view usage_text) {
    std::println("{}", usage_text);
    return 0;
}

int usage_error(std::string_view usage_text, std::string_view message) {
    if (!message.empty()) std::println(stderr, "error: {}", message);
    std::println(stderr, "{}", usage_text);
    return 2;
}

std::optional<std::uint64_t> parse_hex(std::string_view text) {
    if (text.starts_with("0x") || text.starts_with("0X")) text.remove_prefix(2);
    if (text.empty()) return std::nullopt;
    std::uint64_t value = 0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value, 16);
    if (ec != std::errc{} || end != text.data() + text.size()) return std::nullopt;
    return value;
}

std::optional<std::uint64_t> parse_u64(std::string_view text, bool allow_hex) {
    int base = 10;
    if (allow_hex && (text.starts_with("0x") || text.starts_with("0X"))) {
        text.remove_prefix(2);
        base = 16;
    }
    if (text.empty()) return std::nullopt;
    std::uint64_t value = 0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value, base);
    if (ec != std::errc{} || end != text.data() + text.size()) return std::nullopt;
    return value;
}

bool parse_bounded_unsigned(std::string_view opt_name, std::string_view text, unsigned low,
                            unsigned high, unsigned &out, std::string &error) {
    auto value = parse_decimal<unsigned>(text);
    if (!value || *value < low || *value > high) {
        error = std::format("{} requires a decimal integer in {}..{}", opt_name, low, high);
        return false;
    }
    out = *value;
    return true;
}

bool append_bytes(std::string_view token, std::vector<std::uint8_t> &out) {
    if (token.empty() || token.size() % 2 != 0) return false;
    for (std::size_t i = 0; i < token.size(); i += 2) {
        std::uint8_t byte = 0;
        const auto part = token.substr(i, 2);
        const auto [end, ec] = std::from_chars(part.data(), part.data() + part.size(), byte, 16);
        if (ec != std::errc{} || end != part.data() + part.size()) return false;
        out.push_back(byte);
    }
    return true;
}

std::optional<taroo::Arch> parse_arch(std::string_view text) {
    return taroo::parse_arch(text);
}

FileParseOutcome parse_file_args(std::span<char *const> raw_args,
                                 std::span<const OptionSpec> extra_specs) {
    std::vector<OptionSpec> specs;
    specs.reserve(extra_specs.size() + 2);
    specs.assign(extra_specs.begin(), extra_specs.end());
    auto has_spec = [&](std::string_view name) {
        return std::ranges::any_of(specs, [&](const OptionSpec &s) { return s.name == name; });
    };
    if (!has_spec("--arch")) specs.push_back({"--arch", OptionKind::Value});
    if (!has_spec("--no-eh-frame")) specs.push_back({"--no-eh-frame", OptionKind::Flag});

    ParseResult parsed = parse_args(raw_args, specs);
    if (parsed.help_requested) return {.help_requested = true};
    if (!parsed.error.empty()) return {.error = std::move(parsed.error)};

    FileArgs out;
    if (auto arch_name = parsed.value("--arch")) {
        auto arch = parse_arch(*arch_name);
        if (!arch) return {.error = std::format("unknown architecture '{}'", *arch_name)};
        out.options.arch = *arch;
    }
    if (parsed.has("--no-eh-frame")) out.options.unwind_seeds = false;

    if (parsed.positionals.empty()) return {.error = "missing input file"};
    out.path = std::string(parsed.positionals.front());
    out.rest.assign(parsed.positionals.begin() + 1, parsed.positionals.end());
    out.parsed = std::move(parsed);
    return {.args = std::move(out)};
}

std::optional<taroo::image::BinaryImage> load_or_report(const FileArgs &args) {
    auto image = taroo::image::load_file(args.path, args.options);
    if (!image) {
        std::println(stderr, "error: {}: {}", taroo::to_string(image.error().code),
                     image.error().message);
        return std::nullopt;
    }
    return std::move(*image);
}

std::optional<taroo::discover::Program> discover_or_report(const taroo::image::BinaryImage &image,
                                                           const FileArgs &args) {
    taroo::discover::DiscoveryOptions options;
    options.jump_tables.extent_scan = args.has("--extent-scan");
    auto program = taroo::discover::discover_program(image, options);
    if (!program) {
        std::println(stderr, "error: {}", program.error().message);
        return std::nullopt;
    }
    return std::move(*program);
}

std::optional<std::uint64_t> resolve_address(const taroo::image::BinaryImage &image,
                                             std::string_view text) {
    if (text.starts_with("0x") || text.starts_with("0X")) return parse_hex(text);
    for (const auto &symbol : image.symbols())
        if (symbol.name == text) return symbol.address;
    if (const auto *exp = image.export_named(text); exp && exp->address) return exp->address;
    return parse_hex(text);
}

std::optional<std::pair<std::string, std::uint64_t>>
parse_register_assignment(std::string_view item) {
    const std::size_t eq = item.find('=');
    if (eq == std::string_view::npos || eq == 0) return std::nullopt;
    auto value = parse_hex(item.substr(eq + 1));
    if (!value) return std::nullopt;
    return std::pair{std::string(item.substr(0, eq)), *value};
}

std::map<std::string, std::uint64_t> parse_register_assignments(const FileArgs &args) {
    std::map<std::string, std::uint64_t> by_name;
    for (std::string_view list : args.values("--set")) {
        while (!list.empty()) {
            const std::size_t comma = list.find(',');
            const std::string_view item = list.substr(0, comma);
            if (auto parsed = parse_register_assignment(item))
                by_name.emplace(std::move(parsed->first), parsed->second);
            if (comma == std::string_view::npos) break;
            list.remove_prefix(comma + 1);
        }
    }
    return by_name;
}

bool write_file(const std::string &path, std::string_view contents) {
    std::error_code error;
    llvm::raw_fd_ostream out(path, error);
    if (error) {
        std::println(stderr, "error: {}: {}", path, error.message());
        return false;
    }
    out << contents;
    // Surface write errors here: raw_fd_ostream's destructor treats an
    // unchecked error as fatal. flush(), not close(): "-" is stdout, which
    // the stream does not own.
    out.flush();
    if (out.has_error()) {
        std::println(stderr, "error: {}: {}", path, out.error().message());
        out.clear_error();
        return false;
    }
    return true;
}

} // namespace taroo::cli
