// Names for the supported architectures and parsing of the spellings users
// type (see taroo/core/arch.hpp).

#include "taroo/core/arch.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <string>

namespace taroo {

std::string_view to_string(Arch arch) noexcept {
    switch (arch) {
    case Arch::X86_64: return "x86-64";
    case Arch::AArch64: return "aarch64";
    }
    return "unknown";
}

std::optional<Arch> parse_arch(std::string_view name) noexcept {
    std::string lower(name);
    std::ranges::transform(lower, lower.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    struct Alias {
        std::string_view name;
        Arch arch;
    };
    static constexpr std::array aliases{
        Alias{"x86-64", Arch::X86_64}, Alias{"x86_64", Arch::X86_64}, Alias{"x64", Arch::X86_64},
        Alias{"amd64", Arch::X86_64},  Alias{"aarch64", Arch::AArch64},
        Alias{"arm64", Arch::AArch64},
    };
    for (const Alias &alias : aliases)
        if (alias.name == lower) return alias.arch;
    return std::nullopt;
}

} // namespace taroo
