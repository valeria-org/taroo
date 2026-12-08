// libFuzzer harness targeting the Mach-O (and universal) loader (src/image/macho.cpp).

#include "fuzz_common.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t *data, std::size_t size) {
    // Accept 64-bit Mach-O (FE ED FA CF / CF FA ED FE) and universal/fat
    // binaries (CA FE BA BE / BE BA FE CA / CA FE BA BF / BF BA FE CA).
    if (size < 4) return 0;
    const std::uint32_t magic = static_cast<std::uint32_t>(data[0]) |
                                (static_cast<std::uint32_t>(data[1]) << 8) |
                                (static_cast<std::uint32_t>(data[2]) << 16) |
                                (static_cast<std::uint32_t>(data[3]) << 24);
    const bool is_macho = magic == 0xfeedfacfu || magic == 0xcffaedfeu ||
                          magic == 0xcafebabeu || magic == 0xbebafecau ||
                          magic == 0xcafebabfu || magic == 0xbfbafecau;
    if (!is_macho) return 0;
    taroo::fuzz::fuzz_load(data, size, "fuzz.macho");
    // For universal binaries, also exercise explicit architecture slice selection.
    if (magic == 0xcafebabeu || magic == 0xbebafecau ||
        magic == 0xcafebabfu || magic == 0xbfbafecau) {
        taroo::fuzz::fuzz_load(data, size, "fuzz.macho.x64", {.arch = taroo::Arch::X86_64});
        taroo::fuzz::fuzz_load(data, size, "fuzz.macho.a64", {.arch = taroo::Arch::AArch64});
    }
    return 0;
}
