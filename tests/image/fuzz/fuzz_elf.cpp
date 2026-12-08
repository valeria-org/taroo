// libFuzzer harness targeting the ELF loader (src/image/elf.cpp).

#include "fuzz_common.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t *data, std::size_t size) {
    // Reject non-ELF inputs immediately so libFuzzer focuses mutations on ELF
    // headers, program/section headers, dynamic tables, relocations, and eh_frame.
    if (size < 4 || data[0] != 0x7f || data[1] != 'E' || data[2] != 'L' || data[3] != 'F')
        return 0;
    taroo::fuzz::fuzz_load(data, size, "fuzz.elf");
    return 0;
}
