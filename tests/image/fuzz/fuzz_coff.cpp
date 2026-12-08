// libFuzzer harness targeting the PE/COFF loader (src/image/coff.cpp).

#include "fuzz_common.hpp"

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t *data, std::size_t size) {
    // Reject non-MZ inputs immediately so libFuzzer focuses mutations on PE
    // headers, sections, imports, delay-imports, exports, relocs, and .pdata.
    if (size < 2 || data[0] != 'M' || data[1] != 'Z') return 0;
    taroo::fuzz::fuzz_load(data, size, "fuzz.pe");
    return 0;
}
