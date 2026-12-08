// Canonical (smallest allowed) value for an archsem CHOICE request. Used by
// lift/translator.cpp when lowering a CHOICE node and by testing/difftest.cpp
// as the reference machine's choice handler, so both agree.

#include "taroo/sem/choice.hpp"

#include <algorithm>

namespace taroo::sem {
namespace {
constexpr std::size_t kLimbBits = 64; // archsem passes wide values as 64-bit limbs
} // namespace

std::vector<std::uint64_t> canonical_choice(const archsem_choice_request &request) {
    std::size_t limbs = std::max<std::size_t>(1, (request.bits + kLimbBits - 1) / kLimbBits);
    std::vector<std::uint64_t> out(limbs, 0);
    auto copy = [&](const std::uint64_t *from) {
        if (from != nullptr)
            std::copy_n(from, std::min<std::size_t>(limbs, request.limb_count), out.begin());
    };
    switch (request.domain) {
    case ARCHSEM_CHOICE_DOMAIN_FINITE:
        if (request.value_count > 0 && request.values != nullptr) copy(request.values[0]);
        break;
    case ARCHSEM_CHOICE_DOMAIN_RANGE: copy(request.min); break;
    case ARCHSEM_CHOICE_DOMAIN_MASKED: copy(request.known_one); break;
    default: break;
    }
    // Clear the bits of the top limb above the requested width.
    if (request.bits % kLimbBits != 0)
        out.back() &= (std::uint64_t{1} << (request.bits % kLimbBits)) - 1;
    return out;
}

} // namespace taroo::sem
