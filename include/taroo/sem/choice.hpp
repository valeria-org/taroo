#pragma once

// Deterministic resolution of archsem CHOICE nodes (architecturally
// unspecified values such as undefined flags). Shared by the LLVM translator
// and the differential tester's reference machine so both pick the same value.

#include <archsem.h>

#include <cstdint>
#include <vector>

namespace taroo::sem {

// The canonical resolution of an architectural choice: the smallest value
// its domain allows (FINITE: the first listed value; RANGE: min; MASKED: the
// known-one bits; ANY: zero). Deterministic, so taroo's lowering and a
// reference machine's choice handler can agree on it. Little-endian 64-bit
// limbs, at least one; bits at or above request.bits are cleared.
std::vector<std::uint64_t> canonical_choice(const archsem_choice_request &request);

} // namespace taroo::sem
