#pragma once

// The LLVM module lifted code goes into: the guest's target triple and the
// fixed data layout StateLayout's offsets are computed under.

#include "taroo/core/arch.hpp"

#include <memory>
#include <string_view>

namespace llvm {
class LLVMContext;
class Module;
} // namespace llvm

namespace taroo::lift {

// An empty LLVM module prepared to receive lifted code for `guest`.
std::unique_ptr<llvm::Module> create_module(llvm::LLVMContext &context, std::string_view name,
                                            Arch guest);

// The LLVM target triple describing the guest architecture.
std::string_view guest_triple(Arch guest) noexcept;

} // namespace taroo::lift
