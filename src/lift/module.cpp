// Creating modules for lifted code (see taroo/lift/module.hpp).

#include "taroo/lift/module.hpp"
#include "taroo/lift/state.hpp"

#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/TargetParser/Triple.h>

namespace taroo::lift {

std::string_view guest_triple(Arch guest) noexcept {
    switch (guest) {
    case Arch::X86_64: return "x86_64-unknown-unknown";
    case Arch::AArch64: return "aarch64-unknown-unknown";
    }
    return "unknown-unknown-unknown";
}

std::unique_ptr<llvm::Module> create_module(llvm::LLVMContext &context, std::string_view name,
                                            Arch guest) {
    auto module = std::make_unique<llvm::Module>(llvm::StringRef(name.data(), name.size()),
                                                 context);
    std::string_view triple = guest_triple(guest);
    module->setTargetTriple(llvm::Triple(llvm::StringRef(triple.data(), triple.size())));
    std::string_view layout = guest_data_layout();
    module->setDataLayout(llvm::StringRef(layout.data(), layout.size()));
    return module;
}

} // namespace taroo::lift
