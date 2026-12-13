// Example 04: Recover a VM-protected function's guest control-flow graph with
// taroo::devirt and print its DOT graph and JSON summary.
//
// Usage: 04_devirt_region <binary-path> [export-name]

#include "taroo/devirt/explore.hpp"
#include "taroo/devirt/export.hpp"
#include "taroo/devirt/guest_cfg.hpp"
#include "taroo/devirt/lift.hpp"
#include "taroo/image/loader.hpp"

#include <llvm/IR/LLVMContext.h>

#include <cstdint>
#include <print>
#include <string_view>

int main(int argc, char **argv) {
    if (argc < 2) {
        std::println(stderr, "usage: {} <binary-path> [export-name]", argv[0]);
        return 2;
    }
    if (!taroo::devirt::symbolic_evaluation_available()) {
        std::println(stderr, "Guest CFG recovery requires TAROO_WITH_BITWRIGHT=ON for indexed branches.");
        return 77;
    }
    const std::string_view entry_name = argc >= 3 ? argv[2] : "vmflow_branch";

    auto image = taroo::image::load_file(argv[1]);
    if (!image) {
        std::println(stderr, "load failed: {}", image.error().message);
        return 1;
    }

    std::uint64_t entry = 0;
    for (const auto &exp : image->exports())
        if (exp.name == entry_name) entry = exp.address;
    if (entry == 0) {
        std::println(stderr, "export '{}' not found", entry_name);
        return 1;
    }

    auto lifter = taroo::sem::Lifter::create(image->arch());
    if (!lifter) {
        std::println(stderr, "lifter failed: {}", lifter.error().message);
        return 1;
    }

    llvm::LLVMContext ctx;
    taroo::lift::StateLayout layout(ctx, taroo::arch::RegisterFile::get(image->arch()));
    taroo::devirt::GuestRecoveryOptions opts;
    opts.eval.registers = taroo::devirt::concrete_registers(layout, {{"rsp", 0x7ffe0008ull}});

    taroo::devirt::NativeHandlerCache cache(*lifter, *image, opts.region, opts.max_cached_handlers);
    auto cfg = taroo::devirt::recover_guest_cfg(
        [&](auto at, auto &state, const auto &eval) { return cache.evaluate(at, state, eval); },
        *image, entry, taroo::devirt::ByteStore(&*image), opts);
    if (!cfg) {
        std::println(stderr, "recover_guest_cfg failed: {}", cfg.error().message);
        return 1;
    }

    std::println("Recovered guest CFG for '{}' ({:#x}): {} instructions, {} blocks, complete={}",
                 entry_name, entry, cfg->instructions.size(), cfg->blocks.size(),
                 cfg->exploration_complete ? "yes" : "no");
    std::println("\n=== DOT ===\n{}", taroo::devirt::guest_cfg_dot(*cfg));
    std::println("=== JSON ===\n{}", taroo::devirt::guest_cfg_json(*cfg));
    return cfg->exploration_complete ? 0 : 1;
}
