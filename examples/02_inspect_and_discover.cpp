// Example 02: Load a binary image, discover functions and jump tables, and
// recover native C-style signatures using taroo::Pipeline.
//
// Usage: 02_inspect_and_discover <binary-path>

#include "taroo/pipeline.hpp"

#include <print>

int main(int argc, char **argv) {
    if (argc < 2) {
        std::println(stderr, "usage: {} <binary-path>", argv[0]);
        return 2;
    }

    auto pipe = taroo::Pipeline::load_file(argv[1]);
    if (!pipe) {
        std::println(stderr, "load failed: {}", pipe.error().message);
        return 1;
    }

    const taroo::image::BinaryImage &img = pipe->image();
    std::println("{}: {} {} (base={:#x}, {} segments, {} exports)", img.name(),
                 taroo::image::to_string(img.format()), taroo::to_string(img.arch()),
                 img.image_base(), img.segments().size(), img.exports().size());

    auto program = pipe->discover();
    if (!program) {
        std::println(stderr, "discover failed: {}", program.error().message);
        return 1;
    }
    auto facts = pipe->analyze();
    if (!facts) {
        std::println(stderr, "analyze failed: {}", facts.error().message);
        return 1;
    }

    std::println("Discovered {} functions, {} strings:", (*facts)->functions.size(), (*facts)->strings.size());
    for (const auto &[entry, fn] : (*facts)->functions) {
        std::println("  {:#x}  {:<24}  insns={:<4}  frame={:<4}  {}", entry, fn.name,
                     fn.instructions, fn.frame_bytes, fn.prototype);
    }
    return 0;
}
