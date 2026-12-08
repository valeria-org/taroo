#include "taroo/devirt/eval.hpp"
#include <gtest/gtest.h>
#include <array>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

using taroo::devirt::ByteStore;

TEST(DevirtSourcePool, SnapshotsShareImmutableStringsButKeepIndependentProvenance) {
    ByteStore original;
    const std::string reason(256, 'a'); // heap-owned before and after a snapshot
    original.forget(0x1000, 8, reason);
    const auto view = original.source(0x1000);
    auto left = original;
    auto right = original;
    EXPECT_EQ(left.source(0x1000).data(), view.data());
    EXPECT_EQ(right.source(0x1000).data(), view.data());
    left.forget(0x1000, 8, "left-only reason");
    right.write(0x1000, 8, 42);
    EXPECT_EQ(original.source(0x1000), reason);
    EXPECT_EQ(left.source(0x1000), "left-only reason");
    EXPECT_TRUE(right.source(0x1000).empty());
    EXPECT_EQ(right.read(0x1000, 8), 42u);
    EXPECT_FALSE(original.read(0x1000, 8));
    EXPECT_EQ(view, reason);
    EXPECT_EQ(original.symbolic_node_count(), 0u);
    EXPECT_EQ(left.symbolic_node_count(), 0u);
    EXPECT_EQ(right.symbolic_node_count(), 0u);
}

TEST(DevirtSourcePool, ViewsAndInternedIdentitySurviveAppendsAndSemanticRestart) {
    ByteStore memory;
    memory.forget(0x1000, 8, "short"); // exercise in-string character storage too
    const auto view = memory.source(0x1000);
    auto sibling = memory;
    for (unsigned i = 0; i < 4096; ++i)
        sibling.forget(0x2000, 8, "temporary provenance " + std::to_string(i));
    sibling.forget(0x2000, 8, view);
    EXPECT_EQ(sibling.source(0x2000).data(), view.data());
    EXPECT_EQ(memory.source(0x1000).data(), view.data());
    EXPECT_EQ(view, "short");
    llvm::KnownBits bits(64);
    bits.Zero = llvm::APInt(64, 0xff);
    memory.write_bits(0x1000, bits, "partial value");
    EXPECT_EQ(memory.read(0x1000, 1), 0u);
    EXPECT_TRUE(memory.source(0x1000).empty());
    EXPECT_EQ(memory.source(0x1001), "partial value");
    EXPECT_EQ(sibling.source(0x1000), "short");
    if (taroo::devirt::symbolic_evaluation_available()) {
        const auto guards = memory.begin_semantic_block();
        EXPECT_TRUE(guards.empty());
        EXPECT_EQ(memory.source(0x1001), "partial value");
        EXPECT_EQ(memory.read_bits(0x1000, 8).Zero.getZExtValue(), 0xffu);
    }
    EXPECT_EQ(view, "short");
    ByteStore moved = std::move(sibling);
    EXPECT_EQ(moved.source(0x2000).data(), view.data());
    EXPECT_EQ(moved.source(0x1000), "short");
}

TEST(DevirtSourcePool, ConcurrentSiblingAppendsPreserveViewsAndLocalByteMaps) {
    ByteStore original;
    original.forget(0x1000, 8, "immutable seed");
    const auto view = original.source(0x1000);
    std::array<ByteStore, 4> siblings{original, original, original, original};
    std::array<std::jthread, 4> workers;
    for (unsigned worker = 0; worker < workers.size(); ++worker)
        workers[worker] = std::jthread([&, worker] {
            for (unsigned i = 0; i < 512; ++i) {
                const auto source = "worker " + std::to_string(worker) + " step " + std::to_string(i);
                siblings[worker].forget(0x2000, 8, source);
            }
        });
    for (auto &worker : workers) worker.join();
    for (unsigned i = 0; i < siblings.size(); ++i) {
        EXPECT_EQ(siblings[i].source(0x2000), "worker " + std::to_string(i) + " step 511");
        EXPECT_EQ(siblings[i].source(0x1000).data(), view.data());
        EXPECT_EQ(siblings[i].symbolic_node_count(), 0u);
    }
    EXPECT_TRUE(original.source(0x2000).empty());
    EXPECT_EQ(view, "immutable seed");
}

TEST(DevirtSourcePool, HistoricalProvenanceCopyMicrofixture) {
    constexpr unsigned histories = 4096, copies = 512;
    ByteStore memory;
    std::vector<std::string> legacy;
    for (unsigned i = 0; i < histories; ++i) {
        auto reason = std::string(128, 'p') + std::to_string(i);
        memory.forget(0x1000, 8, reason);
        legacy.push_back(std::move(reason));
    }
    const auto current = memory.source(0x1000);
    const auto new_start = std::chrono::steady_clock::now();
    std::size_t new_bytes = 0;
    for (unsigned i = 0; i < copies; ++i) {
        auto snapshot = memory;
        new_bytes += snapshot.source(0x1000).size();
        EXPECT_EQ(snapshot.source(0x1000).data(), current.data());
    }
    const auto new_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-new_start).count();
    const auto old_start = std::chrono::steady_clock::now();
    std::size_t old_bytes = 0;
    for (unsigned i = 0; i < copies; ++i) {
        // Exact legacy provenance vector copy. It excludes the extra ByteStore
        // maps copied by both implementations and is a fixture, not corpus data.
        auto snapshot = legacy;
        old_bytes += snapshot.back().size();
    }
    const auto old_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-old_start).count();
    EXPECT_EQ(old_bytes, new_bytes);
    EXPECT_EQ(memory.symbolic_node_count(), 0u);
    RecordProperty("historical_strings", histories);
    RecordProperty("snapshot_copies", copies);
    RecordProperty("legacy_provenance_copy_ms", std::to_string(old_ms));
    RecordProperty("new_full_bytestore_copy_ms", std::to_string(new_ms));
    // Performance is reported without a brittle timing threshold.
}
