#include "taroo/devirt/eval.hpp"
#include "taroo/devirt/paged_byte_map.hpp"
#include <gtest/gtest.h>
#include <chrono>
#include <map>
#include <random>
#include <vector>

using taroo::devirt::ByteStore;
using taroo::devirt::detail::PagedByteMap;

namespace {
using Map = PagedByteMap<std::uint64_t>;
using Reference = std::map<std::uint64_t, std::uint64_t>;
void compare(const Map &actual, const Reference &expected, std::uint64_t probe) {
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_EQ(actual.empty(), expected.empty());
    const Reference observed(actual.begin(), actual.end());
    EXPECT_EQ(observed, expected);
    const auto found = actual.find(probe), lower = actual.lower_bound(probe);
    const auto ref_found = expected.find(probe), ref_lower = expected.lower_bound(probe);
    EXPECT_EQ(found == actual.end(), ref_found == expected.end());
    EXPECT_EQ(actual.contains(probe), expected.contains(probe));
    if (found != actual.end() && ref_found != expected.end()) EXPECT_EQ(found->second, ref_found->second);
    ASSERT_EQ(lower == actual.end(), ref_lower == expected.end());
    if (lower != actual.end()) {
        EXPECT_EQ(lower->first, ref_lower->first);
        EXPECT_EQ(lower->second, ref_lower->second);
        auto advanced = lower;
        const auto previous = advanced++;
        EXPECT_EQ(previous, lower);
        auto ref_advanced = ref_lower; ++ref_advanced;
        ASSERT_EQ(advanced == actual.end(), ref_advanced == expected.end());
        if (advanced != actual.end()) EXPECT_EQ(advanced->first, ref_advanced->first);
    }
}
struct Counted {
    std::uint64_t value = 0;
    static inline unsigned copies = 0;
    Counted() = default;
    explicit Counted(std::uint64_t value) : value(value) {}
    Counted(const Counted &other) : value(other.value) { ++copies; }
    Counted &operator=(const Counted &other) { value = other.value; ++copies; return *this; }
    Counted(Counted &&) = default;
    Counted &operator=(Counted &&) = default;
};
}

TEST(DevirtPagedByteMap, SeededRandomOperationsAndForksMatchIndependentStdMap) {
    std::mt19937_64 rng(0x53f70a810c82ed31);
    const std::uint64_t edges[]{0, 1, 62, 63, 64, 65, 127, 128, UINT64_MAX - 64,
        UINT64_MAX - 63, UINT64_MAX - 1, UINT64_MAX};
    std::vector<Map> maps(1);
    std::vector<Reference> references(1);
    for (unsigned step = 0; step != 12000; ++step) {
        const auto which = rng() % maps.size();
        const auto address = step % 3 == 0 ? edges[rng() % std::size(edges)] :
            step % 3 == 1 ? rng() % 8192 : rng();
        SCOPED_TRACE(step);
        switch (rng() % 12) {
        case 0: case 1: case 2: case 3: {
            const auto value = rng();
            const auto assigned = maps[which].insert_or_assign(address, value);
            const auto reference = references[which].insert_or_assign(address, value);
            EXPECT_EQ(assigned.second, reference.second);
            EXPECT_EQ(assigned.first->first, reference.first->first);
            EXPECT_EQ(assigned.first->second, reference.first->second);
            break;
        }
        case 4: {
            const auto value = rng(); maps[which][address] = value; references[which][address] = value; break;
        }
        case 5: case 6: EXPECT_EQ(maps[which].erase(address), references[which].erase(address)); break;
        case 7:
            EXPECT_EQ(static_cast<std::uint64_t>(maps[which][address]), references[which][address]); break;
        case 8:
            if (maps.size() < 16) { maps.push_back(maps[which]); references.push_back(references[which]); }
            else {
                const auto destination = rng() % maps.size();
                maps[destination] = maps[which]; references[destination] = references[which];
            }
            break;
        case 9:
            if (step % 19 == 0) { maps[which].clear(); references[which].clear(); }
            break;
        case 10: {
            Map moved(std::move(maps[which]));
            EXPECT_TRUE(maps[which].empty());
            EXPECT_EQ(maps[which].begin(), maps[which].end());
            maps[which] = std::move(moved);
            EXPECT_TRUE(moved.empty());
            break;
        }
        default: break;
        }
        compare(maps[which], references[which], address);
        const auto sibling = rng() % maps.size();
        compare(maps[sibling], references[sibling], rng());
        if (step % 500 == 0)
            for (std::size_t i = 0; i < maps.size(); ++i) compare(maps[i], references[i], UINT64_MAX);
    }
}

TEST(DevirtPagedByteMap, FullAddressRangeAndPageHolesStayOrdered) {
    Map map;
    Reference reference;
    const std::uint64_t addresses[]{0, 63, 64, 128, 0x8000000000000000ull, UINT64_MAX - 63, UINT64_MAX};
    for (auto address : addresses) { map[address] = address; reference[address] = address; }
    for (auto address : addresses) {
        compare(map, reference, address);
        if (address != UINT64_MAX) compare(map, reference, address + 1);
    }
    EXPECT_EQ(map.erase(64), reference.erase(64));
    compare(map, reference, 64);
    EXPECT_EQ(map.erase(UINT64_MAX), reference.erase(UINT64_MAX));
    compare(map, reference, UINT64_MAX);
    EXPECT_EQ(map.erase(UINT64_MAX - 63), reference.erase(UINT64_MAX - 63));
    compare(map, reference, UINT64_MAX - 63);
    Map other{{0, 0}, {63, 63}};
    EXPECT_EQ((map <=> other) > 0, (reference <=> Reference{{0, 0}, {63, 63}}) > 0);
}

TEST(DevirtPagedByteMap, RetainedAssignmentsAndReadViewsCannotWriteIntoSiblingPages) {
    Map original{{63, 1}, {64, 2}, {UINT64_MAX, 3}};
    auto assignment = original[63];
    const auto &read_view = original.find(64)->second;
    const auto sibling = original;
    assignment = 17;
    original[64] = 23;
    original.erase(UINT64_MAX);
    EXPECT_EQ(sibling.find(63)->second, 1u);
    EXPECT_EQ(sibling.find(64)->second, 2u);
    EXPECT_EQ(sibling.find(UINT64_MAX)->second, 3u);
    EXPECT_EQ(read_view, 2u);
    EXPECT_EQ(original.find(63)->second, 17u);
    EXPECT_EQ(original.find(64)->second, 23u);
    static_assert(std::is_const_v<std::remove_reference_t<decltype(sibling.find(64)->second)>>);
}

TEST(DevirtPagedByteMap, SnapshotsShareValuesAndWritesCloneOnlyOneBoundedPage) {
    PagedByteMap<Counted> original;
    for (unsigned i = 0; i != 1024; ++i) original.insert_or_assign(i, Counted(i));
    Counted::copies = 0;
    auto sibling = original;
    EXPECT_EQ(Counted::copies, 0u);
    sibling.insert_or_assign(1, Counted(5000));
    EXPECT_EQ(Counted::copies, 64u);
    sibling.insert_or_assign(63, Counted(6000));
    EXPECT_EQ(Counted::copies, 64u);
    sibling.erase(64);
    EXPECT_EQ(Counted::copies, 128u);
    EXPECT_EQ(original.find(1)->second.value, 1u);
    EXPECT_EQ(original.find(63)->second.value, 63u);
    EXPECT_EQ(original.find(64)->second.value, 64u);
    EXPECT_FALSE(sibling.contains(64));
    sibling.clear();
    EXPECT_EQ(original.size(), 1024u);
}

TEST(DevirtPagedByteMap, ByteStoreForksPreserveUnalignedCrossPageExpressionsAndFacts) {
    if (!taroo::devirt::symbolic_evaluation_available()) GTEST_SKIP();
    ByteStore original;
    original.forget(0xffc, 16, "entry input");
    const auto input = original.semantic_value(0xffc, 8);
    const auto inputs = input.inputs();
    ASSERT_EQ(inputs.size(), 1u);
    const auto before = original.symbolic_node_count();
    auto left = original, right = original;
    EXPECT_EQ(original.symbolic_node_count(), before);
    left.write(0x1000, 2, 0xabcd);
    llvm::KnownBits bits(16);
    bits.Zero = llvm::APInt(16, 0x00ff);
    bits.One = llvm::APInt(16, 0xa000);
    right.write_bits(0xffe, bits, "partial sibling");
    EXPECT_EQ(left.read(0x1000, 2), 0xabcdu);
    EXPECT_EQ(right.read(0xffe, 1), 0u);
    EXPECT_EQ(right.read_bits(0xffe, 2).One, bits.One);
    EXPECT_EQ(right.read_bits(0xffe, 2).Zero, bits.Zero);
    EXPECT_FALSE(original.read(0x1000, 2));
    EXPECT_EQ(original.source(0x1000), "entry input");
    EXPECT_EQ(right.source(0xfff), "partial sibling");
    auto modified = left.semantic_value(0xffc, 8);
    constexpr std::uint64_t seed = 0x12345678deadbeefull;
    const std::map<std::uint64_t, llvm::APInt> environment{{inputs[0].id, llvm::APInt(64, seed)}};
    auto evaluated = modified.evaluate(environment), unchanged = input.evaluate(environment);
    ASSERT_TRUE(static_cast<bool>(evaluated));
    ASSERT_TRUE(static_cast<bool>(unchanged));
    EXPECT_EQ(evaluated->getZExtValue(), (seed & ~(0xffffull << 32)) | (0xabcdull << 32));
    EXPECT_EQ(unchanged->getZExtValue(), seed);
    ByteStore wrapped;
    wrapped.write(UINT64_MAX - 1, 4, 0x12345678);
    EXPECT_EQ(wrapped.read(UINT64_MAX - 1, 4), 0x12345678u);
    EXPECT_EQ(wrapped.written().begin()->first, 0u);
    EXPECT_EQ(wrapped.written().lower_bound(UINT64_MAX)->first, UINT64_MAX);
}

TEST(DevirtPagedByteMap, SnapshotForkCopyMicrofixture) {
    constexpr unsigned count = 4096, snapshots = 512;
    std::flat_map<std::uint64_t, std::uint64_t> flat;
    Map paged;
    for (unsigned i = 0; i != count; ++i) { flat[i] = i; paged[i] = i; }
    using Clock = std::chrono::steady_clock;
    const auto before = Clock::now();
    std::uint64_t flat_result = 0, paged_result = 0;
    for (unsigned i = 0; i != snapshots; ++i) {
        auto copied = flat;
        copied[i % count] = 10000 + i;
        flat_result += copied[i % count];
    }
    const auto middle = Clock::now();
    for (unsigned i = 0; i != snapshots; ++i) {
        auto copied = paged;
        copied[i % count] = 10000 + i;
        paged_result += static_cast<std::uint64_t>(copied[i % count]);
    }
    const auto after = Clock::now();
    EXPECT_EQ(flat_result, paged_result);
    compare(paged, Reference(flat.begin(), flat.end()), 0);
    RecordProperty("flat_copy_write_ms", std::chrono::duration<double, std::milli>(middle - before).count());
    RecordProperty("paged_copy_write_ms", std::chrono::duration<double, std::milli>(after - middle).count());
    RecordProperty("bytes_per_snapshot", count);
    RecordProperty("snapshots", snapshots);
}

TEST(DevirtPagedByteMap, SeededBulkRangesAndForksMatchIndependentStdMap) {
    std::mt19937_64 rng(0x9d394172e6b037c1);
    const std::uint64_t edges[]{0, 1, 62, 63, 64, 127, 128, UINT64_MAX - 65,
        UINT64_MAX - 63, UINT64_MAX - 1, UINT64_MAX, 0x800000000000003full};
    const unsigned counts[]{0, 1, 2, 63, 64, 65, 128, 137};
    std::vector<Map> maps(1);
    std::vector<Reference> references(1);
    for (unsigned step = 0; step != 3500; ++step) {
        SCOPED_TRACE(step);
        const auto which = rng() % maps.size();
        const auto address = step & 1 ? edges[rng() % std::size(edges)] : rng() % 4096;
        const auto count = counts[rng() % std::size(counts)];
        switch (rng() % 7) {
        case 0: case 1: case 2: {
            const auto seed = rng();
            unsigned calls = 0;
            maps[which].assign_range(address, count, [&](unsigned offset) {
                EXPECT_EQ(offset, calls++);
                return seed ^ (0x9e3779b185ebca87ull * offset);
            });
            for (unsigned offset = 0; offset != count; ++offset)
                references[which][address + offset] = seed ^ (0x9e3779b185ebca87ull * offset);
            EXPECT_EQ(calls, count);
            break;
        }
        case 3: case 4: {
            std::size_t removed = 0;
            for (unsigned offset = 0; offset != count; ++offset) removed += references[which].erase(address + offset);
            EXPECT_EQ(maps[which].erase_range(address, count), removed);
            break;
        }
        case 5:
            if (maps.size() < 8) { maps.push_back(maps[which]); references.push_back(references[which]); }
            else {
                const auto destination = rng() % maps.size();
                maps[destination] = maps[which]; references[destination] = references[which];
            }
            break;
        default:
            if (step % 31 == 0) { maps[which].clear(); references[which].clear(); }
            break;
        }
        compare(maps[which], references[which], address);
        const auto sibling = rng() % maps.size();
        compare(maps[sibling], references[sibling], UINT64_MAX);
    }
    for (std::size_t i = 0; i != maps.size(); ++i) compare(maps[i], references[i], 0);
}

TEST(DevirtPagedByteMap, BulkWritesCloneEachTouchedPageOnceAndWholeEraseDoesNotClone) {
    PagedByteMap<Counted> original;
    original.assign_range(0, 192, [](unsigned offset) { return Counted(offset); });
    Counted::copies = 0;
    auto sibling = original;
    EXPECT_EQ(Counted::copies, 0u);
    sibling.assign_range(60, 70, [](unsigned offset) { return Counted(1000 + offset); });
    EXPECT_EQ(Counted::copies, 3u * 64);
    sibling.assign_range(64, 16, [](unsigned offset) { return Counted(2000 + offset); });
    EXPECT_EQ(Counted::copies, 3u * 64);
    EXPECT_EQ(sibling.erase_range(64, 64), 64u);
    EXPECT_EQ(Counted::copies, 3u * 64);
    for (unsigned offset = 0; offset != 192; ++offset)
        EXPECT_EQ(original.at(offset).value, offset);
    auto erased = original;
    Counted::copies = 0;
    EXPECT_EQ(erased.erase_range(60, 70), 70u);
    // Two partial pages clone; the entire middle page is dropped by its index.
    EXPECT_EQ(Counted::copies, 2u * 64);
    EXPECT_EQ(erased.size(), 122u);
    EXPECT_EQ(erased.erase_range(60, 70), 0u);
    EXPECT_EQ(Counted::copies, 2u * 64);
    EXPECT_EQ(erased.erase_range(0, 192), 122u);
    EXPECT_TRUE(erased.empty());
    EXPECT_EQ(Counted::copies, 2u * 64);
    EXPECT_EQ(original.size(), 192u);
}

TEST(DevirtPagedByteMap, BulkWrappingRangesAndRetainedProxiesPreserveSiblingPages) {
    Map original;
    Reference reference;
    original.assign_range(UINT64_MAX - 63, 137, [](unsigned offset) { return 1000ull + offset; });
    for (unsigned offset = 0; offset != 137; ++offset) reference[UINT64_MAX - 63 + offset] = 1000ull + offset;
    compare(original, reference, UINT64_MAX);
    auto assignment = original[UINT64_MAX];
    const auto &read_view = original.at(0);
    const auto sibling = original;
    const auto sibling_reference = reference;
    EXPECT_EQ(original.erase_range(UINT64_MAX - 63, 137), 137u);
    EXPECT_TRUE(original.empty());
    assignment = 42;
    reference.clear(); reference[UINT64_MAX] = 42;
    compare(original, reference, UINT64_MAX);
    compare(sibling, sibling_reference, 0);
    EXPECT_EQ(read_view, 1064u); // the old page remains owned by the sibling
    EXPECT_EQ(sibling.at(UINT64_MAX), 1063u);
    original.assign_range(UINT64_MAX, 2, [](unsigned offset) { return 7ull + offset; });
    reference[UINT64_MAX] = 7; reference[0] = 8;
    compare(original, reference, 0);
    compare(sibling, sibling_reference, UINT64_MAX);
}

TEST(DevirtPagedByteMap, BulkProducerExceptionsKeepCommittedPrefixAndNonemptyPageInvariant) {
    const std::uint64_t addresses[]{0, 63, UINT64_MAX - 1};
    for (const auto address : addresses) {
        for (const auto failure : {0u, 1u, 65u}) {
            Map map{{1, 9}, {64, 9}, {UINT64_MAX, 9}};
            Reference expected{{1, 9}, {64, 9}, {UINT64_MAX, 9}};
            const auto sibling = map;
            const auto sibling_reference = expected;
            EXPECT_THROW(map.assign_range(address, 137, [&](unsigned offset) -> std::uint64_t {
                if (offset == failure) throw std::runtime_error("producer stopped");
                return 1000 + offset;
            }), std::runtime_error);
            for (unsigned offset = 0; offset != failure; ++offset) expected[address + offset] = 1000 + offset;
            compare(map, expected, address);
            compare(sibling, sibling_reference, address);
            map.assign_range(address, 0, [](unsigned) -> std::uint64_t {
                ADD_FAILURE() << "empty assignment invoked producer";
                return 0;
            });
            EXPECT_EQ(map.erase_range(address, 0), 0u);
            compare(map, expected, address);
        }
    }
}
