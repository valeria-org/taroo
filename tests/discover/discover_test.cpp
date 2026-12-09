#include "taroo/discover/program.hpp"
#include "taroo/image/loader.hpp"
#include "taroo/image/image.hpp"
#include "taroo/testing/difftest.hpp"

#include <gtest/gtest.h>

#include <array>
#include <filesystem>
#include <stdexcept>
#include <set>

using namespace taroo;
namespace dt = taroo::testing;

namespace {

image::BinaryImage load_fixture(std::string_view name) {
    auto img = image::load_file(std::filesystem::path(TAROO_FIXTURE_DIR) / name);
    // A missing fixture fails the test; dereferencing the error would crash it.
    if (!img) throw std::runtime_error(img.error().message);
    return std::move(*img);
}

std::optional<std::uint64_t> address_of(const image::BinaryImage &img, std::string_view name) {
    for (const auto &symbol : img.symbols())
        if (symbol.name == name) return symbol.address;
    for (const auto &exp : img.exports())
        if (exp.name == name) return exp.address;
    return std::nullopt;
}

constexpr std::uint32_t kTruthSources = static_cast<std::uint32_t>(image::SeedSource::Symbol) |
                                        static_cast<std::uint32_t>(image::SeedSource::ExceptionTable) |
                                        static_cast<std::uint32_t>(image::SeedSource::UnwindTable);

} // namespace

class ProgramFixtures : public ::testing::TestWithParam<const char *> {};

// Discovery from entry points and exports alone (a "stripped" view) finds
// every function the symbol table / .pdata / .eh_frame lists.
TEST_P(ProgramFixtures, StrippedDiscoveryFindsAllFunctions) {
    image::BinaryImage img = load_fixture(GetParam());
    discover::DiscoveryOptions options;
    options.seed_sources = ~kTruthSources;
    auto program = discover::discover_program(img, options);
    ASSERT_TRUE(program) << program.error().message;

    std::size_t truth = 0, found = 0;
    std::string missed;
    for (const auto &seed : img.seeds()) {
        if ((seed.sources & kTruthSources) == 0) continue;
        ++truth;
        if (program->function(seed.address))
            ++found;
        else
            missed += std::format(" 0x{:x}", seed.address);
    }
    EXPECT_GT(truth, 0u);
    EXPECT_EQ(found, truth) << "missed:" << missed;
    for (const auto &[entry, info] : program->functions())
        EXPECT_TRUE(info.ok()) << std::format("0x{:x}: {}", entry, info.error);
}

// The dense switch in program_dispatch becomes a resolved jump table with
// all nine cases, and the functions only reachable through the table of
// function pointers are found as code pointers.
TEST_P(ProgramFixtures, ResolvesSwitchAndNoreturn) {
    image::BinaryImage img = load_fixture(GetParam());
    auto program = discover::discover_program(img);
    ASSERT_TRUE(program) << program.error().message;

    auto dispatch = address_of(img, "program_dispatch");
    ASSERT_TRUE(dispatch);
    const discover::FunctionInfo *info = program->function(*dispatch);
    ASSERT_NE(info, nullptr);
    ASSERT_TRUE(info->ok());
    EXPECT_TRUE(info->unresolved_indirect_jumps.empty());
    std::size_t cases = 0;
    for (const auto &[site, targets] : info->jump_tables) cases += targets.size();
    // clang emits a jump table for this switch on x86-64 (on AArch64 it
    // builds a compare tree). Identical case bodies may be merged.
    if (img.arch() == Arch::X86_64) EXPECT_EQ(info->jump_tables.size(), 1u);
    if (!info->jump_tables.empty()) EXPECT_GE(cases, 5u);

    std::size_t noreturn = 0;
    for (const auto &[entry, f] : program->functions()) noreturn += f.noreturn;
    EXPECT_GE(noreturn, 1u); // program_fail

    // Code pointers reach the op_* functions when the table lives in data.
    std::size_t pointer_found = 0;
    for (const auto &[entry, f] : program->functions())
        if (f.found_by & static_cast<std::uint32_t>(discover::FoundBy::CodePointer)) ++pointer_found;
    EXPECT_GE(pointer_found, 4u);
}

// With jump tables resolved, the function translator turns the indirect
// jump into a switch; the lifted function still matches the reference
// machine (every case is exercised by the random selector over 12 runs).
TEST_P(ProgramFixtures, ResolvedDispatchMatchesReferenceMachine) {
    image::BinaryImage img = load_fixture(GetParam());
    auto dispatch = address_of(img, "program_dispatch");
    ASSERT_TRUE(dispatch);
    dt::DiffOptions options;
    options.arch = img.arch();
    options.optimize_ir = true;
    options.states = 12;
    std::vector<std::uint64_t> entries{*dispatch};
    auto report = dt::run_function_difftest(options, img, entries);
    ASSERT_TRUE(report) << report.error().message;
    EXPECT_EQ(report->failed, 0u) << dt::format_report(*report);
    EXPECT_GE(report->compared, 12u) << dt::format_report(*report);
}

INSTANTIATE_TEST_SUITE_P(Fixtures, ProgramFixtures,
                         ::testing::Values("program-x64.so", "program-a64.so", "program-x64.dll",
                                           "program-a64.dll"),
                         [](const auto &info) {
                             std::string name = info.param;
                             std::ranges::replace_if(
                                 name, [](char c) { return !std::isalnum(static_cast<unsigned char>(c)); },
                                 '_');
                             return name;
                         });

namespace {

// Block starts of `entry`'s CFG.
std::set<std::uint64_t> block_starts(const discover::Program &program, std::uint64_t entry) {
    std::set<std::uint64_t> out;
    if (const discover::FunctionInfo *info = program.function(entry); info && info->cfg)
        for (sem::Block block : info->cfg->blocks()) out.insert(block.start_address());
    return out;
}

std::vector<discover::ExceptionHandler> handlers_of(const discover::Program &program,
                                                    std::uint64_t entry, discover::HandlerKind kind) {
    std::vector<discover::ExceptionHandler> out;
    if (const discover::FunctionInfo *info = program.function(entry))
        for (const auto &h : info->handlers)
            if (h.kind == kind) out.push_back(h);
    return out;
}

} // namespace

// SEH scope tables: __except blocks become block entries of their function,
// filters and __finally handlers functions of their own.
TEST(ExceptionHandlers, SehScopeTable) {
    image::BinaryImage img = load_fixture("seh-x64.dll");
    auto program = discover::discover_program(img);
    ASSERT_TRUE(program) << program.error().message;
    using discover::HandlerKind;

    for (const char *name : {"seh_guarded", "seh_always"}) {
        auto entry = address_of(img, name);
        ASSERT_TRUE(entry) << name;
        auto excepts = handlers_of(*program, *entry, HandlerKind::Except);
        ASSERT_EQ(excepts.size(), 1u) << name;
        EXPECT_LT(excepts[0].try_begin, excepts[0].try_end);
        EXPECT_TRUE(block_starts(*program, *entry).contains(excepts[0].target)) << name;
    }
    auto guarded = handlers_of(*program, *address_of(img, "seh_guarded"), HandlerKind::Filter);
    ASSERT_EQ(guarded.size(), 1u);
    const discover::FunctionInfo *filter = program->function(guarded[0].target);
    ASSERT_NE(filter, nullptr);
    EXPECT_TRUE(filter->found_by & static_cast<std::uint32_t>(discover::FoundBy::ExceptionHandler));
    EXPECT_TRUE(handlers_of(*program, *address_of(img, "seh_always"), HandlerKind::Filter).empty());

    auto finally = handlers_of(*program, *address_of(img, "seh_finally"), HandlerKind::Finally);
    ASSERT_EQ(finally.size(), 1u);
    EXPECT_NE(program->function(finally[0].target), nullptr);
}

// __CxxFrameHandler3: catch and cleanup funclets are functions; the catch
// continuation (returned by the funclets) is a block of the parent.
TEST(ExceptionHandlers, CxxFrameHandler3) {
    image::BinaryImage img = load_fixture("cxx_eh-x64.dll");
    auto program = discover::discover_program(img);
    ASSERT_TRUE(program) << program.error().message;
    using discover::HandlerKind;

    std::uint64_t catcher = *address_of(img, "cxx_catcher");
    auto catches = handlers_of(*program, catcher, HandlerKind::Catch);
    EXPECT_EQ(catches.size(), 2u); // catch (const Error &), catch (...)
    for (const auto &h : catches) EXPECT_NE(program->function(h.target), nullptr);
    auto continuations = handlers_of(*program, catcher, HandlerKind::Continuation);
    ASSERT_EQ(continuations.size(), 1u);
    EXPECT_TRUE(block_starts(*program, catcher).contains(continuations[0].target));

    auto cleanups = handlers_of(*program, *address_of(img, "cxx_cleanup"), HandlerKind::Cleanup);
    ASSERT_EQ(cleanups.size(), 1u);
    EXPECT_NE(program->function(cleanups[0].target), nullptr);
}

// Itanium LSDA: landing pads are block entries of their function.
TEST(ExceptionHandlers, LsdaLandingPads) {
    image::BinaryImage img = load_fixture("cxx_eh-x64.so");
    auto program = discover::discover_program(img);
    ASSERT_TRUE(program) << program.error().message;
    for (const char *name : {"cxx_catcher", "cxx_cleanup"}) {
        auto entry = address_of(img, name);
        ASSERT_TRUE(entry) << name;
        auto pads = handlers_of(*program, *entry, discover::HandlerKind::LandingPad);
        ASSERT_EQ(pads.size(), 1u) << name;
        EXPECT_TRUE(block_starts(*program, *entry).contains(pads[0].target)) << name;
    }
}

// PE chained unwind: the out-of-line chunk is part of its function, also when
// the function is scoped because it tail-jumps into its neighbour.
TEST(FunctionChunks, ChainedUnwindChunkStaysInItsFunction) {
    image::BinaryImage img = load_fixture("chunks-x64.dll");
    auto chunky = address_of(img, "chunky");
    auto other = address_of(img, "other_fn");
    ASSERT_TRUE(chunky && other);
    ASSERT_EQ(img.function_chunks().size(), 1u);
    const image::FunctionChunk &chunk = img.function_chunks()[0];
    EXPECT_EQ(chunk.function, *chunky);
    EXPECT_GT(chunk.begin, *other);

    auto program = discover::discover_program(img);
    ASSERT_TRUE(program) << program.error().message;
    EXPECT_EQ(program->function(chunk.begin), nullptr);
    const discover::FunctionInfo *info = program->function(*chunky);
    ASSERT_NE(info, nullptr);
    EXPECT_TRUE(info->scope_end.has_value());
    EXPECT_TRUE(block_starts(*program, *chunky).contains(chunk.begin));
    EXPECT_TRUE(info->tail_targets.contains(*other));
}

// Table-extent scanning (opt-in) resolves a control-flow-flattening
// dispatcher whose index is opaque: the default bounded methods find only
// the first state, extent scanning reads the table to its end. It stays off
// by default because assuming the index stays within the table is unsound.
TEST(JumpTableClosure, ExtentScanResolvesFlatteningDispatcher) {
    image::BinaryImage img = load_fixture("flatten-x64.dll");
    auto entry = address_of(img, "cf_branch_flat");
    ASSERT_TRUE(entry);
    auto biggest = [&](const discover::DiscoveryOptions &options) {
        auto program = discover::discover_program(img, options);
        EXPECT_TRUE(program);
        const discover::FunctionInfo *info = program->function(*entry);
        std::size_t most = 0;
        if (info != nullptr)
            for (const auto &[site, targets] : info->jump_tables) most = std::max(most, targets.size());
        return most;
    };
    discover::DiscoveryOptions off;
    discover::DiscoveryOptions on;
    on.jump_tables.extent_scan = true;
    EXPECT_LE(biggest(off), 2u);   // only the statically bounded prefix
    EXPECT_EQ(biggest(on), 4u);    // the whole four-state table
}

// Closure check: a jump-table bound that held on the incomplete CFG (the
// range check dominated the jump) is dropped once another resolved table
// adds an edge into the jump's block; the other table stays resolved.
TEST(JumpTableClosure, StaleBoundIsDropped) {
    image::BinaryImage img = load_fixture("stale_bound-x64.dll");
    auto entry = address_of(img, "stale");
    ASSERT_TRUE(entry);
    auto program = discover::discover_program(img);
    ASSERT_TRUE(program) << program.error().message;
    const discover::FunctionInfo *info = program->function(*entry);
    ASSERT_NE(info, nullptr);
    const std::uint64_t table1 = *entry + 0x1a, table2 = *entry + 0x31;
    EXPECT_FALSE(info->jump_tables.contains(table1));
    EXPECT_TRUE(std::ranges::contains(info->unresolved_indirect_jumps, table1));
    ASSERT_TRUE(info->jump_tables.contains(table2));
    EXPECT_EQ(info->jump_tables.at(table2).size(), 2u);
    EXPECT_TRUE(info->closure_stable);
}

// Noreturn imports match by their exact name (PE / ELF keep the C name's own
// underscores) or with the one '_' Mach-O prepends removed.
TEST(NoreturnImports, MatchesExactAndMachOUnderscoredNames) {
    for (const char *name : {"exit", "_exit", "__exit", "_Exit", "abort", "_abort", "_CxxThrowException",
                             "_invalid_parameter_noinfo_noreturn", "_amsg_exit", "__cxa_throw", "___cxa_throw",
                             "___stack_chk_fail", "ExitProcess", "_longjmp"})
        EXPECT_TRUE(discover::is_noreturn_import(name)) << name;
    for (const char *name : {"printf", "_printf", "CxxThrowException", "Exit", "", "_"})
        EXPECT_FALSE(discover::is_noreturn_import(name)) << name;
}

namespace {
// An AArch64 image laid out as GNU ld does: headers at 0 in the r-x segment,
// .text at 0x40 with `mov x0, #4; mov x1, #0; ret`. `seed_header` also seeds
// address 0, where nothing decodes.
image::BinaryImage headers_in_text_image(bool seed_header) {
    static const std::array<std::uint8_t, 0x50> bytes = [] {
        std::array<std::uint8_t, 0x50> b{0x7f, 'E', 'L', 'F', 2, 1, 1, 0};
        const std::array<std::uint32_t, 3> code{0xd2800080, 0xd2800001, 0xd65f03c0};
        for (std::size_t i = 0; i < code.size(); ++i)
            for (std::size_t j = 0; j < 4; ++j) b[0x40 + i * 4 + j] = static_cast<std::uint8_t>(code[i] >> (8 * j));
        return b;
    }();
    image::ImageBuilder builder(image::Format::ELF, Arch::AArch64, "headers");
    builder.add_segment({"LOAD0", 0, bytes.size(), image::Perm::Read | image::Perm::Execute, bytes});
    builder.add_section({".text", 0x40, 0x10, image::Perm::Read | image::Perm::Execute});
    builder.add_seed(0x40, image::SeedSource::Symbol);
    if (seed_header) builder.add_seed(0x0, image::SeedSource::Symbol);
    return std::move(builder).build();
}
} // namespace

// Small constants (`mov x0, #4`) address the headers in the r-x segment;
// they are not functions taken by address.
TEST(CodeReferences, IgnoreHeadersInExecutableSegment) {
    image::BinaryImage img = headers_in_text_image(false);
    auto program = discover::discover_program(img);
    ASSERT_TRUE(program) << program.error().message;
    EXPECT_NE(program->function(0x40), nullptr);
    for (std::uint64_t address : {0x0u, 0x4u})
        EXPECT_EQ(program->function(address), nullptr) << std::hex << address;
}

// A seed where nothing decodes is a failed function, not an empty CFG that
// later translation trips over.
TEST(CodeReferences, UndecodableSeedFailsCleanly) {
    image::BinaryImage img = headers_in_text_image(true);
    auto program = discover::discover_program(img);
    ASSERT_TRUE(program) << program.error().message;
    const discover::FunctionInfo *header = program->function(0x0);
    ASSERT_NE(header, nullptr);
    EXPECT_FALSE(header->cfg);
    EXPECT_FALSE(header->error.empty());
    const discover::FunctionInfo *text = program->function(0x40);
    ASSERT_NE(text, nullptr);
    EXPECT_TRUE(text->cfg);
}
