#include "taroo/image/loader.hpp"
#include "taroo/sem/lifter.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <stdexcept>
#include <string>

using namespace taroo;
using namespace taroo::image;

namespace {

std::filesystem::path fixture(std::string_view name) {
    return std::filesystem::path(TAROO_FIXTURE_DIR) / name;
}

BinaryImage load(std::string_view name, const LoadOptions &options = {}) {
    auto image = load_file(fixture(name), options);
    // A missing fixture fails the test; dereferencing the error would crash it.
    if (!image) throw std::runtime_error(image.error().message);
    return std::move(*image);
}

const Export *find_export(const BinaryImage &img, std::string_view suffix) {
    for (const Export &exp : img.exports())
        if (exp.name.ends_with(suffix)) return &exp;
    return nullptr;
}

const Import *find_import(const BinaryImage &img, std::string_view suffix) {
    for (const Import &import : img.imports())
        if (import.name.ends_with(suffix)) return &import;
    return nullptr;
}

bool has_seed(const BinaryImage &img, std::uint64_t address, SeedSource source) {
    return std::ranges::any_of(img.seeds(), [&](const FunctionSeed &seed) {
        return seed.address == address && (seed.sources & static_cast<std::uint32_t>(source));
    });
}

bool any_seed(const BinaryImage &img, SeedSource source) {
    return std::ranges::any_of(img.seeds(), [&](const FunctionSeed &seed) {
        return (seed.sources & static_cast<std::uint32_t>(source)) != 0;
    });
}

bool is_pointer_slot(const BinaryImage &img, std::uint64_t address) {
    return std::ranges::binary_search(img.pointer_slots(), address);
}

// Shared expectations for every sample.c build.
void expect_common(const BinaryImage &img, Arch arch) {
    EXPECT_EQ(img.arch(), arch);

    const Export *add = find_export(img, "sample_add");
    ASSERT_NE(add, nullptr);
    EXPECT_TRUE(img.is_executable(add->address));
    EXPECT_TRUE(has_seed(img, add->address, SeedSource::Export));
    EXPECT_NE(find_export(img, "sample_nonleaf"), nullptr);

    // sample_table holds a pointer to helper, relocated at load time.
    const Symbol *table = nullptr;
    for (const Symbol &symbol : img.symbols())
        if (symbol.name.ends_with("sample_table")) table = &symbol;
    if (img.format() != Format::PE) { // PE fixtures have no symbol table
        ASSERT_NE(table, nullptr);
        EXPECT_TRUE(is_pointer_slot(img, table->address));
    }
}

void expect_discovers(const BinaryImage &img, std::string_view export_suffix) {
    const Export *exp = find_export(img, export_suffix);
    ASSERT_NE(exp, nullptr);
    auto lifter = sem::Lifter::create(img.arch());
    ASSERT_TRUE(lifter);
    auto function = lifter->discover(img, exp->address);
    ASSERT_TRUE(function) << function.error().message;
    EXPECT_TRUE(function->complete());
    EXPECT_GE(function->blocks().size(), 1u);
}

// "sample-x64.so" -> "sample_x64_so" for readable parameterized test names.
std::string fixture_test_name(
    const ::testing::TestParamInfo<std::pair<const char *, Arch>> &info) {
    std::string name = info.param.first;
    std::ranges::replace_if(
        name, [](char c) { return !std::isalnum(static_cast<unsigned char>(c)); }, '_');
    return name;
}

} // namespace

class ElfLoader : public ::testing::TestWithParam<std::pair<const char *, Arch>> {};

TEST_P(ElfLoader, LoadsSharedObject) {
    auto [name, arch] = GetParam();
    BinaryImage img = load(name);
    EXPECT_EQ(img.format(), Format::ELF);
    expect_common(img, arch);

    const Import *func = find_import(img, "ext_func");
    ASSERT_NE(func, nullptr);
    ASSERT_TRUE(func->stub.has_value()) << "PLT stub not resolved";
    EXPECT_TRUE(img.is_executable(*func->stub));
    EXPECT_EQ(img.name_for(*func->stub), "ext_func");
    EXPECT_EQ(img.import_at_slot(func->slot), func);
    EXPECT_NE(find_import(img, "ext_data"), nullptr);

    // The constructor comes from .init_array (filled by a RELATIVE reloc).
    const Symbol *init = nullptr;
    for (const Symbol &symbol : img.symbols())
        if (symbol.name == "sample_init") init = &symbol;
    ASSERT_NE(init, nullptr);
    EXPECT_TRUE(has_seed(img, init->address, SeedSource::InitArray));
    EXPECT_TRUE(any_seed(img, SeedSource::UnwindTable));

    // .bss reads as zero.
    for (const Symbol &symbol : img.symbols())
        if (symbol.name == "sample_counter")
            EXPECT_EQ(img.read_value<std::uint32_t>(symbol.address), 0u);

    expect_discovers(img, "sample_nonleaf");
    expect_discovers(img, "sample_calls_ext");
}

INSTANTIATE_TEST_SUITE_P(Fixtures, ElfLoader,
                         ::testing::Values(std::pair{"sample-x64.so", Arch::X86_64},
                                           std::pair{"sample-a64.so", Arch::AArch64}),
                         fixture_test_name);

// Without section headers the loader finds the relocations through the
// dynamic table (DT_RELA, DT_RELR, DT_JMPREL with DT_SYMTAB) and must see the
// same pointers, imports and init-array seeds as with them.
class ElfWithoutSections : public ::testing::TestWithParam<std::pair<const char *, const char *>> {};

TEST_P(ElfWithoutSections, ReadsRelocationsFromDynamicTable) {
    auto [full_name, stripped_name] = GetParam();
    if (!std::filesystem::exists(fixture(stripped_name)))
        GTEST_SKIP() << "llvm-objcopy was not found at configure time";
    BinaryImage full = load(full_name);
    BinaryImage stripped = load(stripped_name);
    ASSERT_TRUE(stripped.sections().empty());
    EXPECT_FALSE(stripped.pointer_slots().empty());
    EXPECT_TRUE(std::ranges::equal(full.pointer_slots(), stripped.pointer_slots()));
    EXPECT_TRUE(std::ranges::equal(full.pointers(), stripped.pointers()));

    auto import_slots = [](const BinaryImage &img) {
        std::vector<std::pair<std::string, std::uint64_t>> out;
        for (const Import &import : img.imports())
            if (import.slot) out.emplace_back(import.name, import.slot);
        std::ranges::sort(out);
        return out;
    };
    EXPECT_EQ(import_slots(full), import_slots(stripped));
    ASSERT_NE(find_import(stripped, "ext_func"), nullptr);

    auto init_seeds = [](const BinaryImage &img) {
        std::vector<std::uint64_t> out;
        for (const FunctionSeed &seed : img.seeds())
            if (seed.sources & static_cast<std::uint32_t>(SeedSource::InitArray)) out.push_back(seed.address);
        return out;
    };
    EXPECT_FALSE(init_seeds(stripped).empty());
    EXPECT_EQ(init_seeds(full), init_seeds(stripped));
}

INSTANTIATE_TEST_SUITE_P(Fixtures, ElfWithoutSections,
                         ::testing::Values(std::pair{"sample-x64.so", "sample-x64-nosections.so"},
                                           std::pair{"sample-a64.so", "sample-a64-nosections.so"},
                                           std::pair{"sample-x64-relr.so", "sample-x64-relr-nosections.so"}),
                         [](const auto &info) {
                             std::string name = info.param.second;
                             std::ranges::replace_if(
                                 name, [](char c) { return !std::isalnum(static_cast<unsigned char>(c)); }, '_');
                             return name;
                         });

class PeLoader : public ::testing::TestWithParam<std::pair<const char *, Arch>> {};

TEST_P(PeLoader, LoadsDll) {
    auto [name, arch] = GetParam();
    BinaryImage img = load(name);
    EXPECT_EQ(img.format(), Format::PE);
    EXPECT_EQ(img.image_base(), 0x180000000u);
    expect_common(img, arch);

    // The non-leaf function has .pdata.
    const Export *nonleaf = find_export(img, "sample_nonleaf");
    ASSERT_NE(nonleaf, nullptr);
    EXPECT_TRUE(has_seed(img, nonleaf->address, SeedSource::ExceptionTable));
    EXPECT_FALSE(img.pointer_slots().empty()); // DIR64 base reloc for sample_table

    expect_discovers(img, "sample_nonleaf");
}

INSTANTIATE_TEST_SUITE_P(Fixtures, PeLoader,
                         ::testing::Values(std::pair{"sample-x64.dll", Arch::X86_64},
                                           std::pair{"sample-a64.dll", Arch::AArch64}),
                         fixture_test_name);

// GNU as gives a static function a section-definition aux record, which
// LLVM marks SF_FormatSpecific; it is still a function symbol and a seed.
TEST(Loader, MingwStaticFunctionsAreSymbols) {
    if (!std::filesystem::exists(fixture("mingw_static-x64.dll")))
        GTEST_SKIP() << "x86_64-w64-mingw32-gcc was not found at configure time";
    BinaryImage img = load("mingw_static-x64.dll");
    const Symbol *helper = nullptr;
    for (const Symbol &symbol : img.symbols())
        if (symbol.name == "helper") helper = &symbol;
    ASSERT_NE(helper, nullptr);
    EXPECT_EQ(helper->kind, SymbolKind::Function);
    EXPECT_TRUE(has_seed(img, helper->address, SeedSource::Symbol));
}

class MachOLoader : public ::testing::TestWithParam<std::pair<const char *, Arch>> {};

TEST_P(MachOLoader, LoadsDylib) {
    auto [name, arch] = GetParam();
    BinaryImage img = load(name);
    EXPECT_EQ(img.format(), Format::MachO);
    expect_common(img, arch);

    const Import *func = find_import(img, "_ext_func");
    ASSERT_NE(func, nullptr);
    ASSERT_TRUE(func->stub.has_value());
    EXPECT_EQ(img.name_for(*func->stub), "_ext_func");
    EXPECT_TRUE(any_seed(img, SeedSource::FunctionStarts));

    expect_discovers(img, "_sample_nonleaf");
    expect_discovers(img, "_sample_calls_ext");
}

INSTANTIATE_TEST_SUITE_P(Fixtures, MachOLoader,
                         ::testing::Values(std::pair{"sample-x64.dylib", Arch::X86_64},
                                           std::pair{"sample-a64.dylib", Arch::AArch64}),
                         fixture_test_name);

TEST(MachOLoader, UniversalSelectsSlice) {
    EXPECT_EQ(load("sample-fat.dylib", {.arch = Arch::AArch64}).arch(), Arch::AArch64);
    EXPECT_EQ(load("sample-fat.dylib", {.arch = Arch::X86_64}).arch(), Arch::X86_64);
    EXPECT_EQ(load("sample-fat.dylib").arch(), Arch::X86_64); // first usable slice
}

TEST(Loader, ArchMismatchIsError) {
    auto img = load_file(fixture("sample-x64.so"), {.arch = Arch::AArch64});
    ASSERT_FALSE(img);
    EXPECT_EQ(img.error().code, ErrorCode::InvalidArgument);
}

TEST(Loader, MissingFileIsIoError) {
    auto img = load_file(fixture("does-not-exist.bin"));
    ASSERT_FALSE(img);
    EXPECT_EQ(img.error().code, ErrorCode::Io);
}

TEST(Loader, GarbageIsDecodeError) {
    auto img = load_memory({'n', 'o', 't', ' ', 'a', 'n', ' ', 'o', 'b', 'j'}, "junk");
    ASSERT_FALSE(img);
}

// Real-world smoke test on the host OS binary, when present.
TEST(Loader, WindowsNotepad) {
    std::filesystem::path notepad = "C:/Windows/System32/notepad.exe";
    if (!std::filesystem::exists(notepad)) GTEST_SKIP() << "not on Windows";
    auto img = load_file(notepad);
    ASSERT_TRUE(img) << img.error().message;
    EXPECT_EQ(img->format(), Format::PE);
    ASSERT_TRUE(img->entry_point());
    EXPECT_TRUE(any_seed(*img, SeedSource::ExceptionTable));
    EXPECT_GT(img->imports().size(), 50u);

    auto lifter = sem::Lifter::create(img->arch());
    ASSERT_TRUE(lifter);
    auto function = lifter->discover(*img, *img->entry_point());
    ASSERT_TRUE(function) << function.error().message;
    EXPECT_GT(function->blocks().size(), 1u);
}

// AArch64 '$x' / '$d' mapping symbols are not program symbols.
TEST(ElfLoader, SkipsMappingSymbols) {
    BinaryImage img = load("sample-a64.so");
    for (const Symbol &symbol : img.symbols()) EXPECT_FALSE(symbol.name.starts_with('$')) << symbol.name;
}

namespace {

// Appends `value` to `out` as `bytes` little-endian bytes.
void put_le(std::vector<std::uint8_t> &out, std::uint64_t value, unsigned bytes) {
    for (unsigned i = 0; i < bytes; ++i) out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
}

} // namespace

// A section-header-less x86-64 ELF shared object whose DT_INIT_ARRAYSZ is
// absurdly large: loading must not walk past the segment holding the array.
TEST(ElfLoader, ClampsInitArrayToSegment) {
    constexpr std::uint64_t kBase = 0x10000;
    constexpr std::uint64_t kDynamicOffset = 64 + 2 * 56; // after the ELF header and two program headers
    constexpr std::uint64_t kDynamicSize = 3 * 16;
    constexpr std::uint64_t kArrayOffset = kDynamicOffset + kDynamicSize;
    constexpr std::uint64_t kCodeOffset = kArrayOffset + 8;
    constexpr std::uint64_t kFileSize = kCodeOffset + 8;

    std::vector<std::uint8_t> elf = {0x7f, 'E', 'L', 'F', 2 /*64-bit*/, 1 /*LE*/, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    put_le(elf, 3, 2);  // e_type = ET_DYN
    put_le(elf, 62, 2); // e_machine = EM_X86_64
    put_le(elf, 1, 4);  // e_version
    put_le(elf, 0, 8);  // e_entry
    put_le(elf, 64, 8); // e_phoff
    put_le(elf, 0, 8);  // e_shoff: no section headers
    put_le(elf, 0, 4);  // e_flags
    put_le(elf, 64, 2); // e_ehsize
    put_le(elf, 56, 2); // e_phentsize
    put_le(elf, 2, 2);  // e_phnum
    put_le(elf, 64, 2); // e_shentsize
    put_le(elf, 0, 2);  // e_shnum
    put_le(elf, 0, 2);  // e_shstrndx
    auto phdr = [&](std::uint32_t type, std::uint64_t offset, std::uint64_t size) {
        put_le(elf, type, 4);
        put_le(elf, 7, 4); // PF_R | PF_W | PF_X
        put_le(elf, offset, 8);
        put_le(elf, kBase + offset, 8); // p_vaddr
        put_le(elf, kBase + offset, 8); // p_paddr
        put_le(elf, size, 8);           // p_filesz
        put_le(elf, size, 8);           // p_memsz
        put_le(elf, 8, 8);              // p_align
    };
    phdr(1 /*PT_LOAD*/, 0, kFileSize);
    phdr(2 /*PT_DYNAMIC*/, kDynamicOffset, kDynamicSize);
    put_le(elf, 25, 8); // DT_INIT_ARRAY
    put_le(elf, kBase + kArrayOffset, 8);
    put_le(elf, 27, 8); // DT_INIT_ARRAYSZ
    put_le(elf, 0x7fff'ffff'ffff'fff0, 8);
    put_le(elf, 0, 16);                  // DT_NULL
    put_le(elf, kBase + kCodeOffset, 8); // the one real init_array entry
    put_le(elf, 0xc3, 8);                // ret
    ASSERT_EQ(elf.size(), kFileSize);

    auto img = load_memory(std::move(elf), "huge-init-array.so");
    ASSERT_TRUE(img) << img.error().message;
    EXPECT_TRUE(has_seed(*img, kBase + kCodeOffset, SeedSource::InitArray));
}
