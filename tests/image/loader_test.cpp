#include "taroo/image/loader.hpp"
#include "taroo/sem/lifter.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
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
// An IBT PLT (.plt.sec entries `endbr64; bnd jmp [GOT]`): the import's
// stub is its .plt.sec entry, the one code calls.
TEST(Loader, IbtPltSecEntriesAreStubs) {
    BinaryImage img = load("sample-x64-ibt.so");
    const Import *func = find_import(img, "ext_func");
    ASSERT_NE(func, nullptr);
    ASSERT_TRUE(func->stub.has_value()) << "PLT stub not resolved";
    const Section *plt_sec = nullptr;
    for (const Section &section : img.sections())
        if (section.name == ".plt.sec") plt_sec = &section;
    ASSERT_NE(plt_sec, nullptr);
    EXPECT_GE(*func->stub, plt_sec->address);
    EXPECT_LT(*func->stub, plt_sec->address + plt_sec->size);
    EXPECT_EQ(img.name_for(*func->stub), "ext_func");
}

// PE import thunks (`jmp qword [rip + disp32]` at an IAT slot, as lld-link
// and MinGW emit them) are their import's stub.
TEST(Loader, PeImportThunksAreStubs) {
    BinaryImage img = load("cxx_eh-x64.dll");
    std::size_t stubs = 0;
    for (const Import &import : img.imports()) {
        if (!import.stub) continue;
        ++stubs;
        std::array<std::uint8_t, 6> bytes{};
        ASSERT_TRUE(img.read(*import.stub, bytes));
        EXPECT_EQ(bytes[0], 0xff);
        EXPECT_EQ(bytes[1], 0x25);
        std::int32_t disp = 0;
        std::memcpy(&disp, &bytes[2], sizeof disp);
        EXPECT_EQ(*import.stub + 6 + static_cast<std::uint64_t>(static_cast<std::int64_t>(disp)), import.slot);
        EXPECT_EQ(img.import_at_stub(*import.stub), &import);
    }
    EXPECT_GT(stubs, 0u);
}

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

namespace {

// Builds a minimal valid 64-bit little-endian x86-64 ELF shared object with a
// single PT_LOAD segment covering the file, plus optional program/section headers
// appended by callers.
std::vector<std::uint8_t> minimal_elf64_header(std::uint16_t phnum, std::uint64_t shoff, std::uint16_t shnum,
                                               std::uint16_t shstrndx) {
    std::vector<std::uint8_t> elf = {0x7f, 'E', 'L', 'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    put_le(elf, 3, 2);        // ET_DYN
    put_le(elf, 62, 2);       // EM_X86_64
    put_le(elf, 1, 4);        // EV_CURRENT
    put_le(elf, 0, 8);        // e_entry
    put_le(elf, 64, 8);       // e_phoff
    put_le(elf, shoff, 8);    // e_shoff
    put_le(elf, 0, 4);        // e_flags
    put_le(elf, 64, 2);       // e_ehsize
    put_le(elf, 56, 2);       // e_phentsize
    put_le(elf, phnum, 2);    // e_phnum
    put_le(elf, 64, 2);       // e_shentsize
    put_le(elf, shnum, 2);    // e_shnum
    put_le(elf, shstrndx, 2); // e_shstrndx
    return elf;
}

void append_elf_phdr(std::vector<std::uint8_t> &elf, std::uint32_t type, std::uint64_t offset, std::uint64_t vaddr,
                     std::uint64_t filesz, std::uint64_t memsz) {
    put_le(elf, type, 4);
    put_le(elf, 7, 4); // PF_R | PF_W | PF_X
    put_le(elf, offset, 8);
    put_le(elf, vaddr, 8);
    put_le(elf, vaddr, 8);
    put_le(elf, filesz, 8);
    put_le(elf, memsz, 8);
    put_le(elf, 8, 8);
}

void append_elf_shdr(std::vector<std::uint8_t> &elf, std::uint32_t name, std::uint32_t type, std::uint64_t flags,
                     std::uint64_t addr, std::uint64_t offset, std::uint64_t size, std::uint32_t link,
                     std::uint64_t entsize) {
    put_le(elf, name, 4);
    put_le(elf, type, 4);
    put_le(elf, flags, 8);
    put_le(elf, addr, 8);
    put_le(elf, offset, 8);
    put_le(elf, size, 8);
    put_le(elf, link, 4);
    put_le(elf, 0, 4); // sh_info
    put_le(elf, 8, 8); // sh_addralign
    put_le(elf, entsize, 8);
}

void write_le32(std::vector<std::uint8_t> &buf, std::size_t off, std::uint32_t v) {
    for (unsigned i = 0; i < 4; ++i) buf[off + i] = static_cast<std::uint8_t>(v >> (8 * i));
}

void write_le64(std::vector<std::uint8_t> &buf, std::size_t off, std::uint64_t v) {
    for (unsigned i = 0; i < 8; ++i) buf[off + i] = static_cast<std::uint8_t>(v >> (8 * i));
}

// Builds a minimal valid 64-bit PE32+ image (1024 bytes) with one RWX section
// mapped at RVA 0x1000 backed by file bytes [0x200, 0x400), returning a mutable
// buffer so fuzz regression tests can populate specific data directories.
std::vector<std::uint8_t> minimal_pe32plus() {
    std::vector<std::uint8_t> pe(0x400, 0);
    pe[0] = 'M';
    pe[1] = 'Z';
    write_le32(pe, 0x3c, 0x80); // e_lfanew
    pe[0x80] = 'P';
    pe[0x81] = 'E';
    // COFF header at 0x84
    pe[0x84] = 0x64;
    pe[0x85] = 0x86;             // IMAGE_FILE_MACHINE_AMD64
    pe[0x86] = 1;                // NumberOfSections = 1
    pe[0x94] = 0xf0;             // SizeOfOptionalHeader = 240
    pe[0x96] = 0x22;             // Characteristics = EXECUTABLE | LARGE_ADDRESS_AWARE
    // PE32+ optional header at 0x98
    pe[0x98] = 0x0b;
    pe[0x99] = 0x02;                         // Magic = PE32+
    write_le32(pe, 0x98 + 16, 0x1000);       // AddressOfEntryPoint
    write_le64(pe, 0x98 + 24, 0x140000000u); // ImageBase
    write_le32(pe, 0x98 + 32, 0x1000);       // SectionAlignment
    write_le32(pe, 0x98 + 36, 0x200);        // FileAlignment
    write_le32(pe, 0x98 + 56, 0x2000);       // SizeOfImage
    write_le32(pe, 0x98 + 60, 0x200);        // SizeOfHeaders
    write_le32(pe, 0x98 + 108, 16);          // NumberOfRvaAndSizes
    // Section header 0 at 0x98 + 0xf0 = 0x188
    constexpr std::size_t kSec = 0x188;
    std::memcpy(pe.data() + kSec, ".text", 5);
    write_le32(pe, kSec + 8, 0x200);       // VirtualSize
    write_le32(pe, kSec + 12, 0x1000);     // VirtualAddress
    write_le32(pe, kSec + 16, 0x200);      // SizeOfRawData
    write_le32(pe, kSec + 20, 0x200);      // PointerToRawData
    write_le32(pe, kSec + 36, 0xe0000020); // RWX | CODE
    pe[0x200] = 0xc3;                      // ret
    return pe;
}

void set_pe_datadir(std::vector<std::uint8_t> &pe, std::size_t index, std::uint32_t rva, std::uint32_t size) {
    const std::size_t off = 0x98 + 112 + index * 8;
    write_le32(pe, off, rva);
    write_le32(pe, off + 4, size);
}

// Builds a minimal valid 64-bit x86-64 Mach-O header with a single __TEXT
// segment and caller-supplied extra load commands.
std::vector<std::uint8_t> minimal_macho64(const std::vector<std::vector<std::uint8_t>> &extra_cmds,
                                          std::span<const std::uint8_t> payload) {
    std::vector<std::uint8_t> out;
    std::size_t cmds_size = 72; // LC_SEGMENT_64 (0 sections)
    for (const auto &c : extra_cmds) cmds_size += c.size();
    // mach_header_64 (32 bytes)
    put_le(out, 0xfeedfacfu, 4);                  // MH_MAGIC_64
    put_le(out, 0x01000007u, 4);                  // CPU_TYPE_X86_64
    put_le(out, 3, 4);                            // CPU_SUBTYPE_X86_64_ALL
    put_le(out, 2, 4);                            // MH_EXECUTE
    put_le(out, 1 + extra_cmds.size(), 4);        // ncmds
    put_le(out, cmds_size, 4);                    // sizeofcmds
    put_le(out, 0, 4);                            // flags
    put_le(out, 0, 4);                            // reserved
    // LC_SEGMENT_64 for __TEXT (72 bytes)
    const std::uint64_t total = 32 + cmds_size + payload.size();
    put_le(out, 0x19, 4); // LC_SEGMENT_64
    put_le(out, 72, 4);   // cmdsize
    const char segname[16] = "__TEXT";
    out.insert(out.end(), segname, segname + 16);
    put_le(out, 0x100000000ull, 8); // vmaddr
    put_le(out, total, 8);          // vmsize
    put_le(out, 0, 8);              // fileoff
    put_le(out, total, 8);          // filesize
    put_le(out, 7, 4);              // maxprot
    put_le(out, 5, 4);              // initprot = R|X
    put_le(out, 0, 4);              // nsects
    put_le(out, 0, 4);              // flags
    for (const auto &c : extra_cmds) out.insert(out.end(), c.begin(), c.end());
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

} // namespace

// Regression tests for every crash, OOB read, and timeout found by libFuzzer
// across the ELF, PE/COFF, and Mach-O loaders.

TEST(LoaderFuzzRegressions, ElfTruncatedPtDynamicDoesNotReadPastBuffer) {
    // PT_DYNAMIC claims 64 bytes starting 6 bytes before EOF (non-multiple of
    // 16 and past end of buffer; previously overflowed in LLVM dynamicEntries).
    std::vector<std::uint8_t> elf = minimal_elf64_header(2, 0, 0, 0);
    const std::uint64_t dyn_off = 64 + 2 * 56;
    append_elf_phdr(elf, 1 /*PT_LOAD*/, 0, 0x10000, dyn_off + 6, dyn_off + 6);
    append_elf_phdr(elf, 2 /*PT_DYNAMIC*/, dyn_off, 0x10000 + dyn_off, 64, 64);
    elf.resize(static_cast<std::size_t>(dyn_off + 6), 0x41);
    auto img = load_memory(std::move(elf), "trunc-pt-dynamic.so");
    EXPECT_TRUE(img);
}

TEST(LoaderFuzzRegressions, ElfHugeCorruptDynsymAndMisalignedRelaDoNotHangOrAbort) {
    // SHT_DYNSYM with 21 TiB sh_size (previously hung LLVM getDynamicSymbolIterators)
    // and misaligned SHT_RELA (sh_size % 24 != 0, previously aborted getPltEntries).
    constexpr std::uint64_t kStrOff = 64 + 56;
    const char strtab[] = "\0.shstrtab\0.dynsym\0.rela.plt\0.eh_frame\0";
    constexpr std::size_t kStrSz = sizeof(strtab);
    const std::uint64_t eh_off = kStrOff + kStrSz;
    // Crafted .eh_frame bytes with bogus CIE length / augmentation that crashed
    // upstream LLVM 21 DWARFDebugFrame::parse().
    const std::uint8_t bad_eh[] = {0x14, 0, 0, 0, 0, 0, 0, 0, 1, 'z', 'R', 'P', 0, 1, 0x78, 16,
                                   0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
    const std::uint64_t sh_off = (eh_off + sizeof(bad_eh) + 7) & ~std::uint64_t{7};

    std::vector<std::uint8_t> elf = minimal_elf64_header(1, sh_off, 5, 1);
    append_elf_phdr(elf, 1 /*PT_LOAD*/, 0, 0x10000, sh_off, sh_off);
    elf.insert(elf.end(), reinterpret_cast<const std::uint8_t *>(strtab),
               reinterpret_cast<const std::uint8_t *>(strtab) + kStrSz);
    elf.insert(elf.end(), std::begin(bad_eh), std::end(bad_eh));
    elf.resize(static_cast<std::size_t>(sh_off), 0);

    append_elf_shdr(elf, 0, 0 /*SHT_NULL*/, 0, 0, 0, 0, 0, 0);
    append_elf_shdr(elf, 1, 3 /*SHT_STRTAB*/, 0, 0, kStrOff, kStrSz, 0, 0);
    append_elf_shdr(elf, 11, 11 /*SHT_DYNSYM*/, 2, 0x10000, 0x1a00000000ull, 0x13c000070002ull, 1, 24);
    append_elf_shdr(elf, 19, 4 /*SHT_RELA*/, 2, 0x10000, kStrOff, 13 /*not % 24*/, 2, 24);
    append_elf_shdr(elf, 29, 1 /*SHT_PROGBITS*/, 2, 0x10000 + eh_off, eh_off, sizeof(bad_eh), 0, 0);

    auto img = load_memory(std::move(elf), "corrupt-elf-sections.so");
    EXPECT_TRUE(img);
}

TEST(LoaderFuzzRegressions, PeMalformedTablesAndLoadConfigDoNotCrashOrHang) {
    // Exercises four PE fuzz findings at once:
    //  - Export directory with AddressTableEntries = 0xcccccccc (hang in LLVM export_directories)
    //  - Import directory with zero/unmapped lookup & IAT RVAs (NULL deref in LLVM imported_symbols)
    //  - Base relocation table with BlockSize = 0 and past-EOF VirtualSize (OOB in getRvaAndSizeAsBytes)
    //  - Load config directory with DynamicValueRelocTableOffset = 0x800021d8 (OOB in initDynamicRelocPtr)
    std::vector<std::uint8_t> pe = minimal_pe32plus();
    // Inflate section VirtualSize beyond SizeOfRawData to test BSS bounds clamping.
    write_le32(pe, 0x188 + 8, 0x100000);

    // Export directory at RVA 0x1020 (file offset 0x220).
    set_pe_datadir(pe, 0 /*EXPORT_TABLE*/, 0x1020, 40);
    write_le32(pe, 0x220 + 20, 0xccccccccu); // AddressTableEntries
    write_le32(pe, 0x220 + 24, 0xccccccccu); // NumberOfNamePointers
    write_le32(pe, 0x220 + 28, 0x10000);     // funcs_rva in BSS tail
    write_le32(pe, 0x220 + 32, 0x10000);     // names_rva in BSS tail
    write_le32(pe, 0x220 + 36, 0x10000);     // ords_rva in BSS tail

    // Import directory at RVA 0x1060 (file offset 0x260) with NameRVA != 0, ILT=0, IAT=0x90000000.
    set_pe_datadir(pe, 1 /*IMPORT_TABLE*/, 0x1060, 40);
    write_le32(pe, 0x260 + 0, 0);            // OriginalFirstThunk = 0
    write_le32(pe, 0x260 + 12, 0x1090);      // NameRVA -> "a.dll"
    write_le32(pe, 0x260 + 16, 0x90000000u); // unmapped FirstThunk
    std::memcpy(pe.data() + 0x290, "a.dll", 6);

    // Base relocations at RVA 0x10a0 (file offset 0x2a0) with bogus BlockSize = 0.
    set_pe_datadir(pe, 5 /*BASE_RELOCATION_TABLE*/, 0x10a0, 0x20000);
    write_le32(pe, 0x2a0 + 0, 0x1000);
    write_le32(pe, 0x2a0 + 4, 0); // BlockSize < 8

    // Load config at RVA 0x10c0 (file offset 0x2c0) with huge DynamicValueRelocTableOffset.
    set_pe_datadir(pe, 10 /*LOAD_CONFIG_TABLE*/, 0x10c0, 0x120);
    write_le32(pe, 0x2c0 + 0, 0x120);          // Size
    write_le64(pe, 0x2c0 + 128, 0x140010000u); // GuardCFFunctionTable in BSS
    write_le64(pe, 0x2c0 + 136, 0x1000000u);   // GuardCFFunctionCount
    write_le32(pe, 0x2c0 + 144, 0x00000100u);  // GuardFlags
    write_le32(pe, 0x2c0 + 196, 0x800021d8u);  // DynamicValueRelocTableOffset
    pe[0x2c0 + 200] = 1;                       // DynamicValueRelocTableSection

    auto img = load_memory(std::move(pe), "malformed-pe-tables.dll");
    ASSERT_TRUE(img) << img.error().message;
}

TEST(LoaderFuzzRegressions, MachoOutOfRangeIndirectAndCyclicExportTrieDoNotCrashOrHang) {
    // 1. LC_DYLD_EXPORTS_TRIE pointing at a cyclic trie (root -> child -> root)
    //    and a second test with out-of-bounds dataoff.
    const std::uint8_t cyclic_trie[] = {
        0x00,                   // terminal_size = 0
        0x02,                   // 2 children
        'a',  0x00, 0x08,       // edge "a" -> offset 8
        'b',  0x00, 0x08,       // edge "b" -> offset 8 (diamond)
        0x00,                   // offset 8: terminal_size = 0
        0x02,                   // 2 children pointing back to root (cycle)
        'c',  0x00, 0x00,
        'd',  0x00, 0x00,
    };
    // LC_DYLD_EXPORTS_TRIE (16 bytes) + LC_SYMTAB (24 bytes) + LC_DYSYMTAB (80 bytes)
    const std::uint32_t payload_off = 32 + 72 + 16 + 24 + 80;
    std::vector<std::uint8_t> lc_trie;
    put_le(lc_trie, 0x80000033u, 4); // LC_DYLD_EXPORTS_TRIE
    put_le(lc_trie, 16, 4);
    put_le(lc_trie, payload_off, 4);
    put_le(lc_trie, sizeof(cyclic_trie), 4);

    std::vector<std::uint8_t> lc_symtab;
    put_le(lc_symtab, 0x2, 4); // LC_SYMTAB
    put_le(lc_symtab, 24, 4);
    put_le(lc_symtab, 0, 4);
    put_le(lc_symtab, 0, 4); // nsyms = 0
    put_le(lc_symtab, 0, 4);
    put_le(lc_symtab, 0, 4);

    // LC_DYSYMTAB with an indirect entry referencing out-of-range symbol 9999.
    std::vector<std::uint8_t> lc_dysymtab(80, 0);
    write_le32(lc_dysymtab, 0, 0xb); // LC_DYSYMTAB
    write_le32(lc_dysymtab, 4, 80);
    write_le32(lc_dysymtab, 56, payload_off + sizeof(cyclic_trie)); // indirectsymoff
    write_le32(lc_dysymtab, 60, 1);                                 // nindirectsyms = 1

    std::vector<std::uint8_t> payload(std::begin(cyclic_trie), std::end(cyclic_trie));
    put_le(payload, 9999, 4); // out-of-range symbol index

    auto macho1 = minimal_macho64({lc_trie, lc_symtab, lc_dysymtab}, payload);
    auto img1 = load_memory(std::move(macho1), "cyclic-trie.dylib");
    EXPECT_TRUE(img1) << img1.error().message;

    // 2. Malformed LC_DYLD_EXPORTS_TRIE with truncated ULEB128 and out-of-range
    //    child offset (previously caused OOB read in LLVM ExportEntry::readULEB128).
    const std::uint8_t bad_trie[] = {
        0x00,                   // terminal_size = 0
        0x02,                   // 2 children
        'x',  0x00, 0xff, 0xff, // child 0: out-of-range offset
        'y',  0x00, 0x80, 0x80, // child 1: truncated ULEB128 at EOF
    };
    const std::uint32_t bad_off = 32 + 72 + 16;
    write_le32(lc_trie, 8, bad_off);
    write_le32(lc_trie, 12, sizeof(bad_trie));
    auto macho2 = minimal_macho64({lc_trie}, bad_trie);
    auto img2 = load_memory(std::move(macho2), "malformed-export-trie.dylib");
    EXPECT_TRUE(img2) << img2.error().message;
}
