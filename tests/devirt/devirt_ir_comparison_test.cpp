#include "taroo/devirt/eval.hpp"
#include "taroo/lift/state.hpp"
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/JSON.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>
#include <gtest/gtest.h>
#include <cstdlib>
#include <random>
#include <set>

using namespace taroo;

// Opt-in corpus check. Interprets lifted LLVM only; never loads or executes the
// guest binary. The JSON names original stages, recovered IR and alias cases.
TEST(DevirtIRComparison, RecoveredMemoryAndStateAgreeWithOriginalStages) {
    const char *manifest = std::getenv("TAROO_IR_COMPARISON_CASES");
    if (!manifest) GTEST_SKIP() << "Set TAROO_IR_COMPARISON_CASES for an IR corpus comparison";
    auto bytes = llvm::MemoryBuffer::getFile(manifest);
    ASSERT_TRUE(bytes);
    auto parsed = llvm::json::parse((*bytes)->getBuffer());
    ASSERT_TRUE(static_cast<bool>(parsed));
    auto *document = parsed->getAsObject();
    ASSERT_NE(document, nullptr);
    auto *stages = document->getArray("stages");
    auto *cases = document->getArray("rsp_cases");
    auto recovered = document->getString("recovered");
    auto global = document->getInteger("global");
    const bool allow_early_exit = document->getBoolean("allow_early_stage_exit").value_or(false);
    ASSERT_NE(stages, nullptr); ASSERT_NE(cases, nullptr);
    ASSERT_TRUE(recovered); ASSERT_TRUE(global);
    llvm::LLVMContext context;
    lift::StateLayout layout(context, arch::RegisterFile::get(Arch::X86_64));
    std::vector<std::unique_ptr<llvm::Module>> modules;
    auto load = [&](llvm::StringRef path) -> llvm::Function * {
        llvm::SMDiagnostic diagnostic;
        auto module = llvm::parseAssemblyFile(path, diagnostic, context);
        if (!module) { ADD_FAILURE() << diagnostic.getMessage().str(); return nullptr; }
        if (llvm::verifyModule(*module, &llvm::errs())) { ADD_FAILURE() << "Invalid IR " << path.str(); return nullptr; }
        llvm::Function *result = nullptr;
        for (auto &fn : *module) if (!fn.isDeclaration()) {
            if (result) { ADD_FAILURE() << "Expected one function in " << path.str(); return nullptr; }
            result = &fn;
        }
        modules.push_back(std::move(module)); return result;
    };
    std::vector<llvm::Function *> original;
    for (const auto &stage : *stages) {
        auto path = stage.getAsString(); ASSERT_TRUE(path);
        auto *fn = load(*path); ASSERT_NE(fn, nullptr); original.push_back(fn);
    }
    ASSERT_FALSE(original.empty());
    auto *clean = load(*recovered); ASSERT_NE(clean, nullptr);
    std::size_t comparisons = 0;
    std::size_t early_exits = 0;
    for (const auto &rsp_case : *cases) for (unsigned seed = 0; seed != 2; ++seed) {
        auto rsp = rsp_case.getAsInteger(); ASSERT_TRUE(rsp);
        SCOPED_TRACE(std::to_string(*rsp) + ":" + std::to_string(seed));
        std::mt19937_64 random(0x3141592653589793ull + seed);
        devirt::EvalOptions options;
        options.seed_return_address = false;
        options.max_steps = 4u << 20;
        devirt::ByteStore left, right;
        auto seed_byte = [&](std::uint64_t at) {
            const auto value = random() & 255;
            left.write(at, 1, value); right.write(at, 1, value);
        };
        for (std::uint64_t offset = 0; offset != 4104; ++offset) seed_byte(*rsp - 4096 + offset);
        for (unsigned offset = 0; offset != 16; ++offset) seed_byte(*global + offset);
        for (std::uint64_t offset = 0; offset != layout.size(); ++offset) seed_byte(options.state_base + offset);
        // Seed semantic register bits; padding above i1/i3/etc is unspecified
        // by LLVM stores and is not part of an architectural State value.
        for (std::uint32_t reg = 0; reg != layout.registers().registers().size(); ++reg) {
            auto *type = layout.field_type(reg);
            if (!type->isIntegerTy()) continue;
            const auto bits = type->getIntegerBitWidth();
            if (bits % 8 == 0) continue;
            const auto at = options.state_base + layout.offset_of(reg) + bits / 8;
            const auto value = *left.read(at, 1) & ((1u << (bits % 8)) - 1);
            left.write(at, 1, value); right.write(at, 1, value);
        }
        left.write(options.state_base + 32, 8, *rsp);
        right.write(options.state_base + 32, 8, *rsp);
        // Optional exact counterexample inputs. Other State/guest bytes keep
        // the independent deterministic seeds above; no native code executes.
        if (const auto *words = document->getArray("initial_state_words")) {
            for (const auto &word : *words) {
                const auto *row = word.getAsObject(); ASSERT_NE(row,nullptr);
                const auto offset = row->getInteger("offset"), count = row->getInteger("bytes");
                auto encoded = row->getString("value");
                ASSERT_TRUE(offset); ASSERT_TRUE(count); ASSERT_TRUE(encoded);
                ASSERT_GE(*offset,0); ASSERT_GT(*count,0); ASSERT_LE(*count,64);
                ASSERT_LE(static_cast<std::uint64_t>(*offset),layout.size());
                ASSERT_LE(static_cast<std::uint64_t>(*offset+*count),layout.size());
                ASSERT_FALSE(*offset < 40 && 32 < *offset+*count) << "Use rsp_cases for the stack pointer";
                auto hex = *encoded; hex.consume_front("0x");
                ASSERT_FALSE(hex.empty());
                for (const auto character : hex)
                    ASSERT_TRUE((character>='0' && character<='9') || (character>='a' && character<='f') ||
                                (character>='A' && character<='F'));
                ASSERT_LE(hex.size(),static_cast<std::size_t>(*count)*2);
                const llvm::APInt value(static_cast<unsigned>(*count)*8,hex,16);
                for (unsigned byte=0; byte<static_cast<unsigned>(*count); ++byte) {
                    const auto at=options.state_base+*offset+byte;
                    const auto bits=value.extractBitsAsZExtValue(8,byte*8);
                    left.write(at,1,bits);right.write(at,1,bits);
                }
            }
        }
        std::optional<std::uint64_t> next;
        std::set<std::uint64_t> touched_guest;
        auto record_guest_writes = [&](const devirt::EvalResult &result) {
            for (const auto &write : result.writes) {
                EXPECT_LE(write.bytes,8192u);
                if (write.bytes>8192) continue;
                for (unsigned byte=0; byte<write.bytes; ++byte)
                    touched_guest.insert(write.address+byte);
            }
        };
        bool followed_expected_stages = true;
        for (std::size_t index = 0; index < original.size(); ++index) {
            auto result = devirt::evaluate(*original[index], layout, left, options);
            ASSERT_TRUE(result) << result.error().message;
            ASSERT_TRUE(result->stop == devirt::EvalStop::Dispatch || result->stop == devirt::EvalStop::Returned)
                << "stage " << index << ": " << result->detail;
            record_guest_writes(*result);
            next = result->next;
            if (index==0) if (auto text=document->getString("expected_first_stage_target")) {
                auto hex=*text;hex.consume_front("0x");std::uint64_t expected=0;
                ASSERT_FALSE(hex.getAsInteger(16,expected));EXPECT_EQ(next,expected);
            }
            if (index + 1 < original.size()) {
                auto name = original[index + 1]->getName();
                std::uint64_t expected = 0;
                ASSERT_TRUE(name.consume_front("region_"));
                ASSERT_FALSE(name.getAsInteger(16, expected));
                if (next != expected) {
                    if (allow_early_exit) ++early_exits;
                    else EXPECT_EQ(next, expected) << "Unexpected native stage target";
                    followed_expected_stages = false; break;
                }
            }
        }
        if (!followed_expected_stages && !allow_early_exit) continue;
        auto result = devirt::evaluate(*clean, layout, right, options);
        ASSERT_TRUE(result) << result.error().message;
        ASSERT_TRUE(result->stop == devirt::EvalStop::Dispatch || result->stop == devirt::EvalStop::Returned)
            << result->detail;
        record_guest_writes(*result);
        EXPECT_EQ(next, result->next);
        for (std::uint64_t offset = 0; offset != layout.size(); ++offset) {
            auto a = left.read(options.state_base + offset, 1), b = right.read(options.state_base + offset, 1);
            if (128 <= offset && offset <= 134) {
                ASSERT_TRUE(a); ASSERT_TRUE(b); EXPECT_EQ(*a & 1, *b & 1) << "flag " << offset;
            } else EXPECT_EQ(a, b) << "State byte " << offset;
        }
        for (std::uint64_t offset = 0; offset != 4104; ++offset)
            EXPECT_EQ(left.read(*rsp - 4096 + offset, 1), right.read(*rsp - 4096 + offset, 1)) << "stack byte " << offset;
        for (unsigned offset = 0; offset != 16; ++offset)
            EXPECT_EQ(left.read(*global + offset, 1), right.read(*global + offset, 1)) << "global byte " << offset;
        for (const auto address : touched_guest)
            EXPECT_EQ(left.read(address,1),right.read(address,1)) << "written guest byte " << address;
        ++comparisons;
    }
    RecordProperty("IR_comparisons", comparisons);
    RecordProperty("early_stage_exits", early_exits);
}
