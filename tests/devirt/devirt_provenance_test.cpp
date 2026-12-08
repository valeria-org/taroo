#include "../../src/devirt/provenance.hpp"
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string>
#include <vector>

using namespace taroo;

namespace {
struct ProvenanceFixture {
    struct Pointer { std::uint64_t address; bool local = false; };
    llvm::LLVMContext context;
    std::unique_ptr<llvm::Module> module;
    devirt::DispatchProvenance provenance;
    devirt::ByteStore memory;
    devirt::EvalOptions options;
    devirt::EvalResult result;
    std::vector<Pointer> pointers;

    ProvenanceFixture(llvm::StringRef ir, std::vector<Pointer> addresses)
        : pointers(std::move(addresses)) {
        llvm::SMDiagnostic diagnostic;
        module = llvm::parseAssemblyString(ir, diagnostic, context);
        if (!module || llvm::verifyModule(*module))
            throw std::runtime_error("invalid provenance fixture IR");
        options.state_base = 0x90000000;
    }

    llvm::Instruction &instruction(llvm::StringRef name) {
        for (auto &block : *module->getFunction("test"))
            for (auto &inst : block)
                if (inst.getName() == name) return inst;
        throw std::runtime_error("missing provenance fixture instruction");
    }

    void observe(llvm::Instruction &inst, const llvm::BasicBlock *from = nullptr) {
        auto resolve = [&](const llvm::Value *value) -> std::optional<std::uint64_t> {
            if (auto *argument = llvm::dyn_cast<llvm::Argument>(value))
                if (argument->getArgNo() < pointers.size()) return pointers[argument->getArgNo()].address;
            if (auto *constant = llvm::dyn_cast<llvm::ConstantInt>(value)) return constant->getZExtValue();
            return std::nullopt;
        };
        auto local = [&](const llvm::Value *value) {
            auto *argument = llvm::dyn_cast<llvm::Argument>(value);
            return argument && argument->getArgNo() < pointers.size() && pointers[argument->getArgNo()].local;
        };
        provenance.observe(inst, from, resolve, local, memory, options, result, 64);
    }

    void run() {
        for (auto &block : *module->getFunction("test"))
            for (auto &inst : block) observe(inst);
    }

    std::vector<std::uint64_t> addresses(llvm::StringRef name) {
        std::vector<std::uint64_t> out;
        for (const auto &origin : provenance.sources(&instruction(name))) out.push_back(origin.address);
        return out;
    }
};
}

TEST(DevirtProvenance, RootsRetainEncounterOrderAndReadMetadata) {
    ProvenanceFixture fixture(R"(
        define i8 @test(ptr %p, ptr %q) {
            %first = load i8, ptr %p, !taroo.pc !0
            %second = load i8, ptr %q, !taroo.pc !1
            %sum = add i8 %first, %second
            ret i8 %sum
        }
        !0 = !{i64 4660}
        !1 = !{i64 22136}
    )", {{0x3000}, {0x1000}});
    fixture.memory.write(0x3000, 1, 0x12);
    fixture.memory.write(0x1000, 1, 0x34);
    fixture.run();
    const auto sources = fixture.provenance.sources(&fixture.instruction("sum"));
    ASSERT_EQ(sources.size(), 2u);
    EXPECT_EQ(sources[0].address, 0x3000u);
    EXPECT_EQ(sources[1].address, 0x1000u);
    EXPECT_EQ(sources[0].value, std::optional<std::uint64_t>(0x12));
    EXPECT_EQ(sources[1].value, std::optional<std::uint64_t>(0x34));
    EXPECT_EQ(sources[0].instruction, std::optional<std::uint64_t>(4660));
    EXPECT_EQ(sources[1].instruction, std::optional<std::uint64_t>(22136));
    for (const auto &source : sources) {
        EXPECT_EQ(source.bytes, 1u);
        EXPECT_FALSE(source.state);
        EXPECT_FALSE(source.image);
        EXPECT_TRUE(source.address_image_reads.empty());
    }
}

TEST(DevirtProvenance, PartialAndFullStoresKillOnlyOverwrittenByteDependencies) {
    ProvenanceFixture fixture(R"(
        define i16 @test(ptr %p) {
            %original = load i16, ptr %p
            store i8 0, ptr %p
            %partial = load i16, ptr %p
            store i16 0, ptr %p
            %killed = load i16, ptr %p
            ret i16 %killed
        }
    )", {{0x2000}});
    fixture.run();
    EXPECT_EQ(fixture.addresses("original"), (std::vector<std::uint64_t>{0x2000}));
    EXPECT_EQ(fixture.addresses("partial"), (std::vector<std::uint64_t>{0x2000}));
    EXPECT_TRUE(fixture.addresses("killed").empty());
}

TEST(DevirtProvenance, LocalAndGuestBytesRemainIndependentAtTheSameAddress) {
    ProvenanceFixture fixture(R"(
        define i8 @test(ptr %guest, ptr %local) {
            %uninitialized_local = load i8, ptr %local
            %original = load i8, ptr %guest
            store i8 %original, ptr %local
            store i8 0, ptr %guest
            %saved = load i8, ptr %local
            %killed = load i8, ptr %guest
            %sum = add i8 %saved, %killed
            ret i8 %sum
        }
    )", {{0x4000, false}, {0x4000, true}});
    fixture.run();
    EXPECT_TRUE(fixture.addresses("uninitialized_local").empty());
    EXPECT_EQ(fixture.addresses("saved"), (std::vector<std::uint64_t>{0x4000}));
    EXPECT_TRUE(fixture.addresses("killed").empty());
    EXPECT_EQ(fixture.addresses("sum"), (std::vector<std::uint64_t>{0x4000}));
}

TEST(DevirtProvenance, FullAddressRangeIncludesSentinelValuesAndWrappedByteKills) {
    ProvenanceFixture fixture(R"(
        define i16 @test(ptr %last, ptr %previous) {
            %wrapped = load i16, ptr %last
            %overlap = load i16, ptr %previous
            %combined = add i16 %wrapped, %overlap
            store i16 0, ptr %last
            %survivor = load i8, ptr %previous
            %killed = load i8, ptr %last
            ret i16 %combined
        }
    )", {{UINT64_MAX}, {UINT64_MAX - 1}});
    fixture.memory.write(UINT64_MAX, 2, 0x3412);
    fixture.memory.write(UINT64_MAX - 1, 1, 0x56);
    fixture.run();
    EXPECT_EQ(fixture.addresses("combined"), (std::vector<std::uint64_t>{UINT64_MAX, UINT64_MAX - 1}));
    EXPECT_EQ(fixture.addresses("survivor"), (std::vector<std::uint64_t>{UINT64_MAX - 1}));
    EXPECT_TRUE(fixture.addresses("killed").empty());
    const auto sources = fixture.provenance.sources(&fixture.instruction("combined"));
    ASSERT_EQ(sources.size(), 2u);
    EXPECT_EQ(sources[0].value, std::optional<std::uint64_t>(0x3412));
    EXPECT_EQ(sources[1].value, std::optional<std::uint64_t>(0x1256));
}

TEST(DevirtProvenance, SelectedPhiAndControlRootsPreserveTheirDependencyOrder) {
    ProvenanceFixture fixture(R"(
        define i8 @test(ptr %p, ptr %q) {
        entry:
            %first = load i8, ptr %p
            %second = load i8, ptr %q
            %condition = icmp eq i8 %second, 0
            br i1 %condition, label %yes, label %no
        yes:
            br label %merge
        no:
            br label %merge
        merge:
            %selected = phi i8 [ %first, %yes ], [ %second, %no ]
            ret i8 %selected
        }
    )", {{0x8000}, {0x7000}});
    fixture.observe(fixture.instruction("first"));
    fixture.observe(fixture.instruction("second"));
    fixture.observe(fixture.instruction("condition"));
    auto &phi = llvm::cast<llvm::PHINode>(fixture.instruction("selected"));
    fixture.observe(phi, phi.getIncomingBlock(0));
    EXPECT_EQ(fixture.addresses("selected"), (std::vector<std::uint64_t>{0x8000}));
    fixture.provenance.branch(&fixture.instruction("condition"));
    EXPECT_EQ(fixture.addresses("selected"), (std::vector<std::uint64_t>{0x8000, 0x7000}));
}
