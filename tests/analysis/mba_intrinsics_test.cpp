#include "taroo/analysis/mba.hpp"
#include "taroo/expr/bitwright.hpp"
#include "taroo/lift/optimize.hpp"

#include <gtest/gtest.h>
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Transforms/Utils/Cloning.h>

namespace {
void check_rewrite(const char *ir, bool expect_zero) {
    if (!taroo::expr::bitwright_available()) GTEST_SKIP() << "built without bitwright";
    llvm::LLVMContext context;
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(ir, diagnostic, context);
    ASSERT_TRUE(module);
    auto *source = module->getFunction("src");
    ASSERT_NE(source, nullptr);
    llvm::ValueToValueMapTy values;
    auto *target = llvm::CloneFunction(source, values);
    target->setName("tgt");
    auto changed = taroo::analysis::simplify_mba(*target);
    ASSERT_TRUE(changed) << changed.error().message;
    EXPECT_FALSE(llvm::verifyModule(*module, &llvm::errs()));
    std::string text;
    llvm::raw_string_ostream stream(text);
    module->print(stream, nullptr);
    auto proof = taroo::expr::validate_llvm(text);
    ASSERT_TRUE(proof) << proof.error().message;
    EXPECT_TRUE(proof->all_valid()) << proof->text;
    if (expect_zero) {
        EXPECT_GT(*changed, 0u);
        taroo::lift::optimize(*module);
        auto *ret = llvm::dyn_cast<llvm::ReturnInst>(target->back().getTerminator());
        ASSERT_NE(ret, nullptr);
        auto *constant = llvm::dyn_cast<llvm::ConstantInt>(ret->getReturnValue());
        ASSERT_NE(constant, nullptr);
        EXPECT_TRUE(constant->isZero());
    }
}
}

TEST(MbaIntrinsics, UnsignedMaskedMinimum) {
    check_rewrite(R"(
declare i64 @llvm.umin.i64(i64, i64)
define i64 @src(i64 %x, i64 %y) {
  %mask = and i64 %x, %y
  %min = call i64 @llvm.umin.i64(i64 %x, i64 %mask)
  %difference = xor i64 %min, %mask
  ret i64 %difference
})", true);
}

TEST(MbaIntrinsics, WideMasksRemainConstants) {
    check_rewrite(R"(
define i128 @src(i128 %x) {
  %lo = and i128 %x, 18446744073709551615
  %hi = and i128 %x, -18446744073709551616
  %both = xor i128 %lo, %hi
  %difference = xor i128 %both, %x
  ret i128 %difference
})", true);
}

TEST(MbaIntrinsics, InverseVariableRotations) {
    check_rewrite(R"(
declare i64 @llvm.fshl.i64(i64, i64, i64)
declare i64 @llvm.fshr.i64(i64, i64, i64)
define i64 @src(i64 %x, i64 %n) {
  %left = call i64 @llvm.fshl.i64(i64 %x, i64 %x, i64 %n)
  %right = call i64 @llvm.fshr.i64(i64 %left, i64 %left, i64 %n)
  %difference = xor i64 %right, %x
  ret i64 %difference
})", true);
}

TEST(MbaIntrinsics, SignedMinimumAndUnequalFunnelOperands) {
    check_rewrite(R"(
declare i16 @llvm.smin.i16(i16, i16)
declare i16 @llvm.smax.i16(i16, i16)
declare i16 @llvm.fshl.i16(i16, i16, i16)
define i16 @src(i16 %x, i16 %y, i16 %n) {
  %a = call i16 @llvm.smin.i16(i16 %x, i16 %y)
  %b = call i16 @llvm.smax.i16(i16 %x, i16 %y)
  %sum = add i16 %a, %b
  %shift = call i16 @llvm.fshl.i16(i16 %x, i16 %y, i16 %n)
  %result = xor i16 %sum, %shift
  ret i16 %result
})", false);
}

// bitwright narrows `trunc i8 (shl i64 (zext %q), %n)` to an i8 shift. An
// amount in [8, 31] is defined in the source (the bits shift out) but would
// make a plain `shl i8` poison; the emitted shift must keep the source value.
TEST(MbaIntrinsics, NarrowedVariableShiftStaysDefined) {
    check_rewrite(R"(
define i8 @src(i8 %q, i64 %b, i8 %y) {
  %z = zext i8 %q to i64
  %m = and i64 %b, 31
  %s = shl i64 %z, %m
  %t = trunc i64 %s to i8
  %r = xor i8 %t, %y
  ret i8 %r
})", false);
}
