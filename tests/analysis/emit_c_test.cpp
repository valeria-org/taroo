// analysis::emit_c: IR translated to C, compiled back by clang, must compute
// what the IR computes. Each function below is `i64 (i64, i64)`; both
// modules are JIT-compiled and called with the same argument pairs.

#include "taroo/analysis/emit_c.hpp"
#include "taroo/testing/jit_runtime.hpp"

#include <gtest/gtest.h>

#include <llvm/AsmParser/Parser.h>
#include <llvm/ExecutionEngine/Orc/ExecutionUtils.h>
#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/FileUtilities.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/Program.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>

#include <bit>
#include <cstdint>
#include <format>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

using namespace taroo;

namespace {

// Edge cases of IR semantics the C has to keep.
constexpr const char *kModule = R"IR(
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"

@table = internal global [16 x i8] c"\00\01\02\03\04\05\06\07\08\09\0A\0B\0C\0D\0E\0F", align 1
@entry4 = private alias i8, getelementptr inbounds (i8, ptr @table, i64 4)
@funcs = internal global { ptr, i64, ptr } { ptr @twice, i64 7, ptr @entry4 }, align 8
@counter = internal global i64 0, align 8

define internal i64 @twice(i64 %x) {
  %r = shl i64 %x, 1
  ret i64 %r
}

; i8 arithmetic wraps at 8 bits; shifts of narrow values stay narrow.
define i64 @narrow(i64 %a, i64 %b) {
  %x = trunc i64 %a to i8
  %y = trunc i64 %b to i8
  %m = mul i8 %x, %y
  %c = and i8 %y, 7
  %s = shl i8 %x, %c
  %l = lshr i8 %m, %c
  %h = ashr i8 %x, %c
  %t = add i8 %s, %l
  %u = sub i8 %t, %h
  %w = udiv i8 %u, 3
  %z = zext i8 %w to i64
  %q = zext i8 %h to i64
  %q2 = shl i64 %q, 8
  %r = or i64 %z, %q2
  ret i64 %r
}

; i16 products past 2^31 (a C int would overflow).
define i64 @wide16(i64 %a, i64 %b) {
  %x = trunc i64 %a to i16
  %y = trunc i64 %b to i16
  %m = mul i16 %x, %y
  %n = mul i16 %m, %m
  %s = shl i16 %n, 15
  %t = add i16 %s, %m
  %u = icmp ult i16 %t, %x
  %z = zext i16 %t to i64
  %v = zext i1 %u to i64
  %v2 = shl i64 %v, 32
  %r = or i64 %z, %v2
  ret i64 %r
}

define i64 @signed_ops(i64 %a, i64 %b) {
  %x = trunc i64 %a to i32
  %y0 = trunc i64 %b to i32
  %y1 = and i32 %y0, 2147483647
  %y = or i32 %y1, 1
  %d = sdiv i32 %x, %y
  %m = srem i32 %x, %y
  %c = and i32 %y0, 31
  %s = ashr i32 %x, %c
  %lt = icmp slt i32 %x, %y0
  %le = icmp sle i32 %d, -3
  %w = trunc i64 %a to i16
  %e = sext i16 %w to i64
  %d64 = zext i32 %d to i64
  %m64 = sext i32 %m to i64
  %s64 = zext i32 %s to i64
  %lt64 = zext i1 %lt to i64
  %le64 = sext i1 %le to i64
  %r1 = add i64 %d64, %m64
  %r2 = xor i64 %r1, %s64
  %r3 = mul i64 %r2, 31
  %r4 = add i64 %r3, %e
  %r5 = add i64 %r4, %lt64
  %r6 = xor i64 %r5, %le64
  %e2 = lshr i32 %s, 3
  %e3 = zext i32 %e2 to i64
  %r = add i64 %r6, %e3
  ret i64 %r
}

; A loop whose phis swap: the edge copy needs a temporary.
define i64 @swap_loop(i64 %a, i64 %b) {
entry:
  %n = and i64 %b, 7
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %x = phi i64 [ %a, %entry ], [ %y, %loop ]
  %y = phi i64 [ %b, %entry ], [ %x2, %loop ]
  %x2 = add i64 %x, 1
  %i1 = add i64 %i, 1
  %done = icmp uge i64 %i1, %n
  br i1 %done, label %exit, label %loop
exit:
  %r0 = mul i64 %x, 1000003
  %r = add i64 %r0, %y
  ret i64 %r
}

define i64 @switches(i64 %a, i64 %b) {
entry:
  %k = and i64 %a, 7
  switch i64 %k, label %other [
    i64 0, label %zero
    i64 3, label %three
    i64 5, label %three
  ]
zero:
  br label %join
three:
  %t = mul i64 %b, 3
  br label %join
other:
  %o = sub i64 %b, %a
  br label %join
join:
  %r = phi i64 [ 17, %zero ], [ %t, %three ], [ %o, %other ]
  ret i64 %r
}

define i64 @bools(i64 %a, i64 %b) {
  %p = icmp ugt i64 %a, %b
  %q = icmp eq i64 %a, 0
  %x = xor i1 %p, true
  %s = add i1 %x, %q
  %m = mul i1 %p, %q
  %n = sext i1 %s to i32
  %sel = select i1 %m, i32 %n, i32 12345
  %z = zext i32 %sel to i64
  %w = select i1 %s, i64 %z, i64 %b
  %f = sitofp i1 %s to double
  %fb = bitcast double %f to i64
  %r = xor i64 %w, %fb
  ret i64 %r
}

define i64 @floats(i64 %a, i64 %b) {
  %x = bitcast i64 %a to double
  %y = bitcast i64 %b to double
  %s = fadd double %x, %y
  %p = fmul double %s, 0.5
  %ueq = fcmp ueq double %x, %y
  %one = fcmp one double %x, %y
  %olt = fcmp olt double %x, %y
  %uno = fcmp uno double %x, %y
  %uge = fcmp uge double %p, 1.0e10
  %c1 = zext i1 %ueq to i64
  %c2 = zext i1 %one to i64
  %c3 = zext i1 %olt to i64
  %c4 = zext i1 %uno to i64
  %c5 = zext i1 %uge to i64
  %i32 = call i32 @llvm.fptosi.sat.i32.f64(double %p)
  %u64 = call i64 @llvm.fptoui.sat.i64.f64(double %p)
  %ff = fptrunc double %p to float
  %fn = fneg float %ff
  %fe = fpext float %fn to double
  %rem = frem double %x, 7.25
  %cs = call double @llvm.copysign.f64(double %rem, double %y)
  %mn = call double @llvm.minnum.f64(double %cs, double %fe)
  %fl = call double @llvm.floor.f64(double %mn)
  %ai = trunc i64 %a to i32
  %si = sitofp i32 %ai to double
  %ui = uitofp i64 %b to double
  %t1 = fadd double %fl, %si
  %t2 = fadd double %t1, %ui
  %tb = bitcast double %t2 to i64
  %i64 = zext i32 %i32 to i64
  %r1 = xor i64 %tb, %i64
  %r2 = add i64 %r1, %u64
  %f1 = shl i64 %c1, 1
  %f2 = shl i64 %c2, 2
  %f3 = shl i64 %c3, 3
  %f4 = shl i64 %c4, 4
  %f5 = shl i64 %c5, 5
  %g1 = or i64 %f1, %f2
  %g2 = or i64 %g1, %f3
  %g3 = or i64 %g2, %f4
  %g4 = or i64 %g3, %f5
  %r = xor i64 %r2, %g4
  ret i64 %r
}

define i64 @bit_ops(i64 %a, i64 %b) {
  %x = trunc i64 %a to i32
  %y = trunc i64 %b to i32
  %h = trunc i64 %a to i16
  %pc = call i64 @llvm.ctpop.i64(i64 %a)
  %lz = call i32 @llvm.ctlz.i32(i32 %x, i1 false)
  %tz = call i64 @llvm.cttz.i64(i64 %b, i1 false)
  %bs = call i32 @llvm.bswap.i32(i32 %x)
  %bs16 = call i16 @llvm.bswap.i16(i16 %h)
  %fl = call i32 @llvm.fshl.i32(i32 %x, i32 %y, i32 %y)
  %rr = call i64 @llvm.fshr.i64(i64 %a, i64 %a, i64 %b)
  %mn = call i32 @llvm.umin.i32(i32 %x, i32 %y)
  %mx = call i32 @llvm.smax.i32(i32 %x, i32 %y)
  %ab = call i32 @llvm.abs.i32(i32 %x, i1 false)
  %b8 = trunc i64 %b to i8
  %a8 = trunc i64 %a to i8
  %ss = call i8 @llvm.usub.sat.i8(i8 %a8, i8 %b8)
  %as = call i16 @llvm.uadd.sat.i16(i16 %h, i16 40000)
  %ov = call { i32, i1 } @llvm.uadd.with.overflow.i32(i32 %x, i32 %y)
  %ovv = extractvalue { i32, i1 } %ov, 0
  %ovf = extractvalue { i32, i1 } %ov, 1
  %sm = call { i64, i1 } @llvm.smul.with.overflow.i64(i64 %a, i64 %b)
  %smf = extractvalue { i64, i1 } %sm, 1
  %v1 = zext i32 %lz to i64
  %v2 = zext i32 %bs to i64
  %v3 = zext i16 %bs16 to i64
  %v4 = zext i32 %fl to i64
  %v5 = zext i32 %mn to i64
  %v6 = zext i32 %mx to i64
  %v7 = zext i32 %ab to i64
  %v8 = zext i8 %ss to i64
  %v9 = zext i16 %as to i64
  %v10 = zext i32 %ovv to i64
  %v11 = zext i1 %ovf to i64
  %v12 = zext i1 %smf to i64
  %s1 = add i64 %pc, %v1
  %s2 = mul i64 %s1, 3
  %s3 = xor i64 %s2, %tz
  %s4 = add i64 %s3, %v2
  %s5 = mul i64 %s4, 5
  %s6 = xor i64 %s5, %v3
  %s7 = add i64 %s6, %v4
  %s8 = xor i64 %s7, %rr
  %s9 = add i64 %s8, %v5
  %s10 = mul i64 %s9, 7
  %s11 = xor i64 %s10, %v6
  %s12 = add i64 %s11, %v7
  %s13 = mul i64 %s12, 11
  %s14 = xor i64 %s13, %v8
  %s15 = add i64 %s14, %v9
  %s16 = xor i64 %s15, %v10
  %s17 = shl i64 %v11, 62
  %s18 = shl i64 %v12, 63
  %s19 = or i64 %s16, %s17
  %r = xor i64 %s19, %s18
  ret i64 %r
}

; 128-bit products and odd widths.
define i64 @widths(i64 %a, i64 %b) {
  %x = zext i64 %a to i128
  %y = zext i64 %b to i128
  %p = mul i128 %x, %y
  %hi = lshr i128 %p, 64
  %hi64 = trunc i128 %hi to i64
  %yd = or i128 %y, 1
  %q = udiv i128 %p, %yd
  %q64 = trunc i128 %q to i64
  %o = trunc i64 %a to i24
  %ob = trunc i64 %b to i24
  %om = mul i24 %o, %ob
  %oa = add i24 %om, -1
  %os = ashr i24 %oa, 3
  %oz = zext i24 %os to i64
  %t = trunc i64 %a to i33
  %ts = sext i33 %t to i64
  %r1 = xor i64 %hi64, %q64
  %r2 = add i64 %r1, %oz
  %r = xor i64 %r2, %ts
  ret i64 %r
}

; Stack memory at odd offsets, memset/memcpy, an atomic counter.
define i64 @memory(i64 %a, i64 %b) {
  %buf = alloca [24 x i8], align 8
  call void @llvm.memset.p0.i64(ptr %buf, i8 -86, i64 24, i1 false)
  %p3 = getelementptr inbounds i8, ptr %buf, i64 3
  %x = trunc i64 %a to i32
  store i32 %x, ptr %p3, align 1
  %p9 = getelementptr inbounds i8, ptr %buf, i64 9
  store i64 %b, ptr %p9, align 1
  %p12 = getelementptr inbounds i8, ptr %buf, i64 12
  call void @llvm.memcpy.p0.p0.i64(ptr %p12, ptr %buf, i64 8, i1 false)
  %l0 = load i64, ptr %buf, align 8
  %p16 = getelementptr inbounds i8, ptr %buf, i64 16
  %l1 = load i64, ptr %p16, align 8
  %old = atomicrmw add ptr @counter, i64 1 seq_cst
  %pair = cmpxchg ptr @counter, i64 1000000, i64 0 seq_cst seq_cst
  %r1 = xor i64 %l0, %l1
  %r = mul i64 %r1, 3
  ret i64 %r
}

; Addresses in a global's initializer; an alias into a global; indirect calls.
define i64 @relocated(i64 %a, i64 %b) {
  %fp = load ptr, ptr @funcs, align 8
  %v = call i64 %fp(i64 %a)
  %k = getelementptr inbounds i8, ptr @funcs, i64 8
  %seven = load i64, ptr %k, align 8
  %e = getelementptr inbounds i8, ptr @funcs, i64 16
  %ep = load ptr, ptr %e, align 8
  %byte = load i8, ptr %ep, align 1
  %idx = and i64 %b, 15
  %tp = getelementptr i8, ptr @table, i64 %idx
  %tb = load i8, ptr %tp, align 1
  %al = load i8, ptr @entry4, align 1
  %fi = ptrtoint ptr @twice to i64
  %fq = inttoptr i64 %fi to ptr
  %w = call i64 %fq(i64 %b)
  %z1 = zext i8 %byte to i64
  %z2 = zext i8 %tb to i64
  %z3 = zext i8 %al to i64
  %r1 = add i64 %v, %seven
  %r2 = mul i64 %r1, %z1
  %r3 = add i64 %r2, %z2
  %r4 = xor i64 %r3, %w
  %r = add i64 %r4, %z3
  ret i64 %r
}

%pair = type { i32, i64 }

define internal { i64, i32 } @both(i64 %a) {
  %s0 = insertvalue { i64, i32 } poison, i64 %a, 0
  %t = trunc i64 %a to i32
  %s1 = insertvalue { i64, i32 } %s0, i32 %t, 1
  ret { i64, i32 } %s1
}

; Aggregates, typed and negative GEPs, vectors.
define i64 @aggregates(i64 %a, i64 %b) {
  %s = call { i64, i32 } @both(i64 %b)
  %f0 = extractvalue { i64, i32 } %s, 0
  %f1 = extractvalue { i64, i32 } %s, 1
  %buf = alloca [4 x %pair], align 8
  %i = and i64 %a, 3
  %slot = getelementptr inbounds [4 x %pair], ptr %buf, i64 0, i64 %i, i32 1
  store i64 %f0, ptr %slot, align 8
  %back = getelementptr inbounds i8, ptr %slot, i64 -8
  store i32 %f1, ptr %back, align 4
  %rd = load i64, ptr %slot, align 8
  %rd2 = load i32, ptr %back, align 4
  %v = insertelement <2 x i64> poison, i64 %a, i32 0
  %v2 = insertelement <2 x i64> %v, i64 %b, i32 1
  %w = add <2 x i64> %v2, <i64 1, i64 -1>
  %sh = shufflevector <2 x i64> %w, <2 x i64> %v2, <2 x i32> <i32 3, i32 0>
  %wide = bitcast <2 x i64> %sh to i128
  %top = lshr i128 %wide, 64
  %t64 = trunc i128 %top to i64
  %e0 = extractelement <2 x i64> %sh, i32 1
  %z = zext i32 %rd2 to i64
  %r1 = add i64 %rd, %z
  %r2 = xor i64 %r1, %t64
  %r = add i64 %r2, %e0
  ret i64 %r
}

; Nested loops: a switch in the inner one, an exit from inside the switch to
; the outer loop's latch, a skip straight back to the outer header.
define i64 @nested(i64 %a, i64 %b) {
entry:
  br label %outer
outer:
  %i = phi i64 [ 0, %entry ], [ %i1, %outer_latch ], [ %i1, %skip ]
  %acc = phi i64 [ %a, %entry ], [ %acc2, %outer_latch ], [ %acc, %skip ]
  %i1 = add i64 %i, 1
  %odd = and i64 %i, 1
  %isodd = icmp ne i64 %odd, 0
  br i1 %isodd, label %skip, label %inner_pre
skip:
  %done0 = icmp ugt i64 %i1, 9
  br i1 %done0, label %exit, label %outer
inner_pre:
  br label %inner
inner:
  %j = phi i64 [ 0, %inner_pre ], [ %j1, %inner_cont ]
  %acc1 = phi i64 [ %acc, %inner_pre ], [ %acc3, %inner_cont ]
  %k = and i64 %j, 3
  switch i64 %k, label %case_def [
    i64 0, label %case0
    i64 1, label %case1
  ]
case0:
  %c0 = mul i64 %acc1, 3
  br label %inner_cont
case1:
  %c1 = xor i64 %acc1, %b
  %big = icmp ugt i64 %c1, 1000000
  br i1 %big, label %outer_latch, label %inner_cont
case_def:
  %cd = add i64 %acc1, %j
  br label %inner_cont
inner_cont:
  %acc3 = phi i64 [ %c0, %case0 ], [ %c1, %case1 ], [ %cd, %case_def ]
  %j1 = add i64 %j, 1
  %more = icmp ult i64 %j1, %i1
  br i1 %more, label %inner, label %outer_latch
outer_latch:
  %acc2 = phi i64 [ %c1, %case1 ], [ %acc3, %inner_cont ]
  %done = icmp ugt i64 %i1, 9
  br i1 %done, label %exit, label %outer
exit:
  %r = phi i64 [ %acc, %skip ], [ %acc2, %outer_latch ]
  ret i64 %r
}

; Optimized stack stores can calculate several addresses in one vector.
define i64 @pointer_lanes(i64 %a, i64 %b) {
  %left = alloca i64, align 8
  %right = alloca i64, align 8
  %x = ptrtoint ptr %left to i64
  %y = ptrtoint ptr %right to i64
  %first = insertelement <2 x i64> poison, i64 %x, i32 0
  %addresses = insertelement <2 x i64> %first, i64 %y, i32 1
  %ptrs = inttoptr <2 x i64> %addresses to <2 x ptr>
  %p = extractelement <2 x ptr> %ptrs, i32 0
  %q = extractelement <2 x ptr> %ptrs, i32 1
  store i64 %a, ptr %p, align 8
  store i64 %b, ptr %q, align 8
  %l = load i64, ptr %left, align 8
  %r = load i64, ptr %right, align 8
  %result = sub i64 %l, %r
  ret i64 %result
}

; A value named like a keyword: `returned = ...;` does not end a branch.
define i64 @keyword_names(i64 %a, i64 %b) {
entry:
  %c = icmp ult i64 %a, %b
  br i1 %c, label %m, label %other
other:
  %x = mul i64 %a, 7
  br label %m
m:
  %returned = phi i64 [ 100, %entry ], [ %x, %other ]
  %r = add i64 %returned, %b
  ret i64 %r
}

; A loop with two entries (irreducible): emitted flat, with gotos.
define i64 @irreducible(i64 %a, i64 %b) {
entry:
  %c = icmp ult i64 %a, %b
  %n = and i64 %b, 15
  br i1 %c, label %left, label %right
left:
  %i = phi i64 [ 0, %entry ], [ %j1, %right ]
  %i1 = add i64 %i, 1
  %t = icmp ugt i64 %i1, %n
  br i1 %t, label %out, label %right
right:
  %j = phi i64 [ 5, %entry ], [ %i1, %left ]
  %j1 = add i64 %j, 2
  %u = icmp ugt i64 %j1, %n
  br i1 %u, label %out, label %left
out:
  %r = phi i64 [ %i1, %left ], [ %j1, %right ]
  ret i64 %r
}

declare i32 @llvm.fptosi.sat.i32.f64(double)
declare i64 @llvm.fptoui.sat.i64.f64(double)
declare double @llvm.copysign.f64(double, double)
declare double @llvm.minnum.f64(double, double)
declare double @llvm.floor.f64(double)
declare i64 @llvm.ctpop.i64(i64)
declare i32 @llvm.ctlz.i32(i32, i1)
declare i64 @llvm.cttz.i64(i64, i1)
declare i32 @llvm.bswap.i32(i32)
declare i16 @llvm.bswap.i16(i16)
declare i32 @llvm.fshl.i32(i32, i32, i32)
declare i64 @llvm.fshr.i64(i64, i64, i64)
declare i32 @llvm.umin.i32(i32, i32)
declare i32 @llvm.smax.i32(i32, i32)
declare i32 @llvm.abs.i32(i32, i1)
declare i8 @llvm.usub.sat.i8(i8, i8)
declare i16 @llvm.uadd.sat.i16(i16, i16)
declare { i32, i1 } @llvm.uadd.with.overflow.i32(i32, i32)
declare { i64, i1 } @llvm.smul.with.overflow.i64(i64, i64)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
)IR";

constexpr const char *kFunctions[] = {"narrow",    "wide16", "signed_ops", "swap_loop", "switches",  "bools",
                                      "floats",    "bit_ops", "widths",    "memory",    "relocated", "aggregates",
                                      "nested",    "irreducible", "keyword_names", "pointer_lanes"};

std::vector<std::uint64_t> interesting_values() {
    std::vector<std::uint64_t> values = {0,          1,          2,          3,          7,          31,
                                         32,         63,         64,         0x7f,       0x80,       0xff,
                                         0x7fff,     0x8000,     0xffff,     40000,      1234567,    0x7fffffff,
                                         0x80000000, 0xffffffff, ~0ull,      ~0ull - 1,  1ull << 63, (1ull << 63) - 1};
    for (double d : {1.5, -0.0, 3e9, -2.5e9, 1e300, -7.75, 0.1})
        values.push_back(std::bit_cast<std::uint64_t>(d));
    values.push_back(std::bit_cast<std::uint64_t>(std::numeric_limits<double>::quiet_NaN()));
    values.push_back(std::bit_cast<std::uint64_t>(std::numeric_limits<double>::infinity()));
    return values;
}

std::unique_ptr<llvm::orc::LLJIT> jit(std::unique_ptr<llvm::Module> module, std::unique_ptr<llvm::LLVMContext> context) {
    auto jit = llvm::orc::LLJITBuilder().create();
    if (!jit) {
        ADD_FAILURE() << llvm::toString(jit.takeError());
        return nullptr;
    }
    module->setDataLayout((*jit)->getDataLayout());
    module->setTargetTriple((*jit)->getTargetTriple());
    auto generator = llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(
        (*jit)->getDataLayout().getGlobalPrefix());
    if (!generator) {
        ADD_FAILURE() << llvm::toString(generator.takeError());
        return nullptr;
    }
    (*jit)->getMainJITDylib().addGenerator(std::move(*generator));
    // The static Windows CRT doesn't export the i128 division helpers.
    if (auto error = taroo::testing::define_compiler_support(**jit)) {
        ADD_FAILURE() << llvm::toString(std::move(error));
        return nullptr;
    }
    if (auto error = (*jit)->addIRModule(llvm::orc::ThreadSafeModule(std::move(module), std::move(context)))) {
        ADD_FAILURE() << llvm::toString(std::move(error));
        return nullptr;
    }
    return std::move(*jit);
}

// `source` compiled by clang to LLVM IR, or null (with a test failure).
std::unique_ptr<llvm::Module> compile(const std::string &source, llvm::LLVMContext &context, const char *opt) {
    llvm::SmallString<128> c_path, ir_path, err_path;
    for (auto [path, suffix] : {std::pair{&c_path, "c"}, {&ir_path, "ll"}, {&err_path, "txt"}})
        EXPECT_FALSE(llvm::sys::fs::createTemporaryFile("emit-c-test", suffix, *path));
    llvm::FileRemover remove_c(c_path), remove_ir(ir_path), remove_err(err_path);
    std::ofstream(c_path.c_str(), std::ios::binary) << source;
    const std::vector<llvm::StringRef> argv = {TAROO_CLANG_PATH, "-std=c23", opt, "-ffp-contract=off", "-fno-builtin",
                                               "-Werror", "-S", "-emit-llvm", "-o", ir_path, c_path};
    std::optional<llvm::StringRef> redirects[3] = {std::nullopt, llvm::StringRef(err_path), llvm::StringRef(err_path)};
    if (llvm::sys::ExecuteAndWait(TAROO_CLANG_PATH, argv, std::nullopt, redirects) != 0) {
        auto errors = llvm::MemoryBuffer::getFile(err_path);
        ADD_FAILURE() << "clang rejected the C:\n" << (errors ? (*errors)->getBuffer().str() : "") << "\n" << source;
        return nullptr;
    }
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseIRFile(ir_path, diagnostic, context);
    if (!module) ADD_FAILURE() << diagnostic.getMessage().str();
    return module;
}

std::unique_ptr<llvm::Module> parse(const char *text, llvm::LLVMContext &context) {
    llvm::SMDiagnostic diagnostic;
    auto module = llvm::parseAssemblyString(text, diagnostic, context);
    if (!module) {
        std::string message;
        llvm::raw_string_ostream os(message);
        diagnostic.print("emit_c_test", os);
        ADD_FAILURE() << message;
    }
    return module;
}

struct Init {
    Init() {
        llvm::InitializeNativeTarget();
        llvm::InitializeNativeTargetAsmPrinter();
    }
};

} // namespace

class EmitCRoundTrip : public ::testing::TestWithParam<const char *> {};

// Every edge case gives the IR's result through C, unoptimized and optimized
// (the optimizer exploits any undefined behaviour the C would have).
TEST_P(EmitCRoundTrip, MatchesTheIr) {
    static Init init;
    auto ir_context = std::make_unique<llvm::LLVMContext>();
    auto ir = parse(kModule, *ir_context);
    ASSERT_NE(ir, nullptr);
    ASSERT_FALSE(llvm::verifyModule(*ir, &llvm::errs()));
    auto c = analysis::emit_c(*ir);
    ASSERT_TRUE(c) << c.error().message;

    auto c_context = std::make_unique<llvm::LLVMContext>();
    auto compiled = compile(*c, *c_context, GetParam());
    ASSERT_NE(compiled, nullptr);
    auto ir_jit = jit(std::move(ir), std::move(ir_context));
    auto c_jit = jit(std::move(compiled), std::move(c_context));
    ASSERT_TRUE(ir_jit && c_jit);

    const std::vector<std::uint64_t> values = interesting_values();
    using Fn = std::uint64_t (*)(std::uint64_t, std::uint64_t);
    for (const char *name : kFunctions) {
        auto ir_fn = ir_jit->lookup(name), c_fn = c_jit->lookup(name);
        ASSERT_TRUE(static_cast<bool>(ir_fn)) << name << ": " << llvm::toString(ir_fn.takeError());
        ASSERT_TRUE(static_cast<bool>(c_fn)) << name << ": " << llvm::toString(c_fn.takeError());
        unsigned mismatches = 0;
        for (std::uint64_t a : values)
            for (std::uint64_t b : values) {
                const std::uint64_t want = ir_fn->toPtr<Fn>()(a, b), got = c_fn->toPtr<Fn>()(a, b);
                if (want != got && ++mismatches <= 3)
                    ADD_FAILURE() << std::format("{}({:#x}, {:#x}): IR {:#x}, C {:#x}", name, a, b, want, got);
            }
        EXPECT_EQ(mismatches, 0u) << name;
    }
}

INSTANTIATE_TEST_SUITE_P(EmitC, EmitCRoundTrip, ::testing::Values("-O0", "-O2"));

TEST(EmitC, ReadableScalarCode) {
    llvm::LLVMContext context;
    auto module = parse(R"(
        define i32 @add_or_sub(i32 %a, i32 %b, i1 %flag) {
        entry:
          br i1 %flag, label %t, label %f
        t:
          %s = add i32 %a, %b
          br label %done
        f:
          %d = add i32 %a, -1
          br label %done
        done:
          %r = phi i32 [ %s, %t ], [ %d, %f ]
          ret i32 %r
        }
    )", context);
    ASSERT_NE(module, nullptr);
    auto c = analysis::emit_c(*module);
    ASSERT_TRUE(c) << c.error().message;
    EXPECT_NE(c->find("u32 add_or_sub(u32 a, u32 b, bool flag) {"), std::string::npos) << *c;
    EXPECT_NE(c->find("r = a + b;"), std::string::npos) << *c;
    EXPECT_NE(c->find("r = a - 1u;"), std::string::npos) << *c;
    EXPECT_NE(c->find("return r;"), std::string::npos) << *c;
}

// Reducible control flow comes out as loops and ifs, without gotos.
TEST(EmitC, StructuredControlFlow) {
    llvm::LLVMContext context;
    auto module = parse(R"(
        define i32 @count(i32 %n, i32 %limit) {
        entry:
          br label %loop
        loop:
          %i = phi i32 [ 0, %entry ], [ %i1, %latch ]
          %sum = phi i32 [ 0, %entry ], [ %sum1, %latch ]
          %stop = icmp uge i32 %i, %n
          br i1 %stop, label %done, label %body
        body:
          %odd = and i32 %i, 1
          %isodd = icmp ne i32 %odd, 0
          br i1 %isodd, label %add, label %sub
        add:
          %a = add i32 %sum, %i
          br label %latch
        sub:
          %s = sub i32 %sum, 1
          br label %latch
        latch:
          %sum1 = phi i32 [ %a, %add ], [ %s, %sub ]
          %i1 = add i32 %i, 1
          %over = icmp ugt i32 %sum1, %limit
          br i1 %over, label %done, label %loop
        done:
          %r = phi i32 [ %sum, %loop ], [ %sum1, %latch ]
          ret i32 %r
        }
    )", context);
    ASSERT_NE(module, nullptr);
    auto c = analysis::emit_c(*module);
    ASSERT_TRUE(c) << c.error().message;
    EXPECT_NE(c->find("for (;;) {"), std::string::npos) << *c;
    EXPECT_NE(c->find("} else {"), std::string::npos) << *c;
    EXPECT_NE(c->find("break;"), std::string::npos) << *c;
    EXPECT_EQ(c->find("goto "), std::string::npos) << *c;
}

TEST(EmitC, SymbolsKeepTheirNames) {
    llvm::LLVMContext context;
    auto module = parse(R"(
        declare i64 @memcpy(i64, i64, i64, i64)
        define i64 @f.part.0(i64 %x) {
          %r = call i64 @memcpy(i64 %x, i64 1, i64 2, i64 3)
          ret i64 %r
        }
        define i32 @main() {
          ret i32 0
        }
    )", context);
    ASSERT_NE(module, nullptr);
    auto c = analysis::emit_c(*module);
    ASSERT_TRUE(c) << c.error().message;
    EXPECT_NE(c->find("u64 f_part_0(u64) __asm__(\"f.part.0\");"), std::string::npos) << *c;
    EXPECT_NE(c->find("u32 main_(void) __asm__(\"main\");"), std::string::npos) << *c;
    EXPECT_NE(c->find("extern u64 memcpy(u64, u64, u64, u64);"), std::string::npos) << *c;
}

TEST(EmitC, RefusesWhatItCannotTranslate) {
    llvm::LLVMContext context;
    auto module = parse(R"(
        define i64 @f(i64 %x) {
          %r = call i64 asm "bswap $0", "=r,0"(i64 %x)
          ret i64 %r
        }
    )", context);
    ASSERT_NE(module, nullptr);
    auto c = analysis::emit_c(*module);
    ASSERT_FALSE(c);
    EXPECT_EQ(c.error().code, ErrorCode::Unsupported);
    EXPECT_NE(c.error().message.find("inline asm"), std::string::npos) << c.error().message;
}
