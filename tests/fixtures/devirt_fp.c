// SSE scalar floating-point arithmetic, comparisons and conversions for devirt
// behavioral tests.
#define EXPORT __declspec(dllexport)
#define NOINLINE __attribute__((noinline))
typedef unsigned long long u64;
typedef long long i64;
typedef unsigned u32;
typedef int i32;

int _fltused;
static u64 bits(double d) {
    u64 r;
    __builtin_memcpy(&r, &d, 8);
    return r;
}

EXPORT NOINLINE u64 fp_arith(u64 a) {
    const double d = (double)(a >> 11) * 1e-3;
    const float f = (float)(i64)a * 0.25f;
    const double s = __builtin_sqrt(d) + d / 7.0 - (double)f;
    return bits(s) ^ (u64)(i64)(d * 0.5) ^ ((u64)(u32)(i32)f << 32);
}

EXPORT NOINLINE u64 fp_compare(u64 a) {
    double v[3];
    __builtin_memcpy(&v[0], &a, 8);
    v[1] = (double)(i64)a;
    const u64 nan = 0x7ff8000000000001ull;
    __builtin_memcpy(&v[2], &nan, 8);
    u64 acc = 0;
    for (int i = 0; i < 3; ++i) {
        acc = acc * 7 + (v[i] > 0.0) + 2 * (v[i] < 0.0) + 4 * (v[i] == v[i]) + 8 * !(v[i] <= 0.0);
        if (v[i] == v[i] && v[i] < 1e18 && v[i] > -1e18) acc ^= (u64)(i64)v[i] & 0xffff;
    }
    return acc;
}

EXPORT NOINLINE u64 fp_convert(u64 a) {
    const float f = (float)(double)(a & 0xffffffffffffull) * 3.0f;
    const double back = (double)f / 3.0;
    return bits(back) + (u64)(u32)(i32)(f * 1e-9f);
}
