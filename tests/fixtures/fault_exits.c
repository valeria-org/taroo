// Architectural #DE fault exits (divide-by-zero and signed overflow) for devirt
// behavioral tests.
typedef unsigned long long u64;
typedef long long i64;

__declspec(dllexport) __attribute__((noinline)) u64 fault_divide(u64 a) {
    return (a >> 8) / (a & 0xff) + (a & 0xff);
}

// Divides by zero for a >= 0xC000...; overflows for INT64_MIN / -1.
__declspec(dllexport) __attribute__((noinline)) u64 fault_signed(u64 a) {
    return (u64)((i64)a / ((i64)(a >> 62) - 3));
}
