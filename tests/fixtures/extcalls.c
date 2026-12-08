// External library call contracts for devirt behavioral tests.
// Imports CRT & Win32 functions from stub libraries; never loaded natively.
#define EXPORT __declspec(dllexport)
#define NOINLINE __attribute__((noinline))
typedef unsigned long long u64;

__declspec(dllimport) void *memset(void *, int, u64);
__declspec(dllimport) void *memcpy(void *, const void *, u64);
__declspec(dllimport) void *memmove(void *, const void *, u64);
__declspec(dllimport) int memcmp(const void *, const void *, u64);
__declspec(dllimport) u64 strlen(const char *);
__declspec(dllimport) void GetSystemInfo(void *);
__declspec(dllimport) int TlsSetValue(unsigned, void *);
__declspec(dllimport) void *TlsGetValue(unsigned);

EXPORT NOINLINE u64 extcalls_fill(u64 a) {
    volatile unsigned char buf[32];
    memset((void *)buf, (int)a, sizeof buf);
    return buf[3] + buf[31] * 7u + a;
}

EXPORT NOINLINE u64 extcalls_copy(u64 a) {
    u64 src[4] = {a, a * 3, a ^ 7, ~a}, dst[4];
    memcpy(dst, src, sizeof dst);
    const int same = memcmp(dst, src, sizeof dst) == 0;
    return dst[1] + dst[3] + same;
}

EXPORT NOINLINE u64 extcalls_overlap(u64 a) {
    unsigned char buf[16];
    for (int i = 0; i < 16; ++i) buf[i] = (unsigned char)(a >> (i & 7) * 8) + (unsigned char)i;
    memmove(buf + 2, buf, 12); // overlapping: source read before any write
    u64 r = 0;
    for (int i = 0; i < 16; ++i) r = r * 31 + buf[i];
    return r;
}

EXPORT NOINLINE u64 extcalls_opaque(u64 a) {
    unsigned char info[48];
    GetSystemInfo(info);
    const unsigned page = *(volatile unsigned *)(info + 4);
    TlsSetValue(3, (void *)a);
    return (u64)TlsGetValue(3) + page;
}

static const char kText[] = "external";
EXPORT NOINLINE u64 extcalls_length(u64 a) { return strlen(kText) * a; }
