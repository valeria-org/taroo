// GS-relative TEB reads and TLS variables for devirt behavioral tests.
#define EXPORT __declspec(dllexport)
#define NOINLINE __attribute__((noinline))
typedef unsigned long long u64;

unsigned int _tls_index;
static __declspec(thread) u64 t_counter = 5;
unsigned __int64 __readgsqword(unsigned long);
#pragma intrinsic(__readgsqword)

EXPORT NOINLINE u64 thread_stack(u64 a) {
    const u64 self = __readgsqword(0x30), base = __readgsqword(0x08);
    return (a ^ base) + (self & 0xfff);
}

EXPORT NOINLINE u64 thread_counter(u64 a) {
    const u64 before = t_counter;
    t_counter = before * 3 + a;
    return t_counter - before * 2;
}
