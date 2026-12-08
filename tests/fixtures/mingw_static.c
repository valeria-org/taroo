// A DLL built by MinGW GCC (GNU as / ld): its COFF symbol table gives each
// static function a section-definition aux record, the shape LLVM flags
// SF_FormatSpecific. The loader must still list `helper` as a function.
static __attribute__((noinline)) int helper(int x) { return x * 3 + 1; }

__declspec(dllexport) int mingw_api(int x) { return helper(x) + helper(x + 1); }

int DllMainCRTStartup(void *instance, unsigned reason, void *reserved) {
    (void)instance;
    (void)reason;
    (void)reserved;
    return 1;
}
