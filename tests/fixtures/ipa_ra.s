# gcc -fipa-ra shapes (SysV): a caller keeps a callee's double result in
# xmm0 across a call to a local function it knows leaves xmm0 alone, copies
# it to xmm3, and keeps that across further local calls that do SSE math
# (each SSE instruction has a fault exit in the lift).
        .intel_syntax noprefix
        .text
        .globl  ipa_half
        .type   ipa_half, @function
        .hidden ipa_half
ipa_half:                       # double ipa_half(long n) = sum of i * 0.5, i < n
        xor     eax, eax        # rax written too: only callers say which result
        pxor    xmm0, xmm0
        test    rdi, rdi
        jle     2f
1:      pxor    xmm1, xmm1
        cvtsi2sd xmm1, rax
        mulsd   xmm1, qword ptr [rip + .Lhalf]
        addsd   xmm0, xmm1
        add     rax, 1
        cmp     rax, rdi
        jne     1b
2:      ret

        .globl  ipa_mix
        .type   ipa_mix, @function
        .hidden ipa_mix
ipa_mix:                        # int ipa_mix(long n): no vector registers
        lea     eax, [rdi + rdi*2 + 1]
        ret

        .globl  ipa_scale
        .type   ipa_scale, @function
        .hidden ipa_scale
ipa_scale:                      # float ipa_scale(float x) = x * x, xmm0 only
        mulss   xmm0, xmm0
        ret

        .globl  ipa_caller
        .type   ipa_caller, @function
        .hidden ipa_caller
ipa_caller:                     # int ipa_caller(long n)
        push    rbx
        mov     rbx, rdi
        call    ipa_half
        mov     rdi, rbx
        call    ipa_mix         # xmm0 still holds ipa_half's result
        movapd  xmm3, xmm0
        mov     esi, eax
        movss   xmm0, dword ptr [rip + .Ltwo]
        call    ipa_scale       # xmm3 kept
        cvttss2si eax, xmm0
        add     esi, eax
        cvttsd2si eax, xmm3
        add     eax, esi
        pop     rbx
        ret

        .section .rodata
        .p2align 3
.Lhalf: .double 0.5
.Ltwo:  .float 2.0
