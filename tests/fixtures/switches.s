# MSVC-style switch tables: RVA entries off __ImageBase.
# sw_rva: a 32-bit index (lea eax, [rcx-2]) range-checked, then used
#   zero-extended (rax) to index the table.
# sw_two: a 16-bit index checked by `c == 'z' || c - 'a' <u 5`, mapped by a
#   byte table to a case number, then through an RVA table.
        .intel_syntax noprefix
        .text
        .globl  sw_rva
sw_rva:
        lea     eax, [rcx - 2]
        cmp     eax, 3
        ja      .Lrva_default
        lea     rdx, [rip + __ImageBase]
        .att_syntax
        movl    .Lrva_table@IMGREL(%rdx,%rax,4), %ecx
        .intel_syntax noprefix
        add     rcx, rdx
        jmp     rcx
.Lrva_0:
        mov     eax, 10
        ret
.Lrva_1:
        mov     eax, 11
        ret
.Lrva_2:
        mov     eax, 12
        ret
.Lrva_3:
        mov     eax, 13
        ret
.Lrva_default:
        mov     eax, -1
        ret

        .globl  sw_two
sw_two:
        movzx   eax, cx
        cmp     eax, 122
        je      .Ltwo_dispatch
        lea     edx, [rax - 97]
        cmp     edx, 5
        jae     .Ltwo_default
.Ltwo_dispatch:
        sub     eax, 97
        lea     rdx, [rip + __ImageBase]
        .att_syntax
        movzbl  .Ltwo_map@IMGREL(%rdx,%rax), %eax
        movl    .Ltwo_table@IMGREL(%rdx,%rax,4), %ecx
        .intel_syntax noprefix
        add     rcx, rdx
        jmp     rcx
.Ltwo_a:
        mov     eax, 1
        ret
.Ltwo_b:
        mov     eax, 2
        ret
.Ltwo_z:
        mov     eax, 26
        ret
.Ltwo_default:
        xor     eax, eax
        ret

        .section .rdata,"dr"
        .p2align 2
.Lrva_table:
        .rva    .Lrva_0, .Lrva_1, .Lrva_2, .Lrva_3
.Ltwo_table:
        .rva    .Ltwo_a, .Ltwo_b, .Ltwo_z
# 'a'..'e' -> a, b, a, b, a; 'z' (index 25) -> z.
.Ltwo_map:
        .byte   0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0
        .byte   0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2
