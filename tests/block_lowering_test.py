"""Native regression tests for the independent block-program LLVM exporter."""
import argparse
import ctypes
import json
import re
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_block_semantics import Expression, MASK
from lower_block_semantics import lower
from prove_block_program import exclude_instrumentation, extend_signature, totalize_proved_failure, validation_succeeded
from proof_normalize import reciprocal_certificate, normalize_reciprocals, quotient_domain, trap_contract
from prove_loop_steps import step_template, progress_contract
from complete_loop_proof import checked_prerequisites
from abi_memory import observe as observe_abi, constant as abi_constant
from prove_abi_memory import with_observable_read, rebind_initial_words, check_source_read_paths


class DAG:
    def __init__(self):
        self.nodes, self.inputs = [], []

    def node(self, op, width, *args, **extra):
        at = len(self.nodes)
        self.nodes.append(dict(id=at, op=op, width=width, args=list(args), **extra))
        return at

    def constant(self, width, value):
        return self.node("constant", width, value=hex(value & ((1 << width) - 1)))

    def input(self, address=0x100, width=64, zero=0, one=0):
        at = self.node("input", width, name=f"input{len(self.nodes)}")
        self.inputs.append(dict(id=at, address=hex(address), opaque=False,
                                known_zero=hex(zero), known_one=hex(one)))
        return at

    def expression(self, root):
        return Expression(dict(schema="taroo.bitvector.v1", exact=True, root=root,
                               nodes=self.nodes, inputs=self.inputs))


def program(name, blocks):
    return SimpleNamespace(metadata=dict(function=name, entry_block=0,
                           registers=dict(rcx="0x100", rax="0x200")), blocks=blocks)


class LoweringTests(unittest.TestCase):
    serial = 0

    def test_paired_cli_preserves_both_forms_and_trace_status(self):
        prefix = OPTIONS.work / "paired-export"
        metadata = dict(function="paired", entry_block=0, registers=dict(rcx="0x100", rax="0x200"))
        cfg = dict(exploration_complete=True, unresolved=[], entry_block=0,
                   blocks=[dict(id=0, successors=[], instructions=[0])], instructions=[dict(returned=True)])
        value = dict(schema="taroo.bitvector.v1", exact=True, root=0,
                     nodes=[dict(id=0, op="constant", width=64, args=[], value="0x7")], inputs=[])
        row = dict(block=0, semantics=dict(complete=True, entry_constants={}, outcomes=[
            dict(exact=True, gaps=[], guards=[], stop="returned", memory_trace_complete=True,
                 effects=[dict(address="0x200", bytes=8, value=value)])]))
        for suffix, data in ((".cfg.json", cfg), (".blocks.meta.json", metadata), (".blocks.jsonl", row)):
            Path(str(prefix) + suffix).write_text(json.dumps(data) + "\n")
        checked, projected = OPTIONS.work / "paired-checked.ll", OPTIONS.work / "paired-projected.ll"
        tool = Path(__file__).resolve().parents[1] / "tools/lower_block_semantics.py"
        subprocess.run([sys.executable, "-B", str(tool), str(prefix), str(checked), "--also-project", str(projected)], check=True, capture_output=True)
        from check_block_semantics import Program
        original = Program(str(prefix))
        for path, project in ((checked, False), (projected, True)):
            self.assertEqual(path.read_text(), lower(original, project=project)[0])
            contract = json.loads(Path(str(path) + ".json").read_text())
            self.assertTrue(contract["recovery_memory_trace_complete"])
            self.assertEqual(len(contract["source_exports"]), 3)
        invalid = subprocess.run([sys.executable, "-B", str(tool), str(prefix), str(checked), "--also-project", str(checked)], capture_output=True)
        self.assertNotEqual(invalid.returncode, 0)

    def abi_fixture(self):
        names = ["rax", "rcx", "rsp", "rip", "df", "rbx", "rbp", "rsi", "rdi", "r12", "r13", "r14", "r15", "fpcw", "mxcsr", "rflags_control"] + [f"zmm{i}" for i in range(6, 16)]
        regs = {name: 0x10000 + i * 16 for i, name in enumerate(names)}
        initial = {}
        for at, size, value in ((regs["rsp"], 8, 0x20000), (0x20000, 8, 0x30000), (regs["rflags_control"], 8, 0)):
            initial.update({at + i: (value >> (8 * i)) & 255 for i in range(size)})
        effect = (regs["rsp"], 8, abi_constant(0x20008))
        p = program("recovered", {0: [(initial, [(None, "returned", [], [effect])])]})
        p.metadata.update(ordered_memory_accesses=True, state_base="0x10000", state_bytes=0x1000,
            registers={k: hex(v) for k, v in regs.items()}, register_storage=[dict(name=k, address=hex(v), bytes=16 if k.startswith("zmm") else 8) for k, v in regs.items()],
            image_segments=[dict(address="0x40000", bytes=0x1000, permissions="rw-", name=".data")],
            symbolic_memory=[dict(address="0x40008", bytes=8)])
        zero = dict(schema="taroo.bitvector.v1", exact=True, root=0, nodes=[dict(id=0, op="input", width=64, args=[])],
                    inputs=[dict(id=0, address="0x40008", opaque=False, known_zero="0x0", known_one="0x0")])
        event = dict(kind="read", address="0x40008", bytes=8, value=zero)
        outcome = dict(memory_trace_complete=True, stop="returned", next="0x30000", memory_accesses=[event],
                       effects=[dict(address=hex(effect[0]), bytes=8)])
        return p, [dict(block=0, semantics=dict(outcomes=[outcome]))], regs

    def test_abi_observer_rejects_public_writes_and_wrong_read_counts(self):
        for mutation in ("public-write", "missing-read", "duplicate-read", "partial-read", "state-alias", "wrong-return", "constant-global", "incomplete"):
            p, rows, _ = self.abi_fixture()
            outcome = rows[0]["semantics"]["outcomes"][0]
            event = outcome["memory_accesses"][0]
            if mutation == "public-write": event["kind"] = "write"
            elif mutation == "missing-read": outcome["memory_accesses"] = []
            elif mutation == "duplicate-read": outcome["memory_accesses"].append(dict(event))
            elif mutation == "partial-read": event["bytes"] = 4
            elif mutation == "state-alias": event["address"] = "0x10000"
            elif mutation == "wrong-return": outcome["next"] = "0x30008"
            elif mutation == "constant-global": event["value"]["inputs"][0]["known_zero"] = "0x1"
            else: outcome["memory_trace_complete"] = False
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                observe_abi(p, rows, 0x1f000, 0x40008)

    def test_abi_saved_register_corruption_is_false(self):
        for corrupt in (False, True):
            p, rows, regs = self.abi_fixture()
            if corrupt:
                p.blocks[0][0][1][0][3].append((regs["rbx"], 8, abi_constant(123)))
                rows[0]["semantics"]["outcomes"][0]["effects"].append(dict(address=hex(regs["rbx"]), bytes=8))
            observed, cert = observe_abi(p, rows, 0x1f000, 0x40008)
            self.assertEqual(cert["public_writes"], 0)
            ir, _ = lower(observed, "zero", observation="contracts", max_steps=3)
            # Match the ctypes i64 ABI, retaining the i1 Boolean internally.
            ir = ir.replace("@recovered(", "@checked(")
            ir += "\ndefine i64 @recovered(i64 %arg) {\n %ok = call i1 @checked(i64 %arg)\n %wide = zext i1 %ok to i64\n ret i64 %wide\n}\n"
            fn, _ = self.compile(ir, unary=True)
            self.assertEqual(fn(0), int(not corrupt))

    def test_observable_read_removes_pure_attributes_without_eating_newlines(self):
        pure = "; Function Attrs: nosync memory(none)\ndefine i64 @recovered(i64 %arg) #0 {\n ret i64 %arg\n}\nattributes #0 = { nosync memory(none) }\n"
        emitted = with_observable_read(pure, "recovered", "barrier")
        self.assertIn("\ndefine i64 @recovered", emitted)
        self.assertEqual(emitted.count("load atomic volatile i64"), 1)
        self.assertNotIn("memory(none)", emitted)
        self.assertNotIn("nosync", emitted)
        emitted = emitted.replace("@barrier = external global i64, align 8", "@barrier = global i64 7, align 8")
        fn, _ = self.compile(emitted, unary=True)
        self.assertEqual(fn(42), 42)
        with self.assertRaises(ValueError): with_observable_read(emitted, "recovered", "barrier")

    def test_proof_bridge_rebinds_state_by_address(self):
        ir = "define i64 @recovered(i64 noundef %arg, i64 noundef %initial0, i64 noundef %initial1) {\n ret i64 %initial0\n}\n"
        rebound = rebind_initial_words(ir, "recovered", ["0x20", "0x10"], ["0x10", "0x20", "0x30"])
        self.assertIn("ret i64 %initial1", rebound)
        self.assertIn("i64 noundef %initial2)", rebound)
        with self.assertRaises(ValueError): rebind_initial_words(ir, "recovered", ["0x20", "0x10"], ["0x10"])

    def test_source_effect_check_counts_paths_not_text_occurrences(self):
        load = "%read = load atomic volatile i64, ptr @barrier acquire, align 8"
        valid = "define i64 @recovered(i64 %arg) {\nentry:\n " + load + "\n ret i64 %arg\n}\n"
        check_source_read_paths(valid, "recovered", load)
        conditional = "define i64 @recovered(i64 %arg) {\nentry:\n br i1 true, label %readblock, label %exit\nreadblock:\n " + load + "\n br label %exit\nexit:\n ret i64 %arg\n}\n"
        loop = conditional.replace("br label %exit\nexit:", "br i1 true, label %readblock, label %exit\nexit:")
        for invalid in (valid.replace(load, ""), conditional, loop):
            with self.assertRaises(ValueError): check_source_read_paths(invalid, "recovered", load)

    LOOP = '''define i64 @recovered(i64 noundef %arg) {
entry:
 br label %loop
loop:
 %i = phi i64 [ 0, %entry ], [ %nexti, %loop ]
 %acc = phi i64 [ %arg, %entry ], [ %nextacc, %loop ]
 %nexti = add i64 %i, 1
 %nextacc = add i64 %acc, %nexti
 %again = icmp ult i64 %nexti, 3
 br i1 %again, label %loop, label %exit
exit:
 ret i64 %nextacc
}'''

    def test_loop_induction_extracts_initial_state_and_tags(self):
        template, state = step_template(self.LOOP)
        self.assertEqual(state["initial_counter"], 0)
        for counter, expected in ((0, (11, 1, 0)), (2, (13, 0, 1))):
            ir = template.replace("PROOF_COUNTER", str(counter))
            for index, value in enumerate(expected):
                wrapper = f"\ndefine i64 @recovered(i64 %arg) {{\n %state = call i192 @step(i64 %arg)\n %field = lshr i192 %state, {index * 64}\n %word = trunc i192 %field to i64\n ret i64 %word\n}}\n"
                fn, _ = self.compile(ir + wrapper, unary=True)
                self.assertEqual(fn(10), value)
        for bad in (self.LOOP.replace("[ 0, %entry ]", "[ 1, %entry ]"),
                    self.LOOP.replace("entry:\n br", "entry:\n %extra = add i64 %arg, 1\n br")):
            with self.assertRaises(ValueError): step_template(bad)

    def test_loop_progress_rejects_counter_aliasing_return_tag(self):
        # The full 64-bit next counter and the return/trap tag occupy disjoint
        # words. A huge next counter must never masquerade as a normal return.
        bad = self.LOOP.replace("%nexti = add i64 %i, 1", "%nexti = add i64 %i, -9223372036854775808").replace("br i1 %again, label %loop, label %exit", "br label %loop")
        template, _ = step_template(bad)
        checked = progress_contract(template.replace("PROOF_COUNTER", "0"), 0, 3)
        checked += "\ndefine i64 @recovered(i64 %arg) {\n %ok = call i1 @step(i64 %arg)\n %wide = zext i1 %ok to i64\n ret i64 %wide\n}\n"
        fn, _ = self.compile(checked, unary=True)
        self.assertEqual(fn(10), 0)

    def test_composition_rejects_missing_or_duplicate_prerequisites(self):
        report = OPTIONS.work / "bad-prerequisites.json"
        obligation = dict(name="source-return-equivalence", direction="forward", status="proved")
        for obligations in ([], [obligation] * 4):
            report.write_text(json.dumps(dict(obligations=obligations)), encoding="utf-8")
            with self.assertRaises(ValueError): checked_prerequisites(report, report)

    def test_reciprocal_certificate_exhaustive_small_widths(self):
        accepted = 0
        for width in range(2, 9):
            for divisor in range(2, min(20, 1 << width)):
                for shift in range(width, 2 * width):
                    multiplier = ((1 << shift) + divisor - 1) // divisor
                    cert = reciprocal_certificate(width, 2 * width, multiplier, shift)
                    if cert:
                        accepted += 1
                        for x in range(1 << width):
                            self.assertEqual((x * multiplier) >> shift, x // cert["divisor"])
        self.assertGreater(accepted, 100)
        self.assertEqual(reciprocal_certificate(64, 128, 7870610804782742023, 73)["divisor"], 1200)
        self.assertIsNone(reciprocal_certificate(64, 128, 7870610804782742022, 73))
        self.assertIsNone(reciprocal_certificate(64, 128, 7870610804782742024, 73))

    def test_quotient_domain_covers_uint64_and_rejects_overflow_pairs(self):
        ir = '''define i64 @recovered(i64 noundef %arg) {
entry:
 %q = udiv i64 %arg, 1200
 %r = urem i64 %arg, 1200
 %a = xor i64 %arg, %q
 %b = xor i64 %a, %r
 ret i64 %b
}'''
        transformed, cert = quotient_domain(ir, 1200)
        self.assertNotIn("udiv", transformed)
        self.assertNotIn("urem", transformed)
        fn, _ = self.compile(transformed, unary=True)
        fn.argtypes = [ctypes.c_uint64, ctypes.c_uint64]
        for arg in (0, 1, 1199, 1200, 1201, MASK - 1, MASK):
            q, r = divmod(arg, 1200)
            self.assertEqual(fn(q, r), arg ^ q ^ r)
        self.assertEqual(fn(0, 1200), 0)
        self.assertEqual(fn(cert["quotient_max"] + 1, 0), 0)
        self.assertEqual(fn(cert["quotient_max"], cert["last_remainder_max"] + 1), 0)

    def test_reciprocal_rewrite_checks_exact_def_use_chain(self):
        ir = '''define i64 @recovered(i64 noundef %arg) {
entry:
 %wide = zext i64 %arg to i128
 %product = mul nuw nsw i128 %wide, 7870610804782742023
 %shifted = lshr i128 %product, 73
 %q = trunc nuw nsw i128 %shifted to i64
 ret i64 %q
}'''
        normalized, certs = normalize_reciprocals(ir)
        self.assertEqual(len(certs), 1)
        self.assertIn("%q = udiv i64 %arg, 1200", normalized)
        original, _ = self.compile(ir, unary=True)
        rewritten, _ = self.compile(normalized, unary=True)
        for arg in (0, 1, 1199, 1200, 1201, 1 << 63, MASK):
            self.assertEqual(original(arg), arg // 1200)
            self.assertEqual(rewritten(arg), arg // 1200)
        for mutation in (ir.replace("zext", "sext"), ir.replace("lshr", "ashr"),
                         ir.replace("7870610804782742023", "7870610804782742022")):
            self.assertEqual(normalize_reciprocals(mutation), (mutation, []))

    def test_projected_trap_is_false_not_an_assumption(self):
        ir = '''define i64 @recovered(i64 noundef %arg) {
entry:
 %ok = icmp eq i64 %arg, 42
 br i1 %ok, label %success, label %failure
success:
 ret i64 %arg
failure:
 tail call void @llvm.trap()
 unreachable
}
declare void @llvm.trap()
'''
        checked = trap_contract(ir).replace("@recovered(", "@checked(")
        checked += "\ndefine i64 @recovered(i64 %arg) {\n %ok = call i1 @checked(i64 %arg)\n %wide = zext i1 %ok to i64\n ret i64 %wide\n}\n"
        fn, _ = self.compile(checked, unary=True)
        self.assertEqual(fn(42), 1)
        self.assertEqual(fn(43), 0)

    def compile(self, ir, extension=".ll", unary=False):
        LoweringTests.serial += 1
        base = OPTIONS.work / str(LoweringTests.serial)
        source, library = base.with_suffix(extension), base.with_suffix(".dll" if sys.platform == "win32" else ".so")
        source.write_text(ir, encoding="utf-8")
        command = [OPTIONS.clang, "-O2", "-shared", "-nostdlib", "-fuse-ld=lld", "-Wno-override-module"]
        if extension == ".c": command += ["-std=c23"]
        command += ["-Wl,/noentry,/export:recovered"] if sys.platform == "win32" else ["-fPIC"]
        subprocess.run(command + [str(source), "-o", str(library)], check=True, capture_output=True, text=True)
        dll = ctypes.CDLL(str(library.resolve()))
        # Keep DLL objects live for the entire test.
        self.libraries = getattr(self, "libraries", []) + [dll]
        fn = dll.recovered
        fn.argtypes, fn.restype = [ctypes.c_uint64] + ([] if unary else [ctypes.c_void_p]), ctypes.c_uint64
        return fn, library

    def c_function(self, ir):
        source = OPTIONS.work / "c-input.ll"
        output = OPTIONS.work / "c-output.c"
        source.write_text(ir, encoding="utf-8")
        subprocess.run([OPTIONS.ir_to_c, str(source), str(output)], check=True, capture_output=True, text=True)
        return self.compile(output.read_text(encoding="utf-8"), ".c", unary=True)[0]

    def expression_function(self, dag, root):
        expr = dag.expression(root)
        p = program("recovered", {0: [({}, [(None, "returned", [], [(0x200, 8, expr)])])]})
        ir, _ = lower(p)
        return self.compile(ir)[0]

    def assert_traps(self, library, seed):
        # Contain the intentionally rejected call in a child process and disable
        # Windows fault dialogs. A valid sibling call is tested before this.
        code = "import ctypes,sys\n"
        if sys.platform == "win32": code += "ctypes.windll.kernel32.SetErrorMode(0x8003)\n"
        code += "f=ctypes.CDLL(sys.argv[1]).recovered\nf.argtypes=[ctypes.c_uint64,ctypes.c_void_p]\nf.restype=ctypes.c_uint64\nf(int(sys.argv[2]),None)\n"
        child = subprocess.run([sys.executable, "-B", "-c", code, str(library.resolve()), str(seed)], capture_output=True)
        self.assertNotEqual(child.returncode, 0, child.stderr)

    def test_total_unsigned_division_and_remainder(self):
        for width in (1, 8, 24, 64):
            for op in ("udiv", "urem"):
                with self.subTest(width=width, op=op):
                    dag = DAG()
                    divisor = dag.input()
                    if width != 64: divisor = dag.node("extract", width, divisor, offset=0)
                    dividend = (1 << width) - 1
                    value = dag.node(op, width, dag.constant(width, dividend), divisor)
                    root = value if width == 64 else dag.node("zext", 64, value)
                    fn = self.expression_function(dag, root)
                    for seed in (0, 1, 2, 7, 255, 256, 1 << 63, MASK):
                        divisor_value = seed & ((1 << width) - 1)
                        expected = (dividend // divisor_value if op == "udiv" else dividend % divisor_value) if divisor_value else dividend
                        memory = {0x100 + i: (seed >> (i * 8)) & 255 for i in range(8)}
                        self.assertEqual(dag.expression(root).evaluate(memory), expected)
                        self.assertEqual(fn(seed, None), expected)

    def test_total_signed_division_and_remainder(self):
        for width in (1, 8, 24, 64):
            mask = (1 << width) - 1
            for op in ("sdiv", "srem"):
                with self.subTest(width=width, op=op):
                    dag = DAG()
                    source = dag.input()
                    if width < 64:
                        dividend = dag.node("extract", width, source, offset=0)
                        divisor = dag.node("extract", width, source, offset=width)
                        words = sorted({v & mask for v in range(-16, 16)} |
                                       {1 << (width - 1), (1 << (width - 1)) - 1})
                        seeds = [a | (b << width) for a in words for b in words]
                    else:
                        dividend = source
                        high = dag.node("lshr", 64, source, dag.constant(64, 61))
                        selector = dag.node("and", 64, high, dag.constant(64, 3))
                        divisor = dag.node("sub", 64, selector, dag.constant(64, 1))
                        seeds = [0, 1, 7, MASK, MASK - 6, 1 << 63, (1 << 63) - 1]
                        seeds += [(tag << 61) | low for tag in range(8) for low in (0, 1, 7)]
                    value = dag.node(op, width, dividend, divisor)
                    root = value if width == 64 else dag.node("zext", 64, value)
                    fn = self.expression_function(dag, root)
                    for seed in seeds:
                        a = seed & mask
                        b = ((seed >> width) & mask) if width < 64 else (((seed >> 61) & 3) - 1) & mask
                        sa = a - (1 << width) if a & (1 << (width - 1)) else a
                        sb = b - (1 << width) if b & (1 << (width - 1)) else b
                        if sb == 0:
                            expected = (1 if sa < 0 else -1) if op == "sdiv" else sa
                        else:
                            q = abs(sa) // abs(sb)
                            if (sa < 0) != (sb < 0): q = -q
                            expected = q if op == "sdiv" else sa - q * sb
                        expected &= mask
                        memory = {0x100 + i: (seed >> (i * 8)) & 255 for i in range(8)}
                        self.assertEqual(dag.expression(root).evaluate(memory), expected)
                        self.assertEqual(fn(seed, None), expected)

    def test_total_shifts_and_rotations_with_wide_counts(self):
        for op in ("shl", "lshr", "ashr", "rotl", "rotr"):
            with self.subTest(op=op):
                dag = DAG()
                x, count = dag.constant(8, 0x81), dag.input()
                shifted = dag.node(op, 8, x, count)
                root = dag.node("zext", 64, shifted)
                fn = self.expression_function(dag, root)
                for seed in (0, 1, 7, 8, 9, 63, 64, 255, 1 << 63, MASK):
                    memory = {0x100 + i: (seed >> (8 * i)) & 255 for i in range(8)}
                    self.assertEqual(fn(seed, None), dag.expression(root).evaluate(memory))

    def test_simultaneous_writes_and_loop_carried_state(self):
        dag = DAG()
        arg, count = dag.input(), dag.input(0x300)
        one, three = dag.constant(64, 1), dag.constant(64, 3)
        increment = dag.node("add", 64, count, one)
        total = dag.node("add", 64, arg, count)
        again = dag.node("ult", 1, count, three)
        done = dag.node("uge", 1, count, three)
        # Both writes read the old counter. Sequential effect evaluation would
        # incorrectly add 1+2+3 instead of 0+1+2.
        p = program("recovered", {
            0: [({0x300 + i: 0 for i in range(8)}, [(1, "dispatch", [], [])])],
            1: [({}, [(1, "dispatch", [dag.expression(again)], [
                (0x300, 8, dag.expression(increment)), (0x100, 8, dag.expression(total))]),
                (None, "returned", [dag.expression(done)], [(0x200, 8, dag.expression(arg))])])]})
        for project in (False, True):
            ir, _ = lower(p, project=project)
            fn, _ = self.compile(ir)
            for seed in (0, 1, MASK - 1, MASK): self.assertEqual(fn(seed, None), (seed + 3) & MASK)

    def test_overlap_consistency_and_known_bit_checks(self):
        dag = DAG()
        arg = dag.input(zero=1)
        constant = dag.constant(64, 42)
        p = program("recovered", {0: [({}, [
            (None, "returned", [], [(0x200, 8, dag.expression(arg))]),
            (None, "returned", [], [(0x200, 8, dag.expression(constant))])])]})
        fn, library = self.compile(lower(p)[0])
        self.assertEqual(fn(42, None), 42)
        # 41 invalidates the first candidate's KnownBits and leaves the second.
        self.assertEqual(fn(41, None), 42)
        self.assert_traps(library, 40)
        p.blocks[0][0][1].pop()
        fn, library = self.compile(lower(p)[0])
        self.assertEqual(fn(42, None), 42)
        self.assert_traps(library, 41)

    def contract_function(self, p, steps):
        ir, metadata = lower(p, "scalars", observation="contracts", max_steps=steps)
        self.assertNotIn("call void @llvm.trap", ir)
        self.assertNotIn("@llvm.assume", ir)
        # i1 has no portable C ABI: widen explicitly instead of interpreting
        # the unspecified upper return-register bits as ctypes.c_bool.
        params = ", ".join(f"i64 %p{i}" for i in range(1 + len(metadata["scalar_word_addresses"])))
        ir = ir.replace("@recovered(", "@checked(")
        ir += f"\ndefine i64 @recovered({params}) {{\n %ok = call i1 @checked({params})\n %wide = zext i1 %ok to i64\n ret i64 %wide\n}}\n"
        fn, _ = self.compile(ir, unary=True)
        fn.argtypes = [ctypes.c_uint64] * (1 + len(metadata["scalar_word_addresses"]))
        return fn, metadata

    def test_contract_bound_includes_return_and_rejects_nontermination(self):
        dag = DAG()
        arg = dag.input()
        p = program("recovered", {
            0: [({}, [(1, "dispatch", [], [])])],
            1: [({}, [(None, "returned", [], [(0x200, 8, dag.expression(arg))])])]})
        for steps, expected in ((1, False), (2, True), (3, True)):
            fn, meta = self.contract_function(p, steps)
            self.assertEqual(fn(17, *([MASK] * len(meta["scalar_word_addresses"]))), expected)
        p.blocks[1] = [({}, [(1, "dispatch", [], [])])]
        fn, meta = self.contract_function(p, 4)
        self.assertFalse(fn(17, *([0] * len(meta["scalar_word_addresses"]))))
        with self.assertRaises(ValueError): lower(p, project=True, observation="contracts")

    def test_contract_checks_arbitrary_state_and_ambiguous_results(self):
        dag = DAG()
        state = dag.input(0x300, zero=1)
        value = dag.expression(state)
        p = program("recovered", {0: [({}, [(None, "returned", [], [(0x200, 8, value)])])]})
        fn, meta = self.contract_function(p, 1)
        def invoke(fn, meta, state):
            return fn(0, *(state if int(at, 16) == 0x300 else MASK for at in meta["scalar_word_addresses"]))
        self.assertTrue(invoke(fn, meta, 42))
        self.assertFalse(invoke(fn, meta, 43))
        p.blocks[0][0][1].append((None, "returned", [], [(0x200, 8, dag.expression(dag.constant(64, 42)))]))
        fn, meta = self.contract_function(p, 1)
        self.assertTrue(invoke(fn, meta, 42))
        self.assertTrue(invoke(fn, meta, 43))  # Only the constant outcome is applicable.
        self.assertFalse(invoke(fn, meta, 40))  # Two applicable outcomes disagree.
        # A later specialized byte is a check, not an assumed initial value.
        p.blocks = {0: [({}, [(1, "dispatch", [], [])])],
                    1: [({0x300: 42}, [(None, "returned", [], [(0x200, 8, value)])])]}
        fn, meta = self.contract_function(p, 2)
        self.assertTrue(invoke(fn, meta, 42))
        self.assertFalse(invoke(fn, meta, 40))

    def test_proof_instrumentation_exclusion_is_explicit_and_unused(self):
        ir = "define i64 @recovered(i64 %arg) {\nentry:\n %marker = load volatile i64, ptr @barrier\n ret i64 %arg\n}\n"
        unchanged, removed = exclude_instrumentation(ir, None)
        self.assertEqual((unchanged, removed), (ir, []))
        clean, removed = exclude_instrumentation(ir, "barrier")
        self.assertEqual(len(removed), 1)
        self.assertNotIn("load volatile", clean)
        for bad in (ir.replace("ret i64 %arg", "ret i64 %marker"), ir.replace("%marker", "%0"), clean):
            with self.assertRaises(ValueError): exclude_instrumentation(bad, "barrier")
        self.assertIn("i64 noundef %initial0", extend_signature(clean, "recovered", 1))
        for bad in (clean.replace("i64 %arg", "ptr %arg"), clean.replace("i64 %arg", "i64 %arg, i64 %extra"), clean.replace("%arg", "%initial0")):
            with self.assertRaises(ValueError): extend_signature(bad, "recovered", 1)
        self.assertEqual(totalize_proved_failure("invalid:\n  call void @llvm.trap()\n  unreachable\n"), "invalid:\n  ret i64 0\n")
        with self.assertRaises(ValueError): totalize_proved_failure("unreachable")
        self.assertTrue(validation_succeeded(SimpleNamespace(returncode=0, stdout="1 valid, 0 invalid, 0 not decided")))
        for code, output in ((1, "1 valid, 0 invalid, 0 not decided"), (124, ""),
                             (0, "0 valid, 0 invalid, 1 not decided"), (0, "0 valid, 1 invalid, 0 not decided"),
                             (0, "0 valid, 0 invalid, 0 not decided"), (0, "")):
            self.assertFalse(validation_succeeded(SimpleNamespace(returncode=code, stdout=output)))

    def test_disjoint_guards_with_colliding_arena_ids(self):
        outcomes = []
        for match, answer in ((0, 111), (1, 222)):
            dag = DAG()
            arg, c = dag.input(), dag.constant(64, match)
            guard = dag.node("eq", 1, arg, c)
            result = dag.constant(64, answer)
            outcomes.append((None, "returned", [dag.expression(guard)], [(0x200, 8, dag.expression(result))]))
        fn, library = self.compile(lower(program("recovered", {0: [({}, outcomes)]}))[0])
        self.assertEqual(fn(0, None), 111)
        self.assertEqual(fn(1, None), 222)
        self.assert_traps(library, 2)

    def test_projection_slices_partial_words_without_zeroing_live_inputs(self):
        dag = DAG()
        arg, unused = dag.input(), dag.input(0x300, 32)
        low = dag.node("extract", 32, arg, offset=0)
        packed = dag.node("concat", 64, unused, low)
        source = dag.input(0x400, 32)
        output = dag.node("zext", 64, source)
        p = program("recovered", {
            0: [({}, [(1, "dispatch", [], [(0x400, 8, dag.expression(packed))])])],
            1: [({}, [(None, "returned", [], [(0x200, 8, dag.expression(output))])])]})
        fn, _ = self.compile(lower(p, project=True)[0])
        self.assertEqual(fn(0x12345678abcdef12, None), 0xabcdef12)

    def test_projection_preserves_specialization_selectors(self):
        for selector in ("constants", "known_bits"):
            dag = DAG()
            arg = dag.input()
            bit = dag.node("and", 64, arg, dag.constant(64, 1))
            variants = []
            for choice in (0, 1):
                arm = DAG()
                answer = arm.expression(arm.constant(64, 100 + choice))
                effects = [(0x200, 8, answer)]
                constants = {0x300: choice} if selector == "constants" else {}
                if selector == "known_bits":
                    # This effect is dead in the return slice, but the input's
                    # bit fact selects which constant return is applicable.
                    source = arm.input(0x300, zero=1 - choice, one=choice)
                    effects.append((0x400, 8, arm.expression(source)))
                variants.append((constants, [(None, "returned", [], effects)]))
            p = program("recovered", {
                0: [({}, [(1, "dispatch", [], [(0x300, 8, dag.expression(bit))])])],
                1: variants})
            for projected in (False, True):
                with self.subTest(selector=selector, projected=projected):
                    fn, _ = self.compile(lower(p, project=projected)[0])
                    for seed in [*range(256), MASK, MASK - 1, 1 << 63]:
                        self.assertEqual(fn(seed, None), 100 + (seed & 1))

    def test_unknown_operation_fails_closed(self):
        dag = DAG()
        x = dag.input()
        bad = dag.node("unknown", 64, x)
        p = program("recovered", {0: [({}, [(None, "returned", [], [(0x200, 8, dag.expression(bad))])])]})
        with self.assertRaisesRegex(ValueError, "does not implement unknown"): lower(p)

    def test_pure_ssa_cse_shares_outcomes_without_aliasing_arena_ids(self):
        outcomes = []
        for tag in (0, 1):
            dag = DAG()
            arg = dag.input()
            product = dag.node("mul", 64, arg, dag.constant(64, 3))
            value = dag.node("add", 64, product, dag.constant(64, 7))
            bit = dag.node("and", 64, arg, dag.constant(64, 1))
            guard = dag.node("eq", 1, bit, dag.constant(64, tag))
            outcomes.append((None, "returned", [dag.expression(guard)], [(0x200, 8, dag.expression(value))]))
        p = program("recovered", {0: [({}, outcomes)]})
        ir, _ = lower(p)
        self.assertEqual(len(re.findall(r" = mul i64 %v\d+, 3\n", ir)), 1)
        fn, _ = self.compile(ir)
        for seed in (0, 1, 2, 99, 1 << 63, MASK): self.assertEqual(fn(seed, None), (seed * 3 + 7) & MASK)
        # Both arenas use the same IDs, but a different constant is a different
        # pure instruction, even when every node ID and shape coincide.
        second = outcomes[1][3][0][2]
        for node in second.nodes.values():
            if node["op"] == "constant" and node["value"] == "0x3": node["value"] = "0x5"
        ir, _ = lower(p)
        self.assertEqual(len(re.findall(r" = mul i64 %v\d+, [35]\n", ir)), 2)
        fn, _ = self.compile(ir)
        for seed in (0, 1, 2, 99, MASK): self.assertEqual(fn(seed, None), (seed * (5 if seed & 1 else 3) + 7) & MASK)

    def test_pure_ssa_cse_retains_known_bits_and_arena_consistency(self):
        outcomes = []
        for tag in (0, 1):
            dag = DAG()
            arg = dag.input(zero=1 - tag, one=tag)
            value = dag.node("add", 64, arg, dag.constant(64, 10 + tag))
            outcomes.append((None, "returned", [], [(0x200, 8, dag.expression(value))]))
        fn, _ = self.compile(lower(program("recovered", {0: [({}, outcomes)]}))[0])
        for seed in (0, 1, 2, 3, MASK): self.assertEqual(fn(seed, None), (seed + 10 + (seed & 1)) & MASK)
        arg, constant = DAG(), DAG()
        guard = arg.expression(arg.input())
        effect = constant.expression(constant.constant(64, 42))
        with self.assertRaisesRegex(ValueError, "inconsistent node ID inside outcome"):
            lower(program("recovered", {0: [({}, [(None, "returned", [guard], [(0x200, 8, effect)])])]}))

    def test_pure_ssa_cse_does_not_reuse_sibling_apply_definitions(self):
        dag = DAG()
        arg = dag.input()
        bit = dag.node("and", 64, arg, dag.constant(64, 1))
        value = dag.constant(8, 42)
        guards = [dag.node("eq", 1, bit, dag.constant(64, tag)) for tag in (0, 1)]
        answer = dag.input(0x300)
        p = program("recovered", {
            0: [({}, [(tag + 1, "dispatch", [dag.expression(guard)], [(0x300, 1, dag.expression(value))])
                      for tag, guard in enumerate(guards)])],
            1: [({}, [(None, "returned", [], [(0x200, 8, dag.expression(answer))])])],
            2: [({}, [(None, "returned", [], [(0x200, 8, dag.expression(answer))])])]})
        ir, _ = lower(p, "zero")
        definitions, region = {}, None
        for line in ir.splitlines():
            if line.endswith(":"): region = line[:-1]
            match = re.match(r"\s*(%v\d+) =", line)
            if region == "b0.apply1":
                for reference in re.findall(r"%v\d+", line[match.end():] if match else line):
                    self.assertNotEqual(definitions.get(reference), "b0.apply0")
            if match: definitions[match[1]] = region
        fn, _ = self.compile(ir, unary=True)
        for seed in (0, 1, 2, 3, MASK): self.assertEqual(fn(seed), 42)

    def test_pure_ssa_cse_reads_old_state_and_resets_after_writes(self):
        first, second = DAG(), DAG()
        old = first.input()
        incremented = first.node("add", 64, old, first.constant(64, 1))
        left, right, saved = second.input(), second.input(0x200), second.input(0x300)
        total = second.node("add", 64, second.node("add", 64, left, right), saved)
        p = program("recovered", {
            0: [({}, [(1, "dispatch", [], [(0x100, 8, first.expression(incremented)),
                (0x200, 8, first.expression(incremented)), (0x300, 8, first.expression(old))])])],
            1: [({}, [(None, "returned", [], [(0x200, 8, second.expression(total))])])]})
        for projected in (False, True):
            ir, _ = lower(p, "zero", project=projected)
            fn, _ = self.compile(ir, unary=True)
            for seed in (0, 1, 2, 99, 1 << 63, MASK): self.assertEqual(fn(seed), (seed * 3 + 2) & MASK)

    def test_c_phi_copies_are_parallel(self):
        fn = self.c_function('''
define i64 @recovered(i64 %a) {
entry:
  %n = and i64 %a, 7
  br label %loop
loop:
  %x = phi i64 [7, %entry], [%y, %body]
  %y = phi i64 [11, %entry], [%x, %body]
  %count = phi i64 [%n, %entry], [%next, %body]
  %done = icmp eq i64 %count, 0
  br i1 %done, label %exit, label %body
body:
  %next = sub i64 %count, 1
  br label %loop
exit:
  %triple = mul i64 %y, 3
  %result = add i64 %x, %triple
  ret i64 %result
}
''')
        for seed in range(16): self.assertEqual(fn(seed), 32 if seed & 1 else 40)

    def test_c_widths_signed_comparison_and_funnel_shift(self):
        fn = self.c_function('''
declare i64 @llvm.fshl.i64(i64, i64, i64)
define i64 @recovered(i64 %a) {
  %byte = trunc i64 %a to i8
  %product = mul i8 %byte, -1
  %signed = sext i8 %product to i64
  %negative = icmp slt i8 %product, 0
  %rotated = call i64 @llvm.fshl.i64(i64 %a, i64 12345, i64 %a)
  %wide = zext i64 %rotated to i128
  %squared = mul i128 %wide, %wide
  %upper = lshr i128 %squared, 64
  %high = trunc i128 %upper to i64
  %result = select i1 %negative, i64 %signed, i64 %high
  ret i64 %result
}
''')
        for seed in (0, 1, 63, 64, 127, 128, 129, 255, 256, 1 << 63, MASK):
            byte = (-seed) & 255
            shift = seed & 63
            rotated = ((seed << shift) | (12345 >> (64 - shift))) & MASK if shift else seed
            expected = (byte - 256) & MASK if byte >= 128 else (rotated * rotated >> 64)
            self.assertEqual(fn(seed), expected)
        fn = self.c_function('''define i64 @recovered(i64 %a) {
 %above_minimum = icmp sgt i64 %a, -9223372036854775808
 %result = zext i1 %above_minimum to i64
 ret i64 %result
}''')
        for seed in (0, 1, MASK, 1 << 63): self.assertEqual(fn(seed), int(seed != 1 << 63))

    def test_native_exporters_reject_remaining_memory(self):
        source = OPTIONS.work / "observable-state.ll"
        source.write_text('''define i64 @recovered(i64 %a, ptr %initial) {
 %v = load i64, ptr %initial
 %r = add i64 %a, %v
 ret i64 %r
}''', encoding="utf-8")
        for command in ([OPTIONS.ir_to_c, str(source), str(OPTIONS.work / "rejected.c")],
                        [OPTIONS.irclean, str(source), str(OPTIONS.work / "rejected.ll"), "--unary"]):
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue("requires scalar" in result.stderr or "cannot remove" in result.stderr, result.stderr)

    def test_cleanup_preserves_shared_round_dags(self):
        source = OPTIONS.work / "shared-rounds.ll"
        target = OPTIONS.work / "shared-rounds-clean.ll"
        body = ["define i64 @recovered(i64 %a) {", "%lo = trunc i64 %a to i32",
                "%hi64 = lshr i64 %a, 32", "%hi = trunc i64 %hi64 to i32"]
        x, y = "%lo", "%hi"
        for step in range(64):
            old, other = (x, y) if step % 2 == 0 else (y, x)
            prefix = f"%r{step}"
            key = (0x9e3779b9 * (step + 1)) & 0xffffffff
            body += [f"{prefix}l = shl i32 {other}, 4", f"{prefix}r = lshr i32 {other}, 5",
                     f"{prefix}m = xor i32 {prefix}l, {prefix}r", f"{prefix}s = add i32 {prefix}m, {other}",
                     f"{prefix}k = xor i32 {prefix}s, {key}", f"{prefix}v = add i32 {old}, {prefix}k"]
            if step % 2 == 0: x = prefix + "v"
            else: y = prefix + "v"
        body += [f"%x64 = zext i32 {x} to i64", f"%y64 = zext i32 {y} to i64",
                 "%upper = shl i64 %y64, 32", "%answer = or i64 %x64, %upper", "ret i64 %answer", "}"]
        source.write_text("\n".join(body))
        result = subprocess.run([OPTIONS.irclean, str(source), str(target)], check=True,
                                capture_output=True, text=True, timeout=30)
        if OPTIONS.bitwright.upper() not in ("OFF", "FALSE", "0"):
            self.assertGreater(int(re.search(r"(\d+) MBA rewrites", result.stdout).group(1)), 0)
        self.assertLess(target.read_text().count(" = "), 2000)
        fn, _ = self.compile(target.read_text(), unary=True)
        for seed in [0, 1, MASK, *range(128), *[1 << bit for bit in range(64)]]:
            x, y = seed & 0xffffffff, seed >> 32
            for step in range(64):
                old, other = (x, y) if step % 2 == 0 else (y, x)
                delta = (((other << 4) ^ (other >> 5)) + other) ^ ((0x9e3779b9 * (step + 1)) & 0xffffffff)
                value = (old + delta) & 0xffffffff
                if step % 2 == 0: x = value
                else: y = value
            self.assertEqual(fn(seed), x | (y << 32))

    def test_predicate_cleanup_requires_universal_equivalence(self):
        if OPTIONS.bitwright.upper() in ("OFF", "FALSE", "0"):
            self.skipTest("built without Bitwright")
        for boundary in (1, 2):
            ir = f'''define i64 @recovered(i64 %a) {{
 %negative = sub i64 0, %a
 %biased = sub i64 {0x8000000000000000 + boundary}, %a
 %encoded = and i64 %negative, %biased
 %condition = icmp sge i64 %encoded, 0
 %result = zext i1 %condition to i64
 ret i64 %result
}}'''
            source = OPTIONS.work / f"predicate-{boundary}.ll"
            target = OPTIONS.work / f"predicate-{boundary}-clean.ll"
            source.write_text(ir, encoding="utf-8")
            subprocess.run([OPTIONS.irclean, str(source), str(target)], check=True, capture_output=True, text=True)
            proofs = json.loads(Path(str(target) + ".proofs.json").read_text())["proofs"]
            # A nearby constant excludes two values. Any accepted replacement
            # must preserve that distinction (a wrapped range may express it).
            if boundary == 1: self.assertTrue(proofs)
            fn, _ = self.compile(target.read_text(), unary=True)
            for seed in (0, 1, 2, 3, 127, (1 << 63) - 1, 1 << 63, (1 << 63) + 1, MASK):
                encoded = ((-seed) & MASK) & ((0x8000000000000000 + boundary - seed) & MASK)
                self.assertEqual(fn(seed), int(encoded < 1 << 63))

    def test_predicate_cleanup_preserves_counter_wrap(self):
        if OPTIONS.bitwright.upper() in ("OFF", "FALSE", "0"):
            self.skipTest("built without Bitwright")
        source = OPTIONS.work / "counter-wrap.ll"
        target = OPTIONS.work / "counter-wrap-clean.ll"
        source.write_text('''define i64 @recovered(i64 %a) {
 %counter = trunc i64 %a to i32
 %offset = add i32 %counter, -127
 %negative = sub i32 -2, %counter
 %encoded = and i32 %offset, %negative
 %condition = icmp sge i32 %encoded, 0
 %result = zext i1 %condition to i64
 ret i64 %result
}''', encoding="utf-8")
        subprocess.run([OPTIONS.irclean, str(source), str(target)], check=True, capture_output=True, text=True)
        self.assertTrue(json.loads(Path(str(target) + ".proofs.json").read_text())["proofs"])
        fn, _ = self.compile(target.read_text(), unary=True)
        for seed in (0, 1, 126, 127, 128, 0x7fffffff, 0xfffffffe, 0xffffffff, 1 << 32, MASK):
            self.assertEqual(fn(seed), int(((seed + 1) & 0xffffffff) >= 128))

    def test_unrolled_divide_error_keeps_its_cause(self):
        # max_steps unrolling copies every outcome and must carry the
        # id()-keyed fault_divisor_zero table with the other side tables.
        dag = DAG()
        zero = dag.node("eq", 1, dag.input(), dag.constant(64, 0))
        p = program("recovered", {0: [({}, [(None, "fault", [], [])])]})
        outcome = p.blocks[0][0][1][0]
        p.faults = {id(outcome): "#DE"}
        p.fault_divisor_zero = {id(outcome): dag.expression(zero)}
        self.assertIn(".zero:", lower(p, "scalars")[0])
        for steps in (1, 3):
            ir, _ = lower(p, "scalars", observation="contracts", max_steps=steps)
            self.assertIn(".zero:", ir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clang", required=True)
    parser.add_argument("--ir-to-c", required=True)
    parser.add_argument("--irclean", required=True)
    parser.add_argument("--bitwright", default="ON")
    parser.add_argument("--work", type=Path, required=True)
    OPTIONS, rest = parser.parse_known_args()
    OPTIONS.work.mkdir(parents=True, exist_ok=True)
    unittest.main(argv=[sys.argv[0]] + rest)
