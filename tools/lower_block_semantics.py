"""Lower recovered block programs to checked, executable LLVM IR.

Consumes the same export as check_block_semantics.py. The generated function
takes the RCX argument and a packed initial-memory buffer; the companion JSON
maps buffer offsets to guest byte addresses. Unknown initial bytes are inputs,
not zeros or LLVM undef. Entry constants and RCX override the buffer.

All expression operands are loaded before any outcome writes. Missing outcomes
and overlapping outcomes with different transfers trap. No source oracle is
used by this exporter. Unsupported operations fail instead of becoming opaque
calls. Run LLVM optimization afterward to promote the memory words to SSA.

--project retains return/control behavior under the original block contracts;
validation-only constraints are omitted and recorded as preconditions instead.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace

from check_block_semantics import Program


class Memory(dict):
    def __init__(self, values=(), words=None):
        super().__init__(values)
        self.words = words or {}

    def updated(self, updates):
        result = Memory(self, dict(self.words))
        for at in updates: result.words.pop(at & ~7, None)
        result.words.update(updates.words)
        result.update(updates)
        return result


class LLVM:
    def __init__(self):
        self.lines = []
        self.count = 0
        self.declarations = {"declare void @llvm.trap()"}
        self.pure_cache = None
        # Values an external call produced, by label, inside its apply region.
        self.call_values = {}
        # Environment reads (cpuid) by label, for the current block.
        self.env_values = {}

    def line(self, text):
        self.lines.append("  " + text)

    def value(self, text):
        self.count += 1
        name = f"%v{self.count}"
        self.line(f"{name} = {text}")
        return name

    def pure_value(self, text):
        # Only enabled in one linear candidate-emission region. Exact typed
        # SSA operands identify a value independently of expression arena IDs.
        if self.pure_cache is None: return self.value(text)
        if text not in self.pure_cache: self.pure_cache[text] = self.value(text)
        return self.pure_cache[text]

    def cast(self, value, source, target, signed=False):
        if source == target:
            return value
        op = "trunc" if source > target else "sext" if signed else "zext"
        return self.pure_value(f"{op} i{source} {value} to i{target}")

    def binary(self, op, width, a, b):
        return self.pure_value(f"{op} i{width} {a}, {b}")

    def compare(self, op, width, a, b):
        return self.pure_value(f"icmp {op} i{width} {a}, {b}")

    def select(self, cond, width, a, b):
        return self.pure_value(f"select i1 {cond}, i{width} {a}, i{width} {b}")

    def conjunction(self, conditions):
        result = "true"
        for condition in conditions:
            if result == "true": result = condition
            else: result = self.binary("and", 1, result, condition)
        return result

    def read(self, memory, address, width):
        if isinstance(memory, Memory) and address in memory.words and width <= 64:
            return self.cast(memory.words[address], 64, width)
        # Building in a byte-rounded type also supports sub-byte inputs.
        full = ((width + 7) // 8) * 8
        value = "0"
        for i in range((width + 7) // 8):
            byte = self.cast(memory[address + i], 8, full)
            if i: byte = self.binary("shl", full, byte, str(i * 8))
            value = self.binary("or", full, value, byte)
        return self.cast(value, full, width)

    def bytes(self, value, width, size):
        if width != size * 8:
            raise ValueError("effect width does not match its byte span")
        return [self.cast(value if i == 0 else self.binary("lshr", width, value, str(i * 8)),
                          width, 8) for i in range(size)]

    # LLVM's IEEE types by bitwright format (exponent bits, significand bits).
    FP_TYPES = {(5, 11): "half", (8, 8): "bfloat", (8, 24): "float", (11, 53): "double", (15, 113): "fp128"}

    def floating(self, node, args, widths):
        """An `fp.*` node: integer encodings in and out, LLVM's IEEE operations
        between. LLVM leaves a NaN result's payload unspecified where the
        exported semantics fix the canonical quiet NaN; every other bit agrees."""
        op, width = node["op"], node["width"]
        fmt = tuple(node["format"])
        if fmt not in self.FP_TYPES: raise ValueError(f"unsupported floating-point format {fmt}")
        ty, size = self.FP_TYPES[fmt], fmt[0] + fmt[1]
        rm = node.get("rounding", "rne")
        intrinsic_suffix = {"half": "f16", "bfloat": "bf16", "float": "f32", "double": "f64", "fp128": "f128"}[ty]

        def as_fp(value, fp=ty, bits=size):
            return self.pure_value(f"bitcast i{bits} {value} to {fp}")

        def as_int(value, fp=ty, bits=size):
            return self.pure_value(f"bitcast {fp} {value} to i{bits}")

        def call(name, *operands, result=None, suffix=intrinsic_suffix):
            result = result or ty
            types = ", ".join(t for t, _ in operands)
            self.declarations.add(f"declare {result} @llvm.{name}.{suffix}({types})")
            return self.pure_value(f"call {result} @llvm.{name}.{suffix}(" + ", ".join(f"{t} {v}" for t, v in operands) + ")")

        integral = {"rtz": "trunc", "rtn": "floor", "rtp": "ceil", "rna": "round", "rne": "roundeven"}
        if op in ("fp.add", "fp.mul", "fp.div", "fp.fma", "fp.sqrt", "fp.from_sbv", "fp.from_ubv") and rm != "rne":
            raise ValueError(f"{op} with rounding {rm} needs constrained floating point")
        x = [as_fp(a) for a in args] if op not in ("fp.from_sbv", "fp.from_ubv") else []
        if op in ("fp.add", "fp.mul", "fp.div"):
            instruction = {"fp.add": "fadd", "fp.mul": "fmul", "fp.div": "fdiv"}[op]
            return as_int(self.pure_value(f"{instruction} {ty} {x[0]}, {x[1]}"))
        if op == "fp.fma":
            return as_int(call("fma", (ty, x[0]), (ty, x[1]), (ty, x[2])))
        if op == "fp.sqrt":
            return as_int(call("sqrt", (ty, x[0])))
        if op == "fp.round":
            return as_int(call(integral[rm], (ty, x[0])))
        if op in ("fp.min", "fp.max"):
            return as_int(call("minimumnum" if op == "fp.min" else "maximumnum", (ty, x[0]), (ty, x[1])))
        if op in ("fp.eq", "fp.lt", "fp.le"):
            predicate = {"fp.eq": "oeq", "fp.lt": "olt", "fp.le": "ole"}[op]
            return self.cast(self.pure_value(f"fcmp {predicate} {ty} {x[0]}, {x[1]}"), 1, width)
        if op == "fp.convert":
            to = tuple(node["to"])
            if to not in self.FP_TYPES: raise ValueError(f"unsupported floating-point format {to}")
            target, target_size = self.FP_TYPES[to], to[0] + to[1]
            widening = to[0] >= fmt[0] and to[1] >= fmt[1]
            if not widening and rm != "rne": raise ValueError("narrowing conversion with directed rounding")
            converted = self.pure_value(f"{'fpext' if widening else 'fptrunc'} {ty} {x[0]} to {target}")
            return as_int(converted, target, target_size)
        if op in ("fp.from_sbv", "fp.from_ubv"):
            instruction = "sitofp" if op == "fp.from_sbv" else "uitofp"
            return as_int(self.pure_value(f"{instruction} i{widths[0]} {args[0]} to {ty}"))
        if op in ("fp.to_sbv", "fp.to_ubv"):
            # Saturating, a NaN giving 0: exactly LLVM's fpto[su]i.sat.
            rounded = x[0] if rm == "rtz" else call(integral[rm], (ty, x[0]))
            name = "fptosi.sat" if op == "fp.to_sbv" else "fptoui.sat"
            return call(name, (ty, rounded), result=f"i{width}", suffix=f"i{width}.{intrinsic_suffix}")
        raise ValueError(f"LLVM exporter does not implement {op}")

    def expression(self, expr, memory, cache, facts):
        for at in expr.order:
            node = expr.nodes[at]
            op, width = node["op"], node["width"]
            # IDs have meaning only inside an outcome's arena. Check definitions
            # as well as IDs so malformed exports cannot alias different nodes.
            if at in cache:
                # The same records (shared row tables) are trivially consistent;
                # otherwise compare the full definitions.
                seen = cache[at][0]
                if seen[0] is node and seen[1] is expr.inputs.get(at): continue
                if ((record_key(seen[0], NODE_FIELDS, ()), record_key(seen[1], INPUT_FIELDS, ())) !=
                        (record_key(node, NODE_FIELDS, ()), record_key(expr.inputs.get(at), INPUT_FIELDS, ()))):
                    raise ValueError("inconsistent node ID inside outcome")
                continue
            signature = (node, expr.inputs.get(at))
            args = [cache[c][1] for c in node["args"]]
            widths = [expr.nodes[c]["width"] for c in node["args"]]
            if not 1 <= width <= 512:
                raise ValueError("unsupported integer width")
            if op == "constant": value = str(int(node["value"], 16))
            elif op == "input":
                info = expr.inputs[at]
                if "call" in info:
                    if info["call"] in self.env_values: value, produced = self.env_values[info["call"]]
                    elif info["call"] not in self.call_values:
                        raise ValueError(f"call value {info['call']} outside its call")
                    else: value, produced = self.call_values[info["call"]]
                    value = self.cast(value, produced, width)
                elif info["opaque"] or "address" not in info:
                    raise ValueError("opaque or unlocated input")
                else:
                    value = self.read(memory, int(info["address"], 16), width)
                zero, one = int(info["known_zero"], 16), int(info["known_one"], 16)
                if zero & one: raise ValueError("contradictory KnownBits")
                if zero | one:
                    masked = self.binary("and", width, value, str(zero | one))
                    facts.append(self.compare("eq", width, masked, str(one)))
            elif op in ("add", "sub", "mul", "and", "or", "xor"):
                value = self.binary(op, width, *args)
            elif op in ("udiv", "urem"):
                # The exported DAG uses total bitvector semantics: division by
                # zero is all ones and remainder by zero is the dividend.
                # Keep LLVM's divisor nonzero even on the unselected path.
                zero = self.compare("eq", width, args[1], "0")
                divisor = self.select(zero, width, "1", args[1])
                result = self.binary(op, width, args[0], divisor)
                value = self.select(zero, width, "-1" if op == "udiv" else args[0], result)
            elif op in ("sdiv", "srem"):
                # DAG operations are total. Guard LLVM's zero divisor and
                # signed-min/-1 overflow before executing either instruction.
                minimum = str(-(1 << (width - 1)))
                zero = self.compare("eq", width, args[1], "0")
                overflow = self.binary("and", 1,
                    self.compare("eq", width, args[0], minimum),
                    self.compare("eq", width, args[1], "-1"))
                bad = self.binary("or", 1, zero, overflow)
                # i1's signed +1 does not exist: replacing only its divisor
                # with 1 leaves min/-1 poison. Zero the guarded dividend too.
                dividend = self.select(bad, width, "0", args[0])
                divisor = self.select(bad, width, "1", args[1])
                result = self.binary(op, width, dividend, divisor)
                if op == "sdiv":
                    negative = self.compare("slt", width, args[0], "0")
                    on_zero = self.select(negative, width, "1", "-1")
                    on_nonzero = self.select(overflow, width, minimum, result)
                else:
                    on_zero = args[0]
                    on_nonzero = self.select(overflow, width, "0", result)
                value = self.select(zero, width, on_zero, on_nonzero)
            elif op in ("umulhi", "smulhi"):
                operands = [self.cast(a, width, width * 2, op == "smulhi") for a in args]
                product = self.binary("mul", width * 2, *operands)
                high = self.binary("lshr", width * 2, product, str(width))
                value = self.cast(high, width * 2, width)
            elif op in ("not", "neg"):
                value = self.binary("xor", width, args[0], "-1") if op == "not" else self.binary("sub", width, "0", args[0])
            elif op in ("shl", "lshr", "ashr"):
                # Bit-vector shifts are total; LLVM shifts by >= width poison.
                # Compare in a type wide enough to represent the width itself.
                cw = max(widths[1], width.bit_length())
                count = self.cast(args[1], widths[1], cw)
                valid = self.compare("ult", cw, count, str(width))
                safe = self.select(valid, cw, count, str(width - 1 if op == "ashr" else 0))
                shifted = self.binary(op, width, args[0], self.cast(safe, cw, width))
                value = shifted if op == "ashr" else self.select(valid, width, shifted, "0")
            elif op in ("rotl", "rotr"):
                cw = max(widths[1], width.bit_length())
                count = self.cast(args[1], widths[1], cw)
                count = self.binary("urem", cw, count, str(width))
                count = self.cast(count, cw, width)
                intrinsic = "fshl" if op == "rotl" else "fshr"
                self.declarations.add(f"declare i{width} @llvm.{intrinsic}.i{width}(i{width}, i{width}, i{width})")
                value = self.value(f"call i{width} @llvm.{intrinsic}.i{width}(i{width} {args[0]}, i{width} {args[0]}, i{width} {count})")
            elif op in ("zext", "sext"):
                value = self.cast(args[0], widths[0], width, op == "sext")
            elif op == "extract":
                offset = node["offset"]
                if offset < 0 or offset + width > widths[0]: raise ValueError("invalid extract")
                shifted = self.binary("lshr", widths[0], args[0], str(offset)) if offset else args[0]
                value = self.cast(shifted, widths[0], width)
            elif op == "concat":
                if sum(widths) != width: raise ValueError("invalid concat")
                high = self.binary("shl", width, self.cast(args[0], widths[0], width), str(widths[1]))
                value = self.binary("or", width, high, self.cast(args[1], widths[1], width))
            elif op == "select":
                condition = args[0] if widths[0] == 1 else self.compare("ne", widths[0], args[0], "0")
                value = self.select(condition, width, args[1], args[2])
            elif op in ("eq", "ne", "ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge"):
                value = self.cast(self.compare(op, widths[0], *args), 1, width)
            elif op in ("popcnt", "clz", "ctz", "bswap", "bitrev"):
                source_width = widths[0]
                intrinsic = {"popcnt": "ctpop", "clz": "ctlz", "ctz": "cttz", "bswap": "bswap", "bitrev": "bitreverse"}[op]
                zero_flag = op in ("clz", "ctz")
                if op == "bswap" and source_width % 16: raise ValueError("unsupported bswap width")
                self.declarations.add(f"declare i{source_width} @llvm.{intrinsic}.i{source_width}(i{source_width}" + (", i1" if zero_flag else "") + ")")
                call = self.value(f"call i{source_width} @llvm.{intrinsic}.i{source_width}(i{source_width} {args[0]}" + (", i1 false" if zero_flag else "") + ")")
                value = self.cast(call, source_width, width)
            elif op.startswith("fp."):
                value = self.floating(node, args, widths)
            else:
                raise ValueError(f"LLVM exporter does not implement {op}")
            cache[at] = signature, value
        return cache[expr.root][1]


def expression_addresses(expr, mask=None):
    # Demand bits through extracts/concats/masks before grouping into bytes.
    # Coalesced effects often contain unrelated VM state in adjacent bytes.
    masks = {expr.root: (1 << expr.nodes[expr.root]["width"]) - 1 if mask is None else mask}
    for at in reversed(expr.order):
        node = expr.nodes[at]
        bits = masks.get(at, 0)
        if not bits: continue
        op, children = node["op"], node["args"]
        widths = [expr.nodes[c]["width"] for c in children]
        needs = [(1 << width) - 1 for width in widths]
        if op in ("and", "or", "xor", "not"): needs = [bits] * len(children)
        if op in ("and", "or"):
            for i in range(2):
                other = expr.nodes[children[1 - i]]
                if other["op"] == "constant":
                    constant = int(other["value"], 16)
                    needs[i] &= constant if op == "and" else ~constant
        elif op == "extract": needs = [bits << node["offset"]]
        elif op == "concat": needs = [bits >> widths[1], bits & ((1 << widths[1]) - 1)]
        elif op == "zext": needs = [bits & ((1 << widths[0]) - 1)]
        elif op == "sext": needs = [(bits & ((1 << widths[0]) - 1)) | (1 << (widths[0] - 1) if bits >> widths[0] else 0)]
        elif op in ("add", "sub", "mul", "neg"): needs = [(1 << bits.bit_length()) - 1] * len(children)
        elif op in ("shl", "lshr", "ashr") and expr.nodes[children[1]]["op"] == "constant":
            count = int(expr.nodes[children[1]]["value"], 16)
            demand = 0 if count >= widths[0] else bits >> count if op == "shl" else bits << count
            if op == "ashr" and (count >= widths[0] or bits >> (widths[0] - count)):
                demand |= 1 << (widths[0] - 1)
            needs = [demand, 0]
        for child, need, width in zip(children, needs, widths):
            masks[child] = masks.get(child, 0) | (need & ((1 << width) - 1))
    result = set()
    for at, info in expr.inputs.items():
        if "call" in info: continue
        address = int(info["address"], 16)
        result.update(address + i for i in range((expr.nodes[at]["width"] + 7) // 8) if masks.get(at, 0) & (255 << (i * 8)))
    return result


def input_constraints(guards, effects):
    constraints = set()
    for expr in guards + [e for _, _, e in effects]:
        for node in expr.order:
            if expr.nodes[node]["op"] != "input": continue
            info = expr.inputs[node]
            if "call" in info: continue
            zero, one = int(info["known_zero"], 16), int(info["known_one"], 16)
            if zero | one:
                constraints.add((int(info["address"], 16), expr.nodes[node]["width"], zero, one))
    return sorted(constraints)


def live_bytes(program, result):
    """Backward return/control slice, excluding validation-only constraints."""
    live = {block: set() for block in program.blocks}
    changed = True
    while changed:
        changed = False
        for block, variants in program.blocks.items():
            needed = set()
            for constants, outcomes in variants:
                # Specializations of one block are selected by their entry
                # state. These facts are control dependencies, even when the
                # chosen transfer returns a constant and never reads them.
                if len(variants) > 1: needed.update(constants)
                for outcome in outcomes:
                    target, stop, guards, effects = outcome
                    call = outcome_call(program, outcome)
                    for arguments, _ in getattr(program, "environment_events", {}).get(id(outcome), ()):
                        for expr in arguments.values(): needed.update(expression_addresses(expr))
                    if len(variants) > 1:
                        for at, width, zero, one in input_constraints(guards, effects):
                            needed.update(at + i for i in range((width + 7) // 8)
                                          if (zero | one) & (255 << (i * 8)))
                    after = set(range(result, result + 8)) if stop == "returned" else set() if stop == "fault" else live[target]
                    written = set()
                    for at, size, expr in effects:
                        span = set(range(at, at + size))
                        written.update(span)
                        if span & after:
                            demand = sum(255 << (8 * (byte - at)) for byte in span & after)
                            needed.update(expression_addresses(expr, demand))
                    if call is not None:
                        # The callee defines what it writes and reads its
                        # arguments and read ranges as of the call. A string
                        # argument's extent is unknown statically: keep every
                        # byte the program's calls may reach on the stack.
                        for at, size in call.writes: written.update(range(at, at + size))
                        for expr in call.arguments.values(): needed.update(expression_addresses(expr))
                        for at, size in call.reads: needed.update(range(at, at + size))
                        if not call.reads and call.function not in ("memset",):
                            needed.update(call_frame_bytes(program))
                    needed.update(after - written)
                    for guard in guards: needed.update(expression_addresses(guard))
            if not needed <= live[block]:
                live[block].update(needed)
                changed = True
    return live


_FROZEN = {}
NODE_FIELDS = ("op", "width", "value", "offset", "name", "format", "to", "rounding")
INPUT_FIELDS = ("opaque", "address", "call", "known_zero", "known_one")


def record_key(record, fields, skip):
    """A flat signature of an exported node or input record (minus `skip`);
    records with an unexpected field fall back to the generic frozen image."""
    if record is None: return None
    if not set(record) <= set(fields) | {"id", "args"}: return ("generic", frozen(record, skip))
    key = tuple((type(v).__name__, tuple(v) if isinstance(v, list) else v)
                for v in (record.get(f, KeyError) for f in fields if f not in skip))
    if "args" not in skip and "args" in record: key += (tuple(record["args"]),)
    if "id" not in skip and "id" in record: key += (record["id"],)
    return key


def frozen(value, skip=()):
    """A hashable, type-preserving image of a decoded JSON value (a dict
    without the keys in `skip`); equal exactly when the values are. Node and
    input records are immutable once loaded: memoize them by identity, holding
    each so its id cannot be reused."""
    if isinstance(value, dict):
        key = (id(value), skip)
        if (found := _FROZEN.get(key)) is not None and found[0] is value: return found[1]
        result = tuple(sorted((k, frozen(v)) for k, v in value.items() if k not in skip))
        _FROZEN[key] = (value, result)
        return result
    if isinstance(value, list):
        return ("list",) + tuple(frozen(v) for v in value)
    return (type(value).__name__, value)


def guard_equalities(guards, intern):
    """Necessary guard facts for conservative pairwise disjointness proofs.

    Keys describe full operand DAGs and input origins/preconditions, never raw
    arena IDs. Only positive Boolean ANDs imply their individual operands.
    Unrecognized predicates remain indivisible; runtime ambiguity checks are
    retained whenever these facts cannot prove a contradiction.
    """
    equalities = {}
    for expr in guards:
        keys = {}
        for at in expr.order:
            node = expr.nodes[at]
            definition = record_key(node, NODE_FIELDS, ("id", "args"))
            origin = record_key(expr.inputs.get(at, {}), INPUT_FIELDS, ("id",))
            key = (definition, origin, tuple(keys[c] for c in node["args"]))
            if key not in intern: intern[key] = len(intern)
            keys[at] = intern[key]
        work = [(expr.root, True)]
        while work:
            at, holds = work.pop()
            node = expr.nodes[at]
            op, args = node["op"], node["args"]
            if node["width"] == 1:
                if op == "and" and holds:
                    work.extend((child, True) for child in args)
                    continue
                if op == "not":
                    work.append((args[0], not holds))
                    continue
                if op == "xor":
                    inverse = next((other for constant, other in (args, args[::-1])
                                    if expr.nodes[constant]["op"] == "constant" and
                                    int(expr.nodes[constant]["value"], 16) == 1), None)
                    if inverse is not None:
                        work.append((inverse, not holds))
                        continue
                if op in ("eq", "ne"):
                    # Normalize only this comparison literal, not comparisons
                    # nested inside operand DAGs: eq and ne are different values.
                    definition = record_key(node, NODE_FIELDS, ("id", "args", "op"))
                    equal = holds if op == "eq" else not holds
                    equalities[("comparison", definition, tuple(sorted(keys[c] for c in args)))] = equal
                    if equal:
                        a, b = args
                        if expr.nodes[a]["op"] == "constant": a, b = b, a
                        if expr.nodes[b]["op"] == "constant":
                            equalities[("value", keys[a])] = int(expr.nodes[b]["value"], 16)
                    continue
            equalities[("truth", keys[at])] = holds
    return equalities


# C signatures of the contract-modeled library functions: (return type,
# argument types for rcx, rdx, r8). "ptr" arguments are guest addresses.
LIBRARY = {
    "memset": ("ptr", ("ptr", "i32", "i64")),
    "memcpy": ("ptr", ("ptr", "ptr", "i64")), "memmove": ("ptr", ("ptr", "ptr", "i64")),
    "memcmp": ("i32", ("ptr", "ptr", "i64")),
    "strlen": ("i64", ("ptr",)), "wcslen": ("i64", ("ptr",)),
    "strcmp": ("i32", ("ptr", "ptr")), "_stricmp": ("i32", ("ptr", "ptr")), "wcscmp": ("i32", ("ptr", "ptr")),
    "strncmp": ("i32", ("ptr", "ptr", "i64")), "_strnicmp": ("i32", ("ptr", "ptr", "i64")),
    "wcsncmp": ("i32", ("ptr", "ptr", "i64")),
    "strchr": ("ptr", ("ptr", "i32")), "strrchr": ("ptr", ("ptr", "i32")), "wcschr": ("ptr", ("ptr", "i16")),
    "strstr": ("ptr", ("ptr", "ptr")),
    "strspn": ("i64", ("ptr", "ptr")), "strcspn": ("i64", ("ptr", "ptr")), "strpbrk": ("ptr", ("ptr", "ptr")),
    "IsProcessorFeaturePresent": ("i32", ("i32",)), "IsThreadAFiber": ("i32", ()), "TlsAlloc": ("i32", ()),
    "GetCurrentThreadId": ("i32", ()), "GetCurrentProcessId": ("i32", ()), "GetLastError": ("i32", ()),
    "GetTickCount": ("i32", ()),
    # Opaque state functions; i64 for integers that merely pass through.
    "TlsSetValue": ("i32", ("i32", "i64")), "TlsGetValue": ("i64", ("i32",)), "TlsFree": ("i32", ("i32",)),
    "GetSystemInfo": ("void", ("ptr",)), "GetNativeSystemInfo": ("void", ("ptr",)),
    "QueryPerformanceFrequency": ("i32", ("ptr",)), "QueryPerformanceCounter": ("i32", ("ptr",)),
    "GetSystemTimeAsFileTime": ("void", ("ptr",)),
    "InitializeCriticalSection": ("void", ("ptr",)), "InitializeCriticalSectionAndSpinCount": ("i32", ("ptr", "i32")),
    "EnterCriticalSection": ("void", ("ptr",)), "LeaveCriticalSection": ("void", ("ptr",)),
    "DeleteCriticalSection": ("void", ("ptr",)), "TryEnterCriticalSection": ("i32", ("ptr",)),
    "AcquireSRWLockExclusive": ("void", ("ptr",)), "ReleaseSRWLockExclusive": ("void", ("ptr",)),
    "AcquireSRWLockShared": ("void", ("ptr",)), "ReleaseSRWLockShared": ("void", ("ptr",)),
    "WakeAllConditionVariable": ("void", ("ptr",)), "WakeConditionVariable": ("void", ("ptr",)),
    "SleepConditionVariableSRW": ("i32", ("ptr", "ptr", "i32", "i32")),
}


def outcome_call(program, outcome):
    """The external call ending `outcome` (its last ordered event), or None."""
    events = getattr(program, "call_events", {}).get(id(outcome))
    if not events: return None
    calls = [event for event in events if event[0] == "call"]
    if len(calls) != 1 or events[-1][0] != "call":
        raise ValueError("an external call must be its block's last event")
    _, record, arguments, result, clobbered = events[-1]
    function = record["function"].split("!")[-1]
    if function not in LIBRARY: raise ValueError(f"no lowering for {record['function']}")
    return SimpleNamespace(record=record, function=function, arguments=arguments, result=result,
                           clobbered=clobbered,
                           writes=[(int(r["address"], 16), r["bytes"]) for r in record["writes"]],
                           reads=[(int(r["address"], 16), r["bytes"]) for r in record["reads"]])


def emit_environment(llvm, events, memory, cache, facts):
    """Ask the running CPU, once per distinct query in a block, in the block's
    linear region: every candidate's guards and effects may read the answer."""
    for arguments, results in events:
        labels = {name: next(info["call"] for info in expr.inputs.values() if "call" in info)
                  for name, expr in results.items()}
        if all(label in llvm.env_values for label in labels.values()): continue
        if not arguments:  # time-stamp counter, or TSC_AUX as rdtscp reads it
            if labels["value"].startswith("tscaux"):
                triple = llvm.value('call { i32, i32, i32 } asm sideeffect "rdtscp", "={ax},={dx},={cx},~{dirflag},~{fpsr},~{flags}"()')
                value = llvm.cast(llvm.value(f"extractvalue {{ i32, i32, i32 }} {triple}, 2"), 32, 64)
            else:
                llvm.declarations.add("declare i64 @llvm.readcyclecounter()")
                value = llvm.value("call i64 @llvm.readcyclecounter()")
            llvm.env_values[labels["value"]] = (value, 64)
            continue
        if set(arguments) == {"ecx"}:  # xgetbv: edx:eax
            selector = llvm.cast(llvm.expression(arguments["ecx"], memory, cache, facts), arguments["ecx"].nodes[arguments["ecx"].root]["width"], 32)
            pair = llvm.value(f'call {{ i32, i32 }} asm sideeffect "xgetbv", "={{ax}},={{dx}},{{cx}},~{{dirflag}},~{{fpsr}},~{{flags}}"(i32 {selector})')
            low = llvm.cast(llvm.value(f"extractvalue {{ i32, i32 }} {pair}, 0"), 32, 64)
            high = llvm.cast(llvm.value(f"extractvalue {{ i32, i32 }} {pair}, 1"), 32, 64)
            llvm.env_values[labels["value"]] = (llvm.binary("or", 64, low, llvm.binary("shl", 64, high, "32")), 64)
            continue
        leaf = llvm.cast(llvm.expression(arguments["eax"], memory, cache, facts), arguments["eax"].nodes[arguments["eax"].root]["width"], 32)
        subleaf = llvm.cast(llvm.expression(arguments["ecx"], memory, cache, facts), arguments["ecx"].nodes[arguments["ecx"].root]["width"], 32)
        answer = llvm.value(f'call {{ i32, i32, i32, i32 }} asm sideeffect "cpuid", "={{ax}},={{bx}},={{cx}},={{dx}},0,2,~{{dirflag}},~{{fpsr}},~{{flags}}"(i32 {leaf}, i32 {subleaf})')
        for index, name in enumerate(("eax", "ebx", "ecx", "edx")):
            llvm.env_values[labels[name]] = (llvm.value(f"extractvalue {{ i32, i32, i32, i32 }} {answer}, {index}"), 32)


def emit_fault(llvm, fault):
    """Raise the guest's architectural fault where it raised it. A divide error
    is reproduced by the instruction itself, so the exception the program
    observes (code, and which handler runs) is the original one; any other
    fault traps."""
    if isinstance(fault, tuple) and fault[0] == "#DE":
        # The hardware decides the exception from the operands: a zero
        # divisor, or INT_MIN / -1 for a quotient that does not fit.
        zero = fault[1]
        label = f"fault{llvm.count}"
        llvm.count += 1
        llvm.line(f"br i1 {zero}, label %{label}.zero, label %{label}.overflow")
        llvm.lines.append(f"{label}.zero:")
        llvm.line('call void asm sideeffect "xorl %ecx, %ecx\\0Adivl %ecx", "~{eax},~{ecx},~{edx},~{dirflag},~{fpsr},~{flags}"()')
        llvm.line("call void @llvm.trap()")
        llvm.line("unreachable")
        llvm.lines.append(f"{label}.overflow:")
        llvm.line('call void asm sideeffect "movl $$0x80000000, %eax\\0Acltd\\0Amovl $$-1, %ecx\\0Aidivl %ecx", "~{eax},~{ecx},~{edx},~{dirflag},~{fpsr},~{flags}"()')
    llvm.line("call void @llvm.trap()")
    llvm.line("unreachable")


def emit_call(llvm, call_site, memory, slots, frame_low, frame_high, image_global, label):
    """Emit one contract-modeled external call, then the effects that depend
    on its values. Bytes the callee writes are never stored here: it writes
    them itself into the frame."""
    call, arguments, deferred = call_site
    returns, parameters = LIBRARY[call.function]
    names = ("rcx", "rdx", "r8", "r9")
    def pointer(guest, part):
        # A guest address inside the frame or the immutable image; else trap.
        checks, choices = [], []
        for name, (low, high) in (("%frame", (frame_low, frame_high)), ("@image.immutable", image_global or (None, None))):
            if low is None: continue
            offset = llvm.value(f"sub i64 {guest}, {low}")
            inside = llvm.value(f"icmp ult i64 {offset}, {high - low}")
            address = llvm.value(f"getelementptr inbounds i8, ptr {name}, i64 {offset}")
            checks.append(inside)
            choices.append((inside, address))
        if not choices: raise ValueError("an external call's pointer has no backing memory")
        valid = "false"
        for inside in checks: valid = llvm.value(f"or i1 {valid}, {inside}")
        llvm.line(f"br i1 {valid}, label %{label}.{part}, label %invalid")
        llvm.lines.append(f"{label}.{part}:")
        result = "null"
        for inside, address in reversed(choices): result = llvm.value(f"select i1 {inside}, ptr {address}, ptr {result}")
        return result
    operands, pointers = [], {}
    for index, kind in enumerate(parameters):
        guest = arguments[names[index]]
        if kind == "ptr":
            pointers[index] = (guest, pointer(guest, f"arg{index}"))
            operands.append(f"ptr {pointers[index][1]}")
        else:
            operands.append(f"{kind} {llvm.cast(guest, 64, int(kind[1:]))}")
    signature = ", ".join(parameters)
    llvm.declarations.add(f"declare {returns} @{call.function}({signature})")
    # nobuiltin: the call stays a call; LLVM may not rewrite it as stores.
    if returns == "void":
        llvm.line(f"call void @{call.function}({', '.join(operands)}) nobuiltin")
        returned = None
    else:
        returned = llvm.value(f"call {returns} @{call.function}({', '.join(operands)}) nobuiltin")
    if returns == "void":
        result = llvm.value("freeze i64 poison")  # rax after a void function
    elif returns == "ptr":
        # A pointer result points into its first argument's object (or null):
        # translate back to the guest address space.
        guest, host = pointers[0]
        null = llvm.value(f"icmp eq ptr {returned}, null")
        delta = llvm.value(f"sub i64 {llvm.value(f'ptrtoint ptr {returned} to i64')}, {llvm.value(f'ptrtoint ptr {host} to i64')}")
        result = llvm.value(f"select i1 {null}, i64 0, i64 {llvm.value(f'add i64 {guest}, {delta}')}")
    elif returns == "i32": result = llvm.value(f"sext i32 {returned} to i64")
    else: result = returned
    llvm.call_values = {}
    for info in call.result.inputs.values():
        if "call" in info: llvm.call_values[info["call"]] = (result, 64)
    for name, expr in call.clobbered.items():
        for at, info in expr.inputs.items():
            if "call" in info:
                width = expr.nodes[at]["width"]
                # A volatile register's value after a call is unspecified.
                llvm.call_values[info["call"]] = (llvm.value(f"freeze i{width} poison"), width)
    cache, facts = {}, []
    for at, size, expr in deferred:
        value = llvm.expression(expr, memory, cache, facts)
        width = expr.nodes[expr.root]["width"]
        if at % 8 == 0 and size % 8 == 0 and at in slots:
            for word in range(0, size, 8):
                part = llvm.cast(value if word == 0 else llvm.binary("lshr", width, value, str(word * 8)), width, 64)
                llvm.line(f"store i64 {part}, ptr {slots[at + word]}, align 8")
        else:
            base = at & ~7
            if base not in slots or (at - base) + size > 8: raise ValueError("unaligned call effect")
            old = llvm.value(f"load i64, ptr {slots[base]}, align 8")
            shift = (at - base) * 8
            mask = ((1 << (size * 8)) - 1) << shift
            kept = llvm.binary("and", 64, old, str(~mask & ((1 << 64) - 1)))
            placed = llvm.binary("shl", 64, llvm.cast(value, width, 64), str(shift))
            llvm.line(f"store i64 {llvm.binary('or', 64, kept, placed)}, ptr {slots[base]}, align 8")
    llvm.call_values = {}
    if facts:
        # Input facts of a deferred effect are block-entry contracts: check them.
        llvm.line(f"br i1 {llvm.conjunction(facts)}, label %{label}.facts, label %invalid")
        llvm.lines.append(f"{label}.facts:")


def call_frame_bytes(program):
    """Every stack byte any external call of `program` reads or writes."""
    image = getattr(program, "image_bytes", None) or {}
    out = set()
    for variants in program.blocks.values():
        for _, outcomes in variants:
            for outcome in outcomes:
                call = outcome_call(program, outcome)
                if call is None: continue
                for at, size in call.reads + call.writes:
                    if at not in image: out.update(range(at, at + size))
    return out


def call_labels(expr):
    return {info["call"] for info in expr.inputs.values() if "call" in info}


def thread_environment(metadata):
    """Classify a synthetic thread-environment address as (region, offset)."""
    described = metadata.get("thread_environment")
    if not described: return lambda at: None
    size = int(described["region_bytes"])
    regions = [(kind, int(described[name], 16)) for kind, name in
               (("teb", "teb"), ("tls_array", "tls_array"), ("tls_block", "tls_block"))]

    def classify(at):
        for kind, base in regions:
            if base <= at < base + size: return kind, at - base
        return None
    return classify


# Per-outcome side tables keyed by id(outcome tuple). Unrolling copies every
# outcome, so each table must be re-keyed to the copies or its data is lost.
OUTCOME_SIDE_TABLES = ("call_events", "faults", "fault_divisor_zero", "environment_events")


def unroll(program, max_steps):
    """Unroll the block program to at most max_steps block executions.

    Step k of block b becomes block k * stride + b. A transfer out of the last
    step goes to the empty budget block. Returns (program, budget_block)."""
    if not 1 <= max_steps <= 1024: raise ValueError("max_steps must be between 1 and 1024")
    stride = max(program.blocks) + 1
    budget_block = stride * max_steps
    expanded = {}
    side_tables = {name: {} for name in OUTCOME_SIDE_TABLES}
    reachable = {program.metadata["entry_block"]}
    for step in range(max_steps):
        following = set()
        for block in sorted(reachable):
            variants = program.blocks[block]
            expanded[step * stride + block] = []
            for constants, outcomes in variants:
                copies = []
                for outcome in outcomes:
                    target, stop, guards, effects = outcome
                    if target is None: unrolled_target = None
                    elif step + 1 < max_steps: unrolled_target = (step + 1) * stride + target
                    else: unrolled_target = budget_block
                    copy = (unrolled_target, stop, guards, effects)
                    for name, table in side_tables.items():
                        source = getattr(program, name, {})
                        if id(outcome) in source:
                            table[id(copy)] = source[id(outcome)]
                    copies.append(copy)
                expanded[step * stride + block].append((constants, copies))
            following.update(target for _, outcomes in variants for target, _, _, _ in outcomes if target is not None)
        reachable = following
        if not reachable: break
    expanded[budget_block] = []
    return SimpleNamespace(metadata=program.metadata, blocks=expanded, image_bytes=getattr(program, "image_bytes", None),
                           **side_tables), budget_block


def lower(program, entry_mode="symbolic", project=False, observation="return", max_steps=None):
    if entry_mode not in ("symbolic", "scalars", "zero"): raise ValueError("invalid entry mode")
    if observation not in ("return", "contracts"): raise ValueError("invalid observation")
    if observation == "contracts" and project: raise ValueError("contract verification requires all checks and effects")
    budget_block = None
    if max_steps is not None:
        program, budget_block = unroll(program, max_steps)
    entry = program.metadata["entry_block"]
    if len(program.blocks[entry]) != 1: raise ValueError("ambiguous entry specialization")
    name = program.metadata["function"]
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", name): raise ValueError("invalid function name")
    initial = program.blocks[entry][0][0]
    argument = int(program.metadata["registers"]["rcx"], 16)
    result = int(program.metadata["registers"]["rax"], 16)
    live = live_bytes(program, result) if project else None
    image_bytes = getattr(program, "image_bytes", None) or {}
    state_low = int(program.metadata.get("state_base", "0x0"), 16)
    state_high = state_low + int(program.metadata.get("state_bytes", 0))
    calls = {}
    for variants in program.blocks.values():
        for _, outcomes in variants:
            for outcome in outcomes:
                if (call := outcome_call(program, outcome)) is not None: calls[id(outcome)] = call
    # Guest bytes an external call reads or writes outside the immutable image
    # live in one frame with the guest layout, so the callee gets a pointer.
    frame_low = frame_high = None
    for call in calls.values():
        for at, size in call.reads + call.writes:
            if size == 0 or (at in image_bytes and (at, size) in call.reads): continue
            if at in image_bytes: raise ValueError("an external call writes the image")
            frame_low = at if frame_low is None else min(frame_low, at)
            frame_high = at + size if frame_high is None else max(frame_high, at + size)
    if frame_low is not None:
        frame_low, frame_high = frame_low & ~7, (frame_high + 7) & ~7
    frame_bytes = call_frame_bytes(program) if calls else set()
    addresses = set(initial) | set(range(argument, argument + 8)) | set(range(result, result + 8))
    if frame_low is not None: addresses.update(range(frame_low, frame_high))
    for variants in program.blocks.values():
        for constants, outcomes in variants:
            addresses.update(constants)
            for _, _, guards, effects in outcomes:
                for at, size, _ in effects: addresses.update(range(at, at + size))
                for expr in guards + [e for _, _, e in effects]:
                    for at, info in expr.inputs.items():
                        if "call" in info: continue
                        address = int(info["address"], 16)
                        addresses.update(range(address, address + (expr.nodes[at]["width"] + 7) // 8))
    # Keep whole words across block boundaries. Byte allocas would split every
    # loop-carried value into eight independent phi nodes that LLVM cannot join.
    words = sorted({at & ~7 for at in addresses})
    addresses = [base + i for base in words for i in range(8)]
    unknown = [at for at in addresses if at not in initial and not argument <= at < argument + 8]
    environment = thread_environment(program.metadata)
    # Thread-environment bytes are the running thread's own state: read them
    # where the guest does (gs: and this module's TLS block), never as inputs.
    unknown = [at for at in unknown if environment(at) is None]
    scalar_words = sorted({at & ~7 for at in unknown}) if entry_mode == "scalars" else []
    llvm = LLVM()
    return_type = "i1" if observation == "contracts" else "i64"
    defined = " noundef" if entry_mode == "scalars" else ""
    parameters = ", ptr %initial" if entry_mode == "symbolic" else "".join(f", i64 noundef %initial{i}" for i in range(len(scalar_words)))
    llvm.lines += [f"; Recovered block semantics for {name}; unknown bytes are explicit inputs.",
                   f"define {return_type} @{name}(i64{defined} %arg{parameters}) {{", "entry:"]
    slots = {at: f"%m{i}" for i, at in enumerate(words)}
    if frame_low is not None:
        llvm.line(f"%frame = alloca [{frame_high - frame_low} x i8], align 16")
    for at, slot in slots.items():
        if frame_low is not None and frame_low <= at < frame_high:
            llvm.line(f"{slot} = getelementptr inbounds i8, ptr %frame, i64 {at - frame_low}")
        else: llvm.line(f"{slot} = alloca i64, align 8")
    image_global = None
    if calls and image_bytes:
        image_low = min(image_bytes)
        image_high = max(image_bytes) + 1
        content = "".join(f"\\{image_bytes.get(at, 0):02X}" for at in range(image_low, image_high))
        image_global = (image_low, image_high)
        llvm.declarations.add(f"@image.immutable = private unnamed_addr constant [{image_high - image_low} x i8] c\"{content}\", align 1")
    start = {at: str(value) for at, value in initial.items()}
    start.update(zip(range(argument, argument + 8), llvm.bytes("%arg", 64, 8)))
    scalar_bytes = {}
    for i, base in enumerate(scalar_words):
        scalar_bytes.update(zip(range(base, base + 8), llvm.bytes(f"%initial{i}", 64, 8)))
    for i, at in enumerate(unknown):
        if entry_mode == "symbolic":
            ptr = llvm.value(f"getelementptr i8, ptr %initial, i64 {i}")
            start[at] = llvm.value(f"load i8, ptr {ptr}, align 1")
        elif entry_mode == "scalars": start[at] = scalar_bytes[at]
        else: start[at] = "0"
    tls = {}
    # Addresses are whole aligned words; a word lies in one region.
    for at in words:
        if at in start or (region := environment(at)) is None: continue
        kind, offset = region
        if kind == "teb": base = "gs"
        else:
            if "array" not in tls:
                tls["array"] = llvm.value("load ptr, ptr addrspace(256) inttoptr (i64 88 to ptr addrspace(256)), align 8")
            if kind == "tls_block" and "block" not in tls:
                llvm.declarations.add("@_tls_index = external global i32, align 4")
                index = llvm.value("load i32, ptr @_tls_index, align 4")
                index = llvm.value(f"zext i32 {index} to i64")  # an unsigned slot number
                slot = llvm.value(f"getelementptr inbounds ptr, ptr {tls['array']}, i64 {index}")
                tls["block"] = llvm.value(f"load ptr, ptr {slot}, align 8")
            base = tls["array" if kind == "tls_array" else "block"]
        if base == "gs":
            word = llvm.value(f"load i64, ptr addrspace(256) inttoptr (i64 {offset} to ptr addrspace(256)), align 8")
        else:
            ptr = llvm.value(f"getelementptr inbounds i8, ptr {base}, i64 {offset}")
            word = llvm.value(f"load i64, ptr {ptr}, align 8")
        start.update(zip(range(at, at + 8), llvm.bytes(word, 64, 8)))
    for at in words:
        # A frame word no execution reads before writing (the projection's
        # entry liveness) keeps the unspecified contents of the original stack:
        # storing an input there would only feed the callee dead bytes.
        if (live is not None and frame_low is not None and frame_low <= at < frame_high and
                not set(range(at, at + 8)) & live[entry]):
            continue
        llvm.line(f"store i64 {llvm.read(start, at, 64)}, ptr {slots[at]}, align 8")
    llvm.line(f"br label %b{entry}")
    outcome_count = 0
    intern = {}
    for block, variants in sorted(program.blocks.items()):
        llvm.lines.append(f"b{block}:")
        if block == budget_block:
            llvm.line("br label %invalid")
            continue
        memory = Memory()
        llvm.env_values = {}
        for at in words:
            value = llvm.value(f"load i64, ptr {slots[at]}, align 8")
            memory.words[at] = value
            memory.update(zip(range(at, at + 8), llvm.bytes(value, 64, 8)))
        # Every candidate reads this same immutable block-entry snapshot.
        # Reused pure definitions dominate later candidates in this block.
        llvm.pure_cache = {}
        candidates = []
        equalities = []
        for constants, outcomes in variants:
            masks, known = {}, {}
            for at, value in constants.items():
                if live is not None and at not in live[block]: continue
                base, offset = at & ~7, (at & 7) * 8
                masks[base] = masks.get(base, 0) | (255 << offset)
                known[base] = known.get(base, 0) | (value << offset)
            valid = llvm.conjunction([llvm.compare("eq", 64, llvm.binary("and", 64, memory.words[at], str(mask)), str(known[at]))
                                      for at, mask in sorted(masks.items())])
            for outcome in outcomes:
                target, stop, guards, effects = outcome
                after = None if live is None else set(range(result, result + 8)) if stop == "returned" else set() if stop == "fault" else live[target]
                cache, facts, predicates, updates = {}, [], [valid], Memory()
                if project and len(variants) > 1:
                    # Retain selectors even if their only expression use was
                    # an effect removed by the return-value slice.
                    for at, width, zero, one in input_constraints(guards, effects):
                        masked = llvm.binary("and", width, llvm.read(memory, at, width), str(zero | one))
                        predicates.append(llvm.compare("eq", width, masked, str(one)))
                emit_environment(llvm, getattr(program, "environment_events", {}).get(id(outcome), ()), memory, cache, facts)
                for guard in guards:
                    value = llvm.expression(guard, memory, cache, facts)
                    predicates.append(value if guard.nodes[guard.root]["width"] == 1 else llvm.compare("ne", guard.nodes[guard.root]["width"], value, "0"))
                call = calls.get(id(outcome))
                deferred, arguments = [], {}
                written_by_call, read_by_call = set(), set()
                if call is not None:
                    for at, size in call.writes: written_by_call.update(range(at, at + size))
                    for at, size in call.reads: read_by_call.update(range(at, at + size))
                    arguments = {name: llvm.expression(expr, memory, cache, facts) for name, expr in call.arguments.items()}
                    # Guest memory as of the call: the block's ordered writes
                    # over its entry state. Final effects cannot stand in for it
                    # where the callee both reads and writes (an overlapping
                    # memmove reads bytes it then overwrites).
                    for event in program.call_events[id(outcome)]:
                        if event[0] != "write": continue
                        _, at, size, expr = event
                        value = llvm.expression(expr, memory, cache, facts)
                        for address, byte in zip(range(at, at + size), llvm.bytes(value, expr.nodes[expr.root]["width"], size)):
                            if address in written_by_call and address not in read_by_call: continue  # only the callee's output
                            if (after is not None and address not in after and address not in read_by_call
                                    and address not in frame_bytes): continue
                            updates[address] = byte
                for at, size, expr in effects:
                    if after is not None and not set(range(at, at + size)) & after: continue
                    if call is not None and not state_low <= at < state_high:
                        continue  # guest memory: its pre-call image is stored above
                    if call is not None and call_labels(expr):
                        deferred.append((at, size, expr))
                        continue
                    value = llvm.expression(expr, memory, cache, facts)
                    if size == 8 and at % 8 == 0 and (after is None or set(range(at, at + size)) <= after): updates.words[at] = value
                    for address, byte in zip(range(at, at + size), llvm.bytes(value, expr.nodes[expr.root]["width"], size)):
                        if after is not None and address not in after: continue
                        if address in updates: raise ValueError("overlapping final effects")
                        updates[address] = byte
                if stop in ("returned", "fault"): target = None
                elif target not in program.blocks: raise ValueError("missing target block")
                if call is not None and stop != "dispatch": raise ValueError("an external call cannot end the function")
                fault = getattr(program, "faults", {}).get(id(outcome)) if stop == "fault" else None
                if stop == "fault" and fault is None: raise ValueError("a fault outcome without its kind")
                if fault == "#DE":
                    # Which cause held decides the exception the program sees.
                    zero_expr = getattr(program, "fault_divisor_zero", {}).get(id(outcome))
                    if zero_expr is None: raise ValueError("a divide error without its cause")
                    zero = llvm.expression(zero_expr, memory, cache, facts)
                    width = zero_expr.nodes[zero_expr.root]["width"]
                    fault = ("#DE", zero if width == 1 else llvm.compare("ne", width, zero, "0"))
                candidates.append((llvm.conjunction(predicates + ([] if project else facts)), target, updates,
                                   (call, arguments, deferred) if call is not None else None, fault))
                equalities.append(guard_equalities(guards, intern))
        if not candidates: raise ValueError("empty block")
        outcome_count += len(candidates)
        # Different equalities of the exact same bit-vector expression cannot
        # overlap. Keep runtime consistency checks for every remaining pair.
        written = sorted(set().union(*(set(u) for _, _, u, _, _ in candidates)))
        written_words = sorted({at & ~7 for at in written})
        write_masks = {at: sum(255 << (8 * i) for i in range(8) if at + i in written) for at in written_words}
        transfers = []
        for _, _, updates, _, _ in candidates:
            final = memory.updated(updates)
            transfers.append({at: llvm.binary("and", 64, llvm.read(final, at, 64), str(write_masks[at])) for at in written_words})
        found, conflict = "false", "false"
        for i, (match, target, _, i_call, i_fault) in enumerate(candidates):
            for j, (previous, other_target, _, j_call, j_fault) in enumerate(candidates[:i]):
                if any(k in equalities[j] and equalities[j][k] != v for k, v in equalities[i].items()): continue
                same = "false" if target != other_target or i_call or j_call or i_fault != j_fault else llvm.conjunction([
                    llvm.compare("eq", 64, transfers[i][at], transfers[j][at]) for at in written_words])
                overlap = llvm.conjunction([previous, match, llvm.binary("xor", 1, same, "true")])
                conflict = llvm.binary("or", 1, conflict, overlap)
            found = llvm.binary("or", 1, found, match)
        okay = llvm.binary("and", 1, found, llvm.binary("xor", 1, conflict, "true"))
        # Apply regions are siblings and perform memory updates: never reuse
        # definitions across their labels or across a later block snapshot.
        llvm.pure_cache = None
        llvm.line(f"br i1 {okay}, label %b{block}.choose0, label %invalid")
        for i, (match, target, updates, call_site, fault) in enumerate(candidates):
            llvm.lines.append(f"b{block}.choose{i}:")
            following = f"b{block}.choose{i + 1}" if i + 1 < len(candidates) else "invalid"
            llvm.line(f"br i1 {match}, label %b{block}.apply{i}, label %{following}")
            llvm.lines.append(f"b{block}.apply{i}:")
            if fault is not None:
                emit_fault(llvm, fault)
            elif target is None:
                final = memory.updated(updates)
                llvm.line("ret i1 true" if observation == "contracts" else f"ret i64 {llvm.read(final, result, 64)}")
            else:
                final = memory.updated(updates)
                for at in sorted({at & ~7 for at in updates}):
                    llvm.line(f"store i64 {llvm.read(final, at, 64)}, ptr {slots[at]}, align 8")
                if call_site is not None:
                    emit_call(llvm, call_site, memory, slots, frame_low, frame_high, image_global, f"b{block}.call{i}")
                llvm.line(f"br label %b{target}")
    llvm.lines += ["invalid:"]
    llvm.lines += ["  ret i1 false"] if observation == "contracts" else ["  call void @llvm.trap()", "  unreachable"]
    llvm.lines += ["}", ""]
    llvm.lines.extend(sorted(llvm.declarations))
    contract = {"schema": "taroo.lowered_program.v1", "function": name,
                "signature": f"{return_type}(i64 argument" + (", ptr initial" if entry_mode == "symbolic" else ", i64" * len(scalar_words)) + ")",
                "entry_mode": entry_mode,
                "recovery_entry_rsp": program.metadata.get("entry_rsp"),
                "scalar_input_domain": "defined bitvectors (noundef); arbitrary concrete register/memory bits" if entry_mode == "scalars" else None,
                "observation": observation,
                "max_steps": max_steps,
                "budget_exhaustion": "false" if observation == "contracts" else "trap",
                "scalar_word_addresses": [hex(at) for at in scalar_words],
                "validation": "observable_projection" if project else "full",
                "domain": "Original block-entry contracts remain required. Projection omits validation-only state; agreement is guaranteed only on executions satisfying those contracts." if project else "All recovered block-entry contracts checked at runtime.",
                "initial_byte_addresses": [hex(at) for at in unknown],
                "thread_environment": "TEB bytes load from gs:, TLS bytes through gs:[0x58][_tls_index]" if program.metadata.get("thread_environment") else None,
                "initial_constants": {hex(at): value for at, value in initial.items()},
                "blocks": len(program.blocks), "outcomes": outcome_count,
                "checks": (["live_entry_constants", "variant_entry_constants", "variant_known_bits"] if project else ["entry_constants", "known_bits"]) + ["guards", "overlap_consistency", "outcome_coverage"]}
    return "\n".join(llvm.lines) + "\n", contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix")
    parser.add_argument("output", help="output LLVM .ll path")
    parser.add_argument("--entry", choices=("symbolic", "scalars", "zero"), default="symbolic",
                        help="unknown bytes in a buffer (default), explicit integer inputs, or specialize them to zero")
    parser.add_argument("--observation", choices=("return", "contracts"), default="return",
                        help="return RAX, or a Boolean with contract failures represented as false (never unreachable)")
    parser.add_argument("--max-steps", type=int, help="expand to acyclic control flow; exhausted bounds fail, never assume success")
    parser.add_argument("--project", action="store_true",
                        help="slice to return/control effects; original entry contracts remain preconditions, not all runtime checks")
    parser.add_argument("--also-project", help="also write return/control projection, parsing the exports once")
    args = parser.parse_args()
    if args.also_project and (args.project or args.observation != "return" or Path(args.output).resolve() == Path(args.also_project).resolve()):
        parser.error("--also-project requires separate output paths and checked return mode")
    program = Program(args.prefix)
    source_exports = [{"path": str(Path(args.prefix + suffix).resolve()),
                                    "sha256": hashlib.sha256(Path(args.prefix + suffix).read_bytes()).hexdigest()}
                                   for suffix in (".cfg.json", ".blocks.meta.json", ".blocks.jsonl")]
    outputs = [(args.output, args.project)]
    if args.also_project: outputs.append((args.also_project, True))
    for path, project in outputs:
        ir, contract = lower(program, args.entry, project, args.observation, args.max_steps)
        contract["source_exports"] = source_exports
        contract["recovery_memory_trace_complete"] = program.memory_trace_complete
        with open(path, "w", encoding="utf-8") as output: output.write(ir)
        with open(path + ".json", "w", encoding="utf-8") as output: json.dump(contract, output, indent=2)
        print(f"{contract['function']}: {contract['blocks']} blocks, {contract['outcomes']} outcomes -> {path}")


if __name__ == "__main__":
    main()
