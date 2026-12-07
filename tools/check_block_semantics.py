"""Execute recovered block DAGs without the native-handler evaluator.

This manual corpus check consumes <prefix>.blocks.jsonl and .blocks.meta.json.
Unspecified entry registers/memory start at zero; image and VM bookkeeping
constants are supplied by the recovered entry specialization. It checks each
subsequent block's specialization rather than resetting its state.
"""
import argparse
import copy
import gc
import json
import random
import ieee754


class GuestFault(Exception):
    """The guest raised an architectural fault ("#DE", ...): its behavior on
    that input, when recovery keeps faults as terminal outcomes."""


class PreconditionError(ValueError):
    pass


def require(condition, message="check failed"):
    """A soundness check that, unlike assert, survives python -O.

    Raises AssertionError, which callers and tests expect, and never a
    PreconditionError (Program.run catches those to skip a variant)."""
    if not condition:
        raise AssertionError(message)


def read(memory, at, bits):
    return sum(memory.get(at + i, 0) << (8 * i) for i in range((bits + 7) // 8)) & ((1 << bits) - 1)


def write(memory, at, size, value):
    for i in range(size):
        memory[at + i] = (value >> (8 * i)) & 255


def signed(value, width):
    return value - (1 << width) if value & (1 << (width - 1)) else value


class Expression:
    def __init__(self, data):
        require(data and data["schema"] == "taroo.bitvector.v1", "unsupported expression schema")
        require(data["exact"], "opaque expression cannot be executed as recovered semantics")
        self.nodes = self.unique_records(data["nodes"], "node")
        self.root = data["root"]
        self.inputs = self.unique_records(data["inputs"], "input")
        if type(self.root) is not int or self.root not in self.nodes:
            raise ValueError("missing expression root")
        for node in self.nodes.values():
            if type(node.get("width")) is not int or node["width"] <= 0:
                raise ValueError("invalid expression width")
            if not isinstance(node.get("args"), list) or any(type(child) is not int or child not in self.nodes for child in node["args"]):
                raise ValueError("missing expression operand")
            if node.get("op") == "input" and node["id"] not in self.inputs:
                raise ValueError("missing expression input")
        self.order = []
        seen, active, work = set(), set(), [(self.root, False)]
        while work:
            at, leaving = work.pop()
            if leaving:
                active.remove(at)
                seen.add(at)
                self.order.append(at)
            elif at not in seen:
                if at in active: raise ValueError("cyclic expression DAG")
                active.add(at)
                work.append((at, True))
                work.extend((child, False) for child in reversed(self.nodes[at]["args"]))

    @staticmethod
    def unique_records(records, kind):
        if not isinstance(records, list): raise ValueError(f"missing expression {kind} records")
        result = {}
        for record in records:
            if not isinstance(record, dict) or type(record.get("id")) is not int:
                raise ValueError(f"invalid expression {kind} identity")
            at = record["id"]
            if at in result and result[at] != record:
                raise ValueError(f"conflicting expression {kind} identity")
            result[at] = record
        return result

    def evaluate(self, memory, values=None, calls=None):
        if values is None: values = {}
        for at in self.order:
            if at in values: continue
            node = self.nodes[at]
            op, width = node["op"], node["width"]
            mask = (1 << width) - 1
            args = [values[c] for c in node["args"]]
            widths = [self.nodes[c]["width"] for c in node["args"]]
            if op == "constant": value = int(node["value"], 16)
            elif op == "input":
                info = self.inputs[at]
                require(not info["opaque"] and ("address" in info or "call" in info), "opaque or unbound expression input")
                if "call" in info and info["call"].startswith(("cpuid", "xgetbv", "tsc")) and not (calls and info["call"] in calls):
                    # The CPU's identification (an environment read):
                    # validation runs read zeros; the clean IR asks the CPU.
                    value = 0
                elif "call" in info:
                    # A value an external call produced (its result, or a
                    # volatile register it left), from this run's replay.
                    if calls is None or info["call"] not in calls:
                        raise PreconditionError(f"call value {info['call']} before its call")
                    value = calls[info["call"]] & mask
                else:
                    value = read(memory, int(info["address"], 16), width)
                zero, one = int(info["known_zero"], 16), int(info["known_one"], 16)
                if value & zero or value & one != one:
                    raise PreconditionError(f"input {info.get('address', info.get('call'))} violates bit facts")
            elif op == "add": value = args[0] + args[1]
            elif op == "sub": value = args[0] - args[1]
            elif op == "mul": value = args[0] * args[1]
            elif op == "udiv": value = args[0] // args[1] if args[1] else mask
            elif op == "urem": value = args[0] % args[1] if args[1] else args[0]
            elif op in ("sdiv", "srem"):
                dividend, divisor = (signed(arg, width) for arg in args)
                if divisor == 0:
                    value = (1 if dividend < 0 else -1) if op == "sdiv" else dividend
                else:
                    # Python // rounds negative results downward. Bitvectors
                    # instead truncate toward zero; keep all arithmetic integer.
                    quotient = abs(dividend) // abs(divisor)
                    if (dividend < 0) != (divisor < 0): quotient = -quotient
                    value = quotient if op == "sdiv" else dividend - quotient * divisor
            elif op == "umulhi": value = (args[0] * args[1]) >> width
            elif op == "smulhi": value = (signed(args[0], width) * signed(args[1], width)) >> width
            elif op == "and": value = args[0] & args[1]
            elif op == "or": value = args[0] | args[1]
            elif op == "xor": value = args[0] ^ args[1]
            elif op == "not": value = ~args[0]
            elif op == "neg": value = -args[0]
            elif op == "shl": value = args[0] << args[1] if args[1] < width else 0
            elif op == "lshr": value = args[0] >> args[1] if args[1] < width else 0
            elif op == "ashr": value = signed(args[0], width) >> min(args[1], width)
            elif op in ("rotl", "rotr"):
                by = args[1] % width
                if op == "rotr": by = (width - by) % width
                value = (args[0] << by) | (args[0] >> ((width - by) % width))
            elif op == "zext": value = args[0]
            elif op == "sext": value = signed(args[0], widths[0])
            elif op == "extract": value = args[0] >> node["offset"]
            elif op == "concat": value = (args[0] << widths[1]) | args[1]
            elif op == "select": value = args[1] if args[0] else args[2]
            elif op in ("eq", "ne", "ult", "ule", "ugt", "uge", "slt", "sle", "sgt", "sge"):
                a, b = args
                if op.startswith("s"): a, b = signed(a, widths[0]), signed(b, widths[1])
                relation = op[1:] if op[0] in "us" else op
                value = {"eq": a == b, "ne": a != b, "lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}[relation]
            elif op == "popcnt": value = args[0].bit_count()
            elif op == "clz": value = widths[0] - args[0].bit_length()
            elif op == "ctz": value = (args[0] & -args[0]).bit_length() - 1 if args[0] else widths[0]
            elif op == "bswap": value = int.from_bytes(args[0].to_bytes(width // 8, "little"), "big")
            elif op == "bitrev": value = int(f"{args[0]:0{width}b}"[::-1], 2)
            elif op.startswith("fp."): value = ieee754.evaluate(node, args, widths)
            else: raise AssertionError(f"independent checker does not implement {op}")
            values[at] = int(value) & mask
        return values[self.root]


class RowExpressionResolver:
    """Resolve root-only references; never cache values or merge root facts."""
    def __init__(self, semantics, *, copy_graphs=True):
        schema = semantics.get("schema", "taroo.block_semantics.v1")
        if schema not in ("taroo.block_semantics.v1", "taroo.block_semantics.v2"):
            raise ValueError("unsupported block semantics schema")
        self.shared = schema == "taroo.block_semantics.v2"
        self.table = semantics.get("expression_table")
        if self.shared:
            if not isinstance(self.table, list): raise ValueError("missing expression table")
            for entry in self.table:
                if not isinstance(entry, dict) or entry.get("schema") != "taroo.bitvector.v1":
                    raise ValueError("expression table entries must be self-contained bitvector graphs")
        elif self.table is not None:
            raise ValueError("expression table requires block semantics v2")
        self.cache = {}
        # Standalone shared-table callers retain mutation isolation. Program
        # alone owns its freshly decoded row and can retain its graph records.
        self.copy_graphs = copy_graphs

    def reference_index(self, data):
        if not self.shared: raise ValueError("expression reference requires block semantics v2")
        if set(data) != {"schema", "index"} or type(data.get("index")) is not int:
            raise ValueError("invalid expression reference index")
        index = data["index"]
        if not 0 <= index < len(self.table): raise ValueError("expression reference index out of range")
        return index

    def resolve_data(self, data):
        if data is None: return None
        if not isinstance(data, dict): raise ValueError("invalid expression")
        if data.get("schema") == "taroo.bitvector.ref.v1":
            return self.table[self.reference_index(data)]
        if self.shared: raise ValueError("block semantics v2 requires root references")
        if data.get("schema") != "taroo.bitvector.v1": raise ValueError("unsupported expression schema")
        return data

    def resolve(self, data):
        graph = self.resolve_data(data)
        if graph is None: return None
        if data.get("schema") == "taroo.bitvector.ref.v1":
            index = self.reference_index(data)
            if index not in self.cache:
                expr = Expression(copy.deepcopy(graph) if self.copy_graphs else graph)
                reachable = set(expr.order)
                expr.inputs = {at: info for at, info in expr.inputs.items() if at in reachable}
                self.cache[index] = expr
            return self.cache[index]
        return Expression(graph)

    def validate_outcome(self, expressions):
        if not self.shared: return
        # Program.run may reuse evaluated node IDs within a single transfer.
        # Only identical definitions and root-local input facts may share IDs.
        nodes, inputs, seen_expressions = {}, {}, set()
        for expr in expressions:
            if expr is None: raise ValueError("missing exact outcome expression")
            if id(expr) in seen_expressions: continue
            seen_expressions.add(id(expr))
            reachable = {at: expr.nodes[at] for at in expr.order}
            for current, seen, kind in ((reachable, nodes, "node"), (expr.inputs, inputs, "input")):
                for at, definition in current.items():
                    if at in seen and seen[at] != definition:
                        raise ValueError(f"conflicting outcome expression {kind} identity")
                    seen[at] = definition


def immutable_image_bytes(path):
    """{address: byte} for the readable, non-writable, non-executable sections
    of a PE32+ file, read as bytes (the image is never loaded or run)."""
    import struct
    data = open(path, "rb").read()
    pe = struct.unpack_from("<I", data, 60)[0]
    if data[pe:pe + 4] != b"PE\0\0": raise ValueError("not PE")
    count, optional_size = struct.unpack_from("<H", data, pe + 6)[0], struct.unpack_from("<H", data, pe + 20)[0]
    optional = pe + 24
    if struct.unpack_from("<H", data, optional)[0] != 0x20b: raise ValueError("expected PE32+")
    base = struct.unpack_from("<Q", data, optional + 24)[0]
    out = {}
    for i in range(count):
        header = optional + optional_size + 40 * i
        virtual_size, rva, raw_size, raw = struct.unpack_from("<IIII", data, header + 8)
        characteristics = struct.unpack_from("<I", data, header + 36)[0]
        # Readable data that is neither writable nor code.
        if not characteristics & 0x40000000 or characteristics & 0xA0000000: continue
        for offset in range(min(raw_size, virtual_size or raw_size)):
            out[base + rva + offset] = data[raw + offset]
    return out


class Backed(dict):
    """A byte memory whose untouched addresses read the immutable image."""
    def __init__(self, memory, image):
        super().__init__(memory)
        self.image = image or {}

    def get(self, at, default=0):
        if at in self: return self[at]
        return self.image.get(at, default)


def library_call(name, args, memory):
    """A contract-modeled library function on `memory` (a byte dict, updated
    in place); returns rax. Comparisons return -1/0/1: the standard specifies
    only the sign, which is all a caller may depend on."""
    a, b, n = args.get("rcx", 0), args.get("rdx", 0), args.get("r8", 0)

    def string(at, wide=False):
        unit, out = (2 if wide else 1), []
        while True:
            value = read(memory, at + unit * len(out), 8 * unit)
            if value == 0: return out
            out.append(value)
            if len(out) > 1 << 16: raise PreconditionError("unterminated string")

    def sign(x, y): return (x > y) - (x < y)
    function = name.split("!")[-1]
    if function == "memset":
        for i in range(n): memory[a + i] = b & 255
        return a
    if function in ("memcpy", "memmove"):
        source = [memory.get(b + i, 0) for i in range(n)]
        for i, byte in enumerate(source): memory[a + i] = byte
        return a
    if function == "memcmp":
        return sign([memory.get(a + i, 0) for i in range(n)], [memory.get(b + i, 0) for i in range(n)])
    if function in ("strlen", "wcslen"): return len(string(a, function == "wcslen"))
    if function in ("strcmp", "wcscmp"):
        return sign(string(a, function == "wcscmp"), string(b, function == "wcscmp"))
    if function in ("strncmp", "wcsncmp"):
        wide = function == "wcsncmp"
        return sign(string(a, wide)[:n], string(b, wide)[:n])
    if function in ("_stricmp", "_strnicmp"):
        def lower(text): return [c + 32 if 65 <= c <= 90 else c for c in text]
        x, y = lower(string(a)), lower(string(b))
        if function == "_strnicmp": x, y = x[:n], y[:n]
        return sign(x, y)
    if function in ("strchr", "strrchr", "wcschr"):
        wide = function == "wcschr"
        text = string(a, wide) + [0]
        target = b & (0xffff if wide else 0xff)
        positions = [i for i, c in enumerate(text) if c == target]
        if not positions: return 0
        return a + (2 if wide else 1) * (positions[-1] if function == "strrchr" else positions[0])
    if function == "strstr":
        found = bytes(string(a)).find(bytes(string(b)))
        return 0 if found < 0 else a + found
    if function == "strpbrk":
        text, accept = string(a), set(string(b))
        return next((a + i for i, c in enumerate(text) if c in accept), 0)
    if function in ("strspn", "strcspn"):
        text, accept = string(a), set(string(b))
        count = 0
        while count < len(text) and ((text[count] in accept) == (function == "strspn")): count += 1
        return count
    # Environment queries: fixed answers for validation runs (a present
    # processor feature, otherwise zero); the clean IR keeps the real call.
    if function == "IsProcessorFeaturePresent": return 1
    if function in ("IsThreadAFiber", "TlsAlloc", "GetCurrentThreadId", "GetCurrentProcessId", "GetLastError", "GetTickCount"):
        return 0
    # Opaque state functions: their outputs (the objects named by pointer
    # arguments) and results are the call's; validation runs see zeroed
    # outputs and success.
    if function in OPAQUE_FUNCTIONS: return 0 if function == "TlsGetValue" else 1
    raise AssertionError(f"no reference model for {name}")


OPAQUE_FUNCTIONS = {
    "TlsSetValue", "TlsGetValue", "TlsFree", "GetSystemInfo", "GetNativeSystemInfo", "QueryPerformanceFrequency",
    "QueryPerformanceCounter", "GetSystemTimeAsFileTime", "InitializeCriticalSection",
    "InitializeCriticalSectionAndSpinCount", "EnterCriticalSection", "LeaveCriticalSection", "DeleteCriticalSection", "TryEnterCriticalSection",
    "AcquireSRWLockExclusive", "ReleaseSRWLockExclusive", "AcquireSRWLockShared", "ReleaseSRWLockShared",
    "WakeAllConditionVariable", "WakeConditionVariable", "SleepConditionVariableSRW"}


def replay_calls(events, memory, values, image=None):
    """Replay one outcome's ordered writes and calls from `memory` (the entry
    state); return each call value by label. A call sees memory as the earlier
    writes and calls of the same transfer left it, over the immutable image."""
    current, calls = Backed(memory, image), {}
    for event in events:
        if event[0] == "write":
            _, at, size, expr = event
            write(current, at, size, expr.evaluate(memory, values, calls))
            continue
        _, record, arguments, result, clobbered = event
        args = {name: expr.evaluate(memory, values, calls) for name, expr in arguments.items()}
        returned = library_call(record["function"], args, current)
        labels = [info["call"] for info in result.inputs.values() if "call" in info]
        for label in labels: calls[label] = returned & ((1 << 64) - 1)
        if record["function"].split("!")[-1] in OPAQUE_FUNCTIONS and labels:
            # out<k>: the k-th written object, as the reference left it (zeros).
            prefix = labels[0].rsplit(".", 1)[0]
            for k, region in enumerate(record["writes"]):
                at, size = int(region["address"], 16), region["bytes"]
                for i in range(size): current[at + i] = 0
                calls[f"{prefix}.out{k}"] = 0
        for expr in clobbered.values():
            for info in expr.inputs.values():
                if "call" in info: calls[info["call"]] = 0  # nothing observable may depend on it
    return calls


class Program:
    def __init__(self, prefix):
        # Decoded JSON and the retained expression records contain no Python
        # reference cycles. Avoid repeatedly scanning these large live graphs
        # during construction; restore the caller's GC state on every exit.
        enabled = gc.isenabled()
        gc.disable()
        try:
            self._load(prefix)
        finally:
            if enabled: gc.enable()
            else: gc.disable()

    def _load(self, prefix):
        with open(prefix + ".blocks.meta.json", encoding="utf-8") as source:
            self.metadata = json.load(source)
        with open(prefix + ".cfg.json", encoding="utf-8") as source:
            cfg = json.load(source)
        require(cfg["exploration_complete"] and not cfg["unresolved"], "incomplete saved CFG")
        require(self.metadata["entry_block"] == cfg["entry_block"], "metadata and CFG disagree on the entry block")
        self.blocks = {}
        self.call_events = {}
        self.faults = {}
        self.fault_divisor_zero = {}
        self.environment_events = {}
        self.memory_trace_complete = True
        edges, returns = {}, set()
        with open(prefix + ".blocks.jsonl", encoding="utf-8") as source:
            for line in source:
                record = json.loads(line)
                semantics = record["semantics"]
                resolver = RowExpressionResolver(semantics, copy_graphs=False)
                require(semantics["complete"], f"block {record['block']} has incomplete semantics")
                constants = {int(k, 16): v for k, v in semantics["entry_constants"].items()}
                outcomes = []
                for outcome in semantics["outcomes"]:
                    require(outcome["exact"] and not outcome["gaps"], "inexact outcome in complete semantics")
                    self.memory_trace_complete &= bool(outcome.get("memory_trace_complete"))
                    if resolver.shared:
                        for event in outcome.get("memory_accesses", []):
                            if event.get("kind") in ("call", "environment"):
                                for value in [event["result"], *event["arguments"].values(), *event["clobbered"].values()]:
                                    if resolver.resolve_data(value) is None: raise ValueError("missing call expression")
                                continue
                            if "value" not in event: raise ValueError("missing memory event expression")
                            value = resolver.resolve_data(event["value"])
                            if value is None and outcome.get("memory_trace_complete"):
                                raise ValueError("missing complete memory event expression")
                    calls = [event for event in outcome.get("memory_accesses", []) if event.get("kind") == "call"]
                    if calls and not outcome.get("memory_trace_complete"):
                        raise ValueError("an external call needs the complete ordered memory trace")
                    events = None
                    if calls:
                        events = []
                        for event in outcome["memory_accesses"]:
                            if event["kind"] == "call":
                                events.append(("call", event,
                                               {name: resolver.resolve(value) for name, value in event["arguments"].items()},
                                               resolver.resolve(event["result"]),
                                               {name: resolver.resolve(value) for name, value in event["clobbered"].items()}))
                            elif event["kind"] == "write":
                                events.append(("write", int(event["address"], 16), event["bytes"],
                                               resolver.resolve(event["value"])))
                    guards = [resolver.resolve(g) for g in outcome["guards"]]
                    effects = [(int(e["address"], 16), e["bytes"], resolver.resolve(e["value"])) for e in outcome["effects"]]
                    require(all(expr is not None for expr in guards + [e[2] for e in effects]), "missing exact outcome expression")
                    resolver.validate_outcome(guards + [e[2] for e in effects])
                    record_outcome = (outcome.get("target_block"), outcome["stop"], guards, effects)
                    # Ordered writes and calls, only where an outcome calls out:
                    # every other consumer keeps the four-field outcome.
                    if events: self.call_events[id(record_outcome)] = events
                    environment = [({name: resolver.resolve(value) for name, value in event["arguments"].items()},
                                    {name: resolver.resolve(value) for name, value in event["clobbered"].items()})
                                   for event in outcome.get("memory_accesses", []) if event.get("kind") == "environment"]
                    if environment: self.environment_events[id(record_outcome)] = environment
                    outcomes.append(record_outcome)
                    if outcome["stop"] == "returned": returns.add(record["block"])
                    elif outcome["stop"] == "fault":
                        require(self.metadata.get("fault_exits") and "target_block" not in outcome, "fault outcome without --fault-exits or with a target")
                        self.faults[id(record_outcome)] = outcome.get("fault", "")
                        if "fault_divisor_zero" in outcome:
                            self.fault_divisor_zero[id(record_outcome)] = resolver.resolve(outcome["fault_divisor_zero"])
                    else:
                        require(outcome["stop"] == "dispatch" and "target_block" in outcome, "transfer outcome without a dispatch target")
                        edges.setdefault(record["block"], set()).add(outcome["target_block"])
                self.blocks.setdefault(record["block"], []).append((constants, outcomes))
        require(set(self.blocks) == {b["id"] for b in cfg["blocks"]}, "CFG block lacks semantic coverage")
        for block in cfg["blocks"]:
            require(edges.get(block["id"], set()) == set(block["successors"]), "CFG edge lacks a predicate")
            require((block["id"] in returns) == cfg["instructions"][block["instructions"][-1]]["returned"], "returning block disagrees with the CFG")

        self.image_bytes = None
        if self.call_events and self.metadata.get("image_path"):
            self.image_bytes = immutable_image_bytes(self.metadata["image_path"])
        self.prepare_constant_prechecks()

    def prepare_constant_prechecks(self):
        self.constant_prechecks = {}
        for block, variants in self.blocks.items():
            first, different = {}, {}
            for constants, _ in variants:
                for address, value in constants.items():
                    if address not in first: first[address] = value
                    elif value != first[address]:
                        different.setdefault(address, {first[address]}).add(value)
            # Check the bytes with the most distinct requirements first. Most
            # wrong variants then fail before scanning their shared frame bytes.
            addresses = sorted(different, key=lambda address: (-len(different[address]), address))
            self.constant_prechecks[block] = [tuple(address for address in addresses if address in constants)
                                             for constants, _ in variants]

    def run(self, seed, caller=None, initial_memory=None):
        if not hasattr(self, "constant_prechecks"): self.prepare_constant_prechecks()
        block = self.metadata["entry_block"]
        require(len(self.blocks[block]) == 1, "ambiguous entry specialization")
        memory = dict(initial_memory or {})
        if any(not isinstance(at, int) or not 0 <= at <= MASK or
               not isinstance(value, int) or not 0 <= value <= 255
               for at, value in memory.items()):
            raise ValueError("initial memory must map unsigned64 addresses to bytes")
        memory.update(self.blocks[block][0][0])
        if caller:
            for name, value in caller.items(): write(memory, int(self.metadata["registers"][name], 16), 8, value)
        write(memory, int(self.metadata["registers"]["rcx"], 16), 8, seed)
        for _ in range(10000):
            matches = []
            prechecks = self.constant_prechecks.get(block, ())
            for index, (constants, outcomes) in enumerate(self.blocks[block]):
                addresses = prechecks[index] if index < len(prechecks) else ()
                # This is only a subset of the original conjunction. Read the
                # current dictionary so stale plans cannot add old conditions.
                if any(memory.get(at, 0) != constants[at] for at in addresses if at in constants): continue
                # Every surviving variant still checks every original constant.
                if any(memory.get(at, 0) != value for at, value in constants.items()): continue
                for outcome in outcomes:
                    target, stop, guards, effects = outcome
                    events = getattr(self, "call_events", {}).get(id(outcome))
                    # Different replay paths may own different expression arenas.
                    # Node IDs are shared only inside one outcome's transfer.
                    values = {}
                    try:
                        calls = replay_calls(events, memory, values, getattr(self, "image_bytes", None)) if events else None
                        if not all(g.evaluate(memory, values, calls) for g in guards): continue
                        updates = {}
                        for at, size, expr in effects: write(updates, at, size, expr.evaluate(memory, values, calls))
                        matches.append((target, stop, updates, getattr(self, "faults", {}).get(id(outcome))))
                    except PreconditionError:
                        continue
            # Explicit raises: the messages are formatted only on failure.
            if not matches: raise AssertionError(f"no matching semantics at block {block} for seed {seed}")
            if any(m != matches[0] for m in matches): raise AssertionError(f"ambiguous semantics at block {block}")
            block, stop, updates, fault = matches[0]
            memory.update(updates)
            if stop == "fault": raise GuestFault(fault)
            if stop == "returned":
                if caller:
                    for name in ("rbx", "rbp", "rsi", "rdi", "r12", "r13", "r14", "r15"):
                        actual = read(memory, int(self.metadata["registers"][name], 16), 64)
                        if actual != caller[name]: raise AssertionError(f"callee-saved register {name} was not preserved")
                return read(memory, int(self.metadata["registers"]["rax"], 16), 64)
            require(block is not None, "missing CFG successor")
        raise AssertionError("block execution budget exhausted")


MASK = (1 << 64) - 1
ROUNDS = [0x9E3779B185EBCA87, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x85EBCA77C2B2AE63,
          0x27D4EB2F165667C5, 0x94D049BB133111EB, 0xBF58476D1CE4E5B9, 0xD1342543DE82EF95]


def asm_bit_ops(a):
    """Literal VmcAsm.asm VmcAsmBitOps, including modified SHRD source."""
    a &= MASK
    result = sum(((a >> bit) & 1) << i for i, bit in enumerate((17, 33, 5, 63)))
    scanned = ((a | (1 << 33)) & ~(1 << 5)) ^ (1 << 63)
    # BTS33 survives BTR5/BTC63, so both native bit scans are defined/nonzero.
    forward = (scanned & -scanned).bit_length() - 1
    reverse = scanned.bit_length() - 1
    result |= (forward << 8) | (reverse << 16)
    complement = a ^ MASK
    left = ((a << 13) | (complement >> 51)) & MASK
    right = ((complement >> 7) | (left << 57)) & MASK
    table = (0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef,
             0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10)
    return ((result ^ left) + right + table[a & 15]) & MASK


def asm_flags_dance(a, b):
    """Literal VmcAsm.asm FlagsDance: LAHF/SAHF, SETcc, ADC/SBB, CMOV."""
    a, b = a & MASK, b & MASK
    total = a + b
    value, carry = total & MASK, int(total > MASK)
    packed = (int(bool(value & (1 << 63))) << 7) | (int(value == 0) << 6)
    packed |= (int(bool((a ^ b ^ value) & 16)) << 4)
    packed |= (int((value & 255).bit_count() % 2 == 0) << 2) | carry
    # AND D5h drops LAHF's fixed bit1. SAHF restores argument bits0/6;
    # the following LEAs add these contributions before the comparison ORs.
    packed += 2 * (a & 1) + 4 * int(bool(a & 64))
    difference = (a - b) & MASK
    overflow = int(bool((a ^ b) & (a ^ difference) & (1 << 63)))
    packed |= int(a > b) | (int(a < b) << 1)
    packed |= (int(signed(a, 64) > signed(b, 64)) << 2)
    packed |= (int(signed(a, 64) <= signed(b, 64)) << 3) | (overflow << 4)
    total = value + carry                    # ADC rax,0
    value, carry = total & MASK, int(total > MASK)
    total = value + b + carry                # ADC rax,rdx
    value, carry = total & MASK, int(total > MASK)
    total = value - a - carry                # SBB rax,rcx
    value, carry = total & MASK, int(total < 0)
    value = (value - carry) & MASK            # SBB rax,0
    selected = b if a == 0 else packed       # CMOVZ after TEST rcx,rcx
    if value > a: selected = value          # CMOVA after CMP rax,rcx
    value ^= packed
    return (((value << 13) | (value >> 51)) + selected) & MASK


def asm_div_idiv(a, b):
    """Literal VmcAsm.asm VmcAsmDivIdiv: DIV64, IDIV64, DIV32, DIV8.

    The native leaf clears the divisor's sign bit and sets its low bit. Each
    unsigned dividend has a zero high half; IDIV64 uses CQO and a positive
    divisor. These source restrictions exclude every native divide fault.
    """
    a, b = a & MASK, b & MASK
    divisor = (b >> 1) | 1
    quotient, remainder = divmod(a, divisor)
    numerator = signed(a, 64)
    signed_quotient = abs(numerator) // divisor
    if numerator < 0: signed_quotient = -signed_quotient
    signed_remainder = numerator - signed_quotient * divisor
    quotient ^= signed_quotient & MASK
    remainder = (remainder + signed_remainder) & MASK
    quotient32, remainder32 = divmod(a & 0xffffffff, (divisor & 0xffffffff) | 1)
    quotient = (quotient + quotient32) & MASK
    remainder ^= remainder32
    quotient8, remainder8 = divmod(a & 255, 7)
    quotient ^= quotient8 | (remainder8 << 8)
    return (quotient + remainder) & MASK


def oracle(case, a, b=0):
    if case in ("VmcArithSimdRef", "VmcArithSimdSse2"):
        # VmcArith.cpp572-620: SSE2 adds wrap independently in each 64-bit
        # lane; unpacklo(rot, sum) gives the same four-round scalar recurrence.
        lane0, lane1 = a & MASK, (a & MASK) ^ 0x9E3779B97F4A7C15
        for i in range(4):
            lane0 = (lane0 + ROUNDS[i]) & MASK
            lane1 ^= ROUNDS[i + 4]
            old_lane0 = lane0
            lane0 = ((lane1 << 13) | (lane1 >> 51)) & MASK
            lane1 = (old_lane0 + lane1) & MASK
        return lane0 ^ lane1
    # validation/virtualizer-fuzzing/src/cases/{VmcArith,VmcControl}.cpp.
    def rotate(x, count, width):
        mask = (1 << width) - 1
        x &= mask
        count %= width
        return ((x << count) | (x >> ((width - count) % width))) & mask
    if case == "VmcCfOpaquePredicate":
        # VmcControl.cpp596-627. VmcOpaque64 stores then reads the same
        # volatile word; this return oracle assumes sequential execution.
        n = a & MASK
        t = n
        if (n * ((n + 1) & MASK)) & 1 == 0:
            t = (t * 3 + ROUNDS[0]) & MASK
        else:
            t ^= 0xDEADBEEFDEADBEEF
        # The source comment's integer-square claim does not survive uint64
        # overflow. For n=0x100000002 the wrapped square has remainder two.
        if ((n * n) & MASK) % 3 == 2:
            t = ((t ^ (t >> 30)) * 0xBF58476D1CE4E5B9) & MASK
            t = ((t ^ (t >> 27)) * 0x94D049BB133111EB) & MASK
            t = ((t ^ (t >> 31)) + 0x1111111111111111) & MASK
        else:
            t = rotate(t, 13, 64)
        product = 1
        for delta in range(4): product = (product * ((n + delta) & MASK)) & MASK
        if product % 4 == 0: t = (t - ROUNDS[2]) & MASK
        else: t ^= MASK
        if ((n | 1) & 1) != 0: t = (t + rotate(t, 57, 64)) & MASK
        return t
    if case == "VmcArithMbaChain":
        # Independent identities for VmcArith.cpp115-126: the disjoint AND
        # and XOR fields combine to OR. All arithmetic is modulo 2^64.
        a, b = a & MASK, b & MASK
        return ((((a + b) & MASK) ^ ((a - b) & MASK)) +
                2 * (a | b) - (a & b)) & MASK
    if case == "VmcArithCarryChain":
        # VmcArith.cpp292-328, x64 branch. Treat the four ADC/SBB limbs as
        # independent whole 256-bit arithmetic, including the final carry/borrow.
        a, b = a & MASK, b & MASK
        x = (a, a ^ 0xffffffff, a ^ MASK, (a + (1 << 63)) & MASK)
        y = (b, b ^ MASK, (b * 3) & MASK, b ^ 0xaaaaaaaaaaaaaaaa)
        left = sum(word << (64 * i) for i, word in enumerate(x))
        right = sum(word << (64 * i) for i, word in enumerate(y))
        total, difference = left + right, left - right
        result = (total >> 256) << 40
        for i in range(4): result ^= (total >> (64 * i)) & MASK
        result += sum((difference >> (64 * i)) & MASK for i in range(4)) + (left < right)
        return result & MASK
    if case == "VmcArithSaturating":
        # VmcArith.cpp442-472. Mathematical signed clamping is independent
        # of the implementation's overflow-bit formulas and unsigned wraps.
        a, b = a & MASK, b & MASK
        def signed(value, width):
            value &= (1 << width) - 1
            return value - (1 << width) if value & (1 << (width - 1)) else value
        def clamp(value, width):
            return max(-(1 << (width - 1)), min((1 << (width - 1)) - 1, value))
        sa, sb = signed(a, 64), signed(b, 64)
        add, sub = clamp(sa + sb, 64), clamp(sa - sb, 64)
        add32 = clamp(signed(a, 32) + signed(b, 32), 32)
        return ((add & MASK) ^ (((sub & MASK) * 3) & MASK) ^ ((add32 & 0xffffffff) << 17)) & MASK
    if case == "VmcArithMul128":
        # VmcArith.cpp x64 branch: unsigned high halves, signed 128-bit product.
        a, b = a & MASK, b & MASK
        product = a * b
        hi2 = ((a ^ 0x5DEECE66D) * ((b + 11) & MASK)) >> 64
        sa = a if a < (1 << 63) else a - (1 << 64)
        odd_b = b | 1
        sb = odd_b if odd_b < (1 << 63) else odd_b - (1 << 64)
        signed_product = sa * sb
        return ((product & MASK) ^ (((product >> 64) * 31) & MASK) ^ hi2 ^
                (signed_product & MASK) ^ (((signed_product >> 64) << 3) & MASK)) & MASK
    if case == "VmcCfSwitchSparse":
        # VmcControl.cpp260-286: compare the low 16 bits, operate on all 64.
        a &= MASK
        key, t = a & 0xffff, a
        if key == 0x0001: t += 1
        elif key == 0x0010: t ^= 2
        elif key == 0x0100: t *= 3
        elif key == 0x0400: t -= 5
        elif key == 0x0999: t = rotate(t, 7, 64)
        elif key == 0x1234: t ^= MASK
        elif key == 0x2000: t += ROUNDS[0]
        elif key == 0x3141: t ^= ROUNDS[1]
        elif key == 0x4000: t *= t
        elif key == 0x5a5a: t //= 3
        elif key == 0x7fff: t %= 1009
        elif key == 0x8000: t = rotate(t, 41, 64)
        elif key == 0xabcd: t += t >> 17
        elif key == 0xc0de:
            t = ((t ^ (t >> 30)) * 0xbf58476d1ce4e5b9) & MASK
            t = ((t ^ (t >> 27)) * 0x94d049bb133111eb) & MASK
            t ^= t >> 31
        elif key == 0xdead: t ^= 0xbeef
        elif key == 0xffff: t -= 0x1234567
        else: t += 0x9e3779b9
        return t & MASK
    if case == "VmcCfSwitchFallthrough":
        # VmcControl.cpp352-369: all eight switch entries reach the final rotate.
        a &= MASK
        k, t = a & 7, a
        if k <= 0: t = (t + ROUNDS[0]) & MASK
        if k <= 1: t ^= ROUNDS[1]
        if k <= 2: t = rotate(t, 5, 64)
        if k <= 3: t = (t * 3) & MASK
        if k <= 4: t = (t - 7) & MASK
        if k <= 5: t ^= t >> 19
        if k <= 6: t = (t + 0x1000193) & MASK
        return rotate(t, 53, 64)
    if case == "VmcArithBitScan":
        # VmcArith.cpp x64 branch: four guarded scans, BT17, PopcountRef.
        a &= MASK
        low, high = a & 0xffffffff, a >> 32
        t = (a & -a).bit_length() - 1 if a else 0
        if a: t ^= (a.bit_length() - 1) << 8
        if low: t += ((low & -low).bit_length() - 1) * 3
        if high: t ^= high.bit_length() - 1
        t += 5 if a & (1 << 17) else 9
        return (t ^ (a.bit_count() << 16)) & MASK
    if case == "VmcCfTernaryCmov":
        # VmcControl.cpp139-154: unsigned differences and wraps, signed-bit flip.
        a, b = a & MASK, b & MASK
        t = a - b if a > b else b - a
        t = (t * 3 + 1) & MASK if t & 1 else t >> 1
        if t & (1 << 63): t = t ^ MASK
        if t == 0: t = ROUNDS[1]
        t = t ^ a if t < a else (t + a) & MASK
        if t > (1 << 63): t -= 1 << 63
        return (t + max(a, b) - min(a, b)) & MASK
    if case == "VmcAsmFlags":
        # Literal VmcAsmCases.cpp89-99, with independent uint64 round wraps.
        # This return oracle does not remove the header's volatile barrier read.
        a, b = a & MASK, b & MASK
        result = 0
        for i in range(4):
            result = (result * 131 + asm_flags_dance((a + i) & MASK, b ^ ROUNDS[i])) & MASK
        return result
    if case == "VmcAsmBits":
        # VmcAsmCases.cpp: the zero/MASK calls and each uint64 wrap are literal.
        acc = asm_bit_ops(a)
        for value in (0, MASK, a ^ ROUNDS[2]):
            acc = (acc * 31 + asm_bit_ops(value)) & MASK
        return acc
    if case == "VmcAsmDiv":
        # VmcAsmCases.cpp: four literal VmcAsm.asm leaf calls, uint64 wrapping.
        acc = 0
        for i in range(4):
            acc = (acc * 131 + asm_div_idiv((a + ROUNDS[i]) & MASK, (b + i) & MASK)) & MASK
        return acc
    if case == "VmcAsmMmxPacked":
        # VmcAsmCases.cpp calls the exact packed operations in VmcAsm.asm.
        def packed(left, right, width, operation):
            mask = (1 << width) - 1
            return sum((operation((left >> bit) & mask, (right >> bit) & mask) & mask) << bit
                       for bit in range(0, 64, width))
        def mmx(left, right):
            left = packed(left, right, 16, lambda x, y: x + y)
            right ^= left
            left = (left << 13) & MASK
            left = packed(left, right, 8, lambda x, y: x - y)
            left = packed(left, right, 16, lambda x, y: x * y)
            right &= left
            left |= right
            saturated = [max(-128, min(127, signed((word >> bit) & 65535, 16))) & 255
                         for word in (left, right) for bit in range(0, 64, 16)]
            left = sum(byte << (8 * i) for i, byte in enumerate(saturated))
            # PUNPCKLBW interleaves the low four bytes of each operand.
            return sum((((left >> (8 * i)) & 255) | (((right >> (8 * i)) & 255) << 8))
                       << (16 * i) for i in range(4))
        acc = 0
        for i in range(4):
            acc = (acc * 131 + mmx(a ^ ROUNDS[i], (b + i) & MASK)) & MASK
        return acc
    if case == "VmcArithDivConstS":
        a = signed(a, 64)
        def quotient(divisor):
            magnitude = abs(a) // abs(divisor)
            return -magnitude if (a < 0) != (divisor < 0) else magnitude
        def remainder(divisor):
            return a - quotient(divisor) * divisor
        t = quotient(3)
        t ^= quotient(8)
        t += remainder(7)
        t ^= quotient(-5)
        t += remainder(-9)
        t ^= quotient(1000000)
        return t & MASK
    if case == "VmcCallDeepStack":
        # VmcCalls.cpp: DeepFrame(a, 96), including every frame's scratch array.
        def frame(value, depth):
            scratch = [(value + ROUNDS[i & 7] + depth) & MASK for i in range(16)]
            if depth == 0:
                acc = 0
                for word in scratch: acc ^= word
                return acc
            sub = frame((scratch[depth & 15] * 3) & MASK, depth - 1)
            return sub ^ scratch[(depth + 1) & 15]
        return frame(a, 96)
    if case == "VmcLoopArgTrip":
        acc, limit = a, b & 255
        for i in range(limit):
            acc = rotate((acc + (ROUNDS[i & 7] ^ i)) & MASK, (i & 31) + 1, 64)
        return acc ^ limit
    if case == "VmcLoopWhileData":
        acc, fuel = a | 1, 512
        while (acc & 255) != 0x5a and fuel:
            acc = (acc * 6364136223846793005 + 1442695040888963407) & MASK
            fuel -= 1
        return acc ^ fuel
    if case == "VmcLoopClearLowestBit":
        x, acc, count = a, 0, 0
        while x:
            low = x & -x
            acc = (acc * 7 + low) & MASK
            x &= x - 1
            count += 1
        return acc ^ (count << 32)
    if case == "VmcCfSwitchStringHash":
        names = (b"alpha", b"bravo", b"charlie", b"delta", b"echo", b"foxtrot")
        h = 2166136261
        for byte in names[a % 6]:
            h = ((h ^ byte) * 16777619) & 0xffffffff
        if h == 0x1fe33fe2: t = a + 11
        elif h == 0x4e20b9b4: t = a ^ 22
        elif h == 0x1a0c1c9b: t = a * 33
        elif h == 0x1e7aee21: t = a - 44
        elif h == 0x2e4b0d4a: t = rotate(a, 5, 64)
        elif h == 0x2a5f8a4c: t = ~a
        else:
            t = a ^ h
            t = ((t ^ (t >> 30)) * 0xbf58476d1ce4e5b9) & MASK
            t = ((t ^ (t >> 27)) * 0x94d049bb133111eb) & MASK
            t ^= t >> 31
        return (t ^ h) & MASK
    if case == "VmcAlgoXtea":
        keys = []
        for i in range(4):
            v = (a + 0x9E3779B97F4A7C15 * (i + 1)) & MASK
            v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & MASK
            v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & MASK
            keys.append((v ^ (v >> 31)) & 0xffffffff)
        x, y, total = a & 0xffffffff, a >> 32, 0
        for _ in range(32):
            x = (x + ((((y << 4) ^ (y >> 5)) + y) ^ (total + keys[total & 3]))) & 0xffffffff
            total = (total + 0x9e3779b9) & 0xffffffff
            y = (y + ((((x << 4) ^ (x >> 5)) + x) ^ (total + keys[(total >> 11) & 3]))) & 0xffffffff
        encrypted = (y << 32) | x
        for _ in range(32):
            y = (y - ((((x << 4) ^ (x >> 5)) + x) ^ (total + keys[(total >> 11) & 3]))) & 0xffffffff
            total = (total - 0x9e3779b9) & 0xffffffff
            x = (x - ((((y << 4) ^ (y >> 5)) + y) ^ (total + keys[total & 3]))) & 0xffffffff
        return encrypted ^ (0 if ((y << 32) | x) == a else MASK)
    if case == "VmcAlgoSpeck":
        keys = []
        for i in range(4):
            v = (a + 0x9E3779B97F4A7C15 * (i + 12)) & MASK
            v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & MASK
            v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & MASK
            keys.append((v ^ (v >> 31)) & 0xffffffff)
        x, y, key, words = a >> 32, a & 0xffffffff, keys[0], keys[1:]
        for i in range(27):
            x = ((rotate(x, -8, 32) + y) & 0xffffffff) ^ key
            y = rotate(y, 3, 32) ^ x
            words[i % 3] = ((key + rotate(words[i % 3], -8, 32)) & 0xffffffff) ^ i
            key = rotate(key, 3, 32) ^ words[i % 3]
        return (x << 32) | y
    if case == "VmcMemArrayOfStructs":
        def word(index):
            v = (a + 0x9e3779b97f4a7c15 * (index + 1)) & MASK
            v = ((v ^ (v >> 30)) * 0xbf58476d1ce4e5b9) & MASK
            v = ((v ^ (v >> 27)) * 0x94d049bb133111eb) & MASK
            return v ^ (v >> 31)
        entries, flat = [], bytearray()
        for i in range(64):
            key = word(i) & 0xffffffff
            value = (key * 2654435761) & 0xffffffff
            extra = word(i + 64)
            entries.append((key, value, extra))
            flat += key.to_bytes(4, "little") + value.to_bytes(4, "little") + extra.to_bytes(8, "little")
        stride, acc = a % 5 + 1, 0
        for i in range(0, 64, stride):
            acc = ((acc * 31 + entries[i][0]) & MASK) ^ ((entries[i][2] + entries[(i + 1) & 63][1]) & MASK)
        for i in range(0, len(flat), 37): acc = (acc * 131 + flat[i]) & MASK
        return acc ^ stride
    if case == "VmcMemPointerArith":
        block = []
        for i in range(32):
            v = (a + 0x9E3779B97F4A7C15 * (i + 1)) & MASK
            v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & MASK
            v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & MASK
            block.append(v ^ (v >> 31))
        delta = a & 31
        # The recovery contract fixes an aligned, non-wrapping stack frame.
        acc = (delta * 1000003 * 31 + delta) & MASK
        acc ^= block[delta]
        acc = (acc + block[(delta + 5) & 31]) & MASK
        return ((acc * 31 + 1) & MASK) ^ (delta * 8)
    if case == "VmcMemAliasing":
        words = []
        for i in range(128):
            v = (a + 0x9E3779B97F4A7C15 * (i + 1)) & MASK
            v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & MASK
            v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & MASK
            words.append((v ^ (v >> 31)) & 0xffffffff)
        acc = 0
        for i in range(64):
            words[i] = (words[i] + words[127 - i]) & 0xffffffff
            words[127 - i] ^= words[i]
            acc = (acc * 31 + words[i] + words[127 - i]) & MASK
        for i in range(64):
            words[2 * i] = (words[2 * i] & 0xffffff00) | ((acc >> (i & 7)) & 255)
            acc ^= words[2 * i]
        return acc
    if case == "VmcCfShortCircuit":
        trace = 0
        def probe(v, tag):
            nonlocal trace
            trace = trace * 3 + tag
            return (v & tag) != 0
        p = probe(a, 1) and probe(b, 2) and probe(a ^ b, 4)
        q = probe(a, 8) or probe(b, 16) or probe((a + b) & MASK, 32)
        s = (probe(a, 64) and probe(b, 128)) or (probe(a, 256) and not probe(b, 512))
        return (trace * 1000003 + int(p) + 2 * int(q) + 4 * int(s)) & MASK
    if case == "VmcArithRotate":
        s = b & 0xffffffff
        t = rotate(a, s & 63, 64) ^ rotate((a + 1) & MASK, -((s >> 2) & 63), 64)
        t = (t + rotate(a, s & 31, 32)) & MASK
        t ^= rotate(a >> 32, -(s & 31), 32)
        t = (t + rotate(a, s & 15, 16)) & MASK
        return t ^ rotate(a, s & 7, 8)
    if case == "VmcArithDivConstU":
        t = a // 3
        t ^= a // 7
        t = (t + a % 10) & MASK
        t ^= a // 1000
        t = (t + a % 255) & MASK
        t ^= a // 0x100000001
        return (t + (a >> 3) // 5) & MASK
    if case == "VmcCfNestedIf":
        if a & 1:
            if b & 2:
                if a > b:
                    if (a ^ b) > 0x1000: t = a * 7 if a & 4 else b * 5
                    else: t = a - b if b & 8 else b - a
                else: t = a + b if a & 16 else (b ^ a) * 3
            elif a < b: t = rotate(a, 11, 64) if b & 32 else rotate(b, -13, 64)
            else: t = a ^ ((b << 3) & MASK)
        elif b & 1:
            if ((a + b) & MASK) > (a ^ b): t = a // 3 if a & 64 else b // 5
            else: t = a % 11 + b % 13
        else: t = (a | b) - (a & b)
        return (t + (a ^ b)) & MASK
    if case == "VmcLoopConstTrip":
        for i in range(64):
            a = (a * 0x100000001B3 + i) & MASK
            a ^= a >> 29
        return a
    if case == "VmcLoopDoWhile":
        for i in range(128):
            x = a ^ ROUNDS[i & 7]
            a = (((x >> 7) | (x << 57)) + i) & MASK
            if a & 7 == 0: break
        return (a + i + 1) & MASK
    require(case == "VmcCfIfLadder", "no source oracle: " + case)
    v = a % 1200
    arm = v // 100
    t = [v * 3 + 1, v ^ 255, v + ROUNDS[0], v * v, ~v, (v << 7) | (v >> 57),
         v - 0x1234, v | 0xf0f0, v & 0x0f0f, v + a, v ^ a, a - v][arm]
    return (t ^ (v << 8)) & MASK


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix")
    parser.add_argument("--random", type=int, default=100)
    parser.add_argument("--randomize-registers", action="store_true", help="randomize other GPR inputs and check Windows x64 callee-saved registers")
    args = parser.parse_args()
    program = Program(args.prefix)
    case = program.metadata["function"]
    seeds = [0, 1, 7, 99, 300, 1 << 63, MASK, ROUNDS[0]]
    if case == "VmcCfIfLadder": seeds += [i * 100 + end for i in range(12) for end in (0, 99)]
    randomizer = random.Random(0x5441524f4f)
    seeds += [randomizer.getrandbits(64) for _ in range(args.random)]
    for seed in seeds:
        caller = {name: randomizer.getrandbits(64) for name in program.metadata["registers"]
                  if name not in ("rcx", "rsp")} if args.randomize_registers else None
        actual, expected = program.run(seed, caller), oracle(case, seed, (caller or {}).get("rdx", 0))
        require(actual == expected, f"seed {seed}: expected {expected:#x}, got {actual:#x}")
    print(f"{case}: {len(seeds)}/{len(seeds)} recovered-block executions match source oracle")


if __name__ == "__main__":
    main()
