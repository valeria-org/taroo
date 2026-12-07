"""Compare a compiled recovered LLVM export with the corpus source oracle.

Loads only the newly compiled export, never the protected input DLL. Use the
exporter's .ll.json contract even after LLVM optimization. --unary is valid
only for taroo-irclean --unary output, which proves the state input unused.
"""
import argparse
import ctypes
import json
from pathlib import Path
import random

from check_block_semantics import MASK, ROUNDS, oracle, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix")
    parser.add_argument("contract")
    parser.add_argument("library")
    parser.add_argument("--unary", action="store_true")
    parser.add_argument("--random", type=int, default=10000)
    parser.add_argument("--randomize-registers", action="store_true")
    args = parser.parse_args()
    contract = json.loads(Path(args.contract).read_text(encoding="utf-8"))
    metadata = json.loads(Path(args.prefix + ".blocks.meta.json").read_text(encoding="utf-8"))
    case = contract["function"]
    require(case == metadata["function"], "contract and metadata name different functions")
    library = ctypes.CDLL(str(Path(args.library).resolve()))
    function = getattr(library, case)
    unary = args.unary or contract["entry_mode"] == "zero"
    function.argtypes = [ctypes.c_uint64] + ([] if unary else [ctypes.POINTER(ctypes.c_uint8)])
    function.restype = ctypes.c_uint64
    addresses = {int(at, 16): i for i, at in enumerate(contract["initial_byte_addresses"])}
    initial = (ctypes.c_uint8 * len(addresses))()
    randomizer = random.Random(0x4c4c564d)
    seeds = [0, 1, 7, 99, 300, 1 << 63, MASK, ROUNDS[0]]
    if case == "VmcCfIfLadder": seeds += list(range(1200))
    seeds += [randomizer.getrandbits(64) for _ in range(args.random)]
    if args.randomize_registers and unary:
        raise ValueError("unary export has no incoming register inputs to randomize")
    for seed in seeds:
        second = 0
        if args.randomize_registers:
            for name, at in metadata["registers"].items():
                if name in ("rcx", "rsp"): continue
                value = randomizer.getrandbits(64)
                if name == "rdx": second = value
                for i in range(8):
                    slot = addresses.get(int(at, 16) + i)
                    if slot is not None: initial[slot] = (value >> (8 * i)) & 255
        actual = function(seed) if unary else function(seed, initial)
        expected = oracle(case, seed, second)
        require(actual == expected, f"{case}({seed:#x}): expected {expected:#x}, got {actual:#x}")
    print(f"{case}: {len(seeds)}/{len(seeds)} native LLVM executions match source oracle"
          + ("; randomized caller GPRs" if args.randomize_registers else ""))


if __name__ == "__main__":
    main()
