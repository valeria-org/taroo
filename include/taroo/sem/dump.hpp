#pragma once

// Human-readable listing of a lifted archsem fragment, used by `taroo lift`
// and tests to show exactly what archsem produced before translation to LLVM.

#include "taroo/sem/lifter.hpp"

#include <string>

namespace taroo::sem {

// A structured, one-node-per-line listing of a lifted fragment. Its shape:
//
//   0x1000  add rax, rbx   [<semantic row>, len=3]
//       v0:i64 = <node kind>[.<op>] i64 rax{cid=0,off=0,bits=64}
//       v2:i64 = <node kind>.<op> i64 v0, v1
//       <node kind> i64 rax{cid=0,off=0,bits=64} v2
//     control: <control kind> -> 0x1003
//
// Registers print as name{cid,off,bits[,flag|,sys|,pc]}; memory nodes append
// "[mem data=N addr=N]"; intrinsic nodes are followed by their metadata and
// register effects on extra indented lines.
std::string dump(const FragmentRef &fragment);

// Human-readable summary of archsem register bit facts (demanded input bits,
// known-zero/known-one output bits, and unsigned output ranges).
std::string dump_bit_effects(const BitEffects &effects);

} // namespace taroo::sem
