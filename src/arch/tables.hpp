#pragma once

// Private to src/arch: the builders of the per-architecture register tables.
// RegisterFile::get() calls each once and caches the result.

#include "taroo/arch/register_file.hpp"

namespace taroo::arch {

RegisterFile make_x86_64_register_file();  // x86_64.cpp
RegisterFile make_aarch64_register_file(); // aarch64.cpp

} // namespace taroo::arch
