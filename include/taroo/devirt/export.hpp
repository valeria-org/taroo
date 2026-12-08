#pragma once

// Lightweight, schema-free formatting helpers for devirtualizer graphs:
// Graphviz DOT, human-readable text summaries, and compact flat JSON.

#include "taroo/devirt/explore.hpp"
#include "taroo/devirt/guest_cfg.hpp"
#include <string>

namespace taroo::devirt {

// Render an exploration path tree as Graphviz DOT.
std::string exploration_dot(const ExploreResult &result);

// Render a recovered guest CFG as Graphviz DOT.
std::string guest_cfg_dot(const GuestCfg &cfg);

// Render a concise human-readable text summary of a recovered guest CFG.
std::string guest_cfg_summary(const GuestCfg &cfg);

// Render a compact, schema-free JSON representation of a recovered guest CFG.
std::string guest_cfg_json(const GuestCfg &cfg);

} // namespace taroo::devirt
