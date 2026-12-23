#pragma once

#include <memory>

#include "backends/ane/graph_set.hpp"

namespace sydrix::backends::ane {

// GraphSet over Core AI (macOS 27); the graphs are .aimodelc directories built by
// tools/ane/coreai_ffn.py for this Mac's chip, with input "x" and output "y".
bool coreai_available();
Result<std::unique_ptr<GraphSet>> load_coreai(const GraphSetSpec& spec);

}  // namespace sydrix::backends::ane
