#pragma once

#include <memory>

#include "backends/ane/graph_set.hpp"

namespace sydrix::backends::ane {

// GraphSet over Core ML; the graphs are .mlmodelc directories with one input and one output.
bool coreml_available();
Result<std::unique_ptr<GraphSet>> load_coreml(const GraphSetSpec& spec);

}  // namespace sydrix::backends::ane
