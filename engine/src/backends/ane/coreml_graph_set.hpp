#pragma once

#include <memory>

#include "backends/ane/graph_set.hpp"
#include "backends/ane/product_graph.hpp"

namespace sydrix::backends::ane {

// GraphSet over Core ML; the graphs are .mlmodelc directories with one input and one output.
bool coreml_available();
Result<std::unique_ptr<GraphSet>> load_coreml(const GraphSetSpec& spec);
Result<std::unique_ptr<ProductGraph>> load_coreml_product(const ProductGraphSpec& spec);

}  // namespace sydrix::backends::ane
