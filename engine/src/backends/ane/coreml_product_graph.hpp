#pragma once

#include <memory>

#include "backends/ane/product_graph.hpp"

namespace sydrix::backends::ane {

// ProductGraph over Core ML; a graph is an .mlmodelc directory with one output.
bool coreml_available();
Result<std::unique_ptr<ProductGraph>> load_coreml_product(const ProductGraphSpec& spec);

}  // namespace sydrix::backends::ane
