#include "backends/ane/coreml_product_graph.hpp"
#include "backends/ane/framework.hpp"

namespace sydrix::backends::ane {

namespace {

constexpr Framework kFrameworks[] = {{"coreml", &coreml_available, &load_coreml_product}};

}  // namespace

std::span<const Framework> frameworks() { return kFrameworks; }

}  // namespace sydrix::backends::ane
