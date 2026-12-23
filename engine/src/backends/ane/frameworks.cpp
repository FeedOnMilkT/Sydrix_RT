#include "backends/ane/coreai_graph_set.hpp"
#include "backends/ane/coreml_graph_set.hpp"
#include "backends/ane/graph_set.hpp"
#include "backends/ane/product_graph.hpp"

namespace sydrix::backends::ane {

namespace {

// In the order of preference: Core ML's calls are shorter and its first load takes seconds, not
// minutes (ADR-010).
constexpr Framework kFrameworks[] = {
    {"coreml", &coreml_available, &load_coreml, &load_coreml_product},
    {"coreai", &coreai_available, &load_coreai},
};

}  // namespace

std::span<const Framework> frameworks() { return kFrameworks; }

}  // namespace sydrix::backends::ane
