#include "backends/ane/coreml_graph_set.hpp"
#include "backends/ane/graph_set.hpp"

namespace sydrix::backends::ane {

namespace {

// Core AI needs the macOS 27 SDK (ADR-010). Its row keeps its place in the order of preference and
// its name on disk; the implementation replaces these two functions.
bool coreai_available() { return false; }
Result<std::unique_ptr<GraphSet>> load_coreai(const GraphSetSpec& /*spec*/) {
  return Status(Code::kUnsupported, "Core AI is not implemented yet (needs the macOS 27 SDK)");
}

constexpr Framework kFrameworks[] = {
    {"coreai", &coreai_available, &load_coreai},
    {"coreml", &coreml_available, &load_coreml},
};

}  // namespace

std::span<const Framework> frameworks() { return kFrameworks; }

}  // namespace sydrix::backends::ane
