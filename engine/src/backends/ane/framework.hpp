#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

#include "core/status.hpp"

namespace sydrix::backends::ane {

// The system lets the Neural Engine sleep 10 s after its last work (macOS 27.3.1, measured).
inline constexpr double kAsleepAfterSeconds = 9.0;

class ProductGraph;
struct ProductGraphSpec;

// One framework that drives the Neural Engine: a row of the table in frameworks.cpp and an
// implementation of ProductGraph (product_graph.hpp). Nothing above this interface knows which
// framework is behind it (ADR-010).
struct Framework {
  std::string_view name;  // names its artifacts on disk
  bool (*available)();    // on this build and this macOS
  // Fails with kUnsupported when the graph would not run on the Neural Engine.
  Result<std::unique_ptr<ProductGraph>> (*load_product)(const ProductGraphSpec& spec);
};

// Every framework, the preferred one first.
std::span<const Framework> frameworks();

}  // namespace sydrix::backends::ane
