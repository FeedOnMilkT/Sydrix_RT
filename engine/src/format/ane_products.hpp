#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "core/status.hpp"

namespace sydrix::format {

inline constexpr uint32_t kAneProductsVersion = 2;

// A Neural Engine graph without weights (ADR-015).
struct AneProduct {
  // kProduct: y [rows, tokens] = w [rows, cols] x. kExperts: SwiGLU FFNs [hidden, inter] of
  // `experts` experts, each on `tokens` tokens of its own; `calls` of them per chunk and layer.
  enum class Kind : uint8_t { kProduct, kExperts };
  Kind kind = Kind::kProduct;
  uint32_t rows = 0, cols = 0;
  uint32_t experts = 0, hidden = 0, inter = 0, calls = 0;
  uint32_t shrink = 1;  // the experts' results are divided by this, to stay in the range of f16
  uint32_t tokens = 0;
  uint64_t bytes = 0;  // that the system locks for the graph, on top of its surfaces
  std::string file;    // compiled, relative to the manifest
};

// How long a pass over so many tokens takes, as the calibration has measured it.
struct PassTime {
  uint32_t tokens = 0;
  double ms = 0.0;
};

// One way to share a pass with the Neural Engine: two chunks of up to `tokens` tokens side by side.
// Several sets may be for chunks of the same size and differ in what they hand over.
struct AneProductSet {
  uint32_t tokens = 0;
  // Eighths of the experts' first product that the GPU computes before it goes on with the other
  // chunk.
  uint32_t experts_head = 0;
  std::vector<PassTime> times;  // by increasing tokens; it is not used for shorter passes
  std::vector<AneProduct> graphs;
};

// products.json: the graphs that take matrix products of a prefill off the GPU, and what the
// calibration has measured, from which the engine plans every prefill (ADR-014).
struct AneProducts {
  std::string framework;
  std::vector<PassTime> alone;      // the GPU without them, by increasing tokens
  double wake_ms = 0.0;             // on top for the first pass after the Neural Engine fell asleep
  std::vector<AneProductSet> sets;  // by tokens
};

Result<AneProducts> read_ane_products(const std::filesystem::path& path);

}  // namespace sydrix::format
