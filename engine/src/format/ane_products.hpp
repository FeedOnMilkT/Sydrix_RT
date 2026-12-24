#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "core/status.hpp"

namespace sydrix::format {

// 4: kProduct has `groups`; 5: and `of`. Older manifests are read as they are.
inline constexpr uint32_t kAneProductsVersion = 5;
inline constexpr uint32_t kOldestAneProductsVersion = 3;

// A Neural Engine graph without weights (ADR-015).
struct AneProduct {
  // kProduct: y [rows, tokens] = w [rows, cols] x. A matrix with more rows than one tensor of the
  // Neural Engine has is cut into `groups` blocks of ceil(rows / groups) rows, each multiplying its
  // own copy of x; the last block is padded with rows that stay zero. The matrix can have more
  // rows, `of` in all: the GPU then multiplies with the others at the same time.
  // kExperts: SwiGLU FFNs [hidden, inter] of `experts` experts, each on `tokens` tokens of its
  // own; `calls` of them per chunk and layer.
  enum class Kind : uint8_t { kProduct, kExperts };
  Kind kind = Kind::kProduct;
  uint32_t rows = 0, cols = 0;
  uint32_t of = 0;
  uint32_t groups = 1;
  uint32_t experts = 0, hidden = 0, inter = 0, calls = 0;
  uint32_t shrink = 1;  // the experts' results are divided by this, to stay in the range of f16
  uint32_t tokens = 0;
  uint64_t bytes = 0;  // that the system locks for the graph, on top of its surfaces
  std::string file;    // compiled, relative to the manifest
};

// How long a pass over so many tokens takes at the start of a context, as the calibration has
// measured it. Behind other tokens it takes `context_ms` longer per 1000 of its own and 1000 of
// those: only the attention grows, and the GPU has all of that.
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
  double context_ms = 0.0;
  std::vector<AneProduct> graphs;
};

// products.json: the graphs that take matrix products of a prefill off the GPU, and what the
// calibration has measured, from which the engine plans every prefill (ADR-014).
struct AneProducts {
  std::string framework;
  std::vector<PassTime> alone;      // the GPU without them, by increasing tokens
  double context_ms = 0.0;          // of the GPU without them
  double wake_ms = 0.0;             // on top for the first pass after the Neural Engine fell asleep
  uint32_t exact_first_tokens = 0;  // of a context, which the GPU computes alone
  std::vector<AneProductSet> sets;  // by tokens
};

Result<AneProducts> read_ane_products(const std::filesystem::path& path);

}  // namespace sydrix::format
