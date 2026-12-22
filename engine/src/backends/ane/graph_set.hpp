#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.hpp"

namespace sydrix::backends::ane {

// Page-aligned memory that the CPU, the GPU (wrapped without a copy) and the Neural Engine all
// reach: f16, one row of `stride` elements per channel, token t in column t.
struct Surface {
  void* data = nullptr;
  uint64_t bytes = 0;   // whole pages
  uint32_t stride = 0;  // elements, >= tokens
};

// What to load: compiled graphs that all map [channels, tokens] to [channels, tokens].
struct GraphSetSpec {
  std::vector<std::filesystem::path> graphs;
  uint32_t channels = 0;
  uint32_t tokens = 0;
};

// Loaded graphs sharing one input and one output surface. The whole contract between the engine
// and a framework that drives the Neural Engine (ADR-010): nothing above this interface knows
// which framework is behind it. Used by one thread at a time.
class GraphSet {
 public:
  virtual ~GraphSet() = default;
  [[nodiscard]] virtual Surface input() const = 0;
  [[nodiscard]] virtual Surface output() const = 0;
  // Runs graph `index` from input() to output(); returns when output() is complete.
  virtual Status run(uint32_t index) = 0;
};

// One framework: a row of the table in frameworks.cpp and an implementation of GraphSet.
struct Framework {
  std::string_view name;  // names its artifacts on disk
  bool (*available)();    // on this build and this macOS
  // Fails with kUnsupported when the graphs would not run on the Neural Engine.
  Result<std::unique_ptr<GraphSet>> (*load)(const GraphSetSpec& spec);
};

// Every framework, the preferred one first.
std::span<const Framework> frameworks();

}  // namespace sydrix::backends::ane
