#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "core/status.hpp"

namespace sydrix::backends::ane {

// Page-aligned memory that the CPU, the GPU (wrapped without a copy) and the Neural Engine all
// reach.
struct Surface {
  void* data = nullptr;
  uint64_t bytes = 0;   // whole pages
  uint32_t stride = 0;  // elements of a row, >= Port::cols
};

enum class Element : uint8_t { kF16, kInt8 };

// An input or the output of a graph: `matrices` of [rows, cols] one below the other in a surface
// of matrices * rows rows.
struct Port {
  std::string name;
  Element element = Element::kF16;
  uint32_t matrices = 1;
  uint32_t rows = 0;
  uint32_t cols = 0;
  bool shared = false;   // an input that all instances have in common
  bool weights = false;  // an input that is the same in ProductGraphSpec::like
};

struct ProductGraphSpec {
  std::filesystem::path path;
  std::vector<Port> inputs;
  Port output;
  uint32_t instances = 1;  // sets of surfaces
  // Another graph of the same framework with at least as many instances, which lends its surfaces
  // for the weights. It must live as long as they are used.
  const class ProductGraph* like = nullptr;
};

// A graph whose weights are inputs like the activations (ADR-015). Several calls can be prepared
// at the same time, each on an instance of its own. run() is for one thread at a time.
class ProductGraph {
 public:
  virtual ~ProductGraph() = default;
  // Surface::stride in elements of the port.
  [[nodiscard]] virtual Surface input(uint32_t instance, uint32_t port) const = 0;
  [[nodiscard]] virtual Surface output(uint32_t instance) const = 0;
  virtual Status run(uint32_t instance) = 0;
};

}  // namespace sydrix::backends::ane
