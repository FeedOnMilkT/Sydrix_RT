#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sydrix::blocks {

// A tensor a Block needs from the .sdx file: canonical name (arch-descriptor.md §5) and logical
// shape [out, in].
struct TensorRequirement {
  std::string name;
  std::vector<uint64_t> shape;
};

}  // namespace sydrix::blocks
