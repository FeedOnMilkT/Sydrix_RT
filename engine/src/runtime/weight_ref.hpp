#pragma once

#include <cstdint>
#include <vector>

#include "format/dtype.hpp"

namespace sydrix::runtime {

// Location of one weight tensor inside the mapped .sdx file.
struct WeightRef {
  uint64_t offset = 0;  // absolute file offset (data_offset + tensor offset)
  uint64_t bytes = 0;
  format::SdxDtype dtype = format::SdxDtype::kF32;
  bool present = false;
};

// Rows [row0, row0 + rows) of a matrix, stored as one tensor.
struct MatrixPart {
  WeightRef w;
  uint32_t row0 = 0;
  uint32_t rows = 0;
};

// A matrix multiplied by the activations: one tensor, or row parts of different dtypes when the
// converter could not fuse sources of different quant types into one (arch-descriptor.md §5,
// `<name>.part<k>`). Each part is its own matmul dispatch writing its rows of the output.
struct MatrixRef {
  std::vector<MatrixPart> parts;
};

}  // namespace sydrix::runtime
