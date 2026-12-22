#pragma once

#include <cstdint>
#include <vector>

#include "format/dtype.hpp"

namespace sydrix::format {

// Location of one weight tensor inside the mapped .sdx file.
struct WeightRef {
  uint64_t offset = 0;  // absolute file offset (data_offset + tensor offset)
  uint64_t bytes = 0;
  format::SdxDtype dtype = format::SdxDtype::kF32;
  bool present = false;
};

// Geometry of a stored matrix part: what a matmul kernel can be compiled for. `out_width` is the
// row count of the whole matrix, i.e. the stride of the output rows.
struct MatrixShape {
  format::SdxDtype dtype = format::SdxDtype::kF32;
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint32_t out_width = 0;
  bool operator==(const MatrixShape&) const = default;
};
inline constexpr uint32_t kNoMatrixShape = 0xFFFFFFFFU;

// Attention heads of a fused QKV row: Q heads, then K heads, then V heads.
struct HeadShape {
  uint32_t n_heads = 0;
  uint32_t n_kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t shape = 0;  // index into ExecutionPlan::head_shapes, set when the Block is bound

  [[nodiscard]] uint32_t q_width() const { return n_heads * head_dim; }
  [[nodiscard]] uint32_t kv_width() const { return n_kv_heads * head_dim; }
  [[nodiscard]] uint32_t qkv_width() const { return q_width() + 2 * kv_width(); }
};

// Rows [row0, row0 + rows) of a matrix, stored as one tensor.
struct MatrixPart {
  WeightRef w;
  uint32_t row0 = 0;
  uint32_t rows = 0;
  uint32_t shape = kNoMatrixShape;  // index into ExecutionPlan::matrix_shapes
};

// A matrix multiplied by the activations: one tensor, or row parts of different dtypes when the
// converter could not fuse sources of different quant types into one (arch-descriptor.md §5,
// `<name>.part<k>`). Each part is its own matmul dispatch writing its rows of the output.
struct MatrixRef {
  std::vector<MatrixPart> parts;
};

}  // namespace sydrix::format
