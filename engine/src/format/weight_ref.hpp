#pragma once

#include <algorithm>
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

// What multiplies a matrix: every token, or (k_moe.metal) the tokens routed to one of the experts
// stacked in it.
enum class MatrixUse : uint8_t { kDense, kExpertGateUp, kExpertDown };

// Geometry of a matrix part: what a matmul kernel can be compiled for. `out_width` is the row
// count of the whole matrix, i.e. the stride of the output rows; `stored_cols` the length of the
// stored rows, of which the first `cols` are used. For experts `rows` is the row count of one, and
// so it is for `groups` stacked matrices that each multiply their part of every input row, which is
// `in_width` long.
struct MatrixShape {
  format::SdxDtype dtype = format::SdxDtype::kF32;
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint32_t out_width = 0;
  uint32_t stored_cols = 0;
  uint32_t in_width = 0;
  MatrixUse use = MatrixUse::kDense;
  uint32_t groups = 1;
  bool operator==(const MatrixShape&) const = default;
};
inline constexpr uint32_t kNoMatrixShape = 0xFFFFFFFFU;

// `groups` matrices [rows, cols] stacked in one tensor. Input and output rows are as many parts,
// one after another: of `in_part` values, of which the first `cols` are read, and of `rows` values.
struct GroupedShape {
  uint32_t groups = 1;
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint32_t in_part = 0;
};

// Attention heads of a fused QKV row: Q heads, then K heads, then V heads, all behind `lead` values
// that are something else.
struct HeadShape {
  uint32_t n_heads = 0;
  uint32_t n_kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t shape = 0;  // index into ExecutionPlan::head_shapes, set when the Block is bound
  uint32_t lead = 0;

  [[nodiscard]] uint32_t q_width() const { return n_heads * head_dim; }
  [[nodiscard]] uint32_t kv_width() const { return n_kv_heads * head_dim; }
  [[nodiscard]] uint32_t row_width() const { return lead + q_width() + 2 * kv_width(); }
};

// Rows [row0, row0 + rows) of a matrix, read from one stored tensor: all of it, or a window of it
// (slice()).
struct MatrixPart {
  WeightRef w;
  uint32_t row0 = 0;
  uint32_t rows = 0;
  uint32_t shape = kNoMatrixShape;  // index into ExecutionPlan::matrix_shapes
  uint32_t first_row = 0;           // the tensor row that `row0` is read from
  uint32_t stored_rows = 0;         // the tensor's own shape; 0 = this part is the whole tensor
  uint32_t stored_cols = 0;
};

// A matrix multiplied by the activations: one tensor, or row parts of different dtypes when the
// converter could not fuse sources of different quant types into one (arch-descriptor.md §5,
// `<name>.part<k>`). Each part is its own matmul dispatch writing its rows of the output.
struct MatrixRef {
  std::vector<MatrixPart> parts;
};

// Appends rows [first, first + rows) of the unsliced matrix `m` (`stored_cols` columns) to `out`,
// as its rows row0 ... No weights are copied. The slices still need their shapes filed.
inline void append_rows(const MatrixRef& m, uint32_t stored_cols, uint32_t first, uint32_t rows,
                        uint32_t row0, MatrixRef& out) {
  for (const auto& p : m.parts) {
    const uint32_t begin = std::max(first, p.row0);
    const uint32_t end = std::min(first + rows, p.row0 + p.rows);
    if (begin < end) {
      out.parts.push_back({.w = p.w,
                           .row0 = row0 + begin - first,
                           .rows = end - begin,
                           .first_row = begin - p.row0,
                           .stored_rows = p.rows,
                           .stored_cols = stored_cols});
    }
  }
}

}  // namespace sydrix::format
