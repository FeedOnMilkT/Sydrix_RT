#pragma once

#include <array>
#include <cstdint>

#include "format/dtype.hpp"

namespace sydrix::backends::metal {

// Launch shape of the single-token matmul (k_gemv_<dtype>): each simdgroup computes rows_per_sg
// output rows, so x is loaded once per rows_per_sg rows; simdgroups of a threadgroup own disjoint
// rows.
struct GemvShape {
  uint32_t rows_per_sg = 4;
  uint32_t sgs_per_tg = 2;
};

// Per-chip launch parameters that are free to tune (development-conventions.md §5.2). Kernel
// geometry the shaders are written for (threads per norm row, GEMM tiles, ...) is a contract, not
// a tunable, and lives in engine/shaders/common/sdx_shared.h.
//
// The defaults are the values measured on the only tuned chip, the M2 Pro with a 16-core GPU
// (docs/kb/decisions/bench-p2-gpu-m2pro.md); deriving the table from roofline.json on other chips
// is development-plan.md §10.1.
struct ChipProfile {
  // Threadgroup width of the elementwise kernels (embed, add, bias, swiglu).
  uint32_t elementwise_threads = 256;
  // k_attention_decode: used up to this many query tokens. One simdgroup per this many keys scans
  // a query head, between the two bounds (wide heads lower the upper one, SDX_ATTN_MERGE_FLOATS).
  uint32_t attention_decode_max_rows = 8;
  uint32_t attention_decode_keys_per_sg = 16;
  uint32_t attention_decode_min_sgs = 8;
  uint32_t attention_decode_max_sgs = 32;
  // k_attention_prefill (simdgroup_matrix) from this many query tokens on; k_attention below it and
  // for head widths it does not support. Under 48 tokens k_attention is 2-3% faster on an empty
  // context, but its cost per key is several times higher, so short turns on a long one lose.
  uint32_t attention_prefill_min_rows = 9;
  // Indexed by format::index_of(dtype): f32 (no matrix kernels), f16 (not tuned), q8_0, q4_k, q6_k.
  std::array<GemvShape, format::kDtypeCount> gemv = {{{4, 2}, {4, 2}, {4, 2}, {2, 2}, {2, 2}}};
  // From this many token rows on, matmul uses the simdgroup_matrix GEMM (k_gemm_<dtype>), whose
  // cost hardly depends on the row count up to 32; below, one GEMV per row is faster. Indexed like
  // `gemv`.
  std::array<uint32_t, format::kDtypeCount> gemm_min_rows = {3, 3, 4, 7, 7};
};

}  // namespace sydrix::backends::metal
