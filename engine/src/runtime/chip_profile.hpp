#pragma once

#include <array>
#include <cstdint>

#include "format/dtype.hpp"

namespace sydrix::runtime {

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
  // Threadgroup width of the elementwise kernels (embed, add, bias, swiglu, rope, kv_store).
  uint32_t elementwise_threads = 256;
  // Indexed by format::index_of(dtype): f32 (no matrix kernels), f16 (not tuned), q8_0, q4_k, q6_k.
  std::array<GemvShape, format::kDtypeCount> gemv = {{{4, 2}, {4, 2}, {4, 2}, {2, 2}, {2, 2}}};
  // From this many token rows on, matmul uses the simdgroup_matrix GEMM (k_gemm_<dtype>) instead
  // of k_matmul_<dtype>; one row always uses the GEMV. Same indexing as `gemv`. Placeholder until
  // measured (ADR-008 ②).
  std::array<uint32_t, format::kDtypeCount> gemm_min_rows = {16, 16, 16, 16, 16};
};

}  // namespace sydrix::runtime
