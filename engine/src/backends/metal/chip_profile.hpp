#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "common/sdx_shared.h"
#include "core/status.hpp"
#include "format/dtype.hpp"

namespace sydrix::backends::metal {

// Launch shape of the single-token matmul (k_gemv_<dtype>): each simdgroup computes rows_per_sg
// output rows, so x is loaded once per rows_per_sg rows; simdgroups of a threadgroup own disjoint
// rows.
struct GemvShape {
  uint32_t rows_per_sg = 4;
  uint32_t sgs_per_tg = 2;
  // In matrices of up to SDX_GEMV_NARROW columns; 0: as many. A kernel whose lanes take 32 weights
  // each has less than one round of work per row there, which only more rows make up for.
  uint32_t narrow_rows_per_sg = 0;

  // The rows that a simdgroup computes of a matrix with `cols` columns.
  [[nodiscard]] uint32_t rows_for(uint32_t cols) const {
    return cols <= SDX_GEMV_NARROW && narrow_rows_per_sg != 0 ? narrow_rows_per_sg : rows_per_sg;
  }
};

// Per-chip launch parameters that are free to tune (development-conventions.md §5.2). Kernel
// geometry the shaders are written for (threads per norm row, GEMM tiles, ...) is a contract, not
// a tunable, and lives in engine/shaders/common/sdx_shared.h.
//
// The defaults are the values measured on the M2 Pro with a 16-core GPU, the first tuned chip
// (docs/kb/decisions/bench-p2-gpu-m2pro.md). Any valid profile gives the same results on every
// chip; only the speed differs.
struct ChipProfile {
  // Threadgroup width of the elementwise kernels (embed, add, bias, swiglu).
  uint32_t elementwise_threads = 256;
  // k_attention_decode: used up to this many query tokens. One simdgroup per this many keys scans
  // a query head, between the two bounds (wide heads lower the upper one, SDX_ATTN_MERGE_FLOATS).
  uint32_t attention_decode_max_rows = 8;
  uint32_t attention_decode_keys_per_sg = 16;
  uint32_t attention_decode_min_sgs = 8;
  uint32_t attention_decode_max_sgs = 32;
  // A single token takes k_attention_token_matrix instead of k_attention_token from this many keys
  // on, with about this many simdgroups on the whole GPU. Its second dispatch costs 20 us, so a
  // layer that only attends a short window is better off without it.
  uint32_t attention_matrix_min_keys = 2048;
  uint32_t attention_matrix_sgs = 128;
  // k_attention_prefill (simdgroup_matrix) from this many query tokens on; k_attention below it and
  // for head widths it does not support. Under 48 tokens k_attention is 2-3% faster on an empty
  // context, but its cost per key is several times higher, so short turns on a long one lose.
  uint32_t attention_prefill_min_rows = 9;
  // Indexed by format::index_of(dtype): f32 (no matrix kernels), f16 (not tuned), q8_0, q4_k, q6_k,
  // q5_0, q5_k.
  std::array<GemvShape, format::kDtypeCount> gemv = {
      {{4, 2}, {4, 2}, {4, 2}, {2, 2}, {2, 2}, {2, 2, 8}, {2, 2}}};
  // From this many token rows on, matmul uses the simdgroup_matrix GEMM (k_gemm_<dtype>), whose
  // cost hardly depends on the row count up to 32; below, one GEMV per row is faster. Indexed like
  // `gemv`.
  std::array<uint32_t, format::kDtypeCount> gemm_min_rows = {3, 3, 4, 7, 7, 4, 7};
  // From this many tokens on, a mixture's experts run as matrix products over their sorted tokens
  // (k_moe_gemm_*); below, one GEMV per token and expert. Measured on real text: even at 8 of 64
  // experts and at 9 of 129, which differ fourfold in size.
  uint32_t moe_sort_min_rows = 16;
};

// Ranges the kernels are written for.
Status validate(const ChipProfile& profile);

struct TunedChip {
  std::string_view id;  // current_chip_id()
  ChipProfile profile;
};
std::span<const TunedChip> tuned_chips();

struct ChipProfileMatch {
  ChipProfile profile;
  std::string_view tuned_on;  // the table row it came from
  bool exact = false;         // tuned on this very chip
};
// The chip's own row, else one of the same chip with another GPU core count, else the first.
ChipProfileMatch find_chip_profile(std::string_view chip_id);

}  // namespace sydrix::backends::metal
