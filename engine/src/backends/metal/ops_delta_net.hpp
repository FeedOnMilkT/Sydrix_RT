#pragma once

#include <algorithm>
#include <cstdint>

#include "backends/metal/ops.hpp"
#include "common/sdx_params_delta_net.h"

// Linear attention with the delta rule (k_delta_net.metal), in two kinds.
namespace sydrix::backends::metal {

extern const OpFamily kKdaOps;
extern const OpFamily kGatedDeltaNetOps;

// Linear attention with the delta rule (k_delta_net.metal), see SdxDeltaParams. The weights are
// f32.
struct DeltaNetSpec {
  bool gated = false;  // "gated_delta_net", else "kda"
  uint32_t n_heads = 0;
  uint32_t n_qk_heads = 0;
  uint32_t taps = 0;         // of the convolutions
  float decay_floor = 0.0F;  // "kda" only
  NormSpec norm;             // of the output
  uint32_t proj_width = 0;   // values of a projected row

  // delta_net() works through the blocks of tokens in groups of at most this many bytes of them:
  // the matrices of a block are 17 KB per head, 2 KB per token and head, so 4096 tokens of a model
  // with 32 heads would take 275 MB. 16 MB is 30 blocks (240 tokens) of such a model: enough
  // threadgroups for the blocks kernel (32 x 30), the recurrence has a fixed number of them, and
  // each group costs it one read and write of S (4 MB, a quarter of what it reads of blocks).
  // Not measured; the number only has to be far from both ends.
  static constexpr uint64_t kGroupBytes = 16ULL << 20;
  [[nodiscard]] uint64_t block_bytes() const { return n_heads * sizeof(SdxDeltaBlock); }
  [[nodiscard]] uint32_t blocks_per_group() const {
    return static_cast<uint32_t>(std::max<uint64_t>(1, kGroupBytes / block_bytes()));
  }
};
struct DeltaNetWeightRefs {
  format::WeightRef conv;         // [(2 qk_heads + heads) * dim, taps]
  format::WeightRef decay_bias;   // [heads * dim], gated: [heads]
  format::WeightRef decay_scale;  // [heads]
  format::WeightRef o_norm;       // [dim]
};

// Linear attention from `proj` rows (arch-descriptor.md §4.2, §4.5) to y[rows, heads * dim], a
// matmul input. The carry is the state before and after these tokens, and may be the same twice.
// fresh: no token came before. scratch: DeltaNetSpec::block_bytes() per started block of
// SDX_DELTA_BLOCK tokens; y has room for whole blocks, too.
void delta_net(MetalOps& ops, BufView proj, const DeltaNetWeightRefs& w, BufView carry_in,
               BufView carry_out, BufView scratch, BufView y, const DeltaNetSpec& spec,
               uint32_t rows, bool fresh);

}  // namespace sydrix::backends::metal
