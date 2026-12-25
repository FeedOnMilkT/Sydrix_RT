#pragma once

#include <cstdint>

#include "backends/metal/ops.hpp"
#include "common/sdx_params_mamba2.h"

// Mamba-2 (k_mamba2.metal).
namespace sydrix::backends::metal {

extern const OpFamily kMamba2Ops;

// Mamba-2 (k_mamba2.metal), see SdxMambaParams. The weights are f32.
struct Mamba2Spec {
  uint32_t n_heads = 0;
  uint32_t head_dim = 0;
  uint32_t n_groups = 0;
  uint32_t taps = 0;  // of the convolutions
  NormSpec norm;      // of the output, over the heads of a group

  [[nodiscard]] uint32_t width() const { return n_heads * head_dim; }
  // Channels with a convolution: x, B and C.
  [[nodiscard]] uint32_t channels() const { return width() + 2 * n_groups * SDX_MAMBA_STATE; }
  // Scratch per started block of SDX_MAMBA_BLOCK tokens, or per token of less than a block.
  [[nodiscard]] uint64_t block_bytes() const {
    return uint64_t{n_groups} * SDX_MAMBA_BLOCK * SDX_MAMBA_BLOCK * sizeof(float);
  }
  [[nodiscard]] uint64_t token_bytes() const { return width() * sizeof(float); }
};
struct Mamba2WeightRefs {
  format::WeightRef conv;         // [channels, taps]
  format::WeightRef conv_bias;    // [channels], may be absent
  format::WeightRef decay_scale;  // [heads]
  format::WeightRef dt_bias;      // [heads]
  format::WeightRef skip;         // [heads]
  format::WeightRef o_norm;       // [width]
};

// Mamba-2 from `proj` rows (§4.6), which it overwrites, to y[rows, width], a matmul input. The
// carry as in delta_net(). proj and y have room for whole blocks of SDX_MAMBA_BLOCK tokens;
// scratch: Mamba2Spec::block_bytes() for each, or token_bytes() per token of less than one.
void mamba2(MetalOps& ops, BufView proj, const Mamba2WeightRefs& w, BufView carry_in,
            BufView carry_out, BufView scratch, BufView y, const Mamba2Spec& spec, uint32_t rows,
            bool fresh);

}  // namespace sydrix::backends::metal
