// Mamba-2 (engine/shaders/linear_attn/k_mamba2.metal): what the host and the kernels share.
#ifndef SYDRIX_SDX_PARAMS_MAMBA2_H
#define SYDRIX_SDX_PARAMS_MAMBA2_H

#include "sdx_shared.h"

// Mamba-2 (k_mamba2.metal, arch-descriptor.md §4.6). A projected row is z, x, B, C, dt: twice
// n_heads * head_dim values, twice n_groups * SDX_MAMBA_STATE, and n_heads.
#define SDX_MAMBA_STATE 128      // values of the state per value of x
#define SDX_MAMBA_BLOCK 8        // tokens that go through the state together
#define SDX_MAMBA_STEP_DIMS 8    // values of x per simdgroup of k_mamba2_step
#define SDX_MAMBA_RECUR_DIMS 16  // and of k_mamba2_recur
#define SDX_MAMBA_MAX_TAPS 8
#define SDX_MAMBA_MAX_HEAD_DIM 128  // k_mamba2_step has 4 threads for each: 512 of the 768 allowed
struct SdxMambaParams {
  uint32_t rows;
  uint32_t n_heads;
  uint32_t head_dim;
  uint32_t n_groups;  // head h reads B and C number h / (n_heads / n_groups)
  uint32_t taps;      // of the convolution
  uint32_t fresh;     // 1: no token came before, whatever the carry holds
  uint32_t biased;    // 1: the convolution has a bias
  float eps;          // of the output norm
  float offset;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(SdxMambaParams) == 36, "SdxMambaParams layout changed");
#endif

#endif  // SYDRIX_SDX_PARAMS_MAMBA2_H
