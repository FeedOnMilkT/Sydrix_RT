// Gated multi-head latent attention (engine/shaders/attention/k_latent*.metal): what the host and
// the kernels share.
#ifndef SYDRIX_SDX_PARAMS_LATENT_H
#define SYDRIX_SDX_PARAMS_LATENT_H

#include "sdx_shared.h"

// Gated multi-head latent attention (k_latent.metal, arch-descriptor.md §4.3). A `row` of the
// attention is one head of one token: row = token * n_heads + head. All heads read the same keys,
// so the rows are those of one matrix product, taken in tiles of tile_rows (16 or 32) of them.
#define SDX_LATENT_SGS 4                                 // simdgroups per threadgroup,
#define SDX_LATENT_KEYS(tile_rows) (4096 / (tile_rows))  // and keys that they take at a time,
#define SDX_LATENT_FEW_KEYS 32                           // also when the keys are cut into slices:
#define SDX_LATENT_MAX_GROUPS 128                        // so many threadgroups
// k_latent_unfolded.metal: positions whose keys and values are in memory at a time, tokens per
// threadgroup, and the only width of a head's values.
#define SDX_LATENT_SLAB 1024
#define SDX_LATENT_UNFOLDED_ROWS 32
#define SDX_LATENT_UNFOLDED_V 128
struct SdxLatentParams {
  uint32_t rows;  // tokens
  uint32_t pos0;
  uint32_t n_heads;
  uint32_t q_rank;
  uint32_t kv_rank;
  uint32_t nope_dim;
  uint32_t rotary_dim;
  uint32_t neox;
  float eps;
  float offset;
  float scale;  // of the scores
  uint32_t tile_rows;
  // The keys are cut into slices of slice_keys. With `partial` the attention over each is left
  // unfinished, for k_latent_merge.
  uint32_t slices;
  uint32_t slice_keys;
  uint32_t partial;
  uint32_t slab_begin;  // the positions of the slab (k_latent_unfolded.metal)
  uint32_t slab_end;
};

// Element (row, column) of head h goes to h * head_step + row * row_step + column * col_step.
struct SdxLatentWeightsParams {
  uint32_t rows;  // of a head's matrix
  uint32_t cols;
  uint32_t w_stride;  // weights per stored row
  uint32_t head_step;
  uint32_t row_step;
  uint32_t col_step;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(SdxLatentParams) == 68, "SdxLatentParams layout changed");
static_assert(sizeof(SdxLatentWeightsParams) == 24, "SdxLatentWeightsParams layout changed");
#endif

#endif  // SYDRIX_SDX_PARAMS_LATENT_H
