// Mixtures of experts (engine/shaders/moe): what the host and the kernels share.
#ifndef SYDRIX_SDX_PARAMS_MOE_H
#define SYDRIX_SDX_PARAMS_MOE_H

#include "sdx_shared.h"

#define SDX_MOE_MAX_EXPERTS 256  // k_moe_topk, k_moe_sort: experts of one layer
#define SDX_MOE_MAX_TOP_K 16     // and experts per token
#define SDX_MOE_MAX_GROUPS 32    // k_moe_topk: groups that the experts are chosen from
#define SDX_MOE_ROUTE_EXPERTS 4  // k_moe_logits: rows of the router per threadgroup
#define SDX_MOE_ROUTE_SGS 4      // and simdgroups that share them, at most
#define SDX_MOE_TILE_EXPERTS 32  // k_moe_logits_tiles
#define SDX_MOE_TILE_TOKENS 16

// Mixture-of-experts FFN over `rows` tokens, each of which goes to top_k of n_experts
// (k_moe.metal). An entry is one (token, slot) pair: entry = token * top_k + slot, slots in the
// order in which the experts were chosen. The last n_shared experts are not chosen: every token has
// them in its last slots, with probability 1. Only the router tells them from the others.
struct SdxMoeParams {
  uint32_t rows;
  uint32_t n_experts;
  uint32_t top_k;
  uint32_t hidden;
  uint32_t inter;      // units of one expert
  uint32_t norm_topk;  // 1: the probabilities of the chosen experts are scaled to sum up to 1
  // A bit per expert, SDX_MOE_IS_ABSENT(): its products are left out, for another compute unit
  // that has them. Only the kernels for many tokens know this.
  uint32_t absent[SDX_MOE_MAX_EXPERTS / 32];
  // The `picks` experts with the most entries leave their first `pick_tokens` entries to another
  // compute unit, which the host cannot tell in advance. At most n_experts.
  uint32_t picks;
  uint32_t pick_tokens;
  // So many eighths of the product with gate | up on the sorted path are dispatched on their own, a
  // part of the output columns, so that other work can go before the rest.
  uint32_t head;
  // Router only. Softmax of the logits, or with `sigmoid` that of each one; with `biased` the
  // experts are chosen by score + bias, and with groups_used < groups from the best groups only.
  uint32_t n_shared;
  uint32_t sigmoid;
  uint32_t biased;
  uint32_t groups;
  uint32_t groups_used;
  float scale;  // of the probabilities, after norm_topk
};
// Threadgroups along the `n` output columns, and those of the head.
static inline uint32_t sdx_moe_groups(uint32_t n, uint32_t shape) {
  return (n + SDX_GEMM_ROWS(shape) - 1) / SDX_GEMM_ROWS(shape);
}
static inline uint32_t sdx_moe_head(uint32_t n, uint32_t shape, uint32_t head) {
  return sdx_moe_groups(n, shape) * head / 8;
}
// The indirect grids {tiles, threadgroups, 1} of k_moe_gemm_*, one per tile shape for each of
// these.
#define SDX_MOE_GRID_HEAD 0  // gate | up
#define SDX_MOE_GRID_REST 1  // gate | up
#define SDX_MOE_GRID_DOWN 2
#define SDX_MOE_GRID_SETS 3
#define SDX_MOE_IS_ABSENT(absent, e) (((absent)[(e) / 32] >> ((e) % 32) & 1U) != 0)

// One call of the unit that takes the picked experts: `experts` of them, from `first_pick` on.
struct SdxMoePickParams {
  uint32_t rows;
  uint32_t top_k;
  uint32_t hidden;
  uint32_t experts;
  uint32_t first_pick;
  uint32_t pick_tokens;
  uint32_t stride;  // elements per channel row
  float shrink;     // the results in the surface are smaller by this factor
};

struct SdxMoeChannelRowsParams {
  uint32_t top_k;
  uint32_t stride;  // elements per row
};

// Up to SDX_GEMM_TOKENS(shape) entries of one expert, consecutive in the order of k_moe_sort. The
// tiles of each shape are a list of their own.
struct SdxMoeTile {
  uint32_t expert;
  uint32_t first;
  uint32_t count;
};
// The tile shape for the next of the `rest` entries of an expert, by the cost of the shapes on real
// text (M2 Pro, relative to 64 x 32: 1.95 to 2.1 for 64 x 64, 1.5 to 1.7 for 128 x 16).
static inline uint32_t sdx_moe_tile_shape(uint32_t rest) {
  return rest > 48 ? 0 : rest > 16 ? 1 : 2;
}
// Where the list of a shape starts; of SDX_GEMM_SHAPES: the length of all.
static inline uint32_t sdx_moe_tiles_at(uint32_t entries, uint32_t n_experts, uint32_t shape) {
  return shape == 0 ? 0 : entries / 64 + shape * n_experts;
}

#ifndef __METAL_VERSION__
static_assert(sizeof(SdxMoeParams) == 92, "SdxMoeParams layout changed");
static_assert(sizeof(SdxMoePickParams) == 32, "SdxMoePickParams layout changed");
static_assert(sizeof(SdxMoeChannelRowsParams) == 8, "SdxMoeChannelRowsParams layout changed");
static_assert(sizeof(SdxMoeTile) == 12, "SdxMoeTile layout changed");
#endif

#endif  // SYDRIX_SDX_PARAMS_MOE_H
