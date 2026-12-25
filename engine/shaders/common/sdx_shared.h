// Types shared by C++ host code and Metal shaders. Keep layout-stable: every struct here is
// checked with static_assert on the host side.
#ifndef SYDRIX_SDX_SHARED_H
#define SYDRIX_SDX_SHARED_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cstdint>
#endif

// Launch geometry constants (host dispatch code and kernels must agree).
#define SDX_GEMV_MAX_ROWS 8         // upper bound of ChipProfile::gemv rows_per_sg
#define SDX_GEMV_NARROW 1024        // columns up to which GemvShape::narrow_rows_per_sg applies
#define SDX_NORM_THREADS 256        // upper bound of threads per row in k_rmsnorm
#define SDX_ATTN_MERGE_FLOATS 4096  // threadgroup floats k_attention_decode merges through
// k_attention_token: heads of 128 or 256 dims, of which the first SDX_ATTN_TOKEN_ROTARY at most
// rotate; and its simdgroups per threadgroup, at most.
#define SDX_ATTN_TOKEN_ROTARY 128
#define SDX_ATTN_TOKEN_SGS(head_dim) (3584 / (head_dim))
// Query heads that share one read of their KV head there.
#define SDX_ATTN_TOKEN_SHARE(heads, kv_heads) ((heads) / (kv_heads) % 2 == 0 ? 2 : 1)
// k_attention_token_matrix: query heads of a KV head that a simdgroup serves, and the simdgroups
// among which the keys of a KV head can be split, at most.
#define SDX_ATTN_MATRIX_ROWS 8
#define SDX_ATTN_MATRIX_SCANNERS 64
// k_attention_prefill_128, _256: heads of so many dims; the query tokens per threadgroup, which
// share its memory with the width of the heads, and its threads (4 simdgroups).
#define SDX_ATTN_MMA_ROWS(head_dim) (4096 / (head_dim))
#define SDX_ATTN_MMA_THREADS 128
#define SDX_ATTN_MMA_KEY_BLOCK 32  // keys it reads as one piece of the cache
#define SDX_CHANNEL_ROWS_SIDE 32   // k_*_channel_rows: threadgroup of side x side threads
#define SDX_MAX_HEAD_DIM 256       // k_attention keeps head_dim / 32 values per lane
// k_gemm_*, k_moe_gemm_*: one threadgroup (4 simdgroups) computes one tile of the output, K in
// steps of 32. A weight is dequantized once per tile, so tiles of many tokens are the fastest, but
// tokens missing from a tile are multiplied all the same. Hence three shapes, n x tokens: 0 is 64 x
// 64, 1 is 64 x 32, 2 is 128 x 16 (experts only). The weight tile is half, as in llama.cpp: at most
// half's rounding (3e-4 relative at kernel level); SDX_GEMM_HALF_WEIGHTS 0 gives an f32 tile.
// Threadgroup memory holds the weight tile and the f32 x tile, or the f32 output of an edge tile.
#define SDX_GEMM_SHAPES 3
#define SDX_GEMM_ROWS(shape) ((shape) == 2 ? 128u : 64u)
#define SDX_GEMM_TOKENS(shape) (64u >> (shape))
#define SDX_GEMM_K 32
#define SDX_GEMM_THREADS 128
#define SDX_GEMM_HALF_WEIGHTS 1
#define SDX_GEMM_WEIGHT_TILE_BYTES(shape) \
  (SDX_GEMM_ROWS(shape) * SDX_GEMM_K * (SDX_GEMM_HALF_WEIGHTS ? 2 : 4))
#define SDX_GEMM_INPUT_BYTES(shape) \
  (SDX_GEMM_WEIGHT_TILE_BYTES(shape) + SDX_GEMM_TOKENS(shape) * SDX_GEMM_K * 4)
#define SDX_GEMM_OUTPUT_BYTES(shape) (SDX_GEMM_ROWS(shape) * SDX_GEMM_TOKENS(shape) * 4)
#define SDX_GEMM_SHMEM_BYTES(shape)                                                         \
  (SDX_GEMM_INPUT_BYTES(shape) > SDX_GEMM_OUTPUT_BYTES(shape) ? SDX_GEMM_INPUT_BYTES(shape) \
                                                              : SDX_GEMM_OUTPUT_BYTES(shape))
#define SDX_MOE_MAX_EXPERTS 256  // k_moe_topk, k_moe_sort: experts of one layer
#define SDX_MOE_MAX_TOP_K 16     // and experts per token
#define SDX_MOE_MAX_GROUPS 32    // k_moe_topk: groups that the experts are chosen from
#define SDX_MOE_ROUTE_EXPERTS 4  // k_moe_logits: rows of the router per threadgroup
#define SDX_MOE_ROUTE_SGS 4      // and simdgroups that share them, at most
#define SDX_MOE_TILE_EXPERTS 32  // k_moe_logits_tiles
#define SDX_MOE_TILE_TOKENS 16
#define SDX_SAMPLE_GROUPS 64    // threadgroups of k_sample_topk: each scans a slice of the vocab
#define SDX_SAMPLE_THREADS 256  // threads per threadgroup of both sampling kernels
#define SDX_SAMPLE_MAX_K 64     // largest top-k the GPU sampler handles

// Function constant indices (one space for the whole metallib).
#define SDX_FC_GEMV_ROWS 0  // k_gemv_*: output rows per simdgroup
#define SDX_FC_MATMUL_N 1   // matmul kernels: geometry of one matrix shape, all or none
#define SDX_FC_MATMUL_K 2   // (sdx_specialize.h)
#define SDX_FC_MATMUL_Y_STRIDE 3
#define SDX_FC_ATTN_HEADS 4  // k_attention_decode, _token: head geometry, always set
#define SDX_FC_ATTN_KV_HEADS 5
#define SDX_FC_ATTN_HEAD_DIM 6
#define SDX_FC_MATMUL_W_STRIDE 7   // with the other SDX_FC_MATMUL_*
#define SDX_FC_HALF_INPUT 8        // 1: matmul inputs are half (sdx_half_input.h), default f32
#define SDX_FC_GEMV_TOKENS 9       // *_gemv_*: tokens per weight read, 1 (default) or 2
#define SDX_FC_GEMM_SHAPE 10       // *_gemm_*: tile shape, default 0
#define SDX_FC_MATMUL_X_STRIDE 11  // with the other SDX_FC_MATMUL_*
#define SDX_FC_MATMUL_GROUPS 12
#define SDX_FC_DELTA_GATED 13  // k_delta_*: the kind of layer, default 0

#define SDX_HALF_INPUT_SCALE 32.0f  // half matmul inputs are stored divided by this

struct SdxAddParams {
  uint32_t n;
};

// y[t, n] = sum_k x[t, k] * w[n, k]; x/y f32 with row strides in elements. w_stride: weights per
// stored row of W; > k when only the first k columns are used (whole quantization groups).
// With groups > 1, W is so many [n, k] matrices stacked, each for its own part of every row: group
// g reads x from g * x_group on and writes y from g * n on.
struct SdxMatmulParams {
  uint32_t rows;
  uint32_t n;
  uint32_t k;
  uint32_t x_stride;
  uint32_t y_stride;
  uint32_t w_stride;
  uint32_t groups;
  uint32_t x_group;
};

// y = x * rsqrt(mean(x^2) + eps) * (w + offset) over contiguous rows.
struct SdxRmsNormParams {
  uint32_t rows;
  uint32_t width;
  float eps;
  float offset;
};

// QK norm, RoPE and KV store of `rows` fused QKV rows (stride = their width) at positions pos0...
// (k_qk_prep). qk_norm / neox: 0 or 1; rotary_dim 0 = no rotation. The cache has `capacity` slots
// per KV head; position p is in slot p % capacity.
struct SdxQkPrepParams {
  uint32_t rows;
  uint32_t pos0;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t rotary_dim;
  uint32_t neox;
  uint32_t qk_norm;
  uint32_t capacity;
  uint32_t stride;
  float eps;
  float offset;
};

// Causal attention of `rows` query tokens (absolute positions pos0 ...) over the f16 cache. The
// query at position t attends the keys (t - window, t]; SDX_ATTN_NO_WINDOW = all of them.
#define SDX_ATTN_NO_WINDOW 0xFFFFFFFFu
struct SdxAttentionParams {
  uint32_t rows;
  uint32_t pos0;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t capacity;
  uint32_t q_stride;
  uint32_t out_stride;
  float scale;
  uint32_t window;
};

// k_attention_token: QK norm, rotation, KV store and attention of the token at `pos`. qk_norm and
// neox are 0 or 1; the rest as in the two structs above.
struct SdxAttentionTokenParams {
  uint32_t pos;
  uint32_t capacity;
  uint32_t window;
  uint32_t rotary_dim;  // 0: no rotation
  uint32_t neox;
  uint32_t qk_norm;
  float eps;
  float offset;
  float scale;
  uint32_t scanners;  // k_attention_token_matrix: simdgroups per KV head and block of query heads
};

// The angles of one position, for every pair of dims. All layers and simdgroups need the same ones,
// so the host works them out once per token.
struct SdxRotation {
  float cosines[SDX_ATTN_TOKEN_ROTARY / 2];
  float sines[SDX_ATTN_TOKEN_ROTARY / 2];
};

// Linear attention with the delta rule (k_delta_net.metal). SDX_FC_DELTA_GATED tells the two kinds
// apart: "kda" (0, arch-descriptor.md §4.2) and "gated_delta_net" (1, §4.5).
#define SDX_DELTA_HEAD_DIM 128
#define SDX_DELTA_COLUMNS 8  // value dims per simdgroup
#define SDX_DELTA_MAX_TAPS 8
#define SDX_DELTA_BLOCK 8  // tokens that go through S together
#define SDX_DELTA_WIDE 2   // k_delta_recur: times 8 value dims per simdgroup
struct SdxDeltaParams {
  uint32_t rows;
  uint32_t n_heads;
  uint32_t n_qk_heads;  // head h of the values uses number h % n_qk_heads of these
  uint32_t taps;        // of the convolution
  uint32_t fresh;       // 1: no token came before, whatever the carry holds
  float decay_floor;    // "kda" only
  float eps;            // of the output norm
  float offset;
};

// What SDX_DELTA_BLOCK tokens do to S, for one head. Token t (counted from 0) scales S by D_t, a
// factor per key dim, and adds k_t e_t^T. With P_t = D_0 ... D_t:
//   e_t = beta_t (v_t - (P_t k_t)^T S - sum over i < t of k_t^T (P_t / P_i) k_i e_i)
//       = sum over i <= t of solve[i][t] (v_i - (P_i k_i)^T S)
//   q_t^T S_t = (P_t q_t)^T S + sum over i <= t of now[i][t] e_i,  now[i][t] = q_t^T (P_t / P_i)
//   k_i S after the block = kept S + sum over i of faded_i e_i^T,  kept = P_7, faded_i = (P_7 /
//   P_i) k_i
struct SdxDeltaBlock {
  float carried_k[SDX_DELTA_HEAD_DIM][SDX_DELTA_BLOCK];  // P_t k_t
  float carried_q[SDX_DELTA_HEAD_DIM][SDX_DELTA_BLOCK];
  float faded[SDX_DELTA_BLOCK][SDX_DELTA_HEAD_DIM];
  float v[SDX_DELTA_BLOCK][SDX_DELTA_HEAD_DIM];
  float kept[SDX_DELTA_HEAD_DIM];
  float solve[SDX_DELTA_BLOCK][SDX_DELTA_BLOCK];
  float now[SDX_DELTA_BLOCK][SDX_DELTA_BLOCK];
};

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

struct SdxEmbedParams {
  uint32_t rows;
  uint32_t width;
};

// out[t, i] = silu(in[t, i]) * in[t, width + i]
struct SdxSwigluParams {
  uint32_t rows;
  uint32_t width;
  uint32_t in_stride;
  uint32_t out_stride;
};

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

// x[t, i] += b[i]
struct SdxBiasParams {
  uint32_t rows;
  uint32_t width;
  uint32_t stride;
};

// x[t, i] *= sigmoid(gate[t, i]), rows of `width`; those of the gate are gate_stride apart.
struct SdxGateParams {
  uint32_t width;
  uint32_t gate_stride;
};

// Activations [tokens, channels] <-> a surface of `channels` rows, `stride` elements apart.
// Weight rows as int8 (k_unpack.metal).
struct SdxUnpackParams {
  uint32_t rows;          // of one matrix
  uint32_t k;             // weights per row
  uint32_t w_stride;      // weights per stored row
  uint32_t y_stride;      // bytes per output row, a multiple of 4
  uint32_t first;         // output row of the first matrix's row 0
  uint32_t scale_stride;  // elements from the scale of one output row to that of the next
};

struct SdxChannelRowsParams {
  uint32_t x_stride;  // values from one token to the next
  uint32_t stride;
};

// One token of a sampling candidate list: its logit and id. Ordered by logit descending, then id
// ascending (the CPU sampler's order, so ties resolve to the lowest id).
struct SdxCand {
  float val;
  uint32_t idx;
};

// One draw from a row of `vocab` logits (k_sample_topk, then k_sample_merge). sampled == 0: argmax
// (k must be 1). Otherwise temperature sampling over the top `k` (1 .. SDX_SAMPLE_MAX_K) logits:
// top-p, min-p, then the token whose cumulative probability first exceeds uniform * total.
// `uniform` is drawn on the CPU from the position's seed, so CPU and GPU share one stream.
struct SdxSampleParams {
  uint32_t vocab;
  uint32_t k;
  uint32_t sampled;
  float inv_temperature;
  float top_p;
  float min_p;
  float uniform;
};

#ifndef __METAL_VERSION__
static_assert(sizeof(SdxAddParams) == 4, "SdxAddParams layout changed");
static_assert(sizeof(SdxMatmulParams) == 32, "SdxMatmulParams layout changed");
static_assert(sizeof(SdxRmsNormParams) == 16, "SdxRmsNormParams layout changed");
static_assert(sizeof(SdxQkPrepParams) == 48, "SdxQkPrepParams layout changed");
static_assert(sizeof(SdxAttentionParams) == 40, "SdxAttentionParams layout changed");
static_assert(sizeof(SdxAttentionTokenParams) == 40, "SdxAttentionTokenParams layout changed");
static_assert(sizeof(SdxRotation) == 512, "SdxRotation layout changed");
static_assert(sizeof(SdxDeltaParams) == 32, "SdxDeltaParams layout changed");
static_assert(sizeof(SdxMambaParams) == 36, "SdxMambaParams layout changed");
static_assert(sizeof(SdxLatentParams) == 68, "SdxLatentParams layout changed");
static_assert(sizeof(SdxLatentWeightsParams) == 24, "SdxLatentWeightsParams layout changed");
static_assert(sizeof(SdxEmbedParams) == 8, "SdxEmbedParams layout changed");
static_assert(sizeof(SdxSwigluParams) == 16, "SdxSwigluParams layout changed");
static_assert(sizeof(SdxMoeParams) == 92, "SdxMoeParams layout changed");
static_assert(sizeof(SdxMoePickParams) == 32, "SdxMoePickParams layout changed");
static_assert(sizeof(SdxMoeChannelRowsParams) == 8, "SdxMoeChannelRowsParams layout changed");
static_assert(sizeof(SdxMoeTile) == 12, "SdxMoeTile layout changed");
static_assert(sizeof(SdxBiasParams) == 12, "SdxBiasParams layout changed");
static_assert(sizeof(SdxUnpackParams) == 24, "SdxUnpackParams layout changed");
static_assert(sizeof(SdxGateParams) == 8, "SdxGateParams layout changed");
static_assert(sizeof(SdxChannelRowsParams) == 8, "SdxChannelRowsParams layout changed");
static_assert(sizeof(SdxCand) == 8, "SdxCand layout changed");
static_assert(sizeof(SdxSampleParams) == 28, "SdxSampleParams layout changed");
#endif

#endif  // SYDRIX_SDX_SHARED_H
