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
#define SDX_MATMUL_ROWS_PER_TG 4    // output rows per threadgroup (one simdgroup each)
#define SDX_MATMUL_TOKENS 8         // tokens per simdgroup pass: weights are read once per 8 tokens
#define SDX_GEMV_MAX_ROWS 8         // upper bound of ChipProfile::gemv rows_per_sg
#define SDX_NORM_THREADS 256        // upper bound of threads per row in k_rmsnorm
#define SDX_ATTN_MERGE_FLOATS 4096  // threadgroup floats k_attention_decode merges through
#define SDX_ATTN_MMA_HEAD_DIM 128   // the only head width of k_attention_prefill
#define SDX_ATTN_MMA_ROWS 32        // query tokens per threadgroup of k_attention_prefill
#define SDX_MAX_HEAD_DIM 256        // k_attention keeps head_dim / 32 values per lane
// k_gemm_*: one threadgroup (4 simdgroups) computes a 64 (n) x 32 (token) output tile, K in
// steps of 32; threadgroup memory holds the dequantized weight tile and the f32 x tile (4 KiB),
// reused as the f32 output staging area (8 KiB) of edge tiles. The weight tile is half, as in
// llama.cpp: at most half's rounding (3e-4 relative at kernel level), and pp512 of the 4B q4_k_m
// is 447 instead of 401 tok/s. SDX_GEMM_HALF_WEIGHTS 0 gives an f32 tile.
#define SDX_GEMM_ROWS 64
#define SDX_GEMM_TOKENS 32
#define SDX_GEMM_K 32
#define SDX_GEMM_THREADS 128
#define SDX_GEMM_HALF_WEIGHTS 1
#define SDX_GEMM_WEIGHT_TILE_BYTES (SDX_GEMM_ROWS * SDX_GEMM_K * (SDX_GEMM_HALF_WEIGHTS ? 2 : 4))
#define SDX_GEMM_SHMEM_BYTES (SDX_GEMM_WEIGHT_TILE_BYTES + SDX_GEMM_TOKENS * SDX_GEMM_K * 4)
#define SDX_SAMPLE_GROUPS 64    // threadgroups of k_sample_topk: each scans a slice of the vocab
#define SDX_SAMPLE_THREADS 256  // threads per threadgroup of both sampling kernels
#define SDX_SAMPLE_MAX_K 64     // largest top-k the GPU sampler handles

// Function constant indices (one space for the whole metallib).
#define SDX_FC_GEMV_ROWS 0  // k_gemv_*: output rows per simdgroup
#define SDX_FC_MATMUL_N 1   // matmul kernels: geometry of one matrix shape, all or none
#define SDX_FC_MATMUL_K 2   // (sdx_specialize.h)
#define SDX_FC_MATMUL_Y_STRIDE 3

struct SdxAddParams {
  uint32_t n;
};

// y[t, n] = sum_k x[t, k] * w[n, k]; x/y f32 with row strides in elements, w f16 [n, k].
struct SdxMatmulParams {
  uint32_t rows;
  uint32_t n;
  uint32_t k;
  uint32_t x_stride;
  uint32_t y_stride;
};

// Row r lives at (r / rows_per_group) * group_stride + (r % rows_per_group) * row_stride, both in
// the input and the output (in-place is allowed). y = x * rsqrt(mean(x^2) + eps) * (w + offset).
struct SdxRmsNormParams {
  uint32_t rows;
  uint32_t width;
  uint32_t rows_per_group;
  uint32_t group_stride;
  uint32_t row_stride;
  float eps;
  float offset;
};

// Rotates the first rotary_dim dims of heads [0, n_heads) of each row in place (Q heads then K
// heads are contiguous at the start of a fused QKV row). neox: pairs (i, i + rotary_dim / 2);
// otherwise GPT-J pairs (2i, 2i + 1).
struct SdxRopeParams {
  uint32_t rows;
  uint32_t pos0;
  uint32_t n_heads;
  uint32_t head_dim;
  uint32_t rotary_dim;
  uint32_t stride;
  uint32_t neox;
};

// Copies K and V of `rows` tokens from fused QKV rows into the f16 cache
// [n_kv_heads, max_ctx, head_dim] at positions pos0 ...
struct SdxKvStoreParams {
  uint32_t rows;
  uint32_t pos0;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t max_ctx;
  uint32_t stride;
  uint32_t k_offset;
  uint32_t v_offset;
};

// Causal attention of `rows` query tokens (absolute positions pos0 ...) over the f16 cache. Keys
// before kv_begin are not attended (sliding-window layers, ADR-006 decision 7 seam 6).
struct SdxAttentionParams {
  uint32_t rows;
  uint32_t pos0;
  uint32_t n_heads;
  uint32_t n_kv_heads;
  uint32_t head_dim;
  uint32_t max_ctx;
  uint32_t q_stride;
  uint32_t out_stride;
  float scale;
  uint32_t kv_begin;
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

// x[t, i] += b[i]
struct SdxBiasParams {
  uint32_t rows;
  uint32_t width;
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
static_assert(sizeof(SdxMatmulParams) == 20, "SdxMatmulParams layout changed");
static_assert(sizeof(SdxRmsNormParams) == 28, "SdxRmsNormParams layout changed");
static_assert(sizeof(SdxRopeParams) == 28, "SdxRopeParams layout changed");
static_assert(sizeof(SdxKvStoreParams) == 32, "SdxKvStoreParams layout changed");
static_assert(sizeof(SdxAttentionParams) == 40, "SdxAttentionParams layout changed");
static_assert(sizeof(SdxEmbedParams) == 8, "SdxEmbedParams layout changed");
static_assert(sizeof(SdxSwigluParams) == 16, "SdxSwigluParams layout changed");
static_assert(sizeof(SdxBiasParams) == 12, "SdxBiasParams layout changed");
static_assert(sizeof(SdxCand) == 8, "SdxCand layout changed");
static_assert(sizeof(SdxSampleParams) == 28, "SdxSampleParams layout changed");
#endif

#endif  // SYDRIX_SDX_SHARED_H
