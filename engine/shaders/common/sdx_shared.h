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
#define SDX_MATMUL_ROWS_PER_TG 4  // output rows per threadgroup (one simdgroup each)
#define SDX_MATMUL_TOKENS 8       // tokens per simdgroup pass: weights are read once per 8 tokens
#define SDX_GEMV_MAX_ROWS 8       // upper bound of ChipProfile::gemv rows_per_sg
#define SDX_NORM_THREADS 128      // threads per row in k_rmsnorm
#define SDX_MAX_HEAD_DIM 256      // k_attention keeps head_dim / 32 values per lane
// k_gemm_*: one threadgroup (4 simdgroups) computes a 64 (n) x 32 (token) output tile, K in
// steps of 32; threadgroup memory holds the dequantized weight tile and the f32 x tile (4 KiB),
// reused as the f32 output staging area (8 KiB) of edge tiles. The weight tile is f32 by default:
// rounding dequantized weights to half costs ~1e-3 relative on the logits of the synthetic
// models (llama.cpp accepts it); SDX_GEMM_HALF_WEIGHTS 1 halves the tile (4 KiB) and registers.
#define SDX_GEMM_ROWS 64
#define SDX_GEMM_TOKENS 32
#define SDX_GEMM_K 32
#define SDX_GEMM_THREADS 128
#define SDX_GEMM_HALF_WEIGHTS 0
#define SDX_GEMM_WEIGHT_TILE_BYTES (SDX_GEMM_ROWS * SDX_GEMM_K * (SDX_GEMM_HALF_WEIGHTS ? 2 : 4))
#define SDX_GEMM_SHMEM_BYTES (SDX_GEMM_WEIGHT_TILE_BYTES + SDX_GEMM_TOKENS * SDX_GEMM_K * 4)

// Function constant indices (one space for the whole metallib).
#define SDX_FC_GEMV_ROWS 0  // k_gemv_*: output rows per simdgroup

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

// Causal attention of `rows` query tokens (absolute positions pos0 ...) over the f16 cache.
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

#ifndef __METAL_VERSION__
static_assert(sizeof(SdxAddParams) == 4, "SdxAddParams layout changed");
static_assert(sizeof(SdxMatmulParams) == 20, "SdxMatmulParams layout changed");
static_assert(sizeof(SdxRmsNormParams) == 28, "SdxRmsNormParams layout changed");
static_assert(sizeof(SdxRopeParams) == 28, "SdxRopeParams layout changed");
static_assert(sizeof(SdxKvStoreParams) == 32, "SdxKvStoreParams layout changed");
static_assert(sizeof(SdxAttentionParams) == 36, "SdxAttentionParams layout changed");
static_assert(sizeof(SdxEmbedParams) == 8, "SdxEmbedParams layout changed");
static_assert(sizeof(SdxSwigluParams) == 16, "SdxSwigluParams layout changed");
static_assert(sizeof(SdxBiasParams) == 12, "SdxBiasParams layout changed");
#endif

#endif  // SYDRIX_SDX_SHARED_H
