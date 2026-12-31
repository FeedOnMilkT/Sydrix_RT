// Types and constants shared by C++ host code and Metal shaders, those that every model needs. What
// a single family of ops needs is in its own sdx_params_<family>.h, so that a new Block adds a file
// and changes nothing here. Keep layout-stable: every struct is checked with static_assert on the
// host side.
#ifndef SYDRIX_SDX_SHARED_H
#define SYDRIX_SDX_SHARED_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <cstdint>
#endif

// Launch geometry constants (host dispatch code and kernels must agree).
#define SDX_GEMV_MAX_ROWS 8       // upper bound of rows_per_sg in a schedule
#define SDX_NORM_THREADS 256      // upper bound of threads per row in k_rmsnorm
#define SDX_CHANNEL_ROWS_SIDE 32  // k_*_channel_rows: threadgroup of side x side threads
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
// k_gemm_few_*: for 3 to SDX_GEMM_FEW_TOKENS tokens. Every simdgroup is a tile of its own, 32 output
// columns by 8 tokens, over a part of K; the SDX_GEMM_FEW_SPLIT simdgroups of a threadgroup add
// their parts at the end. Threadgroup memory per simdgroup: the weight tile (half) and the f32 x
// tile of one K step, or the f32 result of the 4 tiles.
#define SDX_GEMM_FEW_TOKENS 8
#define SDX_GEMM_FEW_ROWS 32
#define SDX_GEMM_FEW_SPLIT 4
#define SDX_GEMM_FEW_STEP_BYTES                                                   \
  (SDX_GEMM_FEW_ROWS * SDX_GEMM_K * (SDX_GEMM_HALF_WEIGHTS ? 2 : 4) + \
   SDX_GEMM_FEW_TOKENS * SDX_GEMM_K * 4)
#define SDX_GEMM_FEW_OUT_BYTES (SDX_GEMM_FEW_ROWS * SDX_GEMM_FEW_TOKENS * 4)
#define SDX_GEMM_FEW_SHMEM_BYTES                                                          \
  (SDX_GEMM_FEW_SPLIT * (SDX_GEMM_FEW_STEP_BYTES > SDX_GEMM_FEW_OUT_BYTES                 \
                             ? SDX_GEMM_FEW_STEP_BYTES                                    \
                             : SDX_GEMM_FEW_OUT_BYTES))
#define SDX_SAMPLE_GROUPS 64    // threadgroups of k_sample_topk: each scans a slice of the vocab
#define SDX_SAMPLE_THREADS 256  // threads per threadgroup of both sampling kernels
#define SDX_SAMPLE_MAX_K 64     // largest top-k the GPU sampler handles

// Function constant indices. A kernel must not use one for two things, so those of a family of ops,
// which are in its own header, are none of these.
#define SDX_FC_GEMV_ROWS 0  // k_gemv_*: output rows per simdgroup
#define SDX_FC_MATMUL_N 1   // matmul kernels: geometry of one matrix shape, all or none
#define SDX_FC_MATMUL_K 2   // (sdx_specialize.h)
#define SDX_FC_MATMUL_Y_STRIDE 3
#define SDX_FC_MATMUL_W_STRIDE 7   // with the other SDX_FC_MATMUL_*
#define SDX_FC_HALF_INPUT 8        // 1: matmul inputs are half (sdx_half_input.h), default f32
#define SDX_FC_GEMV_TOKENS 9       // *_gemv_*: tokens per weight read, 1 (default) or 2
#define SDX_FC_GEMM_SHAPE 10       // *_gemm_*: tile shape, default 0
#define SDX_FC_MATMUL_X_STRIDE 11  // with the other SDX_FC_MATMUL_*
#define SDX_FC_MATMUL_GROUPS 12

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

#define SDX_ATTN_TOKEN_ROTARY \
  128  // dims of a head that rotate in the kernels for one token, at most
// The angles of one position, for every pair of dims. All layers and simdgroups need the same ones,
// so the host works them out once per token.
struct SdxRotation {
  float cosines[SDX_ATTN_TOKEN_ROTARY / 2];
  float sines[SDX_ATTN_TOKEN_ROTARY / 2];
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

// x[t, i] *= sigmoid(gate[t, i]), rows of `width`; those of the gate are gate_stride apart.
struct SdxGateParams {
  uint32_t width;
  uint32_t gate_stride;
};

// Weight rows as int8 (k_unpack.metal).
struct SdxUnpackParams {
  uint32_t rows;          // of one matrix
  uint32_t k;             // weights per row
  uint32_t w_stride;      // weights per stored row
  uint32_t y_stride;      // bytes per output row, a multiple of 4
  uint32_t first;         // output row of the first matrix's row 0
  uint32_t scale_stride;  // elements from the scale of one output row to that of the next
};

// Activations [tokens, channels] <-> a surface of `channels` rows, `stride` elements apart.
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
static_assert(sizeof(SdxRotation) == 512, "SdxRotation layout changed");
static_assert(sizeof(SdxEmbedParams) == 8, "SdxEmbedParams layout changed");
static_assert(sizeof(SdxSwigluParams) == 16, "SdxSwigluParams layout changed");
static_assert(sizeof(SdxBiasParams) == 12, "SdxBiasParams layout changed");
static_assert(sizeof(SdxUnpackParams) == 24, "SdxUnpackParams layout changed");
static_assert(sizeof(SdxGateParams) == 8, "SdxGateParams layout changed");
static_assert(sizeof(SdxChannelRowsParams) == 8, "SdxChannelRowsParams layout changed");
static_assert(sizeof(SdxCand) == 8, "SdxCand layout changed");
static_assert(sizeof(SdxSampleParams) == 28, "SdxSampleParams layout changed");
#endif

#endif  // SYDRIX_SDX_SHARED_H
