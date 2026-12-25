// Attention with a KV cache (engine/shaders/attention): what the host and the kernels share.
#ifndef SYDRIX_SDX_PARAMS_ATTENTION_H
#define SYDRIX_SDX_PARAMS_ATTENTION_H

#include "sdx_shared.h"

#define SDX_ATTN_MERGE_FLOATS 4096  // threadgroup floats k_attention_decode merges through
// k_attention_token: heads of 128 or 256 dims, of which the first SDX_ATTN_TOKEN_ROTARY at most
// rotate; and its simdgroups per threadgroup, at most.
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
#define SDX_MAX_HEAD_DIM 256       // k_attention keeps head_dim / 32 values per lane

#define SDX_FC_ATTN_HEADS 4  // k_attention_decode, _token: head geometry, always set
#define SDX_FC_ATTN_KV_HEADS 5
#define SDX_FC_ATTN_HEAD_DIM 6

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

#ifndef __METAL_VERSION__
static_assert(sizeof(SdxQkPrepParams) == 48, "SdxQkPrepParams layout changed");
static_assert(sizeof(SdxAttentionParams) == 40, "SdxAttentionParams layout changed");
static_assert(sizeof(SdxAttentionTokenParams) == 40, "SdxAttentionTokenParams layout changed");
#endif

#endif  // SYDRIX_SDX_PARAMS_ATTENTION_H
