#pragma once

#include <cstdint>

#include "backends/metal/ops.hpp"
#include "common/sdx_params_attention.h"

// Attention with a KV cache (engine/shaders/attention).
namespace sydrix::backends::metal {

extern const OpFamily kAttentionOps;

// What happens to Q and K heads between the projection and attention.
struct QkSpec {
  format::WeightRef q_norm, k_norm;  // [head_dim] each; absent = no QK norm
  NormSpec norm;
  uint32_t rotary_dim = 0;  // leading dims rotated, 0 = no RoPE
  bool neox = false;        // pairs (i, i + rotary_dim / 2), otherwise (2i, 2i + 1)
};

// One layer's f16 KV cache: K and V each [n_kv_heads, capacity, head_dim], position p at
// p % capacity. What attention() reads must not have been overwritten yet.
struct KvView {
  BufView k;
  BufView v;
  uint32_t capacity = 0;
};

// Fused QKV rows at positions pos0 ... -> what attention needs: QK norm (when `spec` has the
// weights) and RoPE of every Q and K head; Q in place, K and V into the cache. The K rows of
// `qkv` keep their projected values. Here and below `qkv` starts at the first Q head, behind
// HeadShape::lead.
void qk_prep(MetalOps& ops, BufView qkv, const format::HeadShape& h, const QkSpec& spec,
             BufView inv_freq, const KvView& kv, uint32_t rows, uint32_t pos0);
// qk_prep() and attention() of a single token in one dispatch, from the same arguments. False,
// and nothing encoded, if there is no kernel for that: the caller then uses those two.
// partials: attention_partial_bytes(), only written for long contexts.
bool attention_token(MetalOps& ops, BufView qkv, const format::HeadShape& h, const QkSpec& spec,
                     BufView inv_freq, const KvView& kv, BufView partials, BufView out,
                     uint32_t pos, float scale, uint32_t window);
uint64_t attention_partial_bytes(const format::HeadShape& h);
// Causal GQA attention of the Q heads of fused QKV rows over the last `window` positions of the
// cache (SDX_ATTN_NO_WINDOW = all); scores are multiplied by `scale`; out [rows, q_width].
void attention(MetalOps& ops, BufView qkv, const format::HeadShape& h, const KvView& kv,
               BufView out, uint32_t rows, uint32_t pos0, float scale, uint32_t window);

}  // namespace sydrix::backends::metal
