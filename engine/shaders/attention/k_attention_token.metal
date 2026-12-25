// Attention of a single token (decode) in one dispatch: what k_qk_prep and k_attention_decode do
// one after the other, for heads of 128 or 256 dims, of which the first 64 or 128 may rotate.
//
// Grid = n_heads / kShare; a threadgroup of S x 32 threads serves kShare query heads of one KV head
// with a single read of its cache, which is what limits k_attention_decode (55 GB/s there, 93 here
// at depth 3000 on M2 Pro). Simdgroup s scans keys s, s + S, ... with an online softmax per query,
// each lane one or two float4 of a head; the partial results are merged in threadgroup memory. The
// new K and V take part from registers, so the store into the cache needs no barrier before the
// reads: nobody reads their slot, which held a position that has left the window.
//
// On a long context k_attention_token_matrix takes over.
#include <metal_stdlib>

#include "sdx_attention_token.h"
#include "sdx_half_input.h"
#include "sdx_params_attention.h"
#include "sdx_shared.h"

using namespace metal;

constant constexpr float kNegLarge = -1.0e30f;  // finite "-inf": fast-math leaves inf undefined

constant uint kShare = SDX_ATTN_TOKEN_SHARE(kHeads, kKvHeads);

struct Partial {
  Dims acc[2];
  float2 top;  // largest score so far
  float2 sum;  // of exp(score - top)
};

static inline void attend(thread Partial& a, thread const Dims* q, thread const Dims& k,
                          thread const Dims& v) {
  const float2 s = simd_sum(float2(dot_of(q[0], k), kShare == 2 ? dot_of(q[1], k) : kNegLarge));
  const float2 top = max(a.top, s);
  const float2 old = exp(a.top - top);
  const float2 now = exp(s - top);
  for (uint i = 0; i < kShare; ++i) {
    for (uint d = 0; d < kPer; ++d) {
      a.acc[i].v[d] = a.acc[i].v[d] * old[i] + now[i] * v.v[d];
    }
  }
  a.sum = a.sum * old + now;
  a.top = top;
}

static inline Dims from_cache(device const half4* head) {
  Dims x;
  for (uint i = 0; i < kPer; ++i) {
    x.v[i] = float4(head[32 * i]);
  }
  return x;
}

kernel void k_attention_token(
    device const float4* qkv [[buffer(0)]], device const float4* q_norm [[buffer(1)]],
    device const float4* k_norm [[buffer(2)]], constant SdxRotation& rotation [[buffer(3)]],
    device half4* k_cache [[buffer(4)]], device half4* v_cache [[buffer(5)]],
    device float4* out [[buffer(6)]], constant SdxAttentionTokenParams& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  // [simdgroup][query][float4 of the head], for either width
  threadgroup float4 parts[SDX_ATTN_TOKEN_SGS(128) * 2 * 32];
  threadgroup float2 tops[SDX_ATTN_TOKEN_SGS(128)];
  threadgroup float2 sums[SDX_ATTN_TOKEN_SGS(128)];
  const uint h = tg * kShare;
  const uint g = h / kQueriesPerKv;
  const Position at = position_of(rotation, lane, p);
  Dims q[2];
  for (uint i = 0; i < kShare; ++i) {
    q[i] = prepared(qkv + (h + i) * kQuads, q_norm, at, lane, p);
    for (uint d = 0; d < kPer; ++d) {
      q[i].v[d] *= p.scale;
    }
  }
  const Entry entry = new_entry(qkv, k_norm, g, at, lane, p);
  if (sg == 0 && h % kQueriesPerKv == 0) {
    entry.store(k_cache, v_cache, g, lane, p);
  }
  const ulong base = (ulong)g * p.capacity;

  Partial a;
  for (uint i = 0; i < kShare; ++i) {
    for (uint d = 0; d < kPer; ++d) {
      a.acc[i].v[d] = float4(0.0f);
    }
  }
  a.top = float2(kNegLarge);
  a.sum = float2(0.0f);
  const uint begin = p.pos + 1 - min(p.pos + 1, p.window);  // attends keys [begin, pos]
  uint slot = (begin + sg) % p.capacity;
  device const half4* k = k_cache + (base + slot) * kQuads + lane;
  device const half4* v = v_cache + (base + slot) * kQuads + lane;
  const uint step = sgs * kQuads;
  const ulong ring = (ulong)p.capacity * kQuads;
  for (uint j = begin + sg; j < p.pos; j += sgs) {
    attend(a, q, from_cache(k), from_cache(v));
    slot += sgs;
    k += step;
    v += step;
    if (slot >= p.capacity) {
      slot -= p.capacity;
      k -= ring;
      v -= ring;
    }
  }
  if ((p.pos - begin) % sgs == sg) {
    attend(a, q, entry.k, entry.v);
  }

  for (uint i = 0; i < kShare; ++i) {
    for (uint d = 0; d < kPer; ++d) {
      parts[(sg * kShare + i) * kQuads + 32 * d + lane] = a.acc[i].v[d];
    }
  }
  if (lane == 0) {
    tops[sg] = a.top;
    sums[sg] = a.sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg >= kShare) {
    return;
  }
  // One simdgroup per query head merges.
  float top = kNegLarge;
  for (uint s = 0; s < sgs; ++s) {
    top = max(top, tops[s][sg]);
  }
  float sum = 0.0f;
  for (uint s = 0; s < sgs; ++s) {
    sum += exp(tops[s][sg] - top) * sums[s][sg];  // 0 for simdgroups without keys
  }
  for (uint d = 0; d < kPer; ++d) {
    float4 acc = float4(0.0f);
    for (uint s = 0; s < sgs; ++s) {
      acc += exp(tops[s][sg] - top) * parts[(s * kShare + sg) * kQuads + 32 * d + lane];
    }
    store_input(out, (ulong)(h + sg) * kQuads + 32 * d + lane, acc / sum);
  }
}
