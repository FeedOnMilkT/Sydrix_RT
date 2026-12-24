// Attention of a single token (decode) in one dispatch: what k_qk_prep and k_attention_decode do
// one after the other, for heads of 128 dims that are rotated as a whole or not at all.
//
// Grid = n_heads / kShare; a threadgroup of S x 32 threads serves kShare query heads of one KV head
// with a single read of its cache, which is what limits k_attention_decode (55 GB/s there, 93 here
// at depth 3000 on M2 Pro). Simdgroup s scans keys s, s + S, ... with an online softmax per query,
// each lane one float4 of a head; the partial results are merged in threadgroup memory. The new K
// and V take part from registers, so the store into the cache needs no barrier before the reads:
// nobody reads their slot, which held a position that has left the window.
#include <metal_stdlib>

#include "sdx_half_input.h"
#include "sdx_shared.h"

using namespace metal;

constant constexpr float kNegLarge = -1.0e30f;  // finite "-inf": fast-math leaves inf undefined

constant uint kHeads [[function_constant(SDX_FC_ATTN_HEADS)]];
constant uint kKvHeads [[function_constant(SDX_FC_ATTN_KV_HEADS)]];
constant constexpr uint kLanes = 32;  // float4 per head
constant uint kQueriesPerKv = kHeads / kKvHeads;
constant uint kShare = SDX_ATTN_TOKEN_SHARE(kHeads, kKvHeads);

struct Position {
  float4 c, s;  // of the angles of a lane's dims
};

// The value of the pairs that dims 4 lane .. + 3 belong to: (i, i + 64) with neox, else (2 i, 2 i +
// 1).
static inline float4 of_dims(constant float4* pairs, uint lane, uint neox) {
  if (neox != 0) {
    return pairs[lane % 16];
  }
  const float4 v = pairs[lane / 2];
  return lane % 2 == 0 ? v.xxyy : v.zzww;
}

// A lane's part of a Q or K head after the optional RMSNorm and the rotation.
static inline float4 prepared(float4 v, device const float4* w, thread const Position& at,
                              uint lane, constant SdxAttentionTokenParams& p) {
  if (p.qk_norm != 0) {
    v *= precise::rsqrt(simd_sum(dot(v, v)) / float(4 * kLanes) + p.eps) * (w[lane] + p.offset);
  }
  if (p.rotary == 0) {
    return v;
  }
  if (p.neox == 0) {
    return v * at.c + float4(-v.y, v.x, -v.w, v.z) * at.s;
  }
  const float4 other = simd_shuffle(v, ushort(lane ^ 16));
  return lane < 16 ? v * at.c - other * at.s : v * at.c + other * at.s;
}

struct Partial {
  float4 acc[2];
  float2 top;  // largest score so far
  float2 sum;  // of exp(score - top)
};

static inline void attend(thread Partial& a, thread const float4* q, float4 k, float4 v) {
  const float2 s = simd_sum(float2(dot(q[0], k), kShare == 2 ? dot(q[1], k) : kNegLarge));
  const float2 top = max(a.top, s);
  const float2 old = exp(a.top - top);
  const float2 now = exp(s - top);
  for (uint i = 0; i < kShare; ++i) {
    a.acc[i] = a.acc[i] * old[i] + now[i] * v;
  }
  a.sum = a.sum * old + now;
  a.top = top;
}

kernel void k_attention_token(
    device const float4* qkv [[buffer(0)]], device const float4* q_norm [[buffer(1)]],
    device const float4* k_norm [[buffer(2)]], constant SdxRotation& rotation [[buffer(3)]],
    device half4* k_cache [[buffer(4)]], device half4* v_cache [[buffer(5)]],
    device float4* out [[buffer(6)]], constant SdxAttentionTokenParams& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 parts[SDX_ATTN_TOKEN_SGS * 2 * kLanes];
  threadgroup float2 tops[SDX_ATTN_TOKEN_SGS];
  threadgroup float2 sums[SDX_ATTN_TOKEN_SGS];
  const uint h = tg * kShare;
  const uint g = h / kQueriesPerKv;
  const Position at = {of_dims((constant float4*)rotation.cosines, lane, p.neox),
                       of_dims((constant float4*)rotation.sines, lane, p.neox)};
  float4 q[2] = {float4(0.0f), float4(0.0f)};
  for (uint i = 0; i < kShare; ++i) {
    q[i] = prepared(qkv[(h + i) * kLanes + lane], q_norm, at, lane, p) * p.scale;
  }
  // As the cache will hold them.
  const half4 new_k = half4(prepared(qkv[(kHeads + g) * kLanes + lane], k_norm, at, lane, p));
  const half4 new_v = half4(qkv[(kHeads + kKvHeads + g) * kLanes + lane]);
  const ulong base = (ulong)g * p.capacity;
  if (sg == 0 && h % kQueriesPerKv == 0) {
    const ulong slot = (base + p.pos % p.capacity) * kLanes + lane;
    k_cache[slot] = new_k;
    v_cache[slot] = new_v;
  }

  Partial a = {{float4(0.0f), float4(0.0f)}, float2(kNegLarge), float2(0.0f)};
  const uint begin = p.pos + 1 - min(p.pos + 1, p.window);  // attends keys [begin, pos]
  uint slot = (begin + sg) % p.capacity;
  device const half4* k = k_cache + (base + slot) * kLanes + lane;
  device const half4* v = v_cache + (base + slot) * kLanes + lane;
  const uint step = sgs * kLanes;
  const ulong ring = (ulong)p.capacity * kLanes;
  for (uint j = begin + sg; j < p.pos; j += sgs) {
    attend(a, q, float4(*k), float4(*v));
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
    attend(a, q, float4(new_k), float4(new_v));
  }

  for (uint i = 0; i < kShare; ++i) {
    parts[(sg * kShare + i) * kLanes + lane] = a.acc[i];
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
  float4 acc = float4(0.0f);
  float sum = 0.0f;
  for (uint s = 0; s < sgs; ++s) {
    const float w = exp(tops[s][sg] - top);  // 0 for simdgroups without keys
    sum += w * sums[s][sg];
    acc += w * parts[(s * kShare + sg) * kLanes + lane];
  }
  store_input(out, (ulong)(h + sg) * kLanes + lane, acc / sum);
}
