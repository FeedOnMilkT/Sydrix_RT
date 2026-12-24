// Attention of a single token (decode) in one dispatch: what k_qk_prep and k_attention_decode do
// one after the other, for heads of 128 or 256 dims, of which the first 64 or 128 may rotate.
//
// Grid = n_heads / kShare; a threadgroup of S x 32 threads serves kShare query heads of one KV head
// with a single read of its cache, which is what limits k_attention_decode (55 GB/s there, 93 here
// at depth 3000 on M2 Pro). Simdgroup s scans keys s, s + S, ... with an online softmax per query,
// each lane one or two float4 of a head; the partial results are merged in threadgroup memory. The
// new K and V take part from registers, so the store into the cache needs no barrier before the
// reads: nobody reads their slot, which held a position that has left the window.
#include <metal_stdlib>

#include "sdx_half_input.h"
#include "sdx_shared.h"

using namespace metal;

constant constexpr float kNegLarge = -1.0e30f;  // finite "-inf": fast-math leaves inf undefined

constant uint kHeads [[function_constant(SDX_FC_ATTN_HEADS)]];
constant uint kKvHeads [[function_constant(SDX_FC_ATTN_KV_HEADS)]];
constant uint kHeadDim [[function_constant(SDX_FC_ATTN_HEAD_DIM)]];
constant uint kQuads = kHeadDim / 4;  // float4 per head
constant uint kPer = kQuads / 32;     // and per lane, 32 apart
constant constexpr uint kMaxPer = 2;
constant uint kQueriesPerKv = kHeads / kKvHeads;
constant uint kShare = SDX_ATTN_TOKEN_SHARE(kHeads, kKvHeads);

// What a lane holds of a head.
struct Dims {
  float4 v[kMaxPer];
};
struct Position {
  float4 c, s;  // of the angles of a lane's first float4, the only one that can rotate
};

// The value of the pairs that dims 4 lane .. + 3 belong to: (i, i + rotary_dim / 2) with neox, else
// (2 i, 2 i + 1).
static inline float4 of_dims(constant float4* pairs, uint lane,
                             constant SdxAttentionTokenParams& p) {
  if (p.neox != 0) {
    return pairs[lane % (p.rotary_dim / 8)];
  }
  const float4 v = pairs[lane / 2];
  return lane % 2 == 0 ? v.xxyy : v.zzww;
}

// A lane's part of a Q or K head after the optional RMSNorm and the rotation.
static inline Dims prepared(device const float4* head, device const float4* w,
                            thread const Position& at, uint lane,
                            constant SdxAttentionTokenParams& p) {
  Dims x;
  float squares = 0.0f;
  for (uint i = 0; i < kPer; ++i) {
    x.v[i] = head[32 * i + lane];
    squares += dot(x.v[i], x.v[i]);
  }
  if (p.qk_norm != 0) {
    const float inv = precise::rsqrt(simd_sum(squares) / float(4 * kQuads) + p.eps);
    for (uint i = 0; i < kPer; ++i) {
      x.v[i] *= inv * (w[32 * i + lane] + p.offset);
    }
  }
  const uint half_turn = p.rotary_dim / 8;  // float4 between the two of a pair, a power of 2
  const float4 v = x.v[0];
  const float4 other = simd_shuffle(v, ushort(lane ^ half_turn));
  if (4 * lane < p.rotary_dim) {
    if (p.neox == 0) {
      x.v[0] = v * at.c + float4(-v.y, v.x, -v.w, v.z) * at.s;
    } else {
      x.v[0] = lane < half_turn ? v * at.c - other * at.s : v * at.c + other * at.s;
    }
  }
  return x;
}

struct Partial {
  Dims acc[2];
  float2 top;  // largest score so far
  float2 sum;  // of exp(score - top)
};

static inline float dot_of(thread const Dims& a, thread const Dims& b) {
  return kPer == 2 ? dot(a.v[0], b.v[0]) + dot(a.v[1], b.v[1]) : dot(a.v[0], b.v[0]);
}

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
  Position at = {float4(1.0f), float4(0.0f)};
  if (4 * lane < p.rotary_dim) {
    at.c = of_dims((constant float4*)rotation.cosines, lane, p);
    at.s = of_dims((constant float4*)rotation.sines, lane, p);
  }
  Dims q[2];
  for (uint i = 0; i < kShare; ++i) {
    q[i] = prepared(qkv + (h + i) * kQuads, q_norm, at, lane, p);
    for (uint d = 0; d < kPer; ++d) {
      q[i].v[d] *= p.scale;
    }
  }
  // As the cache will hold them.
  Dims new_k = prepared(qkv + (kHeads + g) * kQuads, k_norm, at, lane, p);
  Dims new_v;
  for (uint d = 0; d < kPer; ++d) {
    new_k.v[d] = float4(half4(new_k.v[d]));
    new_v.v[d] = float4(half4(qkv[(kHeads + kKvHeads + g) * kQuads + 32 * d + lane]));
  }
  const ulong base = (ulong)g * p.capacity;
  if (sg == 0 && h % kQueriesPerKv == 0) {
    const ulong slot = (base + p.pos % p.capacity) * kQuads + lane;
    for (uint d = 0; d < kPer; ++d) {
      k_cache[slot + 32 * d] = half4(new_k.v[d]);
      v_cache[slot + 32 * d] = half4(new_v.v[d]);
    }
  }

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
    attend(a, q, new_k, new_v);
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
