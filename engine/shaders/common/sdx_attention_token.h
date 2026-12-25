// What the kernels for the attention of a single token share: the shape of the heads, and QK norm
// and rotation of a head that the lanes of a simdgroup hold together.
#ifndef SYDRIX_SDX_ATTENTION_TOKEN_H
#define SYDRIX_SDX_ATTENTION_TOKEN_H

#include <metal_stdlib>

#include "sdx_params_attention.h"
#include "sdx_shared.h"

using namespace metal;

constant uint kHeads [[function_constant(SDX_FC_ATTN_HEADS)]];
constant uint kKvHeads [[function_constant(SDX_FC_ATTN_KV_HEADS)]];
constant uint kHeadDim [[function_constant(SDX_FC_ATTN_HEAD_DIM)]];
constant uint kQuads = kHeadDim / 4;  // float4 per head
constant uint kPer = kQuads / 32;     // and per lane, 32 apart
constant constexpr uint kMaxPer = 2;
constant uint kQueriesPerKv = kHeads / kKvHeads;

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

static inline Position position_of(constant SdxRotation& rotation, uint lane,
                                   constant SdxAttentionTokenParams& p) {
  Position at = {float4(1.0f), float4(0.0f)};
  if (4 * lane < p.rotary_dim) {
    at.c = of_dims((constant float4*)rotation.cosines, lane, p);
    at.s = of_dims((constant float4*)rotation.sines, lane, p);
  }
  return at;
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

static inline float dot_of(thread const Dims& a, thread const Dims& b) {
  return kPer == 2 ? dot(a.v[0], b.v[0]) + dot(a.v[1], b.v[1]) : dot(a.v[0], b.v[0]);
}

// The new K and V of KV head g, as the cache will hold them.
struct Entry {
  Dims k, v;

  void store(device half4* k_cache, device half4* v_cache, uint g, uint lane,
             constant SdxAttentionTokenParams& p) const thread {
    const ulong slot = ((ulong)g * p.capacity + p.pos % p.capacity) * kQuads + lane;
    for (uint d = 0; d < kPer; ++d) {
      k_cache[slot + 32 * d] = half4(k.v[d]);
      v_cache[slot + 32 * d] = half4(v.v[d]);
    }
  }
};

static inline Entry new_entry(device const float4* qkv, device const float4* k_norm, uint g,
                              thread const Position& at, uint lane,
                              constant SdxAttentionTokenParams& p) {
  Entry e;
  e.k = prepared(qkv + (kHeads + g) * kQuads, k_norm, at, lane, p);
  for (uint d = 0; d < kPer; ++d) {
    e.k.v[d] = float4(half4(e.k.v[d]));
    e.v.v[d] = float4(half4(qkv[(kHeads + kKvHeads + g) * kQuads + 32 * d + lane]));
  }
  return e;
}

#endif  // SYDRIX_SDX_ATTENTION_TOKEN_H
