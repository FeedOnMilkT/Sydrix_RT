// Everything between the QKV projection and attention, in one dispatch: optional per-head RMSNorm
// and rotary embedding of every Q and K head of fused QKV rows, and the KV cache store.
//
// Grid = (n_heads + n_kv_heads, rows); one simdgroup per head of one token, each lane owns every
// 32nd float4 of the head. Q heads are written back in place; K heads go to the f16 cache only
// (attention reads K from there), and the group of K head g also stores V head g. Four separate
// dispatches would spend ~5 us each on launch and barrier for almost no arithmetic (ADR-008 ⑥).
//
// inv_freq[i] = theta^(-2i / rotary_dim) comes from the host in f32 (same as the HF reference);
// the angle is pos * inv_freq in f32. head_dim is a multiple of 32, at most SDX_MAX_HEAD_DIM.
// Cache layout [n_kv_heads, capacity, head_dim], position p in slot p % capacity.
#include <metal_stdlib>

#include "sdx_params_attention.h"
#include "sdx_shared.h"

using namespace metal;

// Dim d of the rotated head. neox pairs (i, i + rotary_dim / 2), otherwise GPT-J (2i, 2i + 1).
static inline float rotated(threadgroup const float* v, uint d, float pos,
                            device const float* inv_freq, constant SdxQkPrepParams& p) {
  if (d >= p.rotary_dim) {
    return v[d];
  }
  const uint half_rot = p.rotary_dim / 2;
  const bool first = p.neox != 0 ? d < half_rot : (d & 1) == 0;
  const uint pair = p.neox != 0 ? (first ? d : d - half_rot) : d / 2;
  const uint other = p.neox != 0 ? (first ? d + half_rot : d - half_rot) : (d ^ 1);
  const float angle = pos * inv_freq[pair];
  const float c = precise::cos(angle);
  const float s = precise::sin(angle);
  return first ? v[d] * c - v[other] * s : v[d] * c + v[other] * s;
}

kernel void k_qk_prep(device float4* qkv [[buffer(0)]], device const float4* q_norm [[buffer(1)]],
                      device const float4* k_norm [[buffer(2)]],
                      device const float* inv_freq [[buffer(3)]],
                      device half4* k_cache [[buffer(4)]], device half4* v_cache [[buffer(5)]],
                      constant SdxQkPrepParams& p [[buffer(6)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 head[SDX_MAX_HEAD_DIM / 4];
  const uint h = tg.x;
  const uint t = tg.y;
  const bool is_k = h >= p.n_heads;
  const uint n = p.head_dim / 4;
  device float4* row = qkv + (ulong)t * (p.stride / 4);
  device float4* src = row + h * n;  // K heads follow the Q heads

  float scale = 1.0f;
  if (p.qk_norm != 0) {
    float ss = 0.0f;
    for (uint i = lane; i < n; i += 32) {
      const float4 v = src[i];
      ss += dot(v, v);
    }
    scale = precise::rsqrt(simd_sum(ss) / float(p.head_dim) + p.eps);
  }
  for (uint i = lane; i < n; i += 32) {
    float4 v = src[i];
    if (p.qk_norm != 0) {
      v = v * scale * ((is_k ? k_norm[i] : q_norm[i]) + p.offset);
    }
    head[i] = v;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const float pos = float(p.pos0 + t);
  threadgroup const float* v = (threadgroup const float*)head;
  const uint g = h - p.n_heads;  // KV head, when is_k
  const ulong slot = ((ulong)g * p.capacity + (p.pos0 + t) % p.capacity) * n;
  for (uint i = lane; i < n; i += 32) {
    const float4 r =
        float4(rotated(v, 4 * i, pos, inv_freq, p), rotated(v, 4 * i + 1, pos, inv_freq, p),
               rotated(v, 4 * i + 2, pos, inv_freq, p), rotated(v, 4 * i + 3, pos, inv_freq, p));
    if (is_k) {
      k_cache[slot + i] = half4(r);
      v_cache[slot + i] = half4(src[p.n_kv_heads * n + i]);
    } else {
      src[i] = r;
    }
  }
}
