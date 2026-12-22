// KV-cache store and causal GQA attention over an f16 cache laid out [n_kv_heads, max_ctx,
// head_dim]. k_attention: one simdgroup per (query token, head); keys are scanned in blocks of 32
// (one per lane) with an online softmax, and each lane accumulates head_dim / 32 output values. P1
// baseline for both prefill and decode; flash-style tiling comes in P2.
#include <metal_stdlib>

#include "sdx_shared.h"

using namespace metal;

kernel void k_kv_store(device const float* qkv [[buffer(0)]], device half* k_cache [[buffer(1)]],
                       device half* v_cache [[buffer(2)]],
                       constant SdxKvStoreParams& p [[buffer(3)]],
                       uint3 gid [[thread_position_in_grid]]) {
  const uint d = gid.x;
  const uint g = gid.y;
  const uint t = gid.z;
  if (d >= p.head_dim || g >= p.n_kv_heads || t >= p.rows) {
    return;
  }
  device const float* src = qkv + (ulong)t * p.stride + (ulong)g * p.head_dim + d;
  const ulong dst = ((ulong)g * p.max_ctx + p.pos0 + t) * p.head_dim + d;
  k_cache[dst] = half(src[p.k_offset]);
  v_cache[dst] = half(src[p.v_offset]);
}

constant constexpr float kNegLarge = -1.0e30f;  // finite "-inf": fast-math leaves inf undefined
constant constexpr uint kMaxPerLane = SDX_MAX_HEAD_DIM / 32;

kernel void k_attention(device const float* qkv [[buffer(0)]],
                        device const half* k_cache [[buffer(1)]],
                        device const half* v_cache [[buffer(2)]], device float* out [[buffer(3)]],
                        constant SdxAttentionParams& p [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float qs[SDX_MAX_HEAD_DIM];
  const uint h = tg.x;
  const uint t = tg.y;
  const uint g = h / (p.n_heads / p.n_kv_heads);
  const uint last = p.pos0 + t;  // attends keys [kv_begin, last]

  device const float* q = qkv + (ulong)t * p.q_stride + (ulong)h * p.head_dim;
  for (uint d = lane; d < p.head_dim; d += 32) {
    qs[d] = q[d] * p.scale;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint per_lane = p.head_dim / 32;
  const uint d4n = p.head_dim / 4;
  threadgroup const float4* q4 = (threadgroup const float4*)qs;
  device const half* kb = k_cache + (ulong)g * p.max_ctx * p.head_dim;
  device const half* vb = v_cache + (ulong)g * p.max_ctx * p.head_dim;

  float m = kNegLarge;
  float l = 0.0f;
  float acc[kMaxPerLane];
  for (uint d = 0; d < kMaxPerLane; ++d) {
    acc[d] = 0.0f;
  }

  for (uint j0 = p.kv_begin; j0 <= last; j0 += 32) {
    const uint j = j0 + lane;
    const bool valid = j <= last;
    float s = kNegLarge;
    if (valid) {
      device const half4* kr = (device const half4*)(kb + (ulong)j * p.head_dim);
      float dv = 0.0f;
      for (uint d4 = 0; d4 < d4n; ++d4) {
        dv += dot(q4[d4], float4(kr[d4]));
      }
      s = dv;
    }
    const float m_new = max(m, simd_max(s));
    const float corr = exp(m - m_new);
    const float pj = valid ? exp(s - m_new) : 0.0f;
    l = l * corr + simd_sum(pj);
    for (uint d = 0; d < kMaxPerLane; ++d) {
      acc[d] *= corr;
    }
    const uint nj = min(32u, last + 1 - j0);
    for (uint jj = 0; jj < nj; ++jj) {
      const float pjj = simd_shuffle(pj, ushort(jj));
      device const half* vr = vb + (ulong)(j0 + jj) * p.head_dim + lane;
      for (uint d = 0; d < kMaxPerLane; ++d) {
        if (d < per_lane) {
          acc[d] += pjj * float(vr[32 * d]);
        }
      }
    }
    m = m_new;
  }

  device float* o = out + (ulong)t * p.out_stride + (ulong)h * p.head_dim + lane;
  const float inv_l = 1.0f / l;
  for (uint d = 0; d < kMaxPerLane; ++d) {
    if (d < per_lane) {
      o[32 * d] = acc[d] * inv_l;
    }
  }
}
