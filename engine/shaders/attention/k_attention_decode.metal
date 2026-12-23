// Causal GQA attention for few query tokens (decode, M = 1..8) over the f16 cache laid out
// [n_kv_heads, capacity, head_dim], position p in slot p % capacity; q is f32, out a matmul input
// (sdx_half_input.h). Grid = (n_heads, query tokens); threadgroup = S x 32 threads for one query
// head. Simdgroup s scans keys s, s + S, s + 2S, ... with its own online softmax and the S partial
// results are merged in threadgroup memory. A lane holds head_dim / 32 consecutive dims, so a
// simdgroup reads each K and V row as one contiguous run. Same scheme as MLX sdpa_vector
// (sdpa_vector.h @ b38ebf45).
//
// The head geometry is compiled in (one pipeline per ExecutionPlan::head_shapes entry): the strides
// fold into the addressing and only one of the two attend() variants is left.
#include <metal_stdlib>

#include "sdx_half_input.h"
#include "sdx_shared.h"

using namespace metal;

constant constexpr float kNegLarge = -1.0e30f;  // finite "-inf": fast-math leaves inf undefined
constant constexpr uint kMaxPerLane = SDX_MAX_HEAD_DIM / 32;
constant constexpr uint kMaxSgs = 32;

constant uint kHeads [[function_constant(SDX_FC_ATTN_HEADS)]];
constant uint kKvHeads [[function_constant(SDX_FC_ATTN_KV_HEADS)]];
constant uint kHeadDim [[function_constant(SDX_FC_ATTN_HEAD_DIM)]];
constant uint kQueriesPerKv = kHeads / kKvHeads;
constant uint kOutStride = kHeads * kHeadDim;                   // row of attention outputs
constant uint kQkvStride = (kHeads + 2 * kKvHeads) * kHeadDim;  // fused QKV row

inline float dot_lane(float a, float b) { return a * b; }
inline float dot_lane(float4 a, float4 b) { return dot(a, b); }

// One threadgroup. A lane owns n values of type F (float or float4, H in the cache); MaxN is the
// compile-time bound of n.
template <typename F, typename H, uint MaxN>
void attend(device const float* qkv, device const half* k_cache, device const half* v_cache,
            device float* out, constant SdxAttentionParams& p, threadgroup float* part_out,
            threadgroup float* part_max, threadgroup float* part_sum, uint2 tg, uint sgs, uint sg,
            uint lane) {
  constexpr uint kWidth = sizeof(H) / sizeof(half);
  const uint h = tg.x;
  const uint t = tg.y;
  const uint g = h / kQueriesPerKv;
  const uint last = p.pos0 + t;
  const uint begin = last + 1 - min(last + 1, p.window);  // attends keys [begin, last]
  const uint n = MaxN == 1 ? 1 : kHeadDim / (32 * kWidth);
  const uint first_dim = lane * n * kWidth;

  F q[MaxN];
  F acc[MaxN];
  device const F* qr =
      (device const F*)(qkv + (ulong)t * kQkvStride + (ulong)h * kHeadDim + first_dim);
  for (uint d = 0; d < n; ++d) {
    q[d] = qr[d] * p.scale;
    acc[d] = F(0.0f);
  }

  uint slot = (begin + sg) % p.capacity;
  const ulong at = ((ulong)g * p.capacity + slot) * kHeadDim + first_dim;
  device const H* kr = (device const H*)(k_cache + at);
  device const H* vr = (device const H*)(v_cache + at);
  const uint step = sgs * kHeadDim / kWidth;
  const ulong ring = (ulong)p.capacity * kHeadDim / kWidth;
  float m = kNegLarge;
  float l = 0.0f;
  for (uint j = begin + sg; j <= last; j += sgs) {
    float s = 0.0f;
    for (uint d = 0; d < n; ++d) {
      s += dot_lane(q[d], F(kr[d]));
    }
    s = simd_sum(s);
    const float m_new = max(m, s);
    const float corr = exp(m - m_new);
    const float pj = exp(s - m_new);
    l = l * corr + pj;
    for (uint d = 0; d < n; ++d) {
      acc[d] = acc[d] * corr + pj * F(vr[d]);
    }
    m = m_new;
    slot += sgs;
    kr += step;
    vr += step;
    if (slot >= p.capacity) {
      slot -= p.capacity;
      kr -= ring;
      vr -= ring;
    }
  }

  if (lane == 0) {
    part_max[sg] = m;
    part_sum[sg] = l;
  }
  threadgroup F* mine = (threadgroup F*)(part_out + sg * kHeadDim + first_dim);
  for (uint d = 0; d < n; ++d) {
    mine[d] = acc[d];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) {
    return;
  }
  float m_all = kNegLarge;
  for (uint s = 0; s < sgs; ++s) {
    m_all = max(m_all, part_max[s]);
  }
  float l_all = 0.0f;
  for (uint d = 0; d < n; ++d) {
    acc[d] = F(0.0f);
  }
  for (uint s = 0; s < sgs; ++s) {
    const float w = exp(part_max[s] - m_all);  // 0 for simdgroups without keys
    l_all += w * part_sum[s];
    threadgroup const F* part = (threadgroup const F*)(part_out + s * kHeadDim + first_dim);
    for (uint d = 0; d < n; ++d) {
      acc[d] += w * part[d];
    }
  }
  const ulong o = ((ulong)t * kOutStride + (ulong)h * kHeadDim + first_dim) / kWidth;
  for (uint d = 0; d < n; ++d) {
    store_input((device F*)out, o + d, acc[d] / l_all);
  }
}

kernel void k_attention_decode(
    device const float* qkv [[buffer(0)]], device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]], device float* out [[buffer(3)]],
    constant SdxAttentionParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sgs [[simdgroups_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  // float4: attend() reads it through vector pointers.
  threadgroup float4 part_out[SDX_ATTN_MERGE_FLOATS / 4];
  threadgroup float part_max[kMaxSgs];
  threadgroup float part_sum[kMaxSgs];
  threadgroup float* po = (threadgroup float*)part_out;
  if (kHeadDim == 128) {
    attend<float4, half4, 1>(qkv, k_cache, v_cache, out, p, po, part_max, part_sum, tg, sgs, sg,
                             lane);
  } else {
    attend<float, half, kMaxPerLane>(qkv, k_cache, v_cache, out, p, po, part_max, part_sum, tg, sgs,
                                     sg, lane);
  }
}
