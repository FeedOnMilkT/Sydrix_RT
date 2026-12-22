// RMSNorm over rows of f32 activations, width a multiple of 4; one threadgroup per row, of 32 to
// SDX_NORM_THREADS threads, each owning every T-th float4. Also used for the per-head QK norm
// (rows = tokens x heads, addressed via rows_per_group).
#include <metal_stdlib>

#include "sdx_shared.h"

using namespace metal;

kernel void k_rmsnorm(device const float4* x [[buffer(0)]], device const float4* w [[buffer(1)]],
                      device float4* y [[buffer(2)]], constant SdxRmsNormParams& p [[buffer(3)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint threads [[threads_per_threadgroup]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sgs [[simdgroups_per_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float partial[SDX_NORM_THREADS / 32];
  const ulong base = ((ulong)(row / p.rows_per_group) * p.group_stride +
                      (ulong)(row % p.rows_per_group) * p.row_stride) /
                     4;
  const uint n = p.width / 4;
  float ss = 0.0f;
  for (uint i = tid; i < n; i += threads) {
    const float4 v = x[base + i];
    ss += dot(v, v);
  }
  float total = simd_sum(ss);
  if (sgs > 1) {
    if (lane == 0) {
      partial[sg] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = 0.0f;
    for (uint s = 0; s < sgs; ++s) {
      total += partial[s];
    }
  }
  const float inv = precise::rsqrt(total / float(p.width) + p.eps);
  for (uint i = tid; i < n; i += threads) {
    y[base + i] = x[base + i] * inv * (w[i] + p.offset);
  }
}
