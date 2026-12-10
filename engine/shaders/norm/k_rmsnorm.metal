// RMSNorm over rows of f32 activations; one threadgroup (SDX_NORM_THREADS) per row. Also used
// for the per-head QK norm (rows = tokens x heads, addressed via rows_per_group).
#include <metal_stdlib>

#include "sdx_shared.h"

using namespace metal;

kernel void k_rmsnorm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                      device float* y [[buffer(2)]], constant SdxRmsNormParams& p [[buffer(3)]],
                      uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float partial[SDX_NORM_THREADS / 32];
  const ulong base = (ulong)(row / p.rows_per_group) * p.group_stride +
                     (ulong)(row % p.rows_per_group) * p.row_stride;
  float ss = 0.0f;
  for (uint i = tid; i < p.width; i += SDX_NORM_THREADS) {
    const float v = x[base + i];
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) {
    partial[sg] = ss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0; s < SDX_NORM_THREADS / 32; ++s) {
    total += partial[s];
  }
  const float inv = precise::rsqrt(total / float(p.width) + p.eps);
  for (uint i = tid; i < p.width; i += SDX_NORM_THREADS) {
    y[base + i] = x[base + i] * inv * (w[i] + p.offset);
  }
}
