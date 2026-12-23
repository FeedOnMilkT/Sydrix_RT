// RMSNorm over contiguous rows of f32 activations, width a multiple of 4; one threadgroup per row,
// of 32 to SDX_NORM_THREADS threads, each owning every T-th float4.
//   k_rmsnorm      y = norm(x)
//   k_add_rmsnorm  x += delta, y = norm(x): the residual add of a sub-block and the pre-norm of
//                  the next one in a single dispatch (ADR-008 ⑥).
// y is a matmul input (sdx_half_input.h).
#include <metal_stdlib>

#include "sdx_half_input.h"
#include "sdx_shared.h"

using namespace metal;

template <bool kAdd>
static inline void rmsnorm_row(device float4* x, device const float4* w, device float4* y,
                               device const float4* delta, constant SdxRmsNormParams& p,
                               threadgroup float* partial, uint row, uint threads, uint tid,
                               uint sgs, uint sg, uint lane) {
  const uint n = p.width / 4;
  const ulong base = (ulong)row * n;
  float ss = 0.0f;
  for (uint i = tid; i < n; i += threads) {
    float4 v = x[base + i];
    if (kAdd) {
      v += delta[base + i];
      x[base + i] = v;
    }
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
  for (uint i = tid; i < n; i += threads) {  // x: this thread's own writes
    store_input(y, base + i, x[base + i] * inv * (w[i] + p.offset));
  }
}

#define SDX_NORM_THREAD_ARGS                                                             \
  uint row [[threadgroup_position_in_grid]], uint threads [[threads_per_threadgroup]],   \
      uint tid [[thread_index_in_threadgroup]], uint sgs [[simdgroups_per_threadgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

kernel void k_rmsnorm(device float4* x [[buffer(0)]], device const float4* w [[buffer(1)]],
                      device float4* y [[buffer(2)]], constant SdxRmsNormParams& p [[buffer(3)]],
                      SDX_NORM_THREAD_ARGS) {
  threadgroup float partial[SDX_NORM_THREADS / 32];
  rmsnorm_row<false>(x, w, y, x, p, partial, row, threads, tid, sgs, sg, lane);
}

kernel void k_add_rmsnorm(device float4* x [[buffer(0)]], device const float4* w [[buffer(1)]],
                          device float4* y [[buffer(2)]],
                          constant SdxRmsNormParams& p [[buffer(3)]],
                          device const float4* delta [[buffer(4)]], SDX_NORM_THREAD_ARGS) {
  threadgroup float partial[SDX_NORM_THREADS / 32];
  rmsnorm_row<true>(x, w, y, delta, p, partial, row, threads, tid, sgs, sg, lane);
}
