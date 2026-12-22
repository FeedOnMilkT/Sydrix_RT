// Y[t, n] = X[t, :] . W[n, :]  with f32 activations, f16 weights [N, K] row-major, f32 accumulate.
// One simdgroup per output row; each pass covers SDX_MATMUL_TOKENS tokens so W is read once per
// 8 tokens (decode uses 1 of the 8 slots). P1 baseline; tuned GEMV/GEMM kernels come in P2.
#include <metal_stdlib>

#include "sdx_shared.h"
#include "sdx_specialize.h"

using namespace metal;

kernel void k_matmul_f16(device const float* x [[buffer(0)]], device const half* w [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant SdxMatmulParams& args [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const SdxMatmulParams p = sdx_specialized(args);
  const uint n = tg.x * SDX_MATMUL_ROWS_PER_TG + sg;
  if (n >= p.n) {
    return;  // uniform across the simdgroup
  }
  const uint t0 = tg.y * SDX_MATMUL_TOKENS;
  const uint nt = min(uint(SDX_MATMUL_TOKENS), p.rows - t0);
  const uint k4 = p.k / 4;
  device const half4* wr = (device const half4*)(w + (ulong)n * p.k);

  float acc[SDX_MATMUL_TOKENS];
  for (uint j = 0; j < SDX_MATMUL_TOKENS; ++j) {
    acc[j] = 0.0f;
  }
  for (uint i = lane; i < k4; i += 32) {
    const float4 wv = float4(wr[i]);
    for (uint j = 0; j < SDX_MATMUL_TOKENS; ++j) {
      if (j < nt) {
        device const float4* xr = (device const float4*)(x + (ulong)(t0 + j) * p.x_stride);
        acc[j] += dot(wv, xr[i]);
      }
    }
  }
  for (uint j = 0; j < SDX_MATMUL_TOKENS; ++j) {
    const float s = simd_sum(acc[j]);
    if (lane == 0 && j < nt) {
      y[(ulong)(t0 + j) * p.y_stride + n] = s;
    }
  }
}
