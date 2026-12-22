// Y[t, n] = X[t, :] . W[n, :]  with W stored as q8_0 planes (sdx-format.md §2.4): int8 qs [N, K]
// and f16 scales [N, K / 32]; w = scale * q, exactly the GGUF Q8_0 values. Same structure as
// k_matmul_f16 (one simdgroup per output row, SDX_MATMUL_TOKENS tokens per pass); each lane
// reads 4 weights at a time, all inside one 32-wide scale group. P1 baseline; P2 tunes it.
#include <metal_stdlib>

#include "sdx_shared.h"
#include "sdx_specialize.h"

using namespace metal;

kernel void k_matmul_q8_0(device const float* x [[buffer(0)]], device const char* qs [[buffer(1)]],
                          device float* y [[buffer(2)]],
                          constant SdxMatmulParams& args [[buffer(3)]],
                          device const half* scales [[buffer(4)]],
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
  device const char4* wr = (device const char4*)(qs + (ulong)n * p.k);
  device const half* sr = scales + (ulong)n * (p.k / 32);

  float acc[SDX_MATMUL_TOKENS];
  for (uint j = 0; j < SDX_MATMUL_TOKENS; ++j) {
    acc[j] = 0.0f;
  }
  for (uint i = lane; i < k4; i += 32) {
    const float4 wv = float4(wr[i]) * float(sr[i / 8]);  // 8 char4 per 32-wide group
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
