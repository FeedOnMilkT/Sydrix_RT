// Y[t, n] = X[t, :] . W[n, :]  with W stored as q4_k planes (sdx-format.md §2.4): per row and per
// 256-weight super-block, qs (128 bytes, GGML order), scales (12 bytes, 6-bit packed) and dm
// (f16 d, dmin). Weight = d * sc * q - dmin * m for its 32-weight sub-block, exactly the GGUF
// Q4_K values. Same structure as k_matmul_f16 (one simdgroup per output row,
// SDX_MATMUL_TOKENS tokens per pass); each lane reads 4 qs bytes = 8 weights of one super-block,
// so 32 lanes cover a super-block's 128 qs bytes once. P1 baseline; P2 tunes it.
#include <metal_stdlib>

#include "sdx_shared.h"
#include "sdx_specialize.h"

using namespace metal;

// get_scale_min_k4 of llama.cpp: 6-bit (scale, min) of sub-block j in 0..7.
static inline uint2 q4k_scale_min(uint j, device const uchar* q) {
  if (j < 4) {
    return uint2(q[j] & 63, q[j + 4] & 63);
  }
  return uint2((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4));
}

kernel void k_matmul_q4_k(device const float* x [[buffer(0)]], device const uchar* qs [[buffer(1)]],
                          device float* y [[buffer(2)]],
                          constant SdxMatmulParams& args [[buffer(3)]],
                          device const uchar* scales [[buffer(4)]],
                          device const half* dm [[buffer(5)]],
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
  const uint nb = p.k / 256;
  device const uchar* qr = qs + (ulong)n * nb * 128;
  device const uchar* sr = scales + (ulong)n * nb * 12;
  device const half* dr = dm + (ulong)n * nb * 2;

  // Lane -> 64-weight chunk j (sub-blocks 2j, 2j + 1) and byte b0 inside the chunk's 32 bytes:
  // low nibbles are weights 64j + b0.., high nibbles 64j + 32 + b0...
  const uint j = lane / 8;
  const uint b0 = (lane % 8) * 4;

  float acc[SDX_MATMUL_TOKENS];
  for (uint t = 0; t < SDX_MATMUL_TOKENS; ++t) {
    acc[t] = 0.0f;
  }
  for (uint b = 0; b < nb; ++b) {
    const uint4 q = uint4(*(device const uchar4*)(qr + b * 128 + 32 * j + b0));
    const uint2 sm_lo = q4k_scale_min(2 * j, sr + b * 12);
    const uint2 sm_hi = q4k_scale_min(2 * j + 1, sr + b * 12);
    const float d = float(dr[2 * b]);
    const float dmin = float(dr[2 * b + 1]);
    const float d1 = d * float(sm_lo.x), m1 = dmin * float(sm_lo.y);
    const float d2 = d * float(sm_hi.x), m2 = dmin * float(sm_hi.y);
    const float4 w_lo = float4(q & 0xF) * d1 - m1;
    const float4 w_hi = float4(q >> 4) * d2 - m2;
    const uint i_lo = (b * 256 + 64 * j + b0) / 4;  // float4 index of the low-nibble weights
    for (uint t = 0; t < SDX_MATMUL_TOKENS; ++t) {
      if (t < nt) {
        device const float4* xr = (device const float4*)(x + (ulong)(t0 + t) * p.x_stride);
        acc[t] += dot(w_lo, xr[i_lo]) + dot(w_hi, xr[i_lo + 8]);
      }
    }
  }
  for (uint t = 0; t < SDX_MATMUL_TOKENS; ++t) {
    const float s = simd_sum(acc[t]);
    if (lane == 0 && t < nt) {
      y[(ulong)(t0 + t) * p.y_stride + n] = s;
    }
  }
}
