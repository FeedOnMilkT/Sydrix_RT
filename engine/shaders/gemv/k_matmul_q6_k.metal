// Y[t, n] = X[t, :] . W[n, :]  with W stored as q6_k planes (sdx-format.md §2.4): per row and per
// 256-weight super-block, ql (128 bytes, low 4 bits), qh (64 bytes, high 2 bits), scales (16 x
// int8, one per 16 weights) and d (f16). Weight = d * sc * (q - 32), exactly the GGUF Q6_K
// values. Same structure as k_matmul_f16 (one simdgroup per output row, SDX_MATMUL_TOKENS
// tokens per pass). A super-block is two 128-weight halves; in a half, index l in 0..31 holds
// weights l, l + 32, l + 64, l + 96 in ql[l], ql[l + 32] and qh[l]. Each lane takes 4
// consecutive l of one half (16 weights), so 16 lanes cover a super-block and the simdgroup
// works on two super-blocks at a time. P1 baseline; P2 tunes it.
#include <metal_stdlib>

#include "sdx_shared.h"

using namespace metal;

kernel void k_matmul_q6_k(device const float* x [[buffer(0)]], device const uchar* ql [[buffer(1)]],
                          device float* y [[buffer(2)]], constant SdxMatmulParams& p [[buffer(3)]],
                          device const uchar* qh [[buffer(4)]],
                          device const char* scales [[buffer(5)]],
                          device const half* d [[buffer(6)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * SDX_MATMUL_ROWS_PER_TG + sg;
  if (n >= p.n) {
    return;  // uniform across the simdgroup
  }
  const uint t0 = tg.y * SDX_MATMUL_TOKENS;
  const uint nt = min(uint(SDX_MATMUL_TOKENS), p.rows - t0);
  const uint nb = p.k / 256;
  device const uchar* lr = ql + (ulong)n * nb * 128;
  device const uchar* hr = qh + (ulong)n * nb * 64;
  device const char* sr = scales + (ulong)n * nb * 16;
  device const half* dr = d + (ulong)n * nb;

  const uint first = lane / 16;    // super-block parity handled by this lane
  const uint h = (lane % 16) / 8;  // half
  const uint l0 = (lane % 8) * 4;  // first l
  const uint is = l0 / 16;         // scale index within the half's group of 8

  float acc[SDX_MATMUL_TOKENS];
  for (uint t = 0; t < SDX_MATMUL_TOKENS; ++t) {
    acc[t] = 0.0f;
  }
  for (uint b = first; b < nb; b += 2) {
    device const uchar* lp = lr + b * 128 + h * 64 + l0;
    const int4 a = int4(uint4(*(device const uchar4*)lp));
    const int4 c = int4(uint4(*(device const uchar4*)(lp + 32)));
    const int4 hb = int4(uint4(*(device const uchar4*)(hr + b * 64 + h * 32 + l0)));
    device const char* sc = sr + b * 16 + h * 8 + is;
    const float db = float(dr[b]);
    // (d * sc) * q, the evaluation order of llama.cpp's dequantize_row_q6_K.
    const float4 w1 = db * float(sc[0]) * float4(((a & 0xF) | ((hb & 3) << 4)) - 32);
    const float4 w2 = db * float(sc[2]) * float4(((c & 0xF) | (((hb >> 2) & 3) << 4)) - 32);
    const float4 w3 = db * float(sc[4]) * float4(((a >> 4) | (((hb >> 4) & 3) << 4)) - 32);
    const float4 w4 = db * float(sc[6]) * float4(((c >> 4) | (((hb >> 6) & 3) << 4)) - 32);
    const uint i1 = (b * 256 + h * 128 + l0) / 4;  // float4 index of w1; w2..w4 at +8, +16, +24
    for (uint t = 0; t < SDX_MATMUL_TOKENS; ++t) {
      if (t < nt) {
        device const float4* xr = (device const float4*)(x + (ulong)(t0 + t) * p.x_stride);
        acc[t] +=
            dot(w1, xr[i1]) + dot(w2, xr[i1 + 8]) + dot(w3, xr[i1 + 16]) + dot(w4, xr[i1 + 24]);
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
