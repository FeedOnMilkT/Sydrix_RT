// Embedding gather: out[t, :] = table[tokens[t], :] as f32, for every matrix dtype. Each thread
// dequantizes 16 consecutive weights with the functions the GEMM uses (sdx_dequant.h).
#include <metal_stdlib>

#include "sdx_dequant.h"
#include "sdx_shared.h"

using namespace metal;

// Weights k0 .. k0 + 15 of a row; the end of a row whose width is not a multiple of 16 (f16 only)
// is cut off.
static inline void store16(device float* out, constant SdxEmbedParams& p, uint2 gid, float4x4 w) {
  const uint k0 = gid.x * 16;
  device float4* row = (device float4*)(out + (ulong)gid.y * p.width);
  for (uint j = 0; j < 4 && k0 + 4 * j < p.width; ++j) {
    row[k0 / 4 + j] = w[j];
  }
}

kernel void k_embed_f16(device const int* tokens [[buffer(0)]],
                        device const half* table [[buffer(1)]], device float* out [[buffer(2)]],
                        constant SdxEmbedParams& p [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const ulong row = (ulong)tokens[gid.y];
  store16(out, p, gid, sdx_dequant_f16<float>(table + row * p.width, gid.x * 16, p.width));
}

kernel void k_embed_q8_0(device const int* tokens [[buffer(0)]],
                         device const char* qs [[buffer(1)]], device float* out [[buffer(2)]],
                         constant SdxEmbedParams& p [[buffer(3)]],
                         device const half* scales [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]]) {
  const ulong row = (ulong)tokens[gid.y];
  store16(out, p, gid,
          sdx_dequant_q8_0<float>(qs + row * p.width, scales + row * (p.width / 32), gid.x * 16));
}

kernel void k_embed_q5_0(device const int* tokens [[buffer(0)]],
                         device const uchar* qs [[buffer(1)]], device float* out [[buffer(2)]],
                         constant SdxEmbedParams& p [[buffer(3)]],
                         device const ushort* qh [[buffer(4)]],
                         device const half* scales [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
  const ulong g = (ulong)tokens[gid.y] * (p.width / 32);  // first group of the row
  store16(out, p, gid, sdx_dequant_q5_0<float>(qs + g * 16, qh + g * 2, scales + g, gid.x * 16));
}

kernel void k_embed_q4_k(device const int* tokens [[buffer(0)]],
                         device const uchar* qs [[buffer(1)]], device float* out [[buffer(2)]],
                         constant SdxEmbedParams& p [[buffer(3)]],
                         device const uchar* scales [[buffer(4)]],
                         device const half* dm [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
  const ulong b = (ulong)tokens[gid.y] * (p.width / 256);  // first super-block of the row
  store16(out, p, gid,
          sdx_dequant_q4_k<float>(qs + b * 128, scales + b * 12, dm + b * 2, gid.x * 16));
}

kernel void k_embed_q5_k(device const int* tokens [[buffer(0)]],
                         device const uchar* qs [[buffer(1)]], device float* out [[buffer(2)]],
                         constant SdxEmbedParams& p [[buffer(3)]],
                         device const uchar* qh [[buffer(4)]],
                         device const uchar* scales [[buffer(5)]],
                         device const half* dm [[buffer(6)]],
                         uint2 gid [[thread_position_in_grid]]) {
  const ulong b = (ulong)tokens[gid.y] * (p.width / 256);
  store16(out, p, gid,
          sdx_dequant_q5_k<float>(qs + b * 128, qh + b * 32, scales + b * 12, dm + b * 2,
                                  gid.x * 16));
}

kernel void k_embed_q6_k(device const int* tokens [[buffer(0)]],
                         device const uchar* ql [[buffer(1)]], device float* out [[buffer(2)]],
                         constant SdxEmbedParams& p [[buffer(3)]],
                         device const uchar* qh [[buffer(4)]],
                         device const char* scales [[buffer(5)]],
                         device const half* d [[buffer(6)]],
                         uint2 gid [[thread_position_in_grid]]) {
  const ulong b = (ulong)tokens[gid.y] * (p.width / 256);
  store16(out, p, gid,
          sdx_dequant_q6_k<float>(ql + b * 128, qh + b * 64, scales + b * 16, d + b, gid.x * 16));
}
