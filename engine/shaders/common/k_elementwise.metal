// Small elementwise kernels of the P1 forward pass: embedding gather (f16 / q8_0 / q4_k / q6_k),
// residual add, bias add, SwiGLU. All activations are f32.
#include <metal_stdlib>

#include "sdx_shared.h"

using namespace metal;

kernel void k_embed_f16(device const int* tokens [[buffer(0)]],
                        device const half* table [[buffer(1)]], device float* out [[buffer(2)]],
                        constant SdxEmbedParams& p [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const uint i = gid.x;
  const uint t = gid.y;
  if (i >= p.width || t >= p.rows) {
    return;
  }
  out[(ulong)t * p.width + i] = float(table[(ulong)tokens[t] * p.width + i]);
}

// Embedding gather from a q8_0 table (qs [vocab, width] int8, scales [vocab, width / 32] f16).
kernel void k_embed_q8_0(device const int* tokens [[buffer(0)]],
                         device const char* qs [[buffer(1)]], device float* out [[buffer(2)]],
                         constant SdxEmbedParams& p [[buffer(3)]],
                         device const half* scales [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]]) {
  const uint i = gid.x;
  const uint t = gid.y;
  if (i >= p.width || t >= p.rows) {
    return;
  }
  const ulong row = (ulong)tokens[t];
  out[(ulong)t * p.width + i] =
      float(qs[row * p.width + i]) * float(scales[row * (p.width / 32) + i / 32]);
}

// Embedding gather from a q4_k table (planes qs / scales / dm, see k_matmul_q4_k.metal).
kernel void k_embed_q4_k(device const int* tokens [[buffer(0)]],
                         device const uchar* qs [[buffer(1)]], device float* out [[buffer(2)]],
                         constant SdxEmbedParams& p [[buffer(3)]],
                         device const uchar* scales [[buffer(4)]],
                         device const half* dm [[buffer(5)]],
                         uint2 gid [[thread_position_in_grid]]) {
  const uint i = gid.x;
  const uint t = gid.y;
  if (i >= p.width || t >= p.rows) {
    return;
  }
  const ulong blk = (ulong)tokens[t] * (p.width / 256) + i / 256;  // super-block in the table
  const uint w = i % 256;
  const uint j = w / 64;  // 64-weight chunk: low nibbles first 32, high nibbles last 32
  const uint pos = w % 64;
  const uchar byte = qs[blk * 128 + 32 * j + pos % 32];
  const uint q = pos < 32 ? (byte & 0xF) : (byte >> 4);
  device const uchar* sc = scales + blk * 12;
  const uint sb = w / 32;
  uint s, m;
  if (sb < 4) {
    s = sc[sb] & 63;
    m = sc[sb + 4] & 63;
  } else {
    s = (sc[sb + 4] & 0xF) | ((sc[sb - 4] >> 6) << 4);
    m = (sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4);
  }
  const float d = float(dm[2 * blk]) * float(s);
  const float mn = float(dm[2 * blk + 1]) * float(m);
  out[(ulong)t * p.width + i] = d * float(q) - mn;
}

// Embedding gather from a q6_k table (planes ql / qh / scales / d, see k_matmul_q6_k.metal).
kernel void k_embed_q6_k(device const int* tokens [[buffer(0)]],
                         device const uchar* ql [[buffer(1)]], device float* out [[buffer(2)]],
                         constant SdxEmbedParams& p [[buffer(3)]],
                         device const uchar* qh [[buffer(4)]],
                         device const char* scales [[buffer(5)]],
                         device const half* d [[buffer(6)]],
                         uint2 gid [[thread_position_in_grid]]) {
  const uint i = gid.x;
  const uint t = gid.y;
  if (i >= p.width || t >= p.rows) {
    return;
  }
  const ulong blk = (ulong)tokens[t] * (p.width / 256) + i / 256;
  const uint w = i % 256;
  const uint h = w / 128;         // half
  const uint k = (w % 128) / 32;  // which of the 4 weights sharing ql / qh bytes
  const uint l = w % 32;
  const uchar lo = ql[blk * 128 + h * 64 + l + (k & 1) * 32];
  const uint nib = k < 2 ? (lo & 0xF) : (lo >> 4);
  const uint hi = (qh[blk * 64 + h * 32 + l] >> (2 * k)) & 3;
  const int q = int(nib | (hi << 4)) - 32;
  const float sc = float(scales[blk * 16 + h * 8 + l / 16 + 2 * k]);
  out[(ulong)t * p.width + i] = float(d[blk]) * sc * float(q);
}

// x += y
kernel void k_add_inplace_f32(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                              constant SdxAddParams& p [[buffer(2)]],
                              uint gid [[thread_position_in_grid]]) {
  if (gid < p.n) {
    x[gid] += y[gid];
  }
}

kernel void k_add_bias_f32(device float* x [[buffer(0)]], device const float* b [[buffer(1)]],
                           constant SdxBiasParams& p [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
  if (gid.x < p.width && gid.y < p.rows) {
    x[(ulong)gid.y * p.stride + gid.x] += b[gid.x];
  }
}

kernel void k_swiglu_f32(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                         constant SdxSwigluParams& p [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
  const uint i = gid.x;
  const uint t = gid.y;
  if (i >= p.width || t >= p.rows) {
    return;
  }
  device const float* row = in + (ulong)t * p.in_stride;
  const float g = row[i];
  const float u = row[p.width + i];
  const float silu = g / (1.0f + exp(min(-g, 80.0f)));  // clamp: no inf under fast-math
  out[(ulong)t * p.out_stride + i] = silu * u;
}
