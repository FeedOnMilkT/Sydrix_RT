// Small elementwise kernels of the P1 forward pass: embedding gather, residual add, bias add,
// SwiGLU. All activations are f32.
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
