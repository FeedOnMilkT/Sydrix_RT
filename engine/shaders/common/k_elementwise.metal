// Small elementwise kernels: residual add, bias add, gates and other activations. Activations are
// f32, matmul inputs of one or two tokens half (sdx_half_input.h).
#include <metal_stdlib>

#include "sdx_half_input.h"
#include "sdx_math.h"
#include "sdx_shared.h"

using namespace metal;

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
  store_input(out, (ulong)t * p.out_stride + i, silu(g) * u);
}

// out = max(x, 0)^2, a matmul input. Grid = (width, rows) threads. `out` may be `x` if it is f32.
kernel void k_relu2(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                    uint2 gid [[thread_position_in_grid]], uint2 grid [[threads_per_grid]]) {
  const ulong at = (ulong)gid.y * grid.x + gid.x;
  const float v = max(x[at], 0.0f);
  store_input(out, at, v * v);
}

// In place on x, a matmul input. Grid = (width, rows) threads.
kernel void k_sigmoid_gate(device float* x [[buffer(0)]], device const float* gate [[buffer(1)]],
                           constant SdxGateParams& p [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
  const ulong at = (ulong)gid.y * p.width + gid.x;
  const float g = sigmoid(gate[(ulong)gid.y * p.gate_stride + gid.x]);
  if (kHalfInput) {
    ((device half*)x)[at] *= half(g);
  } else {
    x[at] *= g;
  }
}
