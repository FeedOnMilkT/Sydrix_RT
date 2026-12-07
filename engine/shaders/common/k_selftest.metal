// Smoke-test kernel used by sdx_runtime_selftest(). Layout: three contiguous f32 arrays, 1D grid.
#include <metal_stdlib>
#include "sdx_shared.h"

using namespace metal;

kernel void k_add_f32(device const float* a [[buffer(0)]],
                      device const float* b [[buffer(1)]],
                      device float* out [[buffer(2)]],
                      constant SdxAddParams& params [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
  if (gid < params.n) {
    out[gid] = a[gid] + b[gid];
  }
}
