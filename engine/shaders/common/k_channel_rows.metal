// Hand-over between the engine's activations (f32, one row per token) and the Neural Engine's
// surfaces (f16, one row per channel). One thread per value; gid = (token, channel).
#include <metal_stdlib>

#include "sdx_shared.h"

using namespace metal;

// y[c, t] = x[t, c]
kernel void k_to_channel_rows(device const float* x [[buffer(0)]], device half* y [[buffer(1)]],
                              constant SdxChannelRowsParams& p [[buffer(2)]],
                              uint2 gid [[thread_position_in_grid]]) {
  y[gid.y * p.stride + gid.x] = half(x[gid.x * p.x_stride + gid.y]);
}

// x[t, c] = y[c, t]
kernel void k_from_channel_rows(device float* x [[buffer(0)]], device const half* y [[buffer(1)]],
                                constant SdxChannelRowsParams& p [[buffer(2)]],
                                uint2 gid [[thread_position_in_grid]]) {
  x[gid.x * p.x_stride + gid.y] = float(y[gid.y * p.stride + gid.x]);
}

// x[t, c] += y[c, t]
kernel void k_add_channel_rows(device float* x [[buffer(0)]], device const half* y [[buffer(1)]],
                               constant SdxChannelRowsParams& p [[buffer(2)]],
                               uint2 gid [[thread_position_in_grid]]) {
  x[gid.x * p.x_stride + gid.y] += float(y[gid.y * p.stride + gid.x]);
}
