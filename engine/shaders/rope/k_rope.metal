// Rotary position embedding, in place on fused QKV rows. inv_freq[i] = theta^(-2i / rotary_dim)
// is computed on the host in f32 (same as the HF reference); the angle is pos * inv_freq in f32.
#include <metal_stdlib>

#include "sdx_shared.h"

using namespace metal;

kernel void k_rope(device float* qk [[buffer(0)]], device const float* inv_freq [[buffer(1)]],
                   constant SdxRopeParams& p [[buffer(2)]], uint3 gid [[thread_position_in_grid]]) {
  const uint i = gid.x;
  const uint h = gid.y;
  const uint t = gid.z;
  const uint half_rot = p.rotary_dim / 2;
  if (i >= half_rot || h >= p.n_heads || t >= p.rows) {
    return;
  }
  const float angle = float(p.pos0 + t) * inv_freq[i];
  const float c = precise::cos(angle);
  const float s = precise::sin(angle);
  device float* v = qk + (ulong)t * p.stride + (ulong)h * p.head_dim;
  const uint a = p.neox != 0 ? i : 2 * i;
  const uint b = p.neox != 0 ? i + half_rot : 2 * i + 1;
  const float x1 = v[a];
  const float x2 = v[b];
  v[a] = x1 * c - x2 * s;
  v[b] = x2 * c + x1 * s;
}
