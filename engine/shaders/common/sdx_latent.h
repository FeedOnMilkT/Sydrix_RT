// What the kernels of gated multi-head latent attention have in common (k_latent*.metal).
#ifndef SYDRIX_SDX_LATENT_H
#define SYDRIX_SDX_LATENT_H

#include <metal_stdlib>

#include "sdx_params_latent.h"
#include "sdx_shared.h"

using namespace metal;

// A projected row: query latent, key latent, rotary key, a gate per head.
static inline uint down_width(constant SdxLatentParams& p) {
  return p.q_rank + p.kv_rank + p.rotary_dim + p.n_heads;
}

// `row` = token * n_heads + head.
static inline float gate_of(device const float* down, uint row, constant SdxLatentParams& p) {
  const float g = down[(ulong)(row / p.n_heads + 1) * down_width(p) - p.n_heads + row % p.n_heads];
  return 1.0f / (1.0f + exp(min(-g, 80.0f)));
}

// The two dims of rotary pair i, and dim d of a rotated vector x.
static inline uint2 pair_dims(uint i, constant SdxLatentParams& p) {
  return p.neox != 0 ? uint2(i, i + p.rotary_dim / 2) : uint2(2 * i, 2 * i + 1);
}
static inline float2 rotate(float2 v, float angle) {
  const float c = precise::cos(angle);
  const float s = precise::sin(angle);
  return float2(v.x * c - v.y * s, v.x * s + v.y * c);
}

#endif  // SYDRIX_SDX_LATENT_H
