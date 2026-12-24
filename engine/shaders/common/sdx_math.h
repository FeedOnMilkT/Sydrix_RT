// Functions of activations that more than one kernel needs.
#pragma once

#include <metal_stdlib>

template <typename T>
static inline T sigmoid(T x) {
  return 1.0f / (1.0f + metal::exp(metal::min(-x, 80.0f)));  // e^80 is still finite
}

template <typename T>
static inline T silu(T x) {
  return x / (1.0f + metal::exp(metal::min(-x, 80.0f)));
}

// log(1 + e^x). Far below 0 the sum would lose what makes the result differ from 0.
static inline float softplus(float x) {
  const float e = metal::exp(-metal::abs(x));
  const float rest =
      e < 0.01f ? e * (1.0f - e * (0.5f - e * (1.0f / 3.0f - 0.25f * e))) : metal::log(1.0f + e);
  return metal::max(x, 0.0f) + rest;
}
