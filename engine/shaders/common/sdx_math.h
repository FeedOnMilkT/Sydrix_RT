// Functions of activations that more than one kernel needs.
#pragma once

#include <metal_stdlib>

template <typename T>
static inline T sigmoid(T x) {
  return 1.0f / (1.0f + metal::exp(metal::min(-x, 80.0f)));  // e^80 is still finite
}
