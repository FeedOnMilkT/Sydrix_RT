// A pass over one or two tokens (decode) hands the matmul kernels their input as half: 5% faster
// for one token, and two tokens only fit the register file this way (sdx_gemv.h). The kernels that
// write such inputs and those that read them are compiled with SDX_FC_HALF_INPUT; everything else
// stays f32. Values are stored divided by SDX_HALF_INPUT_SCALE and clamped: norm outputs and
// attention outputs are bounded far below that, but gate * up is not.
#ifndef SYDRIX_SDX_HALF_INPUT_H
#define SYDRIX_SDX_HALF_INPUT_H

#include <metal_stdlib>

#include "sdx_shared.h"

using namespace metal;

constant uint kHalfInputSet [[function_constant(SDX_FC_HALF_INPUT)]];
constant bool kHalfInput = is_function_constant_defined(kHalfInputSet) && kHalfInputSet != 0;

// `at` counts elements of type T (float or float4) from the start of the buffer, in both formats.
template <typename T, typename H>
static inline void store_input_as(device T* y, ulong at, T v) {
  if (kHalfInput) {
    constexpr float kMax = 65504.0f;
    ((device H*)y)[at] = H(clamp(v * (1.0f / SDX_HALF_INPUT_SCALE), T(-kMax), T(kMax)));
  } else {
    y[at] = v;
  }
}
static inline void store_input(device float* y, ulong at, float v) {
  store_input_as<float, half>(y, at, v);
}
static inline void store_input(device float4* y, ulong at, float4 v) {
  store_input_as<float4, half4>(y, at, v);
}
// `x` from element `at` on.
static inline device const float* input_at(device const float* x, ulong at) {
  return kHalfInput ? (device const float*)((device const half*)x + at) : x + at;
}
static inline float4 load_input(device const float4* x, ulong at) {
  return kHalfInput ? float4(((device const half4*)x)[at]) * SDX_HALF_INPUT_SCALE : x[at];
}

#endif  // SYDRIX_SDX_HALF_INPUT_H
