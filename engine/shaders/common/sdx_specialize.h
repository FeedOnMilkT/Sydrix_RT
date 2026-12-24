// Matmul geometry as compile-time constants. The plan of a model holds a handful of distinct
// matrix shapes; the host builds one pipeline per shape with these function constants set, so K
// loops have a fixed trip count and row strides fold into the addressing. Without them (generic
// pipelines, used by kernel-level tests) the same source reads the parameter buffer.
#ifndef SYDRIX_SDX_SPECIALIZE_H
#define SYDRIX_SDX_SPECIALIZE_H

#include <metal_stdlib>

#include "sdx_shared.h"

constant uint kSpecN [[function_constant(SDX_FC_MATMUL_N)]];
constant uint kSpecK [[function_constant(SDX_FC_MATMUL_K)]];
constant uint kSpecYStride [[function_constant(SDX_FC_MATMUL_Y_STRIDE)]];
constant uint kSpecWStride [[function_constant(SDX_FC_MATMUL_W_STRIDE)]];
constant uint kSpecXStride [[function_constant(SDX_FC_MATMUL_X_STRIDE)]];
constant uint kSpecGroups [[function_constant(SDX_FC_MATMUL_GROUPS)]];
constant bool kSpecialized =
    is_function_constant_defined(kSpecN) && is_function_constant_defined(kSpecK) &&
    is_function_constant_defined(kSpecYStride) && is_function_constant_defined(kSpecWStride) &&
    is_function_constant_defined(kSpecXStride) && is_function_constant_defined(kSpecGroups);

static inline SdxMatmulParams sdx_specialized(constant SdxMatmulParams& args) {
  if (kSpecialized) {
    return SdxMatmulParams{args.rows,    kSpecN,       kSpecK,      kSpecXStride,
                           kSpecYStride, kSpecWStride, kSpecGroups, kSpecXStride / kSpecGroups};
  }
  return args;
}

// The group of a threadgroup, a constant where there is only one: a base that is none costs speed.
static inline uint sdx_group(thread const SdxMatmulParams& p, uint at) {
  return p.groups == 1 ? 0 : at;
}

#endif  // SYDRIX_SDX_SPECIALIZE_H
