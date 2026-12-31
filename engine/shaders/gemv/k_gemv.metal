// y[n] = x . W[n, :] for one token, or for up to four with SDX_FC_GEMV_TOKENS: the decode path.
// Few tokens run one dispatch each; from gemm_min_rows of its schedule on, k_gemm_* takes over.
// x is a matmul input (sdx_half_input.h), y f32. Each simdgroup owns kRows consecutive output rows
// (sdx_gemv.h); there is no reduction across simdgroups. Threadgroup = simdgroups_per_tg x 32
// threads, shape from the schedule; grid (along n, groups).
#include <metal_stdlib>

#include "sdx_gemv.h"
#include "sdx_shared.h"
#include "sdx_specialize.h"

using namespace metal;

template <typename Loader>
static inline void gemv(Loader w, device const float* x, device float* y,
                        thread const SdxMatmulParams& p, uint group, uint index, uint lane) {
  const uint first = index * kRows;
  if (first >= p.n) {
    return;
  }
  const uint g = sdx_group(p, group);
  x = input_at(x, g * p.x_group);
  y += g * p.n;
  const GemvRows rows = gemv_rows((ulong)g * p.n, first, p.n);
  float a[SDX_GEMV_MAX_ROWS] = {0.0f};
  float b[SDX_GEMV_MAX_ROWS] = {0.0f};
  float c[SDX_GEMV_MAX_ROWS] = {0.0f};
  float d[SDX_GEMV_MAX_ROWS] = {0.0f};
  // Tokens per weight read (SDX_FC_GEMV_TOKENS); y rows of the others are y_stride on.
  const uint tokens = is_function_constant_defined(kTokensSet) ? kTokensSet : 1;
  if (tokens == 4) {
    gemv_addn<4>(w, x, p.x_stride, rows, p.k, lane, a, b, c, d);
  } else if (tokens == 3) {
    gemv_addn<3>(w, x, p.x_stride, rows, p.k, lane, a, b, c, d);
  } else if (tokens == 2) {
    gemv_add2(w, x, 0, p.x_stride, rows, p.k, lane, a, b);
  } else {
    gemv_add(w, x, 0, rows, p.k, lane, a);
  }
  for (uint r = 0; r < kRows && first + r < p.n; ++r) {
    const float ya = gemv_result(a[r]);
    const float yb = tokens > 1 ? gemv_result(b[r]) : 0.0f;
    const float yc = tokens > 2 ? gemv_result(c[r]) : 0.0f;
    const float yd = tokens > 3 ? gemv_result(d[r]) : 0.0f;
    if (lane == 0) {
      y[first + r] = ya;
      if (tokens > 1) {
        y[p.y_stride + first + r] = yb;
      }
      if (tokens > 2) {
        y[2 * p.y_stride + first + r] = yc;
      }
      if (tokens > 3) {
        y[3 * p.y_stride + first + r] = yd;
      }
    }
  }
}

#define SDX_GEMV_ARGS                                                                      \
  constant SdxMatmulParams &args [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], \
      uint sgs [[simdgroups_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
      uint lane [[thread_index_in_simdgroup]]

kernel void k_gemv_f16(device const float* x [[buffer(0)]], device const half* w [[buffer(1)]],
                       device float* y [[buffer(2)]], SDX_GEMV_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  gemv(GemvF16{w, p.w_stride}, x, y, p, tg.y, tg.x * sgs + sg, lane);
}

kernel void k_gemv_q8_0(device const float* x [[buffer(0)]], device const char* qs [[buffer(1)]],
                        device float* y [[buffer(2)]], device const half* scales [[buffer(4)]],
                        SDX_GEMV_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  gemv(GemvQ8{qs, scales, p.w_stride}, x, y, p, tg.y, tg.x * sgs + sg, lane);
}

kernel void k_gemv_q5_0(device const float* x [[buffer(0)]], device const uchar* qs [[buffer(1)]],
                        device float* y [[buffer(2)]], device const uchar* qh [[buffer(4)]],
                        device const half* scales [[buffer(5)]], SDX_GEMV_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  gemv(GemvQ5{qs, qh, scales, p.w_stride}, x, y, p, tg.y, tg.x * sgs + sg, lane);
}

kernel void k_gemv_q4_k(device const float* x [[buffer(0)]], device const ushort* qs [[buffer(1)]],
                        device float* y [[buffer(2)]], device const ushort* scales [[buffer(4)]],
                        device const half* dm [[buffer(5)]], SDX_GEMV_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  gemv(GemvQ4KWide{{qs, scales, dm, p.w_stride}}, x, y, p, tg.y, tg.x * sgs + sg, lane);
}

kernel void k_gemv_q5_k(device const float* x [[buffer(0)]], device const ushort* qs [[buffer(1)]],
                        device float* y [[buffer(2)]], device const uchar* qh [[buffer(4)]],
                        device const ushort* scales [[buffer(5)]],
                        device const half* dm [[buffer(6)]], SDX_GEMV_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  gemv(GemvQ5KWide{{qs, qh, scales, dm, p.w_stride}}, x, y, p, tg.y, tg.x * sgs + sg, lane);
}

kernel void k_gemv_q6_k(device const float* x [[buffer(0)]], device const uchar* ql [[buffer(1)]],
                        device float* y [[buffer(2)]], device const uchar* qh [[buffer(4)]],
                        device const char* scales [[buffer(5)]], device const half* d [[buffer(6)]],
                        SDX_GEMV_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  gemv(GemvQ6K{ql, qh, scales, d, p.w_stride}, x, y, p, tg.y, tg.x * sgs + sg, lane);
}
