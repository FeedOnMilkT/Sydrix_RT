// y[n] = x . W[n, :] for ONE token, the decode path. Few tokens run one dispatch each; from
// ChipProfile::gemm_min_rows tokens on, k_gemm_* takes over.
// x and y are f32. Each simdgroup owns kRows consecutive output rows and loads every x value once
// for all of them; there is no reduction across simdgroups. Threadgroup = simdgroups_per_tg x 32
// threads, shape from ChipProfile::gemv. Weight planes are the .sdx layout (sdx-format.md §2.4).
//
// The K-quant lane layout and the mask-instead-of-shift nibble trick follow llama.cpp
// ggml-metal kernel_mul_mv_q4_K_f32_impl / _q6_K_ (kernels/mul_mv.metal @ e571a692), adapted from
// interleaved blocks to planes.
#include <metal_stdlib>

#include "sdx_dequant.h"
#include "sdx_shared.h"
#include "sdx_specialize.h"

using namespace metal;

constant uint kRows [[function_constant(SDX_FC_GEMV_ROWS)]];
constant constexpr uint kMaxRows = SDX_GEMV_MAX_ROWS;

// Distance to the next row's data, 0 after the last row: a threadgroup hanging over the end of W
// re-reads the last row instead of reading out of bounds.
static inline uint row_step(uint first, uint r, uint n, uint stride) {
  return first + r + 1 < n ? stride : 0;
}

static inline void write_rows(device float* y, thread const float* sum, uint first, uint n,
                              uint lane) {
  for (uint r = 0; r < kRows && first + r < n; ++r) {
    const float s = simd_sum(sum[r]);
    if (lane == 0) {
      y[first + r] = s;
    }
  }
}

kernel void k_gemv_f16(device const float* x [[buffer(0)]], device const half* w [[buffer(1)]],
                       device float* y [[buffer(2)]], constant SdxMatmulParams& args [[buffer(3)]],
                       uint tg [[threadgroup_position_in_grid]],
                       uint sgs [[simdgroups_per_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  const SdxMatmulParams p = sdx_specialized(args);
  const uint first = (tg * sgs + sg) * kRows;
  if (first >= p.n) {
    return;
  }
  const uint k4 = p.k / 4;
  const uint stride4 = p.w_stride / 4;
  device const float4* x4 = (device const float4*)x;
  device const half4* w0 = (device const half4*)w + (ulong)first * stride4;
  float sum[kMaxRows] = {0.0f};
  for (uint i = lane; i < k4; i += 32) {
    const float4 xv = x4[i];
    device const half4* wr = w0 + i;
    for (uint r = 0; r < kRows; ++r) {
      sum[r] += dot(xv, float4(*wr));
      wr += row_step(first, r, p.n, stride4);
    }
  }
  write_rows(y, sum, first, p.n, lane);
}

// 4 lanes per 32-weight group (8 weights each), 8 groups per simdgroup step.
kernel void k_gemv_q8_0(device const float* x [[buffer(0)]], device const char* qs [[buffer(1)]],
                        device float* y [[buffer(2)]], constant SdxMatmulParams& args [[buffer(3)]],
                        device const half* scales [[buffer(4)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint sgs [[simdgroups_per_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const SdxMatmulParams p = sdx_specialized(args);
  const uint first = (tg * sgs + sg) * kRows;
  if (first >= p.n) {
    return;
  }
  const uint groups = p.k / 32;
  const uint il = lane % 4;
  device const float4* x4 = (device const float4*)x + 2 * il;
  device const char4* q0 = (device const char4*)(qs + (ulong)first * p.w_stride) + 2 * il;
  device const half* s0 = scales + (ulong)first * (p.w_stride / 32);
  float sum[kMaxRows] = {0.0f};
  for (uint g = lane / 4; g < groups; g += 8) {
    const float4 xa = x4[8 * g];
    const float4 xb = x4[8 * g + 1];
    device const char4* q = q0 + 8 * g;
    device const half* s = s0 + g;
    for (uint r = 0; r < kRows; ++r) {
      sum[r] += float(*s) * (dot(xa, float4(q[0])) + dot(xb, float4(q[1])));
      q += row_step(first, r, p.n, p.w_stride / 4);
      s += row_step(first, r, p.n, p.w_stride / 32);
    }
  }
  write_rows(y, sum, first, p.n, lane);
}

// 8 lanes per 256-weight super-block (32 weights each), 4 super-blocks per simdgroup step.
kernel void k_gemv_q4_k(device const float* x [[buffer(0)]], device const ushort* qs [[buffer(1)]],
                        device float* y [[buffer(2)]], constant SdxMatmulParams& args [[buffer(3)]],
                        device const ushort* scales [[buffer(4)]],
                        device const half* dm [[buffer(5)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint sgs [[simdgroups_per_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const SdxMatmulParams p = sdx_specialized(args);
  const uint first = (tg * sgs + sg) * kRows;
  if (first >= p.n) {
    return;
  }
  const uint nb = p.k / 256;
  const uint snb = p.w_stride / 256;  // super-blocks per stored row
  const uint iq = (lane % 8) / 4;  // 64-weight chunk pair: chunks iq and iq + 2
  const uint ir = lane % 4;        // 8 consecutive positions inside a 32-weight sub-block
  device const float* xb = x + 64 * iq + 8 * ir;
  device const ushort* q0 = qs + (ulong)first * snb * 64 + 16 * iq + 4 * ir;
  device const ushort* s0 = scales + (ulong)first * snb * 6 + iq;
  device const half* d0 = dm + (ulong)first * snb * 2;

  float sum[kMaxRows] = {0.0f};
  for (uint b = lane / 8; b < nb; b += 4) {
    device const float4* xv = (device const float4*)(xb + 256 * b);
    // Sub-blocks 2iq, 2iq + 1 (low, high nibbles of chunk iq), then + 4 (chunk iq + 2).
    const float4 a0 = xv[0], a1 = xv[1];
    const float4 b0 = xv[8], b1 = xv[9];
    const float4 c0 = xv[32], c1 = xv[33];
    const float4 e0 = xv[40], e1 = xv[41];
    const float4 sumx =
        float4(dot(a0 + a1, 1.0f), dot(b0 + b1, 1.0f), dot(c0 + c1, 1.0f), dot(e0 + e1, 1.0f));
    // Even positions sit in the low byte of a ushort, odd ones in the high byte. Byte loads would
    // avoid the shuffle but run 20% slower on M2 Pro. The low-byte nibbles and the scales skip the
    // convert instruction (sdx_u10_to_half); the high-byte ones do not fit a half's mantissa, and
    // the f32 form of the trick or a shift costs more than the convert.
    const float4 ae = float4(a0.xz, a1.xz), ao = float4(a0.yw, a1.yw);
    const float4 be = float4(b0.xz, b1.xz), bo = float4(b0.yw, b1.yw);
    const float4 ce = float4(c0.xz, c1.xz), co = float4(c0.yw, c1.yw);
    const float4 ee = float4(e0.xz, e1.xz), eo = float4(e0.yw, e1.yw);

    device const ushort* q = q0 + 64 * b;
    device const ushort* s = s0 + 6 * b;
    device const half* d = d0 + 2 * b;
    for (uint r = 0; r < kRows; ++r) {
      const ushort4 lo = *(device const ushort4*)q;
      const ushort4 hi = *(device const ushort4*)(q + 32);
      const float4 acc = float4(dot(ae, float4(sdx_u10_to_half(lo & 0x000F))) +
                                    dot(ao, float4(lo & 0x0F00)) * (1.0f / 256.0f),
                                (dot(be, float4(sdx_u10_to_half(lo & 0x00F0))) +
                                 dot(bo, float4(lo & 0xF000)) * (1.0f / 256.0f)) *
                                    (1.0f / 16.0f),
                                dot(ce, float4(sdx_u10_to_half(hi & 0x000F))) +
                                    dot(co, float4(hi & 0x0F00)) * (1.0f / 256.0f),
                                (dot(ee, float4(sdx_u10_to_half(hi & 0x00F0))) +
                                 dot(eo, float4(hi & 0xF000)) * (1.0f / 256.0f)) *
                                    (1.0f / 16.0f));
      // 6-bit scales and mins (get_scale_min_k4 of llama.cpp), two per ushort.
      const ushort s_lo = s[0] & 0x3F3F;
      const ushort m_lo = s[2] & 0x3F3F;
      const ushort s_hi = (s[4] & 0x0F0F) | ((s[0] & 0xC0C0) >> 2);
      const ushort m_hi = ((s[4] >> 4) & 0x0F0F) | ((s[2] & 0xC0C0) >> 2);
      const float4 sc =
          float4(sdx_u10_to_half(ushort4(s_lo & 0xFF, s_lo >> 8, s_hi & 0xFF, s_hi >> 8)));
      const float4 mn =
          float4(sdx_u10_to_half(ushort4(m_lo & 0xFF, m_lo >> 8, m_hi & 0xFF, m_hi >> 8)));
      sum[r] += float(d[0]) * dot(acc, sc) - float(d[1]) * dot(sumx, mn);
      q += row_step(first, r, p.n, snb * 64);
      s += row_step(first, r, p.n, snb * 6);
      d += row_step(first, r, p.n, snb * 2);
    }
  }
  write_rows(y, sum, first, p.n, lane);
}

// 16 lanes per 256-weight super-block (16 weights each), 2 super-blocks per simdgroup step.
kernel void k_gemv_q6_k(device const float* x [[buffer(0)]], device const uchar* ql [[buffer(1)]],
                        device float* y [[buffer(2)]], constant SdxMatmulParams& args [[buffer(3)]],
                        device const uchar* qh [[buffer(4)]],
                        device const char* scales [[buffer(5)]], device const half* d [[buffer(6)]],
                        uint tg [[threadgroup_position_in_grid]],
                        uint sgs [[simdgroups_per_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const SdxMatmulParams p = sdx_specialized(args);
  const uint first = (tg * sgs + sg) * kRows;
  if (first >= p.n) {
    return;
  }
  const uint nb = p.k / 256;
  const uint snb = p.w_stride / 256;  // super-blocks per stored row
  const uint h = (lane % 16) / 8;  // 128-weight half
  const uint l0 = (lane % 8) * 4;
  device const float4* xh = (device const float4*)(x + 128 * h + l0);
  device const uchar* l_base = ql + (ulong)first * snb * 128 + 64 * h + l0;
  device const uchar* h_base = qh + (ulong)first * snb * 64 + 32 * h + l0;
  device const char* s_base = scales + (ulong)first * snb * 16 + 8 * h + l0 / 16;
  device const half* d_base = d + (ulong)first * snb;

  float sum[kMaxRows] = {0.0f};
  for (uint b = lane / 16; b < nb; b += 2) {
    device const float4* xv = xh + 64 * b;
    const float4 x0 = xv[0], x1 = xv[8], x2 = xv[16], x3 = xv[24];
    device const uchar* lp = l_base + 128 * b;
    device const uchar* hp = h_base + 64 * b;
    device const char* sp = s_base + 16 * b;
    device const half* dp = d_base + b;
    for (uint r = 0; r < kRows; ++r) {
      const uchar4 a = *(device const uchar4*)lp;
      const uchar4 c = *(device const uchar4*)(lp + 32);
      const uchar4 hb = *(device const uchar4*)hp;
      const float4 w0 = float4(sdx_u6_minus32_to_half(ushort4((a & 0xF) | ((hb & 0x03) << 4))));
      const float4 w1 = float4(sdx_u6_minus32_to_half(ushort4((c & 0xF) | ((hb & 0x0C) << 2))));
      const float4 w2 = float4(sdx_u6_minus32_to_half(ushort4((a >> 4) | (hb & 0x30))));
      const float4 w3 = float4(sdx_u6_minus32_to_half(ushort4((c >> 4) | ((hb & 0xC0) >> 2))));
      sum[r] += float(*dp) * (dot(x0, w0) * float(sp[0]) + dot(x1, w1) * float(sp[2]) +
                              dot(x2, w2) * float(sp[4]) + dot(x3, w3) * float(sp[6]));
      lp += row_step(first, r, p.n, snb * 128);
      hp += row_step(first, r, p.n, snb * 64);
      sp += row_step(first, r, p.n, snb * 16);
      dp += row_step(first, r, p.n, snb);
    }
  }
  write_rows(y, sum, first, p.n, lane);
}
