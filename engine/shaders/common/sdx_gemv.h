// The inner loops of the few-token matmul that k_gemv.metal (dense) and k_moe.metal (experts)
// share: one simdgroup adds x . W[row, :] for a few rows of W to `sum`, per lane (reduce with
// gemv_result). Every x value is loaded once for all of these rows, and gemv_add2 decodes every
// weight once for two tokens. Weight planes are the .sdx layout (sdx-format.md §2.4).
//
// The K-quant lane layout and the mask-instead-of-shift nibble trick follow llama.cpp
// ggml-metal kernel_mul_mv_q4_K_f32_impl / _q6_K_ (kernels/mul_mv.metal @ e571a692), adapted from
// interleaved blocks to planes.
#ifndef SYDRIX_SDX_GEMV_H
#define SYDRIX_SDX_GEMV_H

#include <metal_stdlib>

#include "sdx_dequant.h"
#include "sdx_half_input.h"
#include "sdx_shared.h"

using namespace metal;

// Output rows per simdgroup.
constant uint kRows [[function_constant(SDX_FC_GEMV_ROWS)]];
// Tokens per weight read; 2 needs half inputs.
constant uint kTokensSet [[function_constant(SDX_FC_GEMV_TOKENS)]];
constant bool kTwoTokens = is_function_constant_defined(kTokensSet) && kTokensSet == 2;

// The rows of W one simdgroup reads: first, first + step, ... Only `valid` of them exist; the
// others re-read the last one instead of reading out of bounds, and their results are dropped.
struct GemvRows {
  ulong first;
  uint step;
  uint valid;
};

// The kRows consecutive rows from `first` on, of n. A specialized pipeline knows n, and nearly
// always that no simdgroup hangs over the end; a bound that is not a constant costs 2% of the
// decode speed.
static inline GemvRows gemv_rows(ulong row0, uint first, uint n) {
  return GemvRows{row0 + first, 1, n % kRows == 0 ? kRows : n - first};
}

// Distance to the data of the row after row r, whose stored length is `stride`.
static inline ulong row_step(thread const GemvRows& rows, uint r, uint stride) {
  return r + 1 < rows.valid ? (ulong)rows.step * stride : 0;
}

// A loader is one dtype. kLanes lanes share a group of kGroup weights. Per group and lane it has
//   X<T>   the activations the lane needs, of type T (float or half), as they lie in the buffer
//   Row    where the lane's weights of one row are; next() moves on to the next row
//   W      those weights, decoded; term() is their part of the dot product
// `stride` is always the weights per stored row.

struct GemvF16 {
  static constexpr constant uint kLanes = 1;
  static constexpr constant uint kGroup = 4;
  device const half* w;
  uint stride;

  template <typename T>
  struct X {
    vec<T, 4> v;
    X(device const T* x, uint g, uint) : v(((device const vec<T, 4>*)x)[g]) {}
  };
  struct Row {
    device const half4* w;
  };
  struct W {
    float4 v;
  };
  Row row(ulong first, uint g, uint) const {
    return Row{(device const half4*)w + first * (stride / 4) + g};
  }
  void next(thread Row& p, thread const GemvRows& rows, uint r) const {
    p.w += row_step(rows, r, stride / 4);
  }
  static W load(thread const Row& p) { return W{float4(*p.w)}; }
  template <typename T>
  static float term(thread const X<T>& x, thread const W& w) {
    return dot(float4(x.v), w.v);
  }
};

struct GemvQ8 {
  static constexpr constant uint kLanes = 4;
  static constexpr constant uint kGroup = 32;
  device const char* qs;
  device const half* scales;
  uint stride;

  template <typename T>
  struct X {
    vec<T, 4> a, b;
    X(device const T* x, uint g, uint lane) {
      device const vec<T, 4>* v = (device const vec<T, 4>*)x + 8 * g + 2 * (lane % 4);
      a = v[0];
      b = v[1];
    }
  };
  struct Row {
    device const char4* q;
    device const half* s;
  };
  struct W {
    float4 a, b;
    float s;
  };
  Row row(ulong first, uint g, uint lane) const {
    return Row{(device const char4*)(qs + first * stride) + 2 * (lane % 4) + 8 * g,
               scales + first * (stride / 32) + g};
  }
  void next(thread Row& p, thread const GemvRows& rows, uint r) const {
    p.q += row_step(rows, r, stride / 4);
    p.s += row_step(rows, r, stride / 32);
  }
  static W load(thread const Row& p) { return W{float4(p.q[0]), float4(p.q[1]), float(*p.s)}; }
  template <typename T>
  static float term(thread const X<T>& x, thread const W& w) {
    return w.s * (dot(float4(x.a), w.a) + dot(float4(x.b), w.b));
  }
};

struct GemvQ5 {
  static constexpr constant uint kLanes = 2;
  static constexpr constant uint kGroup = 32;
  device const uchar* qs;
  device const uchar* qh;
  device const half* scales;
  uint stride;

  template <typename T>
  struct X {
    vec<T, 4> a, b, c, d;  // weights 8 il .. and 16 + 8 il ..
    float sum;
    X(device const T* x, uint g, uint lane) {
      device const vec<T, 4>* v = (device const vec<T, 4>*)x + 8 * g + 2 * (lane % 2);
      a = v[0];
      b = v[1];
      c = v[4];
      d = v[5];
      sum = dot(float4(a) + float4(b) + float4(c) + float4(d), 1.0f);
    }
  };
  struct Row {
    device const uchar4* q;
    device const uchar* h;
    device const half* s;
  };
  struct W {
    float4 a, b, c, d;
    float s;
  };
  // The fifth bits of 4 weights, as 0 or 16.
  static ushort4 high(uchar bits) {
    return select(ushort4(0), ushort4(16), (ushort4(bits) & ushort4(1, 2, 4, 8)) != 0);
  }
  Row row(ulong first, uint g, uint lane) const {
    const uint il = lane % 2;
    return Row{(device const uchar4*)(qs + first * (stride / 2)) + 2 * il + 4 * g,
               qh + first * (stride / 8) + il + 4 * g, scales + first * (stride / 32) + g};
  }
  void next(thread Row& p, thread const GemvRows& rows, uint r) const {
    p.q += row_step(rows, r, stride / 8);
    p.h += row_step(rows, r, stride / 8);
    p.s += row_step(rows, r, stride / 32);
  }
  static W load(thread const Row& p) {
    const ushort4 a = ushort4(p.q[0]);
    const ushort4 b = ushort4(p.q[1]);
    const uchar lo = p.h[0];
    const uchar hi = p.h[2];
    return W{float4(sdx_u10_to_half((a & 0xF) | high(lo))),
             float4(sdx_u10_to_half((b & 0xF) | high(lo >> 4))),
             float4(sdx_u10_to_half((a >> 4) | high(hi))),
             float4(sdx_u10_to_half((b >> 4) | high(hi >> 4))), float(*p.s)};
  }
  template <typename T>
  static float term(thread const X<T>& x, thread const W& w) {
    const float acc = dot(float4(x.a), w.a) + dot(float4(x.b), w.b) + dot(float4(x.c), w.c) +
                      dot(float4(x.d), w.d);
    return w.s * (acc - 16.0f * x.sum);
  }
};

// Runs at 137 GB/s on M2 Pro, between 160 with the weights in the cache and 189 for reading them
// only. No faster there: spreading left-over super-blocks over idle lanes, fewer and wider loads,
// half activations (+4%), more rows per simdgroup, nibbles converted by the texture unit (62 GB/s).
struct GemvQ4K {
  static constexpr constant uint kLanes = 8;
  static constexpr constant uint kGroup = 256;
  device const ushort* qs;
  device const ushort* scales;
  device const half* dm;
  uint stride;

  // A lane holds 8 consecutive positions of 4 sub-blocks: 2 iq, 2 iq + 1 (low, high nibbles of the
  // 64-weight chunk iq = 0 or 1), then the same of chunk iq + 2. Even positions sit in the low byte
  // of a ushort, odd ones in the high byte. Byte loads would avoid the shuffle but run 20% slower
  // on M2 Pro.
  template <typename T>
  struct X {
    vec<T, 4> ae, ao, be, bo, ce, co, ee, eo;
    float4 sums;
    X(device const T* x, uint g, uint lane) {
      typedef vec<T, 4> T4;
      device const T4* v = (device const T4*)(x + 256 * g + 64 * ((lane % 8) / 4) + 8 * (lane % 4));
      const T4 a0 = v[0], a1 = v[1], b0 = v[8], b1 = v[9];
      const T4 c0 = v[32], c1 = v[33], e0 = v[40], e1 = v[41];
      sums = float4(dot(float4(a0 + a1), 1.0f), dot(float4(b0 + b1), 1.0f),
                    dot(float4(c0 + c1), 1.0f), dot(float4(e0 + e1), 1.0f));
      ae = T4(a0.xz, a1.xz);
      ao = T4(a0.yw, a1.yw);
      be = T4(b0.xz, b1.xz);
      bo = T4(b0.yw, b1.yw);
      ce = T4(c0.xz, c1.xz);
      co = T4(c0.yw, c1.yw);
      ee = T4(e0.xz, e1.xz);
      eo = T4(e0.yw, e1.yw);
    }
  };
  struct Row {
    device const ushort* q;
    device const ushort* s;
    device const half* d;
  };
  // The nibbles as they are masked: 16, 256 or 4096 times their value.
  struct W {
    float4 ae, ao, be, bo, ce, co, ee, eo;
    float4 scales, mins;
    float d, m;
  };
  Row row(ulong first, uint g, uint lane) const {
    const uint snb = stride / 256;
    const uint iq = (lane % 8) / 4;
    return Row{qs + first * snb * 64 + 64 * g + 16 * iq + 4 * (lane % 4),
               scales + first * snb * 6 + 6 * g + iq, dm + first * snb * 2 + 2 * g};
  }
  void next(thread Row& p, thread const GemvRows& rows, uint r) const {
    const uint snb = stride / 256;
    p.q += row_step(rows, r, snb * 64);
    p.s += row_step(rows, r, snb * 6);
    p.d += row_step(rows, r, snb * 2);
  }
  // The low-byte nibbles and the scales skip the convert instruction (sdx_u10_to_half); the
  // high-byte ones do not fit a half's mantissa, and the f32 form of the trick or a shift costs
  // more than the convert. 6-bit scales and mins (get_scale_min_k4 of llama.cpp), two per ushort.
  static W load(thread const Row& p) {
    const ushort4 lo = *(device const ushort4*)p.q;
    const ushort4 hi = *(device const ushort4*)(p.q + 32);
    device const ushort* s = p.s;
    const ushort s_lo = s[0] & 0x3F3F;
    const ushort m_lo = s[2] & 0x3F3F;
    const ushort s_hi = (s[4] & 0x0F0F) | ((s[0] & 0xC0C0) >> 2);
    const ushort m_hi = ((s[4] >> 4) & 0x0F0F) | ((s[2] & 0xC0C0) >> 2);
    return W{float4(sdx_u10_to_half(lo & 0x000F)),
             float4(lo & 0x0F00),
             float4(sdx_u10_to_half(lo & 0x00F0)),
             float4(lo & 0xF000),
             float4(sdx_u10_to_half(hi & 0x000F)),
             float4(hi & 0x0F00),
             float4(sdx_u10_to_half(hi & 0x00F0)),
             float4(hi & 0xF000),
             float4(sdx_u10_to_half(ushort4(s_lo & 0xFF, s_lo >> 8, s_hi & 0xFF, s_hi >> 8))),
             float4(sdx_u10_to_half(ushort4(m_lo & 0xFF, m_lo >> 8, m_hi & 0xFF, m_hi >> 8))),
             float(p.d[0]),
             float(p.d[1])};
  }
  template <typename T>
  static float term(thread const X<T>& x, thread const W& w) {
    constexpr float k16 = 1.0f / 16.0f;
    constexpr float k256 = 1.0f / 256.0f;
    const float4 acc = float4(dot(float4(x.ae), w.ae) + dot(float4(x.ao), w.ao) * k256,
                              (dot(float4(x.be), w.be) + dot(float4(x.bo), w.bo) * k256) * k16,
                              dot(float4(x.ce), w.ce) + dot(float4(x.co), w.co) * k256,
                              (dot(float4(x.ee), w.ee) + dot(float4(x.eo), w.eo) * k256) * k16);
    return w.d * dot(acc, w.scales) - w.m * dot(x.sums, w.mins);
  }
};

struct GemvQ6K {
  static constexpr constant uint kLanes = 16;
  static constexpr constant uint kGroup = 256;
  device const uchar* ql;
  device const uchar* qh;
  device const char* scales;
  device const half* d;
  uint stride;

  // A lane holds positions l0 .. l0 + 3 of the four 32-weight parts of one 128-weight half.
  template <typename T>
  struct X {
    vec<T, 4> v0, v1, v2, v3;
    X(device const T* x, uint g, uint lane) {
      device const vec<T, 4>* v =
          (device const vec<T, 4>*)(x + 256 * g + 128 * ((lane % 16) / 8) + 4 * (lane % 8));
      v0 = v[0];
      v1 = v[8];
      v2 = v[16];
      v3 = v[24];
    }
  };
  struct Row {
    device const uchar* l;
    device const uchar* h;
    device const char* s;
    device const half* d;
  };
  struct W {
    float4 v0, v1, v2, v3, s;
    float d;
  };
  Row row(ulong first, uint g, uint lane) const {
    const uint snb = stride / 256;
    const uint half_ = (lane % 16) / 8;
    const uint l0 = (lane % 8) * 4;
    return Row{ql + first * snb * 128 + 128 * g + 64 * half_ + l0,
               qh + first * snb * 64 + 64 * g + 32 * half_ + l0,
               scales + first * snb * 16 + 16 * g + 8 * half_ + l0 / 16, d + first * snb + g};
  }
  void next(thread Row& p, thread const GemvRows& rows, uint r) const {
    const uint snb = stride / 256;
    p.l += row_step(rows, r, snb * 128);
    p.h += row_step(rows, r, snb * 64);
    p.s += row_step(rows, r, snb * 16);
    p.d += row_step(rows, r, snb);
  }
  static W load(thread const Row& p) {
    const uchar4 a = *(device const uchar4*)p.l;
    const uchar4 c = *(device const uchar4*)(p.l + 32);
    const uchar4 h = *(device const uchar4*)p.h;
    return W{float4(sdx_u6_minus32_to_half(ushort4((a & 0xF) | ((h & 0x03) << 4)))),
             float4(sdx_u6_minus32_to_half(ushort4((c & 0xF) | ((h & 0x0C) << 2)))),
             float4(sdx_u6_minus32_to_half(ushort4((a >> 4) | (h & 0x30)))),
             float4(sdx_u6_minus32_to_half(ushort4((c >> 4) | ((h & 0xC0) >> 2)))),
             float4(p.s[0], p.s[2], p.s[4], p.s[6]),
             float(*p.d)};
  }
  template <typename T>
  static float term(thread const X<T>& x, thread const W& w) {
    return w.d * dot(float4(dot(float4(x.v0), w.v0), dot(float4(x.v1), w.v1),
                            dot(float4(x.v2), w.v2), dot(float4(x.v3), w.v3)),
                     w.s);
  }
};

template <typename T, typename Loader>
static inline void gemv_add_as(Loader w, device const T* x, GemvRows rows, uint k, uint lane,
                               thread float* sum) {
  for (uint g = lane / Loader::kLanes; g < k / Loader::kGroup; g += 32 / Loader::kLanes) {
    const typename Loader::template X<T> xv(x, g, lane);
    typename Loader::Row row = w.row(rows.first, g, lane);
    for (uint r = 0; r < kRows; ++r) {
      sum[r] += Loader::term(xv, Loader::load(row));
      w.next(row, rows, r);
    }
  }
}

// `at`: elements from the start of x, which is f32 or half (sdx_half_input.h).
template <typename Loader>
static inline void gemv_add(Loader w, device const float* x, ulong at, GemvRows rows, uint k,
                            uint lane, thread float* sum) {
  if (kHalfInput) {
    gemv_add_as(w, (device const half*)x + at, rows, k, lane, sum);
  } else {
    gemv_add_as(w, x + at, rows, k, lane, sum);
  }
}

// Two tokens in 1.25 times the time of one; half inputs only. As f32 the activations do not fit the
// register file, and the time doubles. Three tokens do not fit either way.
template <typename Loader>
static inline void gemv_add2(Loader w, device const float* x, ulong at_a, ulong at_b, GemvRows rows,
                             uint k, uint lane, thread float* sum_a, thread float* sum_b) {
  for (uint g = lane / Loader::kLanes; g < k / Loader::kGroup; g += 32 / Loader::kLanes) {
    const typename Loader::template X<half> xa((device const half*)x + at_a, g, lane);
    const typename Loader::template X<half> xb((device const half*)x + at_b, g, lane);
    typename Loader::Row row = w.row(rows.first, g, lane);
    for (uint r = 0; r < kRows; ++r) {
      const typename Loader::W weights = Loader::load(row);
      sum_a[r] += Loader::term(xa, weights);
      sum_b[r] += Loader::term(xb, weights);
      w.next(row, rows, r);
    }
  }
}

// The dot product from the lanes' parts.
static inline float gemv_result(float sum) {
  return simd_sum(sum) * (kHalfInput ? SDX_HALF_INPUT_SCALE : 1.0f);
}

#endif  // SYDRIX_SDX_GEMV_H
