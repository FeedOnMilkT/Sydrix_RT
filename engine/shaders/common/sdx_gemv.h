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
// Tokens per weight read, 1 to 4; more than 1 needs half inputs.
constant uint kTokensSet [[function_constant(SDX_FC_GEMV_TOKENS)]];
constant bool kTwoTokens = is_function_constant_defined(kTokensSet) && kTokensSet == 2;

// The kRows rows of W one simdgroup reads: consecutive ones from `first` on, or with `pair` != 0
// the rows first, first + pair, first + 1, first + 1 + pair, ... Only `valid` of them exist; the
// others re-read the last one (of their half) instead of reading out of bounds, and their results
// are dropped.
struct GemvRows {
  ulong first;
  uint pair;
  uint valid;

  uint at(uint r) const thread {
    return pair == 0 ? min(r, valid - 1) : min(r / 2, valid / 2 - 1) + (r % 2) * pair;
  }
};

// The kRows consecutive rows from `first` on, of n. A specialized pipeline knows n, and nearly
// always that no simdgroup hangs over the end; a bound that is not a constant costs 2% of the
// decode speed.
static inline GemvRows gemv_rows(ulong row0, uint first, uint n) {
  return GemvRows{row0 + first, 0, n % kRows == 0 ? kRows : n - first};
}

// Distance to the data of the row after row r, whose stored length is `stride`.
static inline long row_step(thread const GemvRows& rows, uint r, uint stride) {
  return r + 1 < kRows ? ((long)rows.at(r + 1) - (long)rows.at(r)) * (long)stride : 0;
}

// A loader is one dtype. kLanes lanes share a group of kGroup weights. Per group and lane it has
//   X<T>   the activations the lane needs, of type T (float or half), as they lie in the buffer
//   Row    where the lane's weights of one row are; next() moves on to the next row
//   W      those weights, decoded; term() is their part of the dot product
// `stride` is always the weights per stored row.
//
// Small integers become floats two at a time: masked out of a uint in place and or-ed with
// kHalfBits, they are the halves 1024 + v (sdx_u10_to_half), and half operands cost nothing in f32
// math. What is too much, 1024 or more per weight, comes off the sum at the end by way of the sum
// of the activations, which all rows share. Per weight that is 2 to 3 instructions besides the
// multiply-add instead of 5 to 7.
constant constexpr uint kHalfBits = 0x64006400u;

static inline half4 sdx_halves(uint2 v) { return as_type<half4>(v | kHalfBits); }
template <typename T>
static inline float sdx_sum(vec<T, 4> a, vec<T, 4> b) {
  return dot(float4(a) + float4(b), 1.0f);
}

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

  // Even positions in e, odd ones in o.
  template <typename T>
  struct X {
    vec<T, 4> e, o;
    float sum;
    X(device const T* x, uint g, uint lane) {
      device const vec<T, 4>* v = (device const vec<T, 4>*)x + 8 * g + 2 * (lane % 4);
      const vec<T, 4> a = v[0], b = v[1];
      sum = sdx_sum(a, b);
      e = vec<T, 4>(a.xz, b.xz);
      o = vec<T, 4>(a.yw, b.yw);
    }
  };
  struct Row {
    device const uint2* q;
    device const half* s;
  };
  struct W {
    float4 e, o;  // 1024 + 128 + the weight
    float s;
  };
  Row row(ulong first, uint g, uint lane) const {
    return Row{(device const uint2*)(qs + first * stride) + lane % 4 + 4 * g,
               scales + first * (stride / 32) + g};
  }
  void next(thread Row& p, thread const GemvRows& rows, uint r) const {
    p.q += row_step(rows, r, stride / 8);
    p.s += row_step(rows, r, stride / 32);
  }
  static W load(thread const Row& p) {
    const uint2 q = *p.q ^ 0x80808080u;  // + 128
    return W{float4(sdx_halves(q & 0x00FF00FFu)), float4(sdx_halves((q >> 8) & 0x00FF00FFu)),
             float(*p.s)};
  }
  template <typename T>
  static float term(thread const X<T>& x, thread const W& w) {
    return w.s * (dot(float4(x.e), w.e) + dot(float4(x.o), w.o) - 1152.0f * x.sum);
  }
};

struct GemvQ5 {
  static constexpr constant uint kLanes = 1;
  static constexpr constant uint kGroup = 32;
  device const uchar* qs;
  device const uchar* qh;
  device const half* scales;
  uint stride;

  // Weights 0 .. 7 (a), 8 .. 15 (b), 16 .. 23 (c) and 24 .. 31 (d), even and odd positions.
  template <typename T>
  struct X {
    vec<T, 4> ae, ao, be, bo, ce, co, de, od;
    float sum;
    X(device const T* x, uint g, uint) {
      typedef vec<T, 4> T4;
      device const T4* v = (device const T4*)x + 8 * g;
      const T4 a0 = v[0], a1 = v[1], b0 = v[2], b1 = v[3];
      const T4 c0 = v[4], c1 = v[5], d0 = v[6], d1 = v[7];
      sum = sdx_sum(a0, a1) + sdx_sum(b0, b1) + sdx_sum(c0, c1) + sdx_sum(d0, d1);
      ae = T4(a0.xz, a1.xz);
      ao = T4(a0.yw, a1.yw);
      be = T4(b0.xz, b1.xz);
      bo = T4(b0.yw, b1.yw);
      ce = T4(c0.xz, c1.xz);
      co = T4(c0.yw, c1.yw);
      de = T4(d0.xz, d1.xz);
      od = T4(d0.yw, d1.yw);
    }
  };
  struct Row {
    device const uint4* q;
    device const uchar4* h;
    device const half* s;
  };
  struct W {
    float4 ae, ao, be, bo, ce, co, de, od;  // 1024 + 16 + the weight
    float s;
  };
  // The fifth bits of the weights i and i + 2 of 8, where they belong next to the other four: at
  // bits 4 and 20. `bits` holds them at 4 + i and 18 + i.
  static uint2 high(uint bits, uint2 i) { return (uint2(bits) >> i) & 0x00100010u; }
  Row row(ulong first, uint g, uint) const {
    return Row{(device const uint4*)(qs + first * (stride / 2)) + g,
               (device const uchar4*)(qh + first * (stride / 8)) + g,
               scales + first * (stride / 32) + g};
  }
  void next(thread Row& p, thread const GemvRows& rows, uint r) const {
    p.q += row_step(rows, r, stride / 32);
    p.h += row_step(rows, r, stride / 32);
    p.s += row_step(rows, r, stride / 32);
  }
  static W load(thread const Row& p) {
    const uint4 q = *p.q;
    const uint4 h = uint4(*p.h) * 0x00040010u;
    return W{float4(sdx_halves((q.xy & 0x000F000Fu) | high(h.x, uint2(0, 4)))),
             float4(sdx_halves(((q.xy >> 8) & 0x000F000Fu) | high(h.x, uint2(1, 5)))),
             float4(sdx_halves((q.zw & 0x000F000Fu) | high(h.y, uint2(0, 4)))),
             float4(sdx_halves(((q.zw >> 8) & 0x000F000Fu) | high(h.y, uint2(1, 5)))),
             float4(sdx_halves(((q.xy >> 4) & 0x000F000Fu) | high(h.z, uint2(0, 4)))),
             float4(sdx_halves(((q.xy >> 12) & 0x000F000Fu) | high(h.z, uint2(1, 5)))),
             float4(sdx_halves(((q.zw >> 4) & 0x000F000Fu) | high(h.w, uint2(0, 4)))),
             float4(sdx_halves(((q.zw >> 12) & 0x000F000Fu) | high(h.w, uint2(1, 5)))),
             float(*p.s)};
  }
  template <typename T>
  static float term(thread const X<T>& x, thread const W& w) {
    const float acc = dot(float4(x.ae), w.ae) + dot(float4(x.ao), w.ao) + dot(float4(x.be), w.be) +
                      dot(float4(x.bo), w.bo) + dot(float4(x.ce), w.ce) + dot(float4(x.co), w.co) +
                      dot(float4(x.de), w.de) + dot(float4(x.od), w.od);
    return w.s * (acc - 1040.0f * x.sum);
  }
};

struct GemvQ4K {
  static constexpr constant uint kLanes = 8;
  static constexpr constant uint kGroup = 256;
  device const ushort* qs;
  device const ushort* scales;
  device const half* dm;
  uint stride;

  // A lane holds 8 consecutive positions of 4 sub-blocks: 2 iq, 2 iq + 1 (low, high nibbles of the
  // 64-weight chunk iq = 0 or 1), then the same of chunk iq + 2; even positions in ?e, odd in ?o.
  template <typename T>
  struct X {
    vec<T, 4> ae, ao, be, bo, ce, co, ee, eo;
    float4 sums;
    X(device const T* x, uint g, uint lane) {
      typedef vec<T, 4> T4;
      device const T4* v = (device const T4*)(x + 256 * g + 64 * ((lane % 8) / 4) + 8 * (lane % 4));
      const T4 a0 = v[0], a1 = v[1], b0 = v[8], b1 = v[9];
      const T4 c0 = v[32], c1 = v[33], e0 = v[40], e1 = v[41];
      sums = float4(sdx_sum(a0, a1), sdx_sum(b0, b1), sdx_sum(c0, c1), sdx_sum(e0, e1));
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
    device const uint2* q;
    device const ushort* s;
    device const half* d;
  };
  // 1024 + the low nibbles (a, c), 1024 + 16 times the high ones (b, e).
  struct W {
    float4 ae, ao, be, bo, ce, co, ee, eo;
    float4 scales, mins;
    float d, m;
  };
  Row row(ulong first, uint g, uint lane) const {
    const uint snb = stride / 256;
    const uint iq = (lane % 8) / 4;
    return Row{(device const uint2*)(qs + first * snb * 64 + 64 * g + 16 * iq + 4 * (lane % 4)),
               scales + first * snb * 6 + 6 * g + iq, dm + first * snb * 2 + 2 * g};
  }
  void next(thread Row& p, thread const GemvRows& rows, uint r) const {
    const uint snb = stride / 256;
    p.q += row_step(rows, r, snb * 16);
    p.s += row_step(rows, r, snb * 6);
    p.d += row_step(rows, r, snb * 2);
  }
  // 6-bit scales and mins (get_scale_min_k4 of llama.cpp), two per ushort.
  static float4 scales_at(device const ushort* s) {
    const ushort lo = s[0] & 0x3F3F;
    const ushort hi = (s[4] & 0x0F0F) | ((s[0] & 0xC0C0) >> 2);
    return float4(sdx_u10_to_half(ushort4(lo & 0xFF, lo >> 8, hi & 0xFF, hi >> 8)));
  }
  static float4 mins_at(device const ushort* s) {
    const ushort lo = s[2] & 0x3F3F;
    const ushort hi = ((s[4] >> 4) & 0x0F0F) | ((s[2] & 0xC0C0) >> 2);
    return float4(sdx_u10_to_half(ushort4(lo & 0xFF, lo >> 8, hi & 0xFF, hi >> 8)));
  }
  static W load(thread const Row& p) {
    const uint2 lo = p.q[0];
    const uint2 hi = p.q[8];
    return W{float4(sdx_halves(lo & 0x000F000Fu)),
             float4(sdx_halves((lo >> 8) & 0x000F000Fu)),
             float4(sdx_halves(lo & 0x00F000F0u)),
             float4(sdx_halves((lo >> 8) & 0x00F000F0u)),
             float4(sdx_halves(hi & 0x000F000Fu)),
             float4(sdx_halves((hi >> 8) & 0x000F000Fu)),
             float4(sdx_halves(hi & 0x00F000F0u)),
             float4(sdx_halves((hi >> 8) & 0x00F000F0u)),
             scales_at(p.s),
             mins_at(p.s),
             float(p.d[0]),
             float(p.d[1])};
  }
  template <typename T>
  static float term(thread const X<T>& x, thread const W& w) {
    const float4 acc = float4(dot(float4(x.ae), w.ae) + dot(float4(x.ao), w.ao),
                              dot(float4(x.be), w.be) + dot(float4(x.bo), w.bo),
                              dot(float4(x.ce), w.ce) + dot(float4(x.co), w.co),
                              dot(float4(x.ee), w.ee) + dot(float4(x.eo), w.eo)) -
                       1024.0f * x.sums;
    constexpr float k16 = 1.0f / 16.0f;
    return w.d * dot(acc * float4(1.0f, k16, 1.0f, k16), w.scales) - w.m * dot(x.sums, w.mins);
  }
};

// q4_k with a fifth bit, which joins the other four of a weight: at bit 4, or at bit 8 of those
// that are read as 16 times their value.
struct GemvQ5K {
  static constexpr constant uint kLanes = GemvQ4K::kLanes;
  static constexpr constant uint kGroup = GemvQ4K::kGroup;
  device const ushort* qs;
  device const uchar* qh;
  device const ushort* scales;
  device const half* dm;
  uint stride;

  template <typename T>
  using X = GemvQ4K::X<T>;
  typedef GemvQ4K::W W;
  struct Row {
    GemvQ4K::Row low;
    device const uint2* h;
    uint chunk;  // 0 or 1: the fifth bits of this lane's sub-blocks start at bit 2 chunk of a byte
  };
  Row row(ulong first, uint g, uint lane) const {
    return Row{GemvQ4K{qs, scales, dm, stride}.row(first, g, lane),
               (device const uint2*)(qh + first * (stride / 8) + 32 * g + 8 * (lane % 4)),
               (lane % 8) / 4};
  }
  void next(thread Row& p, thread const GemvRows& rows, uint r) const {
    GemvQ4K{qs, scales, dm, stride}.next(p.low, rows, r);
    p.h += row_step(rows, r, stride / 64);
  }
  static W load(thread const Row& p) {
    constexpr uint kLow = 0x000F000Fu, kHigh = 0x00F000F0u;  // of bytes 0 and 2 of a word
    constexpr uint kFifth = 0x00100010u, kFifth16 = 0x01000100u;
    const uint2 lo = p.low.q[0];
    const uint2 hi = p.low.q[8];
    const uint2 h = *p.h >> (2 * p.chunk);  // sub-blocks a, b, c, e at bits 0, 1, 4, 5
    return W{float4(sdx_halves((lo & kLow) | ((h << 4) & kFifth))),
             float4(sdx_halves(((lo >> 8) & kLow) | ((h >> 4) & kFifth))),
             float4(sdx_halves((lo & kHigh) | ((h << 7) & kFifth16))),
             float4(sdx_halves(((lo >> 8) & kHigh) | ((h >> 1) & kFifth16))),
             float4(sdx_halves((hi & kLow) | (h & kFifth))),
             float4(sdx_halves(((hi >> 8) & kLow) | ((h >> 8) & kFifth))),
             float4(sdx_halves((hi & kHigh) | ((h << 3) & kFifth16))),
             float4(sdx_halves(((hi >> 8) & kHigh) | ((h >> 5) & kFifth16))),
             GemvQ4K::scales_at(p.low.s),
             GemvQ4K::mins_at(p.low.s),
             float(p.low.d[0]),
             float(p.low.d[1])};
  }
  template <typename T>
  static float term(thread const X<T>& x, thread const W& w) {
    return GemvQ4K::term(x, w);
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

  // A lane holds positions l0 .. l0 + 3 of the four 32-weight parts of one 128-weight half, in the
  // order 0, 2, 1, 3.
  template <typename T>
  struct X {
    vec<T, 4> v0, v1, v2, v3;
    float4 sums;
    X(device const T* x, uint g, uint lane) {
      device const vec<T, 4>* v =
          (device const vec<T, 4>*)(x + 256 * g + 128 * ((lane % 16) / 8) + 4 * (lane % 8));
      v0 = v[0].xzyw;
      v1 = v[8].xzyw;
      v2 = v[16].xzyw;
      v3 = v[24].xzyw;
      sums = float4(dot(float4(v0), 1.0f), dot(float4(v1), 1.0f), dot(float4(v2), 1.0f),
                    dot(float4(v3), 1.0f));
    }
  };
  struct Row {
    device const uint* l;
    device const uint* h;
    device const char* s;
    device const half* d;
  };
  struct W {
    float4 v0, v1, v2, v3, s;  // 1024 + 32 + the weights
    float d;
  };
  Row row(ulong first, uint g, uint lane) const {
    const uint snb = stride / 256;
    const uint half_ = (lane % 16) / 8;
    const uint l0 = (lane % 8) * 4;
    return Row{(device const uint*)(ql + first * snb * 128 + 128 * g + 64 * half_ + l0),
               (device const uint*)(qh + first * snb * 64 + 64 * g + 32 * half_ + l0),
               scales + first * snb * 16 + 16 * g + 8 * half_ + l0 / 16, d + first * snb + g};
  }
  void next(thread Row& p, thread const GemvRows& rows, uint r) const {
    const uint snb = stride / 256;
    p.l += row_step(rows, r, snb * 32);
    p.h += row_step(rows, r, snb * 16);
    p.s += row_step(rows, r, snb * 16);
    p.d += row_step(rows, r, snb);
  }
  static W load(thread const Row& p) {
    const uint a = p.l[0];
    const uint c = p.l[8];
    const uint h = p.h[0];
    // Bytes 0 and 2 of a word, then 1 and 3.
    const uint2 a2 = uint2(a, a >> 8);
    const uint2 c2 = uint2(c, c >> 8);
    const uint2 h2 = uint2(h, h >> 8);
    return W{float4(sdx_halves((a2 & 0x000F000Fu) | ((h2 << 4) & 0x00300030u))),
             float4(sdx_halves((c2 & 0x000F000Fu) | ((h2 << 2) & 0x00300030u))),
             float4(sdx_halves(((a2 >> 4) & 0x000F000Fu) | (h2 & 0x00300030u))),
             float4(sdx_halves(((c2 >> 4) & 0x000F000Fu) | ((h2 >> 2) & 0x00300030u))),
             float4(p.s[0], p.s[2], p.s[4], p.s[6]),
             float(*p.d)};
  }
  template <typename T>
  static float term(thread const X<T>& x, thread const W& w) {
    return w.d * dot(float4(dot(float4(x.v0), w.v0), dot(float4(x.v1), w.v1),
                            dot(float4(x.v2), w.v2), dot(float4(x.v3), w.v3)) -
                         1056.0f * x.sums,
                     w.s);
  }
};

// q4_k with a group shared by 16 lanes instead of 8, for dense matrices: a lane holds half as many
// activations, so that those of four tokens fit the register file next to four rows. With 8 lanes
// four tokens leave room for one row only, and every row reads all activations again. Splitting the
// work of 8 lanes into two steps does not help: the compiler joins them. A lane has 8 positions of 2
// sub-blocks: the low (a) and high (b) nibbles of the 64-weight chunk lane / 4.
struct GemvQ4KWide {
  static constexpr constant uint kLanes = 16;
  static constexpr constant uint kGroup = 256;
  GemvQ4K base;

  template <typename T>
  struct X {
    vec<T, 4> ae, ao, be, bo;
    float2 sums;
    X(device const T* x, uint g, uint lane) {
      typedef vec<T, 4> T4;
      device const T4* v =
          (device const T4*)(x + 256 * g + 64 * ((lane % 16) / 4) + 8 * (lane % 4));
      const T4 a0 = v[0], a1 = v[1], b0 = v[8], b1 = v[9];
      sums = float2(sdx_sum(a0, a1), sdx_sum(b0, b1));
      ae = T4(a0.xz, a1.xz);
      ao = T4(a0.yw, a1.yw);
      be = T4(b0.xz, b1.xz);
      bo = T4(b0.yw, b1.yw);
    }
  };
  struct Row {
    device const uint2* q;
    device const ushort* s;
    device const half* d;
    bool upper;  // chunk 2 or 3, whose 6-bit scales and mins are stored in pieces
  };
  // 1024 + the low nibbles (a), 1024 + 16 times the high ones (b).
  struct W {
    half4 ae, ao, be, bo;
    float2 scales, mins;
  };
  Row row(ulong first, uint g, uint lane) const {
    const uint snb = base.stride / 256;
    const uint chunk = (lane % 16) / 4;
    return Row{(device const uint2*)(base.qs + first * snb * 64 + 64 * g + 16 * chunk +
                                     4 * (lane % 4)),
               base.scales + first * snb * 6 + 6 * g + chunk % 2, base.dm + first * snb * 2 + 2 * g,
               chunk >= 2};
  }
  void next(thread Row& p, thread const GemvRows& rows, uint r) const {
    const uint snb = base.stride / 256;
    p.q += row_step(rows, r, snb * 16);
    p.s += row_step(rows, r, snb * 6);
    p.d += row_step(rows, r, snb * 2);
  }
  static float2 pair_of(ushort v) {
    return float2(sdx_u10_to_half(ushort4(v & 0xFF, v >> 8, 0, 0)).xy);
  }
  // `ae5` .. `bo5`: the bits of the weights above the lowest four, in place.
  static W decode(thread const Row& p, uint2 ae5, uint2 ao5, uint2 be5, uint2 bo5) {
    constexpr uint kLow = 0x000F000Fu, kHigh = 0x00F000F0u;  // of bytes 0 and 2 of a word
    const uint2 q = *p.q;
    const ushort s0 = p.s[0], s2 = p.s[2], s4 = p.s[4];
    const ushort scale = p.upper ? (s4 & 0x0F0F) | ((s0 & 0xC0C0) >> 2) : s0 & 0x3F3F;
    const ushort least = p.upper ? ((s4 >> 4) & 0x0F0F) | ((s2 & 0xC0C0) >> 2) : s2 & 0x3F3F;
    return W{sdx_halves((q & kLow) | ae5),
             sdx_halves(((q >> 8) & kLow) | ao5),
             sdx_halves((q & kHigh) | be5),
             sdx_halves(((q >> 8) & kHigh) | bo5),
             float(p.d[0]) * float2(1.0f, 1.0f / 16.0f) * pair_of(scale),
             float(p.d[1]) * pair_of(least)};
  }
  static W load(thread const Row& p) { return decode(p, 0, 0, 0, 0); }
  template <typename T>
  static float term(thread const X<T>& x, thread const W& w) {
    const float2 acc = float2(dot(float4(x.ae), float4(w.ae)) + dot(float4(x.ao), float4(w.ao)),
                              dot(float4(x.be), float4(w.be)) + dot(float4(x.bo), float4(w.bo))) -
                       1024.0f * x.sums;
    return dot(acc, w.scales) - dot(x.sums, w.mins);
  }
};

// GemvQ5K in the same way.
struct GemvQ5KWide {
  static constexpr constant uint kLanes = GemvQ4KWide::kLanes;
  static constexpr constant uint kGroup = GemvQ4KWide::kGroup;
  GemvQ5K base;

  template <typename T>
  using X = GemvQ4KWide::X<T>;
  typedef GemvQ4KWide::W W;
  struct Row {
    GemvQ4KWide::Row low;
    device const uint2* h;
    uint chunk;  // 0 to 3: the fifth bits of this lane's sub-blocks start at bit 2 chunk of a byte
  };
  GemvQ4KWide low() const { return {{base.qs, base.scales, base.dm, base.stride}}; }
  Row row(ulong first, uint g, uint lane) const {
    return Row{low().row(first, g, lane),
               (device const uint2*)(base.qh + first * (base.stride / 8) + 32 * g + 8 * (lane % 4)),
               (lane % 16) / 4};
  }
  void next(thread Row& p, thread const GemvRows& rows, uint r) const {
    low().next(p.low, rows, r);
    p.h += row_step(rows, r, base.stride / 64);
  }
  static W load(thread const Row& p) {
    constexpr uint kFifth = 0x00100010u, kFifth16 = 0x01000100u;
    const uint2 h = *p.h >> (2 * p.chunk);  // sub-blocks a and b at bits 0 and 1 of a byte
    return GemvQ4KWide::decode(p.low, (h << 4) & kFifth, (h >> 4) & kFifth, (h << 7) & kFifth16,
                               (h >> 1) & kFifth16);
  }
  template <typename T>
  static float term(thread const X<T>& x, thread const W& w) {
    return GemvQ4KWide::term(x, w);
  }
};

// The groups of weights are dealt to the teams of kLanes lanes, all rows of a group to one team. K
// = 2304 has 9 groups of q4_k for 4 teams: when a last round would leave teams idle, every team
// takes a single row of the groups that are left instead. In units of a group of one row that round
// then takes `ceil(left / teams per row)` instead of kRows.
template <typename T, typename Loader>
static inline void gemv_add_as(Loader w, device const T* x, GemvRows rows, uint k, uint lane,
                               thread float* sum) {
  constexpr uint teams = 32 / Loader::kLanes;
  const uint team = lane / Loader::kLanes;
  const uint groups = k / Loader::kGroup;
  const uint left = groups % teams;
  const uint per_row = max(teams / kRows, 1u);
  const bool deal = left != 0 && teams % kRows == 0 && (left + per_row - 1) / per_row < kRows;
  const uint whole = deal ? groups - left : groups;
  for (uint g = team; g < whole; g += teams) {
    const typename Loader::template X<T> xv(x, g, lane);
    typename Loader::Row row = w.row(rows.first + rows.at(0), g, lane);
    for (uint r = 0; r < kRows; ++r) {
      sum[r] += Loader::term(xv, Loader::load(row));
      w.next(row, rows, r);
    }
  }
  if (deal) {
    const uint mine = team / per_row;
    const ulong at = rows.first + rows.at(mine);
    float rest = 0.0f;
    for (uint g = whole + team % per_row; g < groups; g += per_row) {
      const typename Loader::template X<T> xv(x, g, lane);
      rest += Loader::term(xv, Loader::load(w.row(at, g, lane)));
    }
    for (uint r = 0; r < kRows; ++r) {
      sum[r] += r == mine ? rest : 0.0f;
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

// Two tokens in 1.2 times the time of one; half inputs only. As f32 the activations do not fit the
// register file, and the time doubles.
template <typename Loader>
static inline void gemv_add2(Loader w, device const float* x, ulong at_a, ulong at_b, GemvRows rows,
                             uint k, uint lane, thread float* sum_a, thread float* sum_b) {
  for (uint g = lane / Loader::kLanes; g < k / Loader::kGroup; g += 32 / Loader::kLanes) {
    const typename Loader::template X<half> xa((device const half*)x + at_a, g, lane);
    const typename Loader::template X<half> xb((device const half*)x + at_b, g, lane);
    typename Loader::Row row = w.row(rows.first + rows.at(0), g, lane);
    for (uint r = 0; r < kRows; ++r) {
      const typename Loader::W weights = Loader::load(row);
      sum_a[r] += Loader::term(xa, weights);
      sum_b[r] += Loader::term(xb, weights);
      w.next(row, rows, r);
    }
  }
}

// Up to four tokens (3 and 4 are the passes of speculative decoding) in a single pass over the
// weights, half inputs only: every weight is decoded once and used for all of them. The first token
// is at `x`, the others `x_stride` values on.
template <uint N, typename Loader>
static inline void gemv_addn(Loader w, device const float* x, uint x_stride, GemvRows rows, uint k,
                             uint lane, thread float* sum_a, thread float* sum_b, thread float* sum_c,
                             thread float* sum_d) {
  device const half* xh = (device const half*)x;
  for (uint g = lane / Loader::kLanes; g < k / Loader::kGroup; g += 32 / Loader::kLanes) {
    const typename Loader::template X<half> xa(xh, g, lane);
    const typename Loader::template X<half> xb(xh + x_stride, g, lane);
    const typename Loader::template X<half> xc(xh + (N > 2 ? 2 * x_stride : 0), g, lane);
    const typename Loader::template X<half> xd(xh + (N > 3 ? 3 * x_stride : 0), g, lane);
    typename Loader::Row row = w.row(rows.first + rows.at(0), g, lane);
    for (uint r = 0; r < kRows; ++r) {
      const typename Loader::W weights = Loader::load(row);
      sum_a[r] += Loader::term(xa, weights);
      sum_b[r] += Loader::term(xb, weights);
      if (N > 2) {
        sum_c[r] += Loader::term(xc, weights);
      }
      if (N > 3) {
        sum_d[r] += Loader::term(xd, weights);
      }
      w.next(row, rows, r);
    }
  }
}

// The dot product from the lanes' parts.
static inline float gemv_result(float sum) {
  return simd_sum(sum) * (kHalfInput ? SDX_HALF_INPUT_SCALE : 1.0f);
}

#endif  // SYDRIX_SDX_GEMV_H
