// Per-dtype dequantization of 16 consecutive weights of one weight row into a T4x4 (T = half or
// float, a template argument), straight from the .sdx planes (sdx-format.md §2.4). Metal only. The
// functions know nothing about matmul: they take the plane pointers of ONE row (already offset to
// that row) and the index k0 of the first weight inside the row (a multiple of 16), so the
// embedding gather (k_embed.metal) and the GEMM tiles (sdx_gemm.h) share them.
// Values are the exact GGUF ones, computed in f32 and rounded once to T.
//
// Alignment: the row pointers must be 16-byte aligned for the 16-byte plane reads, which the
// planes' 256-byte alignment gives for every row of a quantized matrix (q5_0: K a multiple of 32);
// f16 rows need 8-byte alignment (K a multiple of 4).
#ifndef SYDRIX_SDX_DEQUANT_H
#define SYDRIX_SDX_DEQUANT_H

#include <metal_stdlib>

using namespace metal;

// Small integers to half without the convert instruction, which runs at a quarter of the ALU rate
// on Apple GPUs while bitwise ops, half adds and half operands in f32 math run at full rate
// (philipturner/metal-benchmarks). For v < 1024 the bit pattern 0x6400 | v is the half 1024 + v,
// so both functions are exact. Only worth it where a kernel is ALU-bound: k_gemv_q4_k and _q6_k
// gain 3-5%, k_gemv_q8_0 and the k_gemm_* loaders nothing.
static inline half4 sdx_u10_to_half(ushort4 v) { return as_type<half4>(v | 0x6400) - 1024.0h; }
// 6-bit value minus 32 (q6_k).
static inline half4 sdx_u6_minus32_to_half(ushort4 v) {
  return as_type<half4>(v | 0x6400) - 1056.0h;
}

// f16 row of k weights. Weights at or beyond k read as 0, so a K tail (k % 32 != 0, any multiple
// of 4) needs no special case in the caller.
template <typename T>
static inline matrix<T, 4, 4> sdx_dequant_f16(device const half* row, uint k0, uint k) {
  matrix<T, 4, 4> r;
  device const half4* w4 = (device const half4*)row + k0 / 4;
  for (uint j = 0; j < 4; ++j) {
    r[j] = k0 + 4 * j < k ? vec<T, 4>(w4[j]) : vec<T, 4>(0);
  }
  return r;
}

// q8_0: qs int8 [k] and scales f16 [k / 32] of the row; w = scale * q.
template <typename T>
static inline matrix<T, 4, 4> sdx_dequant_q8_0(device const char* qs_row,
                                               device const half* scales_row, uint k0) {
  const float d = float(scales_row[k0 / 32]);
  device const char4* q = (device const char4*)(qs_row + k0);
  matrix<T, 4, 4> r;
  for (uint j = 0; j < 4; ++j) {
    r[j] = vec<T, 4>(float4(q[j]) * d);
  }
  return r;
}

// q5_0: per group of 32 weights qs 16 bytes (low 4 bits: weights 0..15 in the low nibbles, 16..31
// in the high ones), qh 32 bits (bit i = fifth bit of weight i) and an f16 scale; w = scale * (q -
// 16).
template <typename T>
static inline matrix<T, 4, 4> sdx_dequant_q5_0(device const uchar* qs_row,
                                               device const ushort* qh_row,
                                               device const half* scales_row, uint k0) {
  const uint g = k0 / 32;
  const ushort shift = (k0 & 16) != 0 ? 4 : 0;
  const ushort bits = qh_row[k0 / 16];
  const float d = float(scales_row[g]);
  device const uchar4* q = (device const uchar4*)(qs_row + 16 * g);
  matrix<T, 4, 4> r;
  for (ushort j = 0; j < 4; ++j) {
    const ushort4 low = (ushort4(q[j]) >> shift) & 0xF;
    const ushort4 high = ((ushort4(bits >> (4 * j)) >> ushort4(0, 1, 2, 3)) & 1) << 4;
    r[j] = vec<T, 4>(d * float4(short4(low | high) - 16));
  }
  return r;
}

// get_scale_min_k4 of llama.cpp: 6-bit (scale, min) of sub-block j in 0..7 of a super-block's 12
// scale bytes.
static inline ushort2 sdx_q4k_scale_min(ushort j, device const uchar* q) {
  if (j < 4) {
    return ushort2(q[j] & 63, q[j + 4] & 63);
  }
  return ushort2((q[j + 4] & 0xF) | ((q[j - 4] & 0xC0) >> 2),
                 (q[j + 4] >> 4) | ((q[j] & 0xC0) >> 2));
}

// q4_k: per super-block of 256 weights qs 128 bytes, scales 12 bytes, dm = (f16 d, f16 dmin);
// the row's planes hold k / 256 super-blocks each. w = (d * sc) * q - dmin * m. 16 weights never
// cross a 32-weight sub-block, so one (sc, m) pair serves them all.
template <typename T>
static inline matrix<T, 4, 4> sdx_dequant_q4_k(device const uchar* qs_row,
                                               device const uchar* scales_row,
                                               device const half* dm_row, uint k0) {
  const uint b = k0 / 256;
  const ushort i = ushort(k0) % 256;
  const ushort chunk = i / 64;    // 64-weight chunk: 32 bytes, low nibbles then high nibbles
  const bool hi = (i & 32) != 0;  // high nibbles, read in place as 16 x value
  const ushort l = i % 32;        // first byte of the 16 inside the chunk
  const ushort2 sm = sdx_q4k_scale_min(2 * chunk + ushort(hi), scales_row + b * 12);
  const float d1 = float(dm_row[2 * b]) * float(sm.x) * (hi ? 1.0f / 16.0f : 1.0f);
  const float m1 = float(dm_row[2 * b + 1]) * float(sm.y);
  const ushort mask = hi ? 0xF0 : 0x0F;
  device const uchar4* q = (device const uchar4*)(qs_row + b * 128 + 32 * chunk + l);
  matrix<T, 4, 4> r;
  for (ushort j = 0; j < 4; ++j) {
    r[j] = vec<T, 4>(float4(ushort4(q[j]) & mask) * d1 - m1);
  }
  return r;
}

// q5_k: q4_k with a fifth bit. qh holds 32 bytes per super-block: bit 2 c of byte l belongs to
// weight 64 c + l, bit 2 c + 1 to weight 64 c + 32 + l. w = (d * sc) * q - dmin * m.
template <typename T>
static inline matrix<T, 4, 4> sdx_dequant_q5_k(device const uchar* qs_row,
                                               device const uchar* qh_row,
                                               device const uchar* scales_row,
                                               device const half* dm_row, uint k0) {
  const uint b = k0 / 256;
  const ushort i = ushort(k0) % 256;
  const ushort j = i / 32;
  const ushort l = i % 32;
  const ushort shift = 4 * (j % 2);
  const ushort2 sm = sdx_q4k_scale_min(j, scales_row + b * 12);
  const float d1 = float(dm_row[2 * b]) * float(sm.x);
  const float m1 = float(dm_row[2 * b + 1]) * float(sm.y);
  device const uchar4* q = (device const uchar4*)(qs_row + b * 128 + 32 * (j / 2) + l);
  device const uchar4* h = (device const uchar4*)(qh_row + b * 32 + l);
  matrix<T, 4, 4> r;
  for (ushort n = 0; n < 4; ++n) {
    const ushort4 low = (ushort4(q[n]) >> shift) & 0xF;
    const ushort4 high = ((ushort4(h[n]) >> j) & 1) << 4;
    r[n] = vec<T, 4>(float4(low | high) * d1 - m1);
  }
  return r;
}

// q6_k: per super-block ql 128 bytes (low 4 bits), qh 64 bytes (high 2 bits), 16 int8 scales and
// an f16 d. w = (d * sc) * (q - 32). In each 128-weight half h, l in 0..31 holds weights l,
// l + 32, l + 64, l + 96 (quarters 0..3) in ql[64h + l], ql[64h + 32 + l] (low / high nibbles)
// and qh[32h + l] (bit pairs).
template <typename T>
static inline matrix<T, 4, 4> sdx_dequant_q6_k(device const uchar* ql_row,
                                               device const uchar* qh_row,
                                               device const char* scales_row,
                                               device const half* d_row, uint k0) {
  const uint b = k0 / 256;
  const ushort i = ushort(k0) % 256;
  const ushort h = i / 128;
  const ushort quarter = (i % 128) / 32;
  const ushort l = i % 32;
  device const uchar4* lp =
      (device const uchar4*)(ql_row + b * 128 + 64 * h + (quarter & 1) * 32 + l);
  device const uchar4* hp = (device const uchar4*)(qh_row + b * 64 + 32 * h + l);
  const float dl = float(d_row[b]) * float(scales_row[b * 16 + i / 16]);
  const ushort lo_shift = quarter < 2 ? 0 : 4;
  const ushort hi_shift = 2 * quarter;
  matrix<T, 4, 4> r;
  for (ushort j = 0; j < 4; ++j) {
    const ushort4 low = (ushort4(lp[j]) >> lo_shift) & 0xF;
    const ushort4 high = (ushort4(hp[j]) >> hi_shift) & 3;
    r[j] = vec<T, 4>(dl * float4(short4(low | (high << 4)) - 32));
  }
  return r;
}

#endif  // SYDRIX_SDX_DEQUANT_H
