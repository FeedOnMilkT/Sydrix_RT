// Quantized weight rows as int8 with one scale per row, for a compute unit that takes its weights
// at run time (ADR-015): w ~ y / 256 * scale. One simdgroup per row.
//
// The scale comes from a bound on the row's largest weight that the scales of the blocks give, not
// from the weights themselves: 25% less time for 2% more rounding error (Mellum 2, q4_k).
// Weight planes at buffers 1, 4, 5, 6 as in k_gemm.metal.
#include <metal_stdlib>

#include "sdx_gemm.h"
#include "sdx_params_moe.h"
#include "sdx_shared.h"

using namespace metal;

// bound(): no weight of the 32 from k0 on is larger.
struct UnpackQ8 {
  GemmQ8 w;
  float bound(uint row, uint k0) const {
    return 127.0f * abs(float(w.scales[(ulong)row * (w.stride / 32) + k0 / 32]));
  }
};

struct UnpackQ5 {
  GemmQ5 w;
  float bound(uint row, uint k0) const {
    return 16.0f * abs(float(w.scales[(ulong)row * (w.stride / 32) + k0 / 32]));
  }
};

// q4_k and q5_k: `kMost` is the largest stored value.
template <typename Loader, uint kMost>
struct UnpackSubBlocks {
  Loader w;
  float bound(uint row, uint k0) const {
    const ulong b = (ulong)row * (w.stride / 256) + k0 / 256;
    const ushort2 sm = sdx_q4k_scale_min(ushort(k0 % 256 / 32), w.scales + b * 12);
    const float least = float(w.dm[2 * b + 1]) * float(sm.y);
    return max(abs(float(kMost) * float(w.dm[2 * b]) * float(sm.x) - least), abs(least));
  }
};
typedef UnpackSubBlocks<GemmQ4K, 15> UnpackQ4K;
typedef UnpackSubBlocks<GemmQ5K, 31> UnpackQ5K;

struct UnpackQ6K {
  GemmQ6K w;
  float bound(uint row, uint k0) const {
    const ulong b = (ulong)row * (w.stride / 256) + k0 / 256;
    device const char* s = w.scales + b * 16 + k0 % 256 / 16;
    return 32.0f * abs(float(w.d[b])) * float(max(abs(int(s[0])), abs(int(s[1]))));
  }
};

// Grid (rows, matrices). tiles[i]: which of the matrices stacked in the weights is the i-th one;
// nothing is written for one without tokens.
template <typename Unpack>
static inline void unpack(Unpack u, device char4* y, device half* scales,
                          device const SdxMoeTile* tiles, constant SdxUnpackParams& p, uint2 tg,
                          uint lane) {
  if (tiles[tg.y].count == 0) {
    return;
  }
  const uint from = tiles[tg.y].expert * p.rows + tg.x;
  const uint to = p.first + tg.y * p.rows + tg.x;
  float top = 0.0f;
  for (uint k0 = 32 * lane; k0 < p.k; k0 += 32 * 32) {
    top = max(top, u.bound(from, k0));
  }
  top = max(simd_max(top), 1.0e-6f);
  const float to_int = 127.0f / top;
  device char4* row = y + (ulong)to * (p.y_stride / 4);
  auto weights = u.w.row(from);
  for (uint k0 = 16 * lane; k0 < p.k; k0 += 16 * 32) {
    weights.start(k0);
    const Weight4x4 w = weights.load(k0);
    for (uint j = 0; j < 4; ++j) {
      row[k0 / 4 + j] = char4(clamp(rint(float4(w[j]) * to_int), -127.0f, 127.0f));
    }
  }
  if (lane == 0) {
    scales[(ulong)to * p.scale_stride] = half(top * (256.0f / 127.0f));
  }
}

#define SDX_UNPACK_KERNEL(NAME, PLANES, UNPACK)                                             \
  kernel void k_unpack_##NAME(                                                              \
      PLANES, device char4* y [[buffer(2)]], constant SdxUnpackParams& p [[buffer(3)]],     \
      device const SdxMoeTile* tiles [[buffer(7)]], device half* scales_out [[buffer(8)]],  \
      uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { \
    unpack(UNPACK, y, scales_out, tiles, p, tg, lane);                                      \
  }

#define SDX_PLANES_Q8 device const char *qs [[buffer(1)]], device const half *scales [[buffer(4)]]
SDX_UNPACK_KERNEL(q8_0, SDX_PLANES_Q8, (UnpackQ8{{qs, scales, p.w_stride}}))

#define SDX_PLANES_Q5                                                          \
  device const uchar *qs [[buffer(1)]], device const ushort *qh [[buffer(4)]], \
      device const half *scales [[buffer(5)]]
SDX_UNPACK_KERNEL(q5_0, SDX_PLANES_Q5, (UnpackQ5{{qs, qh, scales, p.w_stride}}))

#define SDX_PLANES_Q4K                                                            \
  device const uchar *qs [[buffer(1)]], device const uchar *scales [[buffer(4)]], \
      device const half *dm [[buffer(5)]]
SDX_UNPACK_KERNEL(q4_k, SDX_PLANES_Q4K, (UnpackQ4K{{qs, scales, dm, p.w_stride}}))

#define SDX_PLANES_Q5K                                                        \
  device const uchar *qs [[buffer(1)]], device const uchar *qh [[buffer(4)]], \
      device const uchar *scales [[buffer(5)]], device const half *dm [[buffer(6)]]
SDX_UNPACK_KERNEL(q5_k, SDX_PLANES_Q5K, (UnpackQ5K{{qs, qh, scales, dm, p.w_stride}}))

#define SDX_PLANES_Q6K                                                        \
  device const uchar *ql [[buffer(1)]], device const uchar *qh [[buffer(4)]], \
      device const char *scales [[buffer(5)]], device const half *d [[buffer(6)]]
SDX_UNPACK_KERNEL(q6_k, SDX_PLANES_Q6K, (UnpackQ6K{{ql, qh, scales, d, p.w_stride}}))
