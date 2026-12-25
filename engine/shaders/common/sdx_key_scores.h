// The scores of 32 keys of the cache for blocks of 8 queries, on the simdgroup_matrix units.
#ifndef SYDRIX_SDX_KEY_SCORES_H
#define SYDRIX_SDX_KEY_SCORES_H

#include <metal_stdlib>

using namespace metal;

#define SDX_UNROLL _Pragma("clang loop unroll(full)")

// s[4 r + k] = K Q^T, a block of scores [key][row], for the row blocks r and the 8 * `n8` keys from
// `keys` on. Transposing the keys while reading them instead took 6% longer.
template <bool kAll, uint kDim, uint kRows>
static inline void score_keys(thread simdgroup_float8x8* s, threadgroup const half* q,
                              device const half* keys, ushort n8) {
  constexpr ushort kRowBlocks = kRows / 8;
  SDX_UNROLL for (ushort i = 0; i < 4 * kRowBlocks; ++i) {
    s[i] = make_filled_simdgroup_matrix<float, 8>(0);
  }
  for (ushort d = 0; d < kDim / 8; ++d) {
    simdgroup_half8x8 mk[4];
    simdgroup_half8x8 mq[kRowBlocks];
    SDX_UNROLL for (ushort i = 0; i < 4; ++i) {
      if (kAll || i < n8) {
        simdgroup_load(mk[i], keys + 8 * i * kDim + 8 * d, kDim, 0, false);
      } else {
        mk[i] = make_filled_simdgroup_matrix<half, 8>(0);
      }
    }
    SDX_UNROLL for (ushort i = 0; i < kRowBlocks; ++i) {
      simdgroup_load(mq[i], q + 8 * d * kRows + 8 * i, kRows, 0, false);
    }
    SDX_UNROLL for (ushort i = 0; i < 4 * kRowBlocks; ++i) {
      simdgroup_multiply_accumulate(s[i], mk[i % 4], mq[i / 4], s[i]);
    }
  }
}

#endif  // SYDRIX_SDX_KEY_SCORES_H
