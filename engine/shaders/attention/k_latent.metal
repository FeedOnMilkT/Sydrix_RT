// Gated multi-head latent attention (arch-descriptor.md §4.3) over a cache of latents: a row of
// [kv_rank | rotary_dim] f16 values per position, the normalized latent and the rotated key, which
// all heads share. The queries are taken to that space (k_up_t) instead of every key and value to
// that of the heads:
//   k_latent_prep     normalizes the query latents, and stores those of the keys in the cache
//   k_latent_queries  the queries in the space of the cache, in tiles
//   k_latent_attention_16 / _32, or _few_16 / _few_32 and k_latent_merge for few tokens
// For many tokens at once k_latent_unfolded.metal is less work.
//
// The value matrix comes after the attention. It and the gate of a head are linear, so the gate
// goes first and needs no dispatch of its own.
#include <metal_stdlib>

#include "sdx_half_input.h"
#include "sdx_latent.h"
#include "sdx_params_latent.h"
#include "sdx_shared.h"
#include "sdx_softmax.h"

using namespace metal;

#define SDX_UNROLL _Pragma("clang loop unroll(full)")

// A simdgroup per token. `q_latent` [rows, q_rank] is a matmul input.
kernel void k_latent_prep(device const float* down [[buffer(0)]],
                          device const float4* q_norm [[buffer(1)]],
                          device const float4* kv_norm [[buffer(2)]],
                          device const float* inv_freq [[buffer(3)]],
                          device half* cache [[buffer(4)]], device float4* q_latent [[buffer(5)]],
                          constant SdxLatentParams& p [[buffer(6)]],
                          uint t [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  device const float* row = down + (ulong)t * down_width(p);
  device const packed_float4* q = (device const packed_float4*)row;
  device const packed_float4* kv = (device const packed_float4*)(row + p.q_rank);
  device const float* rotary = row + p.q_rank + p.kv_rank;
  float2 squares = 0.0f;
  for (uint i = lane; i < p.q_rank / 4; i += 32) {
    squares.x += dot(float4(q[i]), float4(q[i]));
  }
  for (uint i = lane; i < p.kv_rank / 4; i += 32) {
    squares.y += dot(float4(kv[i]), float4(kv[i]));
  }
  const float2 inv =
      precise::rsqrt(simd_sum(squares) / float2(float(p.q_rank), float(p.kv_rank)) + p.eps);
  for (uint i = lane; i < p.q_rank / 4; i += 32) {
    store_input(q_latent, (ulong)t * p.q_rank / 4 + i, q[i] * inv.x * (q_norm[i] + p.offset));
  }
  device half* slot = cache + (ulong)(p.pos0 + t) * (p.kv_rank + p.rotary_dim);
  for (uint i = lane; i < p.kv_rank / 4; i += 32) {
    ((device packed_half4*)slot)[i] = half4(kv[i] * inv.y * (kv_norm[i] + p.offset));
  }
  for (uint i = lane; i < p.rotary_dim / 2; i += 32) {
    const uint2 d = pair_dims(i, p);
    const float2 v = rotate(float2(rotary[d.x], rotary[d.y]), float(p.pos0 + t) * inv_freq[i]);
    slot[p.kv_rank + d.x] = half(v.x);
    slot[p.kv_rank + d.y] = half(v.y);
  }
}

// Threads = (kv_rank + rotary_dim / 2, rows * n_heads rounded up to whole tiles). `latent` [rows *
// n_heads, kv_rank]: the first part of the queries times k_up_t; `q` [rows, n_heads, nope_dim +
// rotary_dim]: the second one is still to be rotated. tiles: [tile][dim][row].
kernel void k_latent_queries(device const float* latent [[buffer(0)]],
                             device const float* q [[buffer(1)]],
                             device const float* inv_freq [[buffer(2)]],
                             device half* tiles [[buffer(3)]],
                             constant SdxLatentParams& p [[buffer(4)]],
                             uint2 at [[thread_position_in_grid]]) {
  const uint row = at.y;
  const bool valid = row < p.rows * p.n_heads;
  device half* tile = tiles +
                      (ulong)(row / p.tile_rows) * p.tile_rows * (p.kv_rank + p.rotary_dim) +
                      row % p.tile_rows;
  if (at.x < p.kv_rank) {
    tile[at.x * p.tile_rows] = valid ? half(latent[(ulong)row * p.kv_rank + at.x] * p.scale) : 0.0h;
    return;
  }
  const uint i = at.x - p.kv_rank;
  const uint2 d = pair_dims(i, p);
  float2 v = 0.0f;
  if (valid) {
    device const float* x = q + (ulong)row * (p.nope_dim + p.rotary_dim) + p.nope_dim;
    v = rotate(float2(x[d.x], x[d.y]), float(p.pos0 + row / p.n_heads) * inv_freq[i]) * p.scale;
  }
  tile[(p.kv_rank + d.x) * p.tile_rows] = half(v.x);
  tile[(p.kv_rank + d.y) * p.tile_rows] = half(v.y);
}

// Grid = (tiles, slices), threadgroups of 4 simdgroups. One has 8 kR rows (heads of tokens) and
// the keys of a slice, a step at a time: the scores (Q Kᵀ) with the keys shared out
// among the simdgroups, an online softmax in threadgroup memory, then P V with the latent dims
// shared out, as in k_attention_prefill. Too many dims to keep the sums in registers: they are in
// `out` [slice][row][kv_rank] between the steps.
//
// Keys are read in groups of 8, so the group holding the last one must lie inside the cache; those
// past a row's position get weight 0 and must be finite.
//
// Every load from the cache may be a wait for memory, so blocks are loaded kAhead columns of the
// scores at a time, and all keys of a step for the sums, before the first of them is used.
template <ushort kR, ushort kN, ushort kD, ushort kAhead>
static inline void latent_attention(device const half* tiles, device const half* cache,
                                    device const float* down, device float* out,
                                    device float2* stats, constant SdxLatentParams& p,
                                    threadgroup float* score, threadgroup float4* part_max,
                                    threadgroup float4* part_sum, threadgroup float* row_max,
                                    threadgroup float* rescale, uint2 tg, uint tid, uint sg,
                                    uint lane) {
  constexpr uint kRows = 8 * kR;
  constexpr ushort kB = kR * kN;  // kN: 8-blocks of keys of a simdgroup at a time; kD: of dims
  constexpr uint kSgs = SDX_LATENT_SGS;
  constexpr uint kMine = 8 * kN;
  constexpr uint kKeys = kSgs * kMine;
  const uint dims = p.kv_rank + p.rotary_dim;
  const uint all_rows = p.rows * p.n_heads;
  const uint r0 = tg.x * kRows;
  const uint nr = min(kRows, all_rows - r0);
  const uint begin = tg.y * p.slice_keys;
  // One past the last key that any row of the tile attends, or of the slice.
  const uint end = min(begin + p.slice_keys, p.pos0 + (r0 + nr - 1) / p.n_heads + 1);
  device const half* q = tiles + (ulong)tg.x * kRows * dims;
  const uint rows_per_slice = (all_rows + kRows - 1) / kRows * kRows;
  device float* sums = out + ((ulong)tg.y * rows_per_slice + r0) * p.kv_rank;
  const uint my_dims = p.kv_rank / kSgs;

  OnlineSoftmax<kRows, kKeys> softmax = {score, part_max, part_sum, row_max, rescale, 0};
  softmax.start(tid, sg, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint j0 = begin; j0 < end; j0 += kKeys) {
    const uint first = j0 + kMine * sg;
    threadgroup float* mine = score + kMine * sg;
    if (first < end) {
      simdgroup_float8x8 s[kB];  // [row block][key block], a block is [key][row]
      SDX_UNROLL for (ushort i = 0; i < kB; ++i) {
        s[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
      }
      // Past the last key a block is read again and its scores are dropped: a branch around every
      // load would cost more than the loads.
      const uint last = (end - first - 1) / 8;
      device const half* keys[kN];
      SDX_UNROLL for (ushort i = 0; i < kN; ++i) {
        keys[i] = cache + (ulong)(first + 8 * min(uint(i), last)) * dims;
      }
      for (uint d = 0; d < dims; d += 8 * kAhead) {
        simdgroup_half8x8 mk[kAhead][kN];
        simdgroup_half8x8 mq[kAhead][kR];
        SDX_UNROLL for (ushort a = 0; a < kAhead; ++a) {
          SDX_UNROLL for (ushort i = 0; i < kN; ++i) {
            simdgroup_load(mk[a][i], keys[i] + d + 8 * a, dims, 0, false);
          }
          SDX_UNROLL for (ushort i = 0; i < kR; ++i) {
            simdgroup_load(mq[a][i], q + (d + 8 * a) * kRows + 8 * i, kRows, 0, false);
          }
        }
        SDX_UNROLL for (ushort a = 0; a < kAhead; ++a) {
          SDX_UNROLL for (ushort i = 0; i < kB; ++i) {
            simdgroup_multiply_accumulate(s[i], mk[a][i % kN], mq[a][i / kN], s[i]);
          }
        }
      }
      SDX_UNROLL for (ushort i = 0; i < kB; ++i) {
        simdgroup_store(s[i], mine + 8 * (i / kN) * kKeys + 8 * (i % kN), kKeys, 0, true);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint reach = p.pos0 + (r0 + min(lane, nr - 1)) / p.n_heads + 1;
    softmax.step(sg, lane, 0, first < reach ? min(kMine, reach - first) : 0);

    // sums = diag(corr) sums + P V for this simdgroup's dims.
    const ushort k8 = ushort(min(kKeys / 8, (end - j0 + 7) / 8));
    for (uint d0 = my_dims * sg; d0 < my_dims * (sg + 1); d0 += 8 * kD) {
      simdgroup_float8x8 acc[kR * kD];  // [row block][dim block]
      SDX_UNROLL for (ushort b = 0; b < kR; ++b) {
        if (j0 == begin) {
          SDX_UNROLL for (ushort i = 0; i < kD; ++i) {
            acc[kD * b + i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
          }
          continue;
        }
        simdgroup_float8x8 c;
        simdgroup_load(c, rescale + 64 * b, 8, 0, false);
        SDX_UNROLL for (ushort i = 0; i < kD; ++i) {
          simdgroup_float8x8 old;
          simdgroup_load(old, sums + 8 * b * p.kv_rank + d0 + 8 * i, p.kv_rank, 0, false);
          acc[kD * b + i] = c * old;
        }
      }
      for (ushort k = 0; k < k8; ++k) {
        simdgroup_float8x8 mp[kR];
        simdgroup_half8x8 mv[kD];
        SDX_UNROLL for (ushort i = 0; i < kR; ++i) {
          simdgroup_load(mp[i], score + 8 * i * kKeys + 8 * k, kKeys, 0, false);
        }
        SDX_UNROLL for (ushort i = 0; i < kD; ++i) {
          simdgroup_load(mv[i], cache + (ulong)(j0 + 8 * k) * dims + d0 + 8 * i, dims, 0, false);
        }
        SDX_UNROLL for (ushort i = 0; i < kR * kD; ++i) {
          simdgroup_multiply_accumulate(acc[i], mp[i / kD], mv[i % kD], acc[i]);
        }
      }
      SDX_UNROLL for (ushort i = 0; i < kR * kD; ++i) {
        simdgroup_store(acc[i], sums + 8 * (i / kD) * p.kv_rank + d0 + 8 * (i % kD), p.kv_rank, 0,
                        false);
      }
    }
    simdgroup_barrier(mem_flags::mem_device);  // the next step reads them again
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (p.partial != 0) {
    if (sg == 0 && lane < nr) {
      stats[(ulong)tg.y * rows_per_slice + r0 + lane] = softmax.stats(lane);
    }
    return;
  }
  for (uint r = 0; r < nr; ++r) {
    const float f = gate_of(down, r0 + r, p) / softmax.total(r);
    for (uint d = my_dims * sg + lane; d < my_dims * (sg + 1); d += 32) {
      sums[(ulong)r * p.kv_rank + d] *= f;
    }
  }
}

#define SDX_LATENT_ATTENTION(name, rows, keys, ahead)                                            \
  kernel void name(                                                                              \
      device const half* tiles [[buffer(0)]], device const half* cache [[buffer(1)]],            \
      device const float* down [[buffer(2)]], device float* out [[buffer(3)]],                   \
      device float2* stats [[buffer(4)]], constant SdxLatentParams& p [[buffer(5)]],             \
      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],       \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {     \
    threadgroup float score[(rows) * (keys)]; /* S, then P in place: [row][key] */               \
    threadgroup float4 part_max[rows];                                                           \
    threadgroup float4 part_sum[rows];                                                           \
    threadgroup float row_max[2 * rows]; /* before / after the current step */                   \
    threadgroup float rescale[8 * rows]; /* diag(exp(old max - new max)) of each 8-row block */  \
    latent_attention<(rows) / 8, (keys) / 8 / SDX_LATENT_SGS, 128 / (rows), ahead>(              \
        tiles, cache, down, out, stats, p, score, part_max, part_sum, row_max, rescale, tg, tid, \
        sg, lane);                                                                               \
  }
SDX_LATENT_ATTENTION(k_latent_attention_16, 16, SDX_LATENT_KEYS(16), 2)
SDX_LATENT_ATTENTION(k_latent_attention_32, 32, SDX_LATENT_KEYS(32), 2)
SDX_LATENT_ATTENTION(k_latent_attention_few_16, 16, SDX_LATENT_FEW_KEYS, 4)
SDX_LATENT_ATTENTION(k_latent_attention_few_32, 32, SDX_LATENT_FEW_KEYS, 4)

// Grid = (kv_rank / 16, rows * n_heads), a simdgroup each: joins 16 dims of the slices, a slice per
// lane. `y` is a matmul input.
kernel void k_latent_merge(device const float* parts [[buffer(0)]],
                           device const float2* stats [[buffer(1)]],
                           device const float* down [[buffer(2)]], device float4* y [[buffer(3)]],
                           constant SdxLatentParams& p [[buffer(4)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint rows_per_slice = (p.rows * p.n_heads + p.tile_rows - 1) / p.tile_rows * p.tile_rows;
  float top = kNegLarge;
  for (uint s = lane; s < p.slices; s += 32) {
    top = max(top, stats[(ulong)s * rows_per_slice + tg.y].x);
  }
  top = simd_max(top);
  float total = 0.0f;
  float4x4 sum(0.0f);
  for (uint s = lane; s < p.slices; s += 32) {
    const ulong row = (ulong)s * rows_per_slice + tg.y;
    const float2 st = stats[row];
    if (st.y > 0.0f) {  // else no key of the slice is in reach, and its sums were never written
      const float weight = exp(st.x - top);
      total += weight * st.y;
      device const float4* part = (device const float4*)(parts + row * p.kv_rank) + 4 * tg.x;
      sum += weight * float4x4(part[0], part[1], part[2], part[3]);
    }
  }
  const float f = gate_of(down, tg.y, p) / simd_sum(total);
  SDX_UNROLL for (uint i = 0; i < 4; ++i) { sum[i] = simd_sum(sum[i]); }
  if (lane < 4) {
    store_input(y, (ulong)tg.y * p.kv_rank / 4 + 4 * tg.x + lane, sum[lane] * f);
  }
}
