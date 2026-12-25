// Gated multi-head latent attention (arch-descriptor.md §4.3) for many tokens. k_latent.metal takes
// the queries to the space of the cache, which costs nothing per key but makes every pair of a
// query and a key as wide as the latent. Here the keys and values of the heads are worked out from
// the latents, for a slab of SDX_LATENT_SLAB positions at a time, and the pairs are as narrow as a
// head. Which of the two is less work depends on the number of queries (LatentSpec::unfolds).
//
//   k_latent_weights_*           both matrices of every head, dequantized, side by side
//   k_latent_unfolded_queries    the queries in tiles, the rotary part rotated
//   k_latent_unfold              a slab: [head][key][nope_dim keys | v_dim values]
//   k_latent_unfolded_attention  goes on with the attention over that slab
#include <metal_stdlib>

#include "sdx_gemm.h"
#include "sdx_latent.h"
#include "sdx_params_latent.h"
#include "sdx_shared.h"
#include "sdx_softmax.h"

using namespace metal;

#define SDX_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint kValues = SDX_LATENT_UNFOLDED_V;
constant constexpr uint kRows = SDX_LATENT_UNFOLDED_ROWS;
constant constexpr uint kKeys = 128;  // per step, a quarter per simdgroup

// A simdgroup per row of a matrix that is stacked for all heads: row r of head h goes to
// y[h * head_step + r * row_step + column * col_step].
template <typename Loader>
static inline void dequantize(Loader w, device float* y, constant SdxLatentWeightsParams& p,
                              uint at, uint lane) {
  device float* to = y + (ulong)(at / p.rows) * p.head_step + (ulong)(at % p.rows) * p.row_step;
  auto row = w.row(at);
  for (uint k0 = 16 * lane; k0 < p.cols; k0 += 16 * 32) {
    row.start(k0);
    const Weight4x4 v = row.load(k0);
    SDX_UNROLL for (uint i = 0; i < 16; ++i) {
      if (k0 + i < p.cols) {
        to[(k0 + i) * p.col_step] = v[i / 4][i % 4];
      }
    }
  }
}

#define SDX_LATENT_WEIGHTS(NAME, LOADER, ...)                                           \
  kernel void k_latent_weights_##NAME(__VA_ARGS__, device float* y [[buffer(2)]],       \
                                      constant SdxLatentWeightsParams& p [[buffer(3)]], \
                                      uint at [[threadgroup_position_in_grid]],         \
                                      uint lane [[thread_index_in_simdgroup]]) {        \
    dequantize(LOADER, y, p, at, lane);                                                 \
  }
SDX_LATENT_WEIGHTS(f16, (GemmF16{w, p.cols, p.w_stride}), device const half* w [[buffer(1)]])
SDX_LATENT_WEIGHTS(q8_0, (GemmQ8{qs, scales, p.w_stride}), device const char* qs [[buffer(1)]],
                   device const half* scales [[buffer(4)]])
SDX_LATENT_WEIGHTS(q5_0, (GemmQ5{qs, qh, scales, p.w_stride}), device const uchar* qs [[buffer(1)]],
                   device const ushort* qh [[buffer(4)]], device const half* scales [[buffer(5)]])
SDX_LATENT_WEIGHTS(q4_k, (GemmQ4K{qs, scales, dm, p.w_stride}),
                   device const uchar* qs [[buffer(1)]], device const uchar* scales [[buffer(4)]],
                   device const half* dm [[buffer(5)]])
SDX_LATENT_WEIGHTS(q5_k, (GemmQ5K{qs, qh, scales, dm, p.w_stride}),
                   device const uchar* qs [[buffer(1)]], device const uchar* qh [[buffer(4)]],
                   device const uchar* scales [[buffer(5)]], device const half* dm [[buffer(6)]])
SDX_LATENT_WEIGHTS(q6_k, (GemmQ6K{ql, qh, scales, d, p.w_stride}),
                   device const uchar* ql [[buffer(1)]], device const uchar* qh [[buffer(4)]],
                   device const char* scales [[buffer(5)]], device const half* d [[buffer(6)]])

// Threads = (nope_dim + rotary_dim / 2, rows rounded up to whole tiles * n_heads). q
// [token][head][nope_dim | rotary_dim] -> tiles [head][tile of kRows tokens][dim][token]. Tokens
// that do not exist get zeros: a NaN there would spread to the others of its block.
kernel void k_latent_unfolded_queries(device const float* q [[buffer(0)]],
                                      device const float* inv_freq [[buffer(1)]],
                                      device half* tiles [[buffer(2)]],
                                      constant SdxLatentParams& p [[buffer(3)]],
                                      uint2 at [[thread_position_in_grid]]) {
  const uint dims = p.nope_dim + p.rotary_dim;
  const uint t = at.y / p.n_heads;
  const uint per_head = (p.rows + kRows - 1) / kRows;
  device const float* x = q + (ulong)at.y * dims;
  device half* tile =
      tiles + (ulong)(at.y % p.n_heads * per_head + t / kRows) * kRows * dims + t % kRows;
  const bool valid = t < p.rows;
  if (at.x < p.nope_dim) {
    tile[at.x * kRows] = valid ? half(x[at.x] * p.scale) : 0.0h;
    return;
  }
  const uint i = at.x - p.nope_dim;
  const uint2 d = p.nope_dim + pair_dims(i, p);
  float2 v = 0.0f;
  if (valid) {
    v = rotate(float2(x[d.x], x[d.y]), float(p.pos0 + t) * inv_freq[i]) * p.scale;
  }
  tile[d.x * kRows] = half(v.x);
  tile[d.y * kRows] = half(v.y);
}

// Grid = (blocks of 32 keys, blocks of 32 columns, n_heads), a simdgroup each. The blocks of a head
// come one after another, so that its weights stay in the cache of the GPU. Past the last key the
// last 8 are repeated.
kernel void k_latent_unfold(device const half* cache [[buffer(0)]],
                            device const float* weights [[buffer(1)]],
                            device half* slab [[buffer(2)]],
                            constant SdxLatentParams& p [[buffer(3)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float staged[32 * 32];
  const uint stride = p.kv_rank + p.rotary_dim;
  const uint width = p.nope_dim + kValues;
  const uint first = p.slab_begin + 32 * tg.x;
  const uint last = (p.slab_end - first - 1) / 8;
  device const half* x[4];
  SDX_UNROLL for (uint i = 0; i < 4; ++i) {
    x[i] = cache + (ulong)(first + 8 * min(i, last)) * stride;
  }
  device const float* w = weights + (ulong)tg.z * p.kv_rank * width + 32 * tg.y;
  simdgroup_float8x8 acc[16];  // [key block][column block]
  SDX_UNROLL for (ushort i = 0; i < 16; ++i) { acc[i] = make_filled_simdgroup_matrix<float, 8>(0); }
  for (uint d = 0; d < p.kv_rank; d += 8) {
    simdgroup_half8x8 mx[4];
    simdgroup_float8x8 mw[4];
    SDX_UNROLL for (ushort i = 0; i < 4; ++i) {
      simdgroup_load(mx[i], x[i] + d, stride);
      simdgroup_load(mw[i], w + d * width + 8 * i, width);
    }
    SDX_UNROLL for (ushort i = 0; i < 16; ++i) {
      simdgroup_multiply_accumulate(acc[i], mx[i / 4], mw[i % 4], acc[i]);
    }
  }
  SDX_UNROLL for (ushort i = 0; i < 16; ++i) {
    simdgroup_store(acc[i], staged + 8 * (i / 4) * 32 + 8 * (i % 4), 32);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  device half* y = slab + ((ulong)tg.z * SDX_LATENT_SLAB + 32 * tg.x) * width + 32 * tg.y + lane;
  SDX_UNROLL for (uint r = 0; r < 32; ++r) { y[r * width] = half(staged[32 * r + lane]); }
}

// s[4 r + k] += K Q^T, a block of scores [key][row], over `dims` dims. q [dim][row].
static inline void add_scores(thread simdgroup_float8x8* s, device const half* q,
                              device const half* keys, uint stride, uint last, uint dims) {
  for (uint d = 0; d < dims; d += 8) {
    simdgroup_half8x8 mk[4];
    simdgroup_half8x8 mq[4];
    SDX_UNROLL for (ushort i = 0; i < 4; ++i) {
      // Past the last key a block is read again and its scores are dropped.
      simdgroup_load(mk[i], keys + 8 * min(uint(i), last) * stride + d, stride);
      simdgroup_load(mq[i], q + d * kRows + 8 * i, kRows);
    }
    SDX_UNROLL for (ushort i = 0; i < 16; ++i) {
      simdgroup_multiply_accumulate(s[i], mk[i % 4], mq[i / 4], s[i]);
    }
  }
}

// Grid = (tiles of kRows tokens, n_heads), threadgroups of 4 simdgroups, as k_attention_prefill.
// Between the slabs the sums are in out [token][head][value], the rest in stats [token][head]. The
// last slab finishes all rows: divided by their total weight, times the gate.
kernel void k_latent_unfolded_attention(
    device const half* tiles [[buffer(0)]], device const half* cache [[buffer(1)]],
    device const half* slab [[buffer(2)]], device const float* down [[buffer(3)]],
    device float* out [[buffer(4)]], device float2* stats [[buffer(5)]],
    constant SdxLatentParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float score[kRows * kKeys];  // the output rows at the end
  threadgroup float4 part_max[kRows];
  threadgroup float4 part_sum[kRows];
  threadgroup float row_max[2 * kRows];
  threadgroup float rescale[8 * kRows];
  static_assert(kValues == kKeys, "the output rows take the place of the scores");

  const uint h = tg.y;
  const uint r0 = tg.x * kRows;
  const uint nr = min(kRows, p.rows - r0);
  // One past the last key of the slab that any row of the tile attends.
  const uint end = min(p.slab_end, p.pos0 + r0 + nr);
  const bool finish = p.slab_end == p.pos0 + p.rows;
  const bool resumed = p.slab_begin != 0;
  if (p.slab_begin >= end && !finish) {
    return;
  }
  const uint stride = p.kv_rank + p.rotary_dim;
  const uint width = p.nope_dim + kValues;
  const uint per_head = (p.rows + kRows - 1) / kRows;
  device const half* q = tiles + (ulong)(h * per_head + tg.x) * kRows * (p.nope_dim + p.rotary_dim);
  device const half* heads = slab + (ulong)h * SDX_LATENT_SLAB * width;
  device float* o = out + ((ulong)r0 * p.n_heads + h) * kValues;
  const uint o_stride = p.n_heads * kValues;
  device float2* st = stats + (ulong)r0 * p.n_heads + h;

  OnlineSoftmax<kRows, kKeys> softmax = {score, part_max, part_sum, row_max, rescale, 0};
  softmax.start(tid, sg, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_float8x8 acc[16];  // [row block][block of 8 values], 32 values per simdgroup
  SDX_UNROLL for (ushort i = 0; i < 16; ++i) { acc[i] = make_filled_simdgroup_matrix<float, 8>(0); }
  if (resumed) {
    if (sg == 0 && lane < nr) {
      softmax.resume(lane, st[lane * p.n_heads]);
    }
    for (uint r = 0; r < kRows; ++r) {
      score[r * kValues + tid] = r < nr ? o[(ulong)r * o_stride + tid] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    SDX_UNROLL for (ushort i = 0; i < 16; ++i) {
      simdgroup_load(acc[i], score + 8 * (i / 4) * kValues + 32 * sg + 8 * (i % 4), kValues);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint j0 = p.slab_begin; j0 < end; j0 += kKeys) {
    const uint first = j0 + 32 * sg;
    if (first < end) {
      simdgroup_float8x8 s[16];
      SDX_UNROLL for (ushort i = 0; i < 16; ++i) {
        s[i] = make_filled_simdgroup_matrix<float, 8>(0);
      }
      const uint last = (end - first - 1) / 8;
      add_scores(s, q, heads + (ulong)(first - p.slab_begin) * width, width, last, p.nope_dim);
      add_scores(s, q + p.nope_dim * kRows, cache + (ulong)first * stride + p.kv_rank, stride, last,
                 p.rotary_dim);
      SDX_UNROLL for (ushort i = 0; i < 16; ++i) {
        simdgroup_store(s[i], score + 32 * sg + 8 * (i / 4) * kKeys + 8 * (i % 4), kKeys, 0, true);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint reach = p.pos0 + r0 + min(lane, nr - 1) + 1;
    softmax.step(sg, lane, 0, first < reach ? min(32u, reach - first) : 0);

    if (j0 != 0) {
      SDX_UNROLL for (ushort b = 0; b < 4; ++b) {
        simdgroup_float8x8 c;
        simdgroup_load(c, rescale + 64 * b, 8);
        SDX_UNROLL for (ushort i = 0; i < 4; ++i) { acc[4 * b + i] = c * acc[4 * b + i]; }
      }
    }
    const ushort k8 = ushort(min(kKeys / 8, (end - j0 + 7) / 8));
    device const half* values = heads + (ulong)(j0 - p.slab_begin) * width + p.nope_dim + 32 * sg;
    for (ushort k = 0; k < k8; ++k) {
      simdgroup_float8x8 mp[4];
      simdgroup_half8x8 mv[4];
      SDX_UNROLL for (ushort i = 0; i < 4; ++i) {
        simdgroup_load(mp[i], score + 8 * i * kKeys + 8 * k, kKeys);
        simdgroup_load(mv[i], values + 8 * k * width + 8 * i, width);
      }
      SDX_UNROLL for (ushort i = 0; i < 16; ++i) {
        simdgroup_multiply_accumulate(acc[i], mp[i / 4], mv[i % 4], acc[i]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // By way of threadgroup memory: rows past nr must not reach the output.
  SDX_UNROLL for (ushort i = 0; i < 16; ++i) {
    simdgroup_store(acc[i], score + 8 * (i / 4) * kValues + 32 * sg + 8 * (i % 4), kValues);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0; r < nr; ++r) {
    const float f = finish ? gate_of(down, (r0 + r) * p.n_heads + h, p) / softmax.total(r) : 1.0f;
    o[(ulong)r * o_stride + tid] = score[r * kValues + tid] * f;
  }
  if (sg == 0 && lane < nr) {
    st[lane * p.n_heads] = softmax.stats(lane);
  }
}
