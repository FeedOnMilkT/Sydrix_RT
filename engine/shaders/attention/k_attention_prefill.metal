// Causal GQA attention for many query tokens (prefill) on the simdgroup_matrix units, head_dim =
// SDX_ATTN_MMA_HEAD_DIM. Cache layout and buffers as k_attention_decode.
//
// Grid = (n_heads, ceil(rows / 32)); a threadgroup (4 simdgroups) owns 32 query tokens of one head
// and walks the keys in steps of 128. Per step: every simdgroup computes the scores of 32 keys
// (Q K^T), the rows are normalized with an online softmax (sdx_softmax.h), and every
// simdgroup accumulates 32 of the 128 output dims (P V).
//
// Almost every step has all of its keys in reach of all rows, so that case has a path without
// tests, here and in the softmax: deep in a context those two took two thirds of the time before.
//
// Keys are read in groups of 8, so the host must guarantee that the group holding the last key
// lies inside the cache, and that a cache which has wrapped around holds whole blocks of 32; slots
// past a query's position get weight 0 and must hold finite values.
#include <metal_stdlib>

#include "sdx_shared.h"
#include "sdx_softmax.h"

using namespace metal;

#define SDX_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint kDim = SDX_ATTN_MMA_HEAD_DIM;
constant constexpr uint kRows = SDX_ATTN_MMA_ROWS;
constant constexpr uint kKeys = 128;  // per step, a block per simdgroup
constant constexpr uint kBlock = SDX_ATTN_MMA_KEY_BLOCK;

// s[4 r + k] = K Q^T, a block of scores [key][row], for 32 rows (row blocks r) and the 8 * `n8`
// keys from `keys` on. Transposing the keys while reading them instead took 6% longer.
template <bool kAll>
static inline void score_keys(thread simdgroup_float8x8* s, threadgroup const half* q,
                              device const half* keys, ushort n8) {
  SDX_UNROLL for (ushort i = 0; i < 16; ++i) { s[i] = make_filled_simdgroup_matrix<float, 8>(0); }
  for (ushort d = 0; d < kDim / 8; ++d) {
    simdgroup_half8x8 mk[4];
    simdgroup_half8x8 mq[4];
    SDX_UNROLL for (ushort i = 0; i < 4; ++i) {
      if (kAll || i < n8) {
        simdgroup_load(mk[i], keys + 8 * i * kDim + 8 * d, kDim, 0, false);
      } else {
        mk[i] = make_filled_simdgroup_matrix<half, 8>(0);
      }
    }
    SDX_UNROLL for (ushort i = 0; i < 4; ++i) {
      simdgroup_load(mq[i], q + 8 * d * kRows + 8 * i, kRows, 0, false);
    }
    SDX_UNROLL for (ushort i = 0; i < 16; ++i) {
      simdgroup_multiply_accumulate(s[i], mk[i % 4], mq[i / 4], s[i]);
    }
  }
}

kernel void k_attention_prefill(
    device const float* qkv [[buffer(0)]], device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]], device float* out [[buffer(3)]],
    constant SdxAttentionParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half q[kDim * kRows];        // [dim][row], so that the keys are read as they lie
  threadgroup float score[kRows * kKeys];  // S, then P in place; the output rows at the end
  threadgroup float4 part_max[kRows];
  threadgroup float4 part_sum[kRows];
  threadgroup float row_max[2 * kRows];
  threadgroup float rescale[8 * kRows];

  const uint h = tg.x;
  const uint r0 = tg.y * kRows;
  const uint nr = min(kRows, p.rows - r0);
  const uint g = h / (p.n_heads / p.n_kv_heads);
  const uint end = p.pos0 + r0 + nr;  // one past the last key any row of the block attends
  // The first key of the block's first row, down to the start of its block of keys: these are one
  // piece of the cache also where it wraps around.
  const uint first_end = p.pos0 + r0 + 1;
  const uint begin = (first_end - min(first_end, p.window)) / kBlock * kBlock;

  device const float* qr = qkv + (ulong)r0 * p.q_stride + (ulong)h * kDim + tid;
  for (uint r = 0; r < kRows; ++r) {
    q[tid * kRows + r] = r < nr ? half(qr[(ulong)r * p.q_stride] * p.scale) : 0.0h;
  }
  OnlineSoftmax<kRows, kKeys> softmax = {score, part_max, part_sum, row_max, rescale, 0};
  softmax.start(tid, sg, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const half* kh = k_cache + (ulong)g * p.capacity * kDim;
  device const half* vh = v_cache + (ulong)g * p.capacity * kDim + 32 * sg;
  simdgroup_float8x8 acc[16];  // [4 row blocks][4 dim blocks]
  SDX_UNROLL for (ushort i = 0; i < 16; ++i) { acc[i] = make_filled_simdgroup_matrix<float, 8>(0); }

  for (uint j0 = begin; j0 < end; j0 += kKeys) {
    const uint slot0 = j0 % p.capacity;
    // Scores of keys [first, first + 32).
    const uint first = j0 + 32 * sg;
    threadgroup float* mine = score + 32 * sg;
    if (first < end) {
      simdgroup_float8x8 s[16];
      const uint slot = slot0 + kBlock * sg;
      device const half* keys = kh + (ulong)(slot < p.capacity ? slot : slot - p.capacity) * kDim;
      const ushort n8 = ushort(min(4u, (end - first + 7) / 8));
      if (n8 == 4) {
        score_keys<true>(s, q, keys, n8);
      } else {
        score_keys<false>(s, q, keys, n8);
      }
      SDX_UNROLL for (ushort i = 0; i < 16; ++i) {
        simdgroup_store(s[i], mine + 8 * (i / 4) * kKeys + 8 * (i % 4), kKeys, 0, true);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Row r attends the last `window` keys up to pos0 + r0 + r.
    const uint reach = p.pos0 + r0 + min(lane, nr - 1) + 1;
    const uint in_reach = first < reach ? min(32u, reach - first) : 0;
    const uint row_begin = reach - min(reach, p.window);
    softmax.step(sg, lane, first < row_begin ? min(32u, row_begin - first) : 0, in_reach);

    // acc = diag(corr) acc + P V for dims [32 sg, 32 sg + 32).
    if (j0 != begin) {
      SDX_UNROLL for (ushort b = 0; b < 4; ++b) {
        simdgroup_float8x8 c;
        simdgroup_load(c, rescale + 64 * b, 8, 0, false);
        SDX_UNROLL for (ushort i = 0; i < 4; ++i) { acc[4 * b + i] = c * acc[4 * b + i]; }
      }
    }
    const ushort k8 = ushort(min(kKeys / 8, (end - j0 + 7) / 8));
    for (ushort k = 0; k < k8; ++k) {
      const uint slot = slot0 + 8 * k;
      device const half* vr = vh + (ulong)(slot < p.capacity ? slot : slot - p.capacity) * kDim;
      simdgroup_float8x8 mp[4];
      simdgroup_half8x8 mv[4];
      SDX_UNROLL for (ushort i = 0; i < 4; ++i) {
        simdgroup_load(mp[i], score + 8 * i * kKeys + 8 * k, kKeys, 0, false);
      }
      SDX_UNROLL for (ushort i = 0; i < 4; ++i) {
        simdgroup_load(mv[i], vr + 8 * i, kDim, 0, false);
      }
      SDX_UNROLL for (ushort i = 0; i < 16; ++i) {
        simdgroup_multiply_accumulate(acc[i], mp[i / 4], mv[i % 4], acc[i]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Stage the block in threadgroup memory: rows past nr must not reach the output buffer.
  SDX_UNROLL for (ushort i = 0; i < 16; ++i) {
    simdgroup_store(acc[i], score + 8 * (i / 4) * kDim + 32 * sg + 8 * (i % 4), kDim, 0, false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float* o = out + (ulong)r0 * p.out_stride + (ulong)h * kDim + tid;
  for (uint r = 0; r < nr; ++r) {
    o[(ulong)r * p.out_stride] = score[r * kDim + tid] / softmax.total(r);
  }
}
