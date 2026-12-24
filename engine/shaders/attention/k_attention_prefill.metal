// Causal GQA attention for many query tokens (prefill) on the simdgroup_matrix units, head_dim =
// SDX_ATTN_MMA_HEAD_DIM. Cache layout and buffers as k_attention_decode.
//
// Grid = (n_heads, ceil(rows / 32)); a threadgroup (4 simdgroups) owns 32 query tokens of one head
// and walks the keys in steps of 128. Per step: every simdgroup computes the scores of 32 keys
// (Q K^T), the rows are normalized with an online softmax in threadgroup memory, and every
// simdgroup accumulates 32 of the 128 output dims (P V). Blocked online softmax as in
// FlashAttention-2 / metal-flash-attention.
//
// Almost every step has all of its keys in reach of all rows, so that case has a path without
// tests: deep in a context the scores and the softmax took two thirds of the time before.
//
// Keys are read in groups of 8, so the host must guarantee that the group holding the last key
// lies inside the cache, and that a cache which has wrapped around holds whole blocks of 32; slots
// past a query's position get weight 0 and must hold finite values.
#include <metal_stdlib>

#include "sdx_shared.h"

using namespace metal;

#define SDX_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr float kNegLarge = -1.0e30f;  // finite "-inf": fast-math leaves inf undefined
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
  threadgroup float4 part_max4[kRows];
  threadgroup float4 part_sum4[kRows];
  threadgroup float row_max[2 * kRows];  // running maximum before / after the current step
  threadgroup float rescale[4 * 64];     // diag(exp(old max - new max)) of each 8-row block

  threadgroup float* part_max = (threadgroup float*)part_max4;  // [row][simdgroup]
  threadgroup float* part_sum = (threadgroup float*)part_sum4;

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
  for (uint i = tid; i < 4 * 64; i += 128) {
    rescale[i] = 0.0f;
  }
  if (tid < kRows) {
    row_max[tid] = kNegLarge;
  }
  part_sum[tid] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const half* kh = k_cache + (ulong)g * p.capacity * kDim;
  device const half* vh = v_cache + (ulong)g * p.capacity * kDim + 32 * sg;
  simdgroup_float8x8 acc[16];  // [4 row blocks][4 dim blocks]
  SDX_UNROLL for (ushort i = 0; i < 16; ++i) { acc[i] = make_filled_simdgroup_matrix<float, 8>(0); }

  uint old_max = 0;  // which half of row_max holds the current maximum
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

    // The softmax, one row per lane. Row r attends the last `window` keys up to pos0 + r0 + r, here
    // [below, in_reach) of this simdgroup's 32; the rows past nr are never read.
    threadgroup float4* row = (threadgroup float4*)(mine + lane * kKeys);
    const uint reach = p.pos0 + r0 + min(lane, nr - 1) + 1;
    const uint in_reach = first < reach ? min(32u, reach - first) : 0;
    const uint row_begin = reach - min(reach, p.window);
    const uint below = first < row_begin ? min(32u, row_begin - first) : 0;
    const bool whole = in_reach == 32 && below == 0;
    float4 mx = kNegLarge;
    if (whole) {
      SDX_UNROLL for (uint k = 0; k < 8; ++k) { mx = max(mx, row[k]); }
    } else {
      SDX_UNROLL for (uint k = 0; k < 8; ++k) {
        const uint4 at = 4 * k + uint4(0, 1, 2, 3);
        row[k] = select(float4(kNegLarge), row[k], at >= below && at < in_reach);
        mx = max(mx, row[k]);
      }
    }
    part_max[4 * lane + sg] = max(max(mx.x, mx.y), max(mx.z, mx.w));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Weights relative to the new maximum.
    const float4 pm = part_max4[lane];
    const float m_old = row_max[old_max + lane];
    const float m_new = max(m_old, max(max(pm.x, pm.y), max(pm.z, pm.w)));
    const float corr = exp(m_old - m_new);
    float4 sum = 0.0f;
    SDX_UNROLL for (uint k = 0; k < 8; ++k) {
      float4 pj = exp(row[k] - m_new);
      if (!whole) {
        const uint4 at = 4 * k + uint4(0, 1, 2, 3);
        pj = select(float4(0.0f), pj, at >= below && at < in_reach);
      }
      row[k] = pj;
      sum += pj;
    }
    part_sum[4 * lane + sg] = part_sum[4 * lane + sg] * corr + sum.x + sum.y + sum.z + sum.w;
    if (sg == 0) {
      row_max[(old_max ^ kRows) + lane] = m_new;
      rescale[64 * (lane / 8) + 9 * (lane % 8)] = corr;
    }
    old_max ^= kRows;
    threadgroup_barrier(mem_flags::mem_threadgroup);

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
    const float4 ps = part_sum4[r];
    o[(ulong)r * p.out_stride] = score[r * kDim + tid] / (ps.x + ps.y + ps.z + ps.w);
  }
}
