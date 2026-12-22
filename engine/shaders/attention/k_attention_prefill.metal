// Causal GQA attention for many query tokens (prefill) on the simdgroup_matrix units, head_dim =
// SDX_ATTN_MMA_HEAD_DIM. Cache layout and buffers as k_attention_decode.
//
// Grid = (n_heads, ceil(rows / 32)); a threadgroup (4 simdgroups) owns 32 query tokens of one head
// and walks the keys in steps of 128. Per step: every simdgroup computes the scores of 32 keys
// (Q K^T), the rows are normalized with an online softmax in threadgroup memory, and every
// simdgroup accumulates 32 of the 128 output dims (P V). Blocked online softmax as in
// FlashAttention-2 / metal-flash-attention.
//
// Keys are read in groups of 8, so the host must guarantee that the group holding the last key
// lies inside the cache; slots past a query's position get weight 0 and must hold finite values.
#include <metal_stdlib>

#include "sdx_shared.h"

using namespace metal;

#define SDX_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr float kNegLarge = -1.0e30f;  // finite "-inf": fast-math leaves inf undefined
constant constexpr uint kDim = SDX_ATTN_MMA_HEAD_DIM;
constant constexpr uint kRows = SDX_ATTN_MMA_ROWS;
constant constexpr uint kKeys = 128;  // per step, 32 per simdgroup

kernel void k_attention_prefill(
    device const float* qkv [[buffer(0)]], device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]], device float* out [[buffer(3)]],
    constant SdxAttentionParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half q[kRows * kDim];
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

  device const float* qr = qkv + (ulong)r0 * p.q_stride + (ulong)h * kDim + tid;
  for (uint r = 0; r < kRows; ++r) {
    q[r * kDim + tid] = r < nr ? half(qr[(ulong)r * p.q_stride] * p.scale) : 0.0h;
  }
  for (uint i = tid; i < 4 * 64; i += 128) {
    rescale[i] = 0.0f;
  }
  if (tid < kRows) {
    row_max[tid] = kNegLarge;
  }
  part_sum[tid] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const half* kh = k_cache + (ulong)g * p.max_ctx * kDim;
  device const half* vh = v_cache + (ulong)g * p.max_ctx * kDim + 32 * sg;
  simdgroup_float8x8 acc[16];  // [4 row blocks][4 dim blocks]
  SDX_UNROLL for (ushort i = 0; i < 16; ++i) { acc[i] = make_filled_simdgroup_matrix<float, 8>(0); }

  uint old_max = 0;  // which half of row_max holds the current maximum
  for (uint j0 = p.kv_begin; j0 < end; j0 += kKeys) {
    // Scores of keys [first, first + 32).
    const uint first = j0 + 32 * sg;
    threadgroup float* mine = score + 32 * sg;
    if (first < end) {
      simdgroup_float8x8 s[16];
      SDX_UNROLL for (ushort i = 0; i < 16; ++i) {
        s[i] = make_filled_simdgroup_matrix<float, 8>(0);
      }
      const ushort n8 = ushort(min(4u, (end - first + 7) / 8));
      device const half* kr = kh + (ulong)first * kDim;
      for (ushort d = 0; d < kDim / 8; ++d) {
        simdgroup_half8x8 mk[4];
        simdgroup_half8x8 mq[4];
        SDX_UNROLL for (ushort i = 0; i < 4; ++i) {
          if (i < n8) {
            simdgroup_load(mk[i], kr + 8 * i * kDim + 8 * d, kDim, 0, true);
          } else {
            mk[i] = make_filled_simdgroup_matrix<half, 8>(0);
          }
        }
        SDX_UNROLL for (ushort i = 0; i < 4; ++i) {
          simdgroup_load(mq[i], q + 8 * i * kDim + 8 * d, kDim, 0, false);
        }
        SDX_UNROLL for (ushort i = 0; i < 16; ++i) {
          simdgroup_multiply_accumulate(s[i], mq[i / 4], mk[i % 4], s[i]);
        }
      }
      SDX_UNROLL for (ushort i = 0; i < 16; ++i) {
        simdgroup_store(s[i], mine + 8 * (i / 4) * kKeys + 8 * (i % 4), kKeys, 0, false);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Row maxima. Row r attends keys up to pos0 + r0 + r.
    const uint key = first + lane;
    for (uint r = 0; r < kRows; ++r) {
      const bool valid = key < end && key <= p.pos0 + r0 + r;
      const float s = valid ? mine[r * kKeys + lane] : kNegLarge;
      mine[r * kKeys + lane] = s;
      const float mx = simd_max(s);
      if (lane == 0) {
        part_max[4 * r + sg] = mx;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Weights relative to the new maximum.
    for (uint r = 0; r < kRows; ++r) {
      const float4 pm = part_max4[r];
      const float m_old = row_max[old_max + r];
      const float m_new = max(m_old, max(max(pm.x, pm.y), max(pm.z, pm.w)));
      const float corr = exp(m_old - m_new);
      const float s = mine[r * kKeys + lane];
      const float pj = s > 0.5f * kNegLarge ? exp(s - m_new) : 0.0f;
      mine[r * kKeys + lane] = pj;
      const float sum = simd_sum(pj);
      if (lane == 0) {
        part_sum[4 * r + sg] = part_sum[4 * r + sg] * corr + sum;
        if (sg == 0) {
          row_max[(old_max ^ kRows) + r] = m_new;
          rescale[64 * (r / 8) + 9 * (r % 8)] = corr;
        }
      }
    }
    old_max ^= kRows;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // acc = diag(corr) acc + P V for dims [32 sg, 32 sg + 32).
    if (j0 != p.kv_begin) {
      SDX_UNROLL for (ushort b = 0; b < 4; ++b) {
        simdgroup_float8x8 c;
        simdgroup_load(c, rescale + 64 * b, 8, 0, false);
        SDX_UNROLL for (ushort i = 0; i < 4; ++i) { acc[4 * b + i] = c * acc[4 * b + i]; }
      }
    }
    const ushort k8 = ushort(min(kKeys / 8, (end - j0 + 7) / 8));
    device const half* vr = vh + (ulong)j0 * kDim;
    for (ushort k = 0; k < k8; ++k) {
      simdgroup_float8x8 mp[4];
      simdgroup_half8x8 mv[4];
      SDX_UNROLL for (ushort i = 0; i < 4; ++i) {
        simdgroup_load(mp[i], score + 8 * i * kKeys + 8 * k, kKeys, 0, false);
      }
      SDX_UNROLL for (ushort i = 0; i < 4; ++i) {
        simdgroup_load(mv[i], vr + 8 * k * kDim + 8 * i, kDim, 0, false);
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
