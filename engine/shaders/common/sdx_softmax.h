// The softmax of an attention that takes the keys a step at a time (blocked online softmax as in
// FlashAttention-2 / metal-flash-attention). A threadgroup has kRows rows, one per lane, and
// kKeys keys per step, of which each of its 4 simdgroups scores a quarter. Weights are relative to
// the largest score so far; the sums over the values have to follow it: after every step but the
// first, multiply those of row block b by the matrix at rescale + 64 b.
#ifndef SYDRIX_SDX_SOFTMAX_H
#define SYDRIX_SDX_SOFTMAX_H

#include <metal_stdlib>

using namespace metal;

constant constexpr float kNegLarge = -1.0e30f;  // finite "-inf": fast-math leaves inf undefined

template <uint kRows, uint kKeys>
struct OnlineSoftmax {
  threadgroup float* score;      // [row][key]: S, after step() P
  threadgroup float4* part_max;  // [row], an element per simdgroup
  threadgroup float4* part_sum;  // the same; its sum is the total weight of a row
  threadgroup float* row_max;    // [2][row], before and after the step in turn
  threadgroup float* rescale;    // [kRows / 8][8][8]: diag(exp(old max - new max))
  uint old_max;                  // which half of row_max holds the current maximum: 0 or kRows

  // Then a barrier.
  void start(uint tid, uint sg, uint lane) thread {
    old_max = 0;
    for (uint i = tid; i < kRows * 8; i += 128) {
      rescale[i] = 0.0f;
    }
    if (tid < kRows) {
      row_max[tid] = kNegLarge;
    }
    if (lane < kRows) {
      ((threadgroup float*)part_sum)[4 * lane + sg] = 0.0f;
    }
  }
  // Goes on with the maximum and the total weight that another threadgroup ended with.
  void resume(uint row, float2 stats) thread {
    row_max[row] = stats.x;
    part_sum[row] = float4(stats.y, 0.0f, 0.0f, 0.0f);
  }
  float2 stats(uint row) const thread { return float2(row_max[old_max + row], total(row)); }
  float total(uint row) const thread {
    const float4 s = part_sum[row];
    return s.x + s.y + s.z + s.w;
  }

  // The simdgroup has stored the scores of its keys. The row of this lane attends those from
  // `below` to `in_reach`; almost always that is all of them, which has a path without tests.
  void step(uint sg, uint lane, uint below, uint in_reach) thread {
    constexpr uint kMine = kKeys / 4;
    threadgroup float4* s =
        (threadgroup float4*)(score + kMine * sg + min(lane, kRows - 1) * kKeys);
    const bool whole = in_reach == kMine && below == 0;
    if (lane < kRows) {
      float4 mx = kNegLarge;
      if (whole) {
        _Pragma("clang loop unroll(full)") for (uint k = 0; k < kMine / 4; ++k) {
          mx = max(mx, s[k]);
        }
      } else {
        _Pragma("clang loop unroll(full)") for (uint k = 0; k < kMine / 4; ++k) {
          const uint4 at = 4 * k + uint4(0, 1, 2, 3);
          s[k] = select(float4(kNegLarge), s[k], at >= below && at < in_reach);
          mx = max(mx, s[k]);
        }
      }
      ((threadgroup float*)part_max)[4 * lane + sg] = max(max(mx.x, mx.y), max(mx.z, mx.w));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (lane < kRows) {
      const float4 pm = part_max[lane];
      const float m_old = row_max[old_max + lane];
      const float m_new = max(m_old, max(max(pm.x, pm.y), max(pm.z, pm.w)));
      const float corr = exp(m_old - m_new);
      float4 sum = 0.0f;
      _Pragma("clang loop unroll(full)") for (uint k = 0; k < kMine / 4; ++k) {
        float4 weight = exp(s[k] - m_new);
        if (!whole) {
          const uint4 at = 4 * k + uint4(0, 1, 2, 3);
          weight = select(float4(0.0f), weight, at >= below && at < in_reach);
        }
        s[k] = weight;
        sum += weight;
      }
      threadgroup float* mine = (threadgroup float*)part_sum + 4 * lane + sg;
      *mine = *mine * corr + sum.x + sum.y + sum.z + sum.w;
      if (sg == 0) {
        row_max[(old_max ^ kRows) + lane] = m_new;
        rescale[64 * (lane / 8) + 9 * (lane % 8)] = corr;
      }
    }
    old_max ^= kRows;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
};

#endif  // SYDRIX_SDX_SOFTMAX_H
