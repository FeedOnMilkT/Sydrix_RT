// GPU sampling of one token from a row of f32 logits (ADR-008 ⑤): greedy argmax, or temperature +
// top-k (1 .. SDX_SAMPLE_MAX_K) + top-p + min-p, in the order and with the rules of
// engine/src/sampling/sampler.cpp. Two dispatches:
//
//   k_sample_topk  SDX_SAMPLE_GROUPS threadgroups x SDX_SAMPLE_THREADS threads. Group g owns the
//                  vocab slice [g * slice, (g + 1) * slice) and writes its k best (logit, id)
//                  pairs, best first, to cand[g * k ..]. Selection runs in k rounds: each round
//                  takes the best pair that sorts after the previous round's winner.
//   k_sample_merge one threadgroup. Merges the groups' lists into the global top k (the same
//                  rounds over the SDX_SAMPLE_GROUPS * k candidates), then one thread applies the
//                  sampler's window / top-p / min-p / draw rules and writes the token id to
//                  out_token[0]. The next forward embeds from that slot.
//
// Order: logit descending, then id ascending, so the lowest id wins ties, like the CPU sampler.
// Arithmetic is f32 where the CPU sampler uses f64 for the probabilities: results can differ only
// where a cumulative probability lands within a few ulps of top-p, min-p or the draw.
#include <metal_stdlib>

#include "sdx_shared.h"

using namespace metal;

constant constexpr uint kSimdGroups = SDX_SAMPLE_THREADS / 32;
// Candidates further than this below the best logit (after temperature) are dropped, as in the
// CPU sampler.
constant constexpr float kLogitWindow = 40.0f;

// True when (a_val, a_idx) sorts before (b_val, b_idx): larger logit first, then smaller id.
static inline bool sorts_before(float a_val, uint a_idx, float b_val, uint b_idx) {
  return a_val > b_val || (a_val == b_val && a_idx < b_idx);
}

// Best pair of the threadgroup, given each thread's own best. One barrier: the partial results
// alternate between two buffers by round, so a slow reader of round r never races the writes of
// round r + 1.
static inline SdxCand group_best(SdxCand mine, threadgroup SdxCand* partial, uint round, uint sg,
                                 uint lane) {
  const float best_val = simd_max(mine.val);
  const uint best_idx = simd_min(mine.val == best_val ? mine.idx : 0xFFFFFFFFu);
  threadgroup SdxCand* slots = partial + (round & 1u) * kSimdGroups;
  if (lane == 0) {
    slots[sg] = SdxCand{best_val, best_idx};
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  SdxCand win = slots[0];
  for (uint s = 1; s < kSimdGroups; ++s) {
    const SdxCand c = slots[s];
    if (sorts_before(c.val, c.idx, win.val, win.idx)) {
      win = c;
    }
  }
  return win;
}

kernel void k_sample_topk(device const float* logits [[buffer(0)]],
                          device SdxCand* cand [[buffer(1)]],
                          constant SdxSampleParams& p [[buffer(2)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  threadgroup SdxCand partial[2 * kSimdGroups];
  const uint slice = (p.vocab + SDX_SAMPLE_GROUPS - 1) / SDX_SAMPLE_GROUPS;
  const uint begin = min(group * slice, p.vocab);
  const uint end = min(begin + slice, p.vocab);
  SdxCand prev = SdxCand{INFINITY, 0u};
  for (uint r = 0; r < p.k; ++r) {
    SdxCand mine = SdxCand{-INFINITY, 0xFFFFFFFFu};
    for (uint i = begin + tid; i < end; i += SDX_SAMPLE_THREADS) {
      const float v = logits[i];
      // Only pairs that sort after the previous winner (every pair in round 0).
      if ((r == 0 || sorts_before(prev.val, prev.idx, v, i)) &&
          sorts_before(v, i, mine.val, mine.idx)) {
        mine = SdxCand{v, i};
      }
    }
    prev = group_best(mine, partial, r, sg, lane);
    if (tid == 0) {
      cand[group * p.k + r] = prev;
    }
  }
}

kernel void k_sample_merge(device const SdxCand* cand [[buffer(0)]],
                           device int* out_token [[buffer(1)]],
                           constant SdxSampleParams& p [[buffer(2)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup SdxCand partial[2 * kSimdGroups];
  threadgroup SdxCand top[SDX_SAMPLE_MAX_K];
  const uint n_cand = SDX_SAMPLE_GROUPS * p.k;
  SdxCand prev = SdxCand{INFINITY, 0u};
  for (uint r = 0; r < p.k; ++r) {
    SdxCand mine = SdxCand{-INFINITY, 0xFFFFFFFFu};
    for (uint e = tid; e < n_cand; e += SDX_SAMPLE_THREADS) {
      const SdxCand c = cand[e];
      if (c.idx != 0xFFFFFFFFu && (r == 0 || sorts_before(prev.val, prev.idx, c.val, c.idx)) &&
          sorts_before(c.val, c.idx, mine.val, mine.idx)) {
        mine = c;
      }
    }
    prev = group_best(mine, partial, r, sg, lane);
    if (tid == 0) {
      top[r] = prev;
    }
  }
  if (tid != 0) {
    return;
  }
  // `top` was written by this thread only, so no barrier is needed to read it back.
  if (p.sampled == 0 || top[0].idx == 0xFFFFFFFFu) {
    out_token[0] = int(top[0].idx == 0xFFFFFFFFu ? 0u : top[0].idx);
    return;
  }

  const float inv_t = p.inv_temperature;
  const float top_scaled = top[0].val * inv_t;
  float e[SDX_SAMPLE_MAX_K];
  uint n = 0;
  float total = 0.0f;
  for (uint j = 0; j < p.k; ++j) {
    if (top[j].idx == 0xFFFFFFFFu || top[j].val * inv_t < top_scaled - kLogitWindow) {
      break;
    }
    // logit * inv_t - top_scaled with a single rounding, the f32 counterpart of the CPU's f64.
    e[n] = precise::exp(fma(top[j].val, inv_t, -top_scaled));
    total += e[n];
    ++n;
  }
  if (p.top_p < 1.0f) {
    float cum = 0.0f;
    uint keep = n;
    for (uint j = 0; j < n; ++j) {
      cum += e[j] / total;
      if (cum >= p.top_p) {
        keep = j + 1;
        break;
      }
    }
    n = keep;
  }
  if (p.min_p > 0.0f) {
    const float threshold = p.min_p * e[0];
    uint keep = 1;
    while (keep < n && e[keep] >= threshold) {
      ++keep;
    }
    n = keep;
  }
  total = 0.0f;
  for (uint j = 0; j < n; ++j) {
    total += e[j];
  }
  const float r = p.uniform * total;
  float acc = 0.0f;
  uint chosen = top[n - 1].idx;
  for (uint j = 0; j < n; ++j) {
    acc += e[j];
    if (r < acc) {
      chosen = top[j].idx;
      break;
    }
  }
  out_token[0] = int(chosen);
}
