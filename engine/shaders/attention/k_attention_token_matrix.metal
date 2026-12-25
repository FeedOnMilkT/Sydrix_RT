// k_attention_token for long contexts, on the simdgroup_matrix units: the up to 8 query heads of a
// KV head are the rows of a matrix, and 32 keys are scored, weighted and added up at a time. What
// limits k_attention_token there is not the reading but the softmax: a simd_sum and two exp per key
// and pair of query heads, the same in all lanes. Here every lane has a key of its own.
//
// Grid = n_kv_heads * ceil(queries per KV head / 8) * scanners threadgroups of one simdgroup.
// Scanner s of a KV head takes the blocks of 32 keys s, s + scanners, ... with an online softmax
// and leaves its sums in `partials` for k_attention_token_merge. The new K and V are not read from
// the cache, where they are stored in the meantime: scanner 0 leaves them as a partial result of
// their own. Slots that a block reads but the token does not attend get weight 0 and must hold
// finite values. The cache is read in groups of 8 keys, see k_attention_prefill.
//
// partials: [KV head][block of 8 query heads][query head][scanners + 1], each the sum over V, then
// (largest score, sum of the weights relative to it).
#include <metal_stdlib>

#include "sdx_attention_token.h"
#include "sdx_half_input.h"
#include "sdx_key_scores.h"
#include "sdx_params_attention.h"
#include "sdx_shared.h"

using namespace metal;

constant constexpr float kNegLarge = -1.0e30f;  // finite "-inf": fast-math leaves inf undefined
constant constexpr uint kRows = SDX_ATTN_MATRIX_ROWS;
constant constexpr uint kBlock = SDX_ATTN_MMA_KEY_BLOCK;
constant uint kRowBlocks = (kQueriesPerKv + kRows - 1) / kRows;
constant uint kStride = kQuads + 1;  // float4 per partial result

template <uint kDim>
kernel void k_attention_token_matrix(
    device const float4* qkv [[buffer(0)]], device const float4* q_norm [[buffer(1)]],
    device const float4* k_norm [[buffer(2)]], constant SdxRotation& rotation [[buffer(3)]],
    device half4* k_cache [[buffer(4)]], device half4* v_cache [[buffer(5)]],
    device float4* partials [[buffer(6)]], constant SdxAttentionTokenParams& p [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half q[kDim * kRows];          // [dim][row], so that the keys are read as they lie
  threadgroup float4 weights[2 * kBlock];    // [key][row]: the scores, then the weights in place
  threadgroup float rescale[kRows * kRows];  // diag(exp(old top - new top))

  const uint scanner = tg % p.scanners;
  const uint rows = tg / p.scanners;  // which block of query heads
  const uint g = rows / kRowBlocks;
  const uint first_query = rows % kRowBlocks * kRows;
  const uint h = g * kQueriesPerKv + first_query;
  const uint heads = min(kRows, kQueriesPerKv - first_query);
  const uint slots = p.scanners + 1;
  device float4* mine = partials + (ulong)rows * kRows * slots * kStride;

  const Position at = position_of(rotation, lane, p);
  Entry entry;
  if (scanner == 0) {
    entry = new_entry(qkv, k_norm, g, at, lane, p);
    if (first_query == 0) {
      entry.store(k_cache, v_cache, g, lane, p);
    }
  }
  SDX_UNROLL for (uint i = 0; i < kRows; ++i) {
    Dims x = {{float4(0.0f), float4(0.0f)}};
    if (i < heads) {
      x = prepared(qkv + (h + i) * kQuads, q_norm, at, lane, p);
    }
    SDX_UNROLL for (uint d = 0; d < kDim / 128; ++d) {
      x.v[d] *= p.scale;
      SDX_UNROLL for (uint c = 0; c < 4; ++c) {
        q[(4 * (32 * d + lane) + c) * kRows + i] = half(x.v[d][c]);
      }
    }
    if (scanner == 0) {
      device float4* own = mine + (i * slots + p.scanners) * kStride;
      const float score = simd_sum(dot_of(x, entry.k));
      SDX_UNROLL for (uint d = 0; d < kDim / 128; ++d) { own[32 * d + lane] = entry.v.v[d]; }
      if (lane == 0) {
        own[kQuads] = float4(score, 1.0f, 0.0f, 0.0f);
      }
    }
  }
  SDX_UNROLL for (uint i = lane; i < kRows * kRows; i += 32) { rescale[i] = 0.0f; }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_float8x8 acc[kDim / 8];
  SDX_UNROLL for (ushort d = 0; d < kDim / 8; ++d) {
    acc[d] = make_filled_simdgroup_matrix<float, 8>(0);
  }
  float4 top[2] = {float4(kNegLarge), float4(kNegLarge)};  // of the rows, largest score so far
  float4 sum[2] = {float4(0.0f), float4(0.0f)};            // of exp(score - top)

  const uint begin = p.pos + 1 - min(p.pos + 1, p.window);  // attends keys [begin, pos]
  for (uint b = begin / kBlock + scanner; b * kBlock < p.pos; b += p.scanners) {
    const uint first = b * kBlock;
    const ulong at_slot = ((ulong)g * p.capacity + first % p.capacity) * kDim;
    device const half* keys = (device const half*)k_cache + at_slot;
    device const half* values = (device const half*)v_cache + at_slot;
    const ushort n8 = ushort(min(kBlock / 8, (p.pos - first + 7) / 8));
    simdgroup_float8x8 s[4];
    if (n8 == 4) {
      score_keys<true, kDim, kRows>(s, q, keys, n8);
    } else {
      score_keys<false, kDim, kRows>(s, q, keys, n8);
    }
    SDX_UNROLL for (ushort i = 0; i < 4; ++i) {
      simdgroup_store(s[i], (threadgroup float*)weights + kRows * 8 * i, kRows, 0, false);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const bool attended = first + lane >= begin && first + lane < p.pos;
    float4 score[2];
    float4 higher[2];
    SDX_UNROLL for (uint i = 0; i < 2; ++i) {
      score[i] = attended ? weights[2 * lane + i] : float4(kNegLarge);
      higher[i] = max(top[i], simd_max(score[i]));
    }
    if (any(higher[0] > top[0]) || any(higher[1] > top[1])) {
      SDX_UNROLL for (uint i = 0; i < 2; ++i) {
        const float4 less = exp(top[i] - higher[i]);
        sum[i] *= less;
        if (lane < 4) {
          rescale[(4 * i + lane) * (kRows + 1)] = less[lane];
        }
        top[i] = higher[i];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      simdgroup_float8x8 c;
      simdgroup_load(c, rescale, kRows, 0, false);
      SDX_UNROLL for (ushort d = 0; d < kDim / 8; ++d) { acc[d] = c * acc[d]; }
    }
    SDX_UNROLL for (uint i = 0; i < 2; ++i) {
      const float4 weight = exp(score[i] - top[i]);
      weights[2 * lane + i] = weight;
      sum[i] += simd_sum(weight);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort k = 0; k < n8; ++k) {
      simdgroup_float8x8 w;
      simdgroup_load(w, (threadgroup const float*)weights + kRows * 8 * k, kRows, 0, true);
      SDX_UNROLL for (ushort d = 0; d < kDim / 8; ++d) {
        simdgroup_half8x8 v;
        simdgroup_load(v, values + 8 * k * kDim + 8 * d, kDim, 0, false);
        simdgroup_multiply_accumulate(acc[d], w, v, acc[d]);
      }
    }
  }

  device float4* sums = mine + scanner * kStride;
  SDX_UNROLL for (ushort d = 0; d < kDim / 8; ++d) {
    simdgroup_store(acc[d], (device float*)sums + 8 * d, 4 * slots * kStride, 0, false);
  }
  if (lane < kRows) {
    sums[lane * slots * kStride + kQuads] =
        float4(top[lane / 4][lane % 4], sum[lane / 4][lane % 4], 0.0f, 0.0f);
  }
}

#define SDX_ATTN_TOKEN_MATRIX(dim)                                                                \
  template [[host_name("k_attention_token_matrix_" #dim)]] kernel void                            \
  k_attention_token_matrix<dim>(device const float4*, device const float4*, device const float4*, \
                                constant SdxRotation&, device half4*, device half4*,              \
                                device float4*, constant SdxAttentionTokenParams&, uint, uint);
SDX_ATTN_TOKEN_MATRIX(128)
SDX_ATTN_TOKEN_MATRIX(256)

// The sums that the scanners left for a query head -> its output. Grid = n_heads threadgroups of
// 32 threads.
kernel void k_attention_token_merge(device const float4* partials [[buffer(0)]],
                                    device float4* out [[buffer(1)]],
                                    constant uint& scanners [[buffer(2)]],
                                    uint h [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
  const uint slots = scanners + 1;
  const uint row = h / kQueriesPerKv * kRowBlocks * kRows + h % kQueriesPerKv;
  device const float4* mine = partials + (ulong)row * slots * kStride;
  float top = kNegLarge;
  for (uint i = 0; i < slots; ++i) {
    top = max(top, mine[i * kStride + kQuads].x);
  }
  float sum = 0.0f;
  Dims acc = {{float4(0.0f), float4(0.0f)}};
  for (uint i = 0; i < slots; ++i) {
    const float4 found = mine[i * kStride + kQuads];
    const float weight = exp(found.x - top);  // 0 for scanners without keys
    sum += weight * found.y;
    for (uint d = 0; d < kPer; ++d) {
      acc.v[d] += weight * mine[i * kStride + 32 * d + lane];
    }
  }
  for (uint d = 0; d < kPer; ++d) {
    store_input(out, (ulong)h * kQuads + 32 * d + lane, acc.v[d] / sum);
  }
}
