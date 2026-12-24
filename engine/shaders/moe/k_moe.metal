// Mixture-of-experts FFN: out[t] = sum over the top_k experts e of p_e * down_e(silu(gate_e x) *
// up_e x). The host never reads the routing: one dispatch covers all experts of all tokens.
//
// k_moe_logits and k_moe_topk pick the experts of every token. Few tokens (decode) then run per
// entry, a pair of token and chosen expert (SdxMoeParams):
//   k_moe_gemv_up_*    act[entry] = p * silu(gate x) * up x, gate and up row in one simdgroup
//   k_moe_gemv_down_*  out[t], summing over the token's experts inside the K loop
// x and act are matmul inputs (sdx_half_input.h). Compiled for two tokens, both kernels read the
// weights of an expert that both tokens chose only once (28% of the entries of Mellum 2).
// Many tokens (prefill) are sorted by expert, so that experts run as matrix products:
//   k_moe_sort         order of the entries, tiles of one expert each by shape, indirect grids
//   k_moe_gemm_up_*    one threadgroup per tile and its output columns: act, as k_moe_gemv_up_*
//   k_moe_gemm_down_*  the same for down, a row per entry
//   k_moe_sum          out[t] from the rows of its entries
// Some experts may be left to another compute unit (SdxMoeParams::absent), which learns the tokens'
// probabilities from k_moe_channel_rows.
//
// Expert matrices are one .sdx matrix with the rows of expert e at e * n (arch-descriptor.md §5).
// Weight planes at buffers 1, 4, 5, 6 as in k_gemv.metal / k_gemm.metal.
#include <metal_stdlib>

#include "sdx_gemm.h"
#include "sdx_gemv.h"
#include "sdx_half_input.h"
#include "sdx_math.h"
#include "sdx_shared.h"
#include "sdx_specialize.h"

using namespace metal;

constant constexpr float kNegLarge = -1.0e30f;  // finite "-inf": fast-math leaves inf undefined

template <typename T>
static inline T silu(T g) {
  return g / (1.0f + exp(min(-g, 80.0f)));  // clamp: no inf under fast-math
}

// logits[t, e] = x[t] . router[e], SDX_MOE_ROUTE_EXPERTS experts per threadgroup, whose simdgroups
// (at most SDX_MOE_ROUTE_SGS) share the columns: a single token has too little work for the GPU
// cores otherwise. E = the experts to choose from. Grid (E / SDX_MOE_ROUTE_EXPERTS, tokens).
kernel void k_moe_logits(device const float* x [[buffer(0)]],
                         device const float4* router [[buffer(1)]],
                         device float* logits [[buffer(2)]], constant SdxMoeParams& p [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sgs [[simdgroups_per_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[SDX_MOE_ROUTE_SGS][SDX_MOE_ROUTE_EXPERTS];
  const uint n4 = p.hidden / 4;
  const uint experts = p.n_experts - p.n_shared;
  const uint first = tg.x * SDX_MOE_ROUTE_EXPERTS;
  const uint n = min(uint(SDX_MOE_ROUTE_EXPERTS), experts - first);
  const ulong row = (ulong)tg.y * n4;
  device const float4* w = router + (ulong)first * n4;
  float sum[SDX_MOE_ROUTE_EXPERTS] = {0.0f};
  for (uint i = tid; i < n4; i += 32 * sgs) {
    const float4 v = load_input((device const float4*)x, row + i);
    for (uint e = 0; e < SDX_MOE_ROUTE_EXPERTS; ++e) {
      sum[e] += dot(v, w[(ulong)min(e, n - 1) * n4 + i]);
    }
  }
  for (uint e = 0; e < SDX_MOE_ROUTE_EXPERTS; ++e) {
    const float s = simd_sum(sum[e]);
    if (lane == 0) {
      parts[sg][e] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < n) {
    float s = 0.0f;
    for (uint i = 0; i < sgs; ++i) {
      s += parts[i][tid];
    }
    logits[(ulong)tg.y * experts + first + tid] = s;
  }
}

// The same for whole tiles of SDX_MOE_TILE_TOKENS tokens and SDX_MOE_TILE_EXPERTS experts, as a
// matrix product. A simdgroup per tile, grid (experts, tokens) in tiles; f32 inputs.
kernel void k_moe_logits_tiles(device const float* x [[buffer(0)]],
                               device const float* router [[buffer(1)]],
                               device float* logits [[buffer(2)]],
                               constant SdxMoeParams& p [[buffer(3)]],
                               uint2 tg [[threadgroup_position_in_grid]]) {
  constexpr ushort kE = SDX_MOE_TILE_EXPERTS / 8;
  constexpr ushort kT = SDX_MOE_TILE_TOKENS / 8;
  const uint experts = p.n_experts - p.n_shared;
  device const float* w = router + (ulong)tg.x * SDX_MOE_TILE_EXPERTS * p.hidden;
  x += (ulong)tg.y * SDX_MOE_TILE_TOKENS * p.hidden;
  simdgroup_float8x8 sum[kT * kE];
  SDX_UNROLL for (ushort i = 0; i < kT * kE; ++i) {
    sum[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
  }
  for (uint k = 0; k < p.hidden; k += 8) {
    simdgroup_float8x8 mw[kE];
    simdgroup_float8x8 mx[kT];
    SDX_UNROLL for (ushort i = 0; i < kE; ++i) {
      simdgroup_load(mw[i], w + 8 * i * p.hidden + k, p.hidden, 0, true);
    }
    SDX_UNROLL for (ushort i = 0; i < kT; ++i) {
      simdgroup_load(mx[i], x + 8 * i * p.hidden + k, p.hidden, 0, false);
    }
    SDX_UNROLL for (ushort i = 0; i < kT * kE; ++i) {
      simdgroup_multiply_accumulate(sum[i], mx[i / kE], mw[i % kE], sum[i]);
    }
  }
  device float* y =
      logits + (ulong)tg.y * SDX_MOE_TILE_TOKENS * experts + tg.x * SDX_MOE_TILE_EXPERTS;
  SDX_UNROLL for (ushort i = 0; i < kT * kE; ++i) {
    simdgroup_store(sum[i], y + 8 * (i / kE) * experts + 8 * (i % kE), experts, 0, false);
  }
}

// best[2 * g] and the one after it: the ranks of the two best experts of group g.
static inline bool group_is_kept(threadgroup const float* best, uint group,
                                 constant SdxMoeParams& p) {
  const float mine = best[2 * group] + best[2 * group + 1];
  uint before = 0;
  for (uint g = 0; g < p.groups; ++g) {
    const float other = best[2 * g] + best[2 * g + 1];
    before += other > mine || (other == mine && g < group) ? 1 : 0;
  }
  return before < p.groups_used;
}

// The experts of a token with their probabilities, a threadgroup of up to a thread per expert for
// each token: alone in its dispatch, a token waits for the thread with the most to do. Everyone
// counts who comes before it, which is its place: equal ones go to the lower expert. With
// groups_used < groups (ranges of experts) only those of the best groups take part, scored by the
// sum of their two best; equal ones go to the lower group. `bias` is read only if p.biased.
kernel void k_moe_topk(device const float* logits [[buffer(0)]], device uint* experts [[buffer(1)]],
                       device float* probs [[buffer(2)]], constant SdxMoeParams& p [[buffer(3)]],
                       device const float* bias [[buffer(4)]],
                       uint t [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint threads [[threads_per_threadgroup]],
                       uint sgs [[simdgroups_per_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float4 rank4[SDX_MOE_MAX_EXPERTS / 4];  // what the experts are chosen by
  threadgroup float best[2 * SDX_MOE_MAX_GROUPS];
  threadgroup float chosen[SDX_MOE_MAX_TOP_K];  // the logits or scores of the chosen
  threadgroup float part[SDX_MOE_MAX_EXPERTS / 32];
  threadgroup float* rank = (threadgroup float*)rank4;
  const uint n = p.n_experts - p.n_shared;
  const uint n4 = (n + 3) / 4;
  const uint top_k = p.top_k - p.n_shared;
  logits += (ulong)t * n;

  for (uint e = tid; e < 4 * n4; e += threads) {
    if (e >= n) {
      rank[e] = 2.0f * kNegLarge;
    } else if (p.biased != 0) {
      rank[e] = sigmoid(logits[e]) + bias[e];
    } else {
      rank[e] = logits[e];  // a sigmoid would keep the order
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint size = n / p.groups;
  const bool grouped = p.groups_used < p.groups;
  if (grouped) {
    for (uint e = tid; e < n; e += threads) {
      const uint first = e / size * size;
      uint before = 0;
      for (uint i = first; i < first + size; ++i) {
        before += rank[i] > rank[e] || (rank[i] == rank[e] && i < e) ? 1 : 0;
      }
      if (before < 2) {
        best[2 * (e / size) + before] = p.biased != 0 ? rank[e] : sigmoid(rank[e]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (grouped) {
    for (uint e = tid; e < n; e += threads) {
      if (!group_is_kept(best, e / size, p)) {
        rank[e] = kNegLarge;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint e = tid; e < n; e += threads) {
    const float r = rank[e];
    if (r == kNegLarge) {
      continue;
    }
    uint4 before = 0;
    for (uint i = 0; i < n4; ++i) {
      const float4 other = rank4[i];
      before +=
          select(uint4(0), uint4(1), other > r || (other == r && 4 * i + uint4(0, 1, 2, 3) < e));
    }
    const uint place = before.x + before.y + before.z + before.w;
    if (place < top_k) {
      experts[t * p.top_k + place] = e;
      chosen[place] = p.sigmoid != 0 ? sigmoid(logits[e]) : logits[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float total = 1.0f;
  if (p.sigmoid == 0 && p.norm_topk == 0) {  // a softmax over all, relative to exp(the best)
    float sum = 0.0f;
    for (uint e = tid; e < n; e += threads) {
      sum += exp(logits[e] - chosen[0]);
    }
    sum = simd_sum(sum);
    if (tid % 32 == 0) {
      part[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = 0.0f;
    for (uint i = 0; i < sgs; ++i) {
      total += part[i];
    }
  }
  if (sg != 0) {
    return;
  }
  const float x = tid < top_k ? chosen[tid] : 0.0f;
  const float score = p.sigmoid != 0 ? x : exp(x - chosen[0]);
  if (p.norm_topk != 0) {
    total = simd_sum(tid < top_k ? score : 0.0f);
  }
  if (tid < top_k) {
    probs[t * p.top_k + tid] = score * p.scale / total;
  } else if (tid < p.top_k) {
    experts[t * p.top_k + tid] = n + tid - top_k;
    probs[t * p.top_k + tid] = 1.0f;
  }
}

// y[i, t] = the probability of token t for the expert ids[i], 0 if it is not among the chosen ones.
// Grid (tokens, experts).
kernel void k_moe_channel_rows(device const uint* experts [[buffer(0)]],
                               device const float* probs [[buffer(1)]],
                               device half* y [[buffer(2)]],
                               constant SdxMoeChannelRowsParams& p [[buffer(3)]],
                               constant uint* ids [[buffer(4)]],
                               uint2 gid [[thread_position_in_grid]]) {
  float found = 0.0f;
  for (uint s = 0; s < p.top_k; ++s) {
    const uint entry = gid.x * p.top_k + s;
    found = experts[entry] == ids[gid.y] ? probs[entry] : found;
  }
  y[(ulong)gid.y * p.stride + gid.x] = half(found);
}

static inline uint3 moe_tiles(uint count) {  // of each shape, as sdx_moe_tile_shape() chooses
  const uint large = (count + 15) / 64;
  const uint rest = count - min(count, large * 64);
  return uint3(large, rest > 16 ? 1 : 0, rest % 32 != 0 && rest % 32 <= 16 ? 1 : 0);
}

// Counting sort of the entries by expert, stable. order[i] = the i-th entry, place[entry] = its i,
// or the number of entries for an absent expert, which gets no tiles. The tiles
// (sdx_moe_tiles_at()) and the grids (SDX_MOE_GRID_*) are for k_moe_gemm_*. picked[r] = the entries
// that the expert with the r-th most of them leaves to another unit. They get no tiles either, and
// place[entry] = the number of entries + r * pick_tokens + the entry's position among them. One
// threadgroup with a thread per expert; the first `blocks` threads also count and place a block of
// the entries each.
kernel void k_moe_sort(device const uint* experts [[buffer(0)]], device uint* order [[buffer(1)]],
                       device uint* place [[buffer(2)]], device SdxMoeTile* tiles [[buffer(3)]],
                       device uint* grids [[buffer(4)]], constant SdxMoeParams& p [[buffer(5)]],
                       device SdxMoeTile* picked [[buffer(6)]],
                       uint t [[thread_index_in_threadgroup]]) {
  constexpr uint kCells = 16 * SDX_MOE_MAX_EXPERTS;
  threadgroup uint cells[kCells];  // [block, expert]: its entries, then where they start
  threadgroup uint counts[SDX_MOE_MAX_EXPERTS];
  threadgroup uint firsts[SDX_MOE_MAX_EXPERTS];
  threadgroup uint ranks[SDX_MOE_MAX_EXPERTS];
  threadgroup uint takes[SDX_MOE_MAX_EXPERTS];
  const uint e = t;
  const uint n = p.rows * p.top_k;
  const uint blocks = min(p.n_experts, kCells / p.n_experts);
  const uint size = (n + blocks - 1) / blocks;
  const uint from = min(t * size, n);
  const uint to = t < blocks ? min(from + size, n) : from;
  threadgroup uint* const mine = cells + t * p.n_experts;  // only of the first `blocks` threads
  if (t < blocks) {
    for (uint o = 0; o < p.n_experts; ++o) {
      mine[o] = 0;
    }
  }
  for (uint i = from; i < to; ++i) {
    ++mine[experts[i]];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint count = 0;
  for (uint b = 0; b < blocks; ++b) {
    const uint here = cells[b * p.n_experts + e];
    cells[b * p.n_experts + e] = count;
    count += here;
  }
  counts[e] = count;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint rank = 0;
  for (uint o = 0; o < p.n_experts; ++o) {
    rank += counts[o] > count || (counts[o] == count && o < e) ? 1 : 0;
  }
  const uint taken = rank < p.picks ? min(count, p.pick_tokens) : 0;
  ranks[e] = rank;
  takes[e] = taken;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint first = 0;
  uint3 at_tile = 0;
  for (uint o = 0; o < e; ++o) {
    first += counts[o];
    at_tile += SDX_MOE_IS_ABSENT(p.absent, o) ? uint3(0) : moe_tiles(counts[o] - takes[o]);
  }
  firsts[e] = first;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = from; i < to; ++i) {
    const uint x = experts[i];
    const uint nth = mine[x]++;
    order[firsts[x] + nth] = i;
    place[i] = SDX_MOE_IS_ABSENT(p.absent, x) ? n
               : nth < takes[x]               ? n + ranks[x] * p.pick_tokens + nth
                                              : firsts[x] + nth;
  }
  if (rank < p.picks) {
    picked[rank] = SdxMoeTile{e, first, taken};
  }
  for (uint done = SDX_MOE_IS_ABSENT(p.absent, e) ? count : taken; done < count;) {
    const uint shape = sdx_moe_tile_shape(count - done);
    const uint take = min(count - done, uint(SDX_GEMM_TOKENS(shape)));
    tiles[sdx_moe_tiles_at(n, p.n_experts, shape) + at_tile[shape]++] =
        SdxMoeTile{e, first + done, take};
    done += take;
  }
  if (e == p.n_experts - 1) {
    for (uint shape = 0; shape < SDX_GEMM_SHAPES; ++shape) {
      const uint head = sdx_moe_head(2 * p.inter, shape, p.head);
      const uint groups[] = {head, sdx_moe_groups(2 * p.inter, shape) - head,
                             sdx_moe_groups(p.hidden, shape)};
      for (uint s = 0; s < SDX_MOE_GRID_SETS; ++s) {
        device uint* grid = grids + 3 * (s * SDX_GEMM_SHAPES + shape);
        grid[0] = at_tile[shape];
        grid[1] = groups[s];
        grid[2] = 1;
      }
    }
  }
}

// out[t] = the sum of the results of token t's entries, which lie at place[entry] if there are any.
kernel void k_moe_sum(device const float4* results [[buffer(0)]], device float4* out [[buffer(1)]],
                      device const uint* place [[buffer(2)]],
                      constant SdxMoeParams& p [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
  const uint n4 = p.hidden / 4;
  float4 sum = 0.0f;
  for (uint s = 0; s < p.top_k; ++s) {
    const uint at = place[gid.y * p.top_k + s];
    if (at < p.rows * p.top_k) {
      sum += results[(ulong)at * n4 + gid.x];
    }
  }
  out[(ulong)gid.y * n4 + gid.x] = sum;
}

// The input of the unit that has picked experts: y[i, c, j] = channel c of the token of the i-th
// one's entry j, 0 past its last entry. Grid (pick_tokens, hidden, experts).
kernel void k_moe_gather(device const float* x [[buffer(0)]], device half* y [[buffer(1)]],
                         device const uint* order [[buffer(2)]],
                         device const SdxMoeTile* picked [[buffer(3)]],
                         constant SdxMoePickParams& p [[buffer(4)]],
                         uint3 gid [[thread_position_in_grid]]) {
  const SdxMoeTile t = picked[p.first_pick + gid.z];
  float v = 0.0f;
  if (gid.x < t.count) {
    v = x[(ulong)(order[t.first + gid.x] / p.top_k) * p.hidden + gid.y];
  }
  y[(ulong)(gid.z * p.hidden + gid.y) * p.stride + gid.x] = half(v);
}

// out[t] += the results y[i, c, j] of that unit for the entries of token t, times their
// probabilities. Grid (hidden / 4, rows).
kernel void k_moe_add_picked(device const half* y [[buffer(0)]], device float4* out [[buffer(1)]],
                             device const uint* place [[buffer(2)]],
                             device const float* probs [[buffer(3)]],
                             constant SdxMoePickParams& p [[buffer(4)]],
                             uint2 gid [[thread_position_in_grid]]) {
  const uint first = (p.rows * p.top_k) + p.first_pick * p.pick_tokens;
  float4 sum = 0.0f;
  bool any = false;
  for (uint s = 0; s < p.top_k; ++s) {
    const uint entry = gid.y * p.top_k + s;
    const uint at = place[entry] - first;  // wraps to a large number below `first`
    if (at < p.experts * p.pick_tokens) {
      device const half* v =
          y + (ulong)(at / p.pick_tokens * p.hidden + 4 * gid.x) * p.stride + at % p.pick_tokens;
      sum += probs[entry] * float4(v[0], v[p.stride], v[2 * p.stride], v[3 * p.stride]);
      any = true;
    }
  }
  if (any) {
    out[(ulong)gid.y * (p.hidden / 4) + gid.x] += p.shrink * sum;
  }
}

// ------------------------------------------------------------------------------- few tokens

// The entry of the other of two tokens that chose the same expert; 2 * top_k if there is none.
static inline uint shared_entry(device const uint* experts, uint top_k, uint entry) {
  const uint other = entry < top_k ? top_k : 0;
  uint found = 2 * top_k;
  for (uint i = other; i < other + top_k; ++i) {
    found = experts[i] == experts[entry] ? i : found;
  }
  return found;
}

// SdxMatmulParams::n = rows of one expert. The kRows rows of a simdgroup are the gate and the up
// row of kRows / 2 units. Grid (units / (kRows / 2 * simdgroups), entries).
template <typename Loader>
static inline void moe_gemv_up(Loader w, device const float* x, device float* act,
                               device const uint* experts, device const float* probs,
                               thread const SdxMatmulParams& p, uint top_k, uint entry, uint group,
                               uint lane) {
  const uint inter = p.n / 2;
  const uint units = kRows / 2;
  const uint unit = group * units;
  if (unit >= inter) {
    return;
  }
  const uint twin = kTwoTokens ? shared_entry(experts, top_k, entry) : 0;
  const bool both = kTwoTokens && twin < 2 * top_k;
  if (both && entry >= top_k) {
    return;  // done with the entry of the first token
  }
  const ulong at = (ulong)(entry / top_k) * p.x_stride;
  const GemvRows rows{(ulong)experts[entry] * p.n + unit, inter,
                      inter % units == 0 ? kRows : 2 * min(units, inter - unit)};
  float a[SDX_GEMV_MAX_ROWS] = {0.0f};
  float b[SDX_GEMV_MAX_ROWS] = {0.0f};
  if (both) {
    gemv_add2(w, x, at, at + p.x_stride, rows, p.k, lane, a, b);
  } else {
    gemv_add(w, x, at, rows, p.k, lane, a);
  }
  for (uint u = 0; u < units && unit + u < inter; ++u) {
    const float gate = gemv_result(a[2 * u]);
    const float up = gemv_result(a[2 * u + 1]);
    const float gate_b = kTwoTokens ? gemv_result(b[2 * u]) : 0.0f;
    const float up_b = kTwoTokens ? gemv_result(b[2 * u + 1]) : 0.0f;
    if (lane == 0) {
      store_input(act, (ulong)entry * inter + unit + u, probs[entry] * silu(gate) * up);
      if (both) {
        store_input(act, (ulong)twin * inter + unit + u, probs[twin] * silu(gate_b) * up_b);
      }
    }
  }
}

// Grid (rows / (kRows * simdgroups), tokens); compiled for two tokens, one threadgroup does both.
template <typename Loader>
static inline void moe_gemv_down(Loader w, device const float* act, device float* y,
                                 device const uint* experts, thread const SdxMatmulParams& p,
                                 uint top_k, uint token, uint group, uint lane) {
  const uint first = group * kRows;
  if (first >= p.n) {
    return;
  }
  float a[SDX_GEMV_MAX_ROWS] = {0.0f};
  float b[SDX_GEMV_MAX_ROWS] = {0.0f};
  const uint end = kTwoTokens ? 2 * top_k : (token + 1) * top_k;
  for (uint entry = token * top_k; entry < end; ++entry) {
    const GemvRows rows = gemv_rows((ulong)experts[entry] * p.n, first, p.n);
    const ulong at = (ulong)entry * p.k;
    const uint twin = kTwoTokens ? shared_entry(experts, top_k, entry) : 0;
    if (!kTwoTokens) {
      gemv_add(w, act, at, rows, p.k, lane, a);
    } else if (twin < 2 * top_k) {
      if (entry < top_k) {  // else done with the entry of the first token
        gemv_add2(w, act, at, (ulong)twin * p.k, rows, p.k, lane, a, b);
      }
    } else if (entry < top_k) {
      gemv_add(w, act, at, rows, p.k, lane, a);
    } else {
      gemv_add(w, act, at, rows, p.k, lane, b);
    }
  }
  for (uint r = 0; r < kRows && first + r < p.n; ++r) {
    const float ya = gemv_result(a[r]);
    const float yb = kTwoTokens ? gemv_result(b[r]) : 0.0f;
    if (lane == 0) {
      y[(ulong)token * p.y_stride + first + r] = ya;
      if (kTwoTokens) {
        y[p.y_stride + first + r] = yb;
      }
    }
  }
}

#define SDX_MOE_GEMV_ARGS                                                                 \
  constant SdxMatmulParams &args [[buffer(3)]], device const uint *experts [[buffer(7)]], \
      device const float *probs [[buffer(8)]], constant uint &top_k [[buffer(9)]],        \
      uint2 tg [[threadgroup_position_in_grid]], uint sgs [[simdgroups_per_threadgroup]], \
      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

// ------------------------------------------------------------------------------ many tokens

struct GatheredRows {  // the token of sorted entry j, for gate | up
  device const float* x;
  device const uint* order;
  uint top_k;
  uint stride;
  device const float* operator()(ushort j) const { return x + (ulong)(order[j] / top_k) * stride; }
};

struct SortedRows {  // sorted entry j itself, for down
  device const float* x;
  uint stride;
  device const float* operator()(ushort j) const { return x + (ulong)j * stride; }
};

// The first half of a tile's columns belongs to gate, the other one to the same units of up, so
// that their product never leaves the threadgroup: act = p * silu(gate) * up for units [r0, r0 +
// nr0).
struct GatedColumns {
  static constant constexpr bool kStaged = true;
  device const float* probs;
  device const uint* order;  // from the tile's first entry on
  uint inter;
  uint weight_row(GemmTile tile, ushort column, ushort NR0) const {
    const ushort half_tile = NR0 / 2;
    const uint unit = tile.r0 + min(ushort(column % half_tile), ushort(tile.nr0 - 1));
    return tile.w_row0 + unit + (column < half_tile ? 0 : inter);
  }
  void store(threadgroup const float* staged, device float* act, GemmTile tile, uint stride,
             ushort NR0, ushort tid) const {
    const ushort groups = NR0 / 8;  // of four units
    const ushort c = 4 * (tid % groups);
    if (c >= tile.nr0) {
      return;
    }
    for (ushort j = tid / groups; j < tile.nr1; j += SDX_GEMM_THREADS / groups) {
      threadgroup const float* row = staged + j * NR0 + c;
      const float4 gate = *(threadgroup const float4*)row;
      const float4 up = *(threadgroup const float4*)(row + NR0 / 2);
      *(device float4*)(act + (ulong)j * stride + tile.r0 + c) = probs[order[j]] * silu(gate) * up;
    }
  }
};

// `first`: threadgroups along the columns before these.
template <typename Loader>
static inline void moe_gemm_up(Loader w, device const float* x, device float* act,
                               device const uint* order, device const float* probs, SdxMoeTile t,
                               uint top_k, uint first, SdxMatmulParams p, threadgroup char* shmem,
                               uint2 tg, ushort tid, ushort sg) {
  const uint inter = p.n / 2;
  p.y_stride = inter;
  const uint units = SDX_GEMM_ROWS(kGemmShape) / 2;
  const uint r0 = (first + tg.y) * units;
  const GemmTile tile{t.expert * p.n, r0, ushort(min(units, inter - r0)), ushort(t.count)};
  sdx_gemm<false>(w, GatheredRows{x, order + t.first, top_k, p.x_stride},
                  act + (ulong)t.first * p.y_stride, tile, p, shmem, tid, sg,
                  GatedColumns{probs, order + t.first, inter});
}

template <typename Loader>
static inline void moe_gemm_down(Loader w, device const float* act, device float* y, SdxMoeTile t,
                                 thread const SdxMatmulParams& p, threadgroup char* shmem, uint2 tg,
                                 ushort tid, ushort sg) {
  const uint columns = SDX_GEMM_ROWS(kGemmShape);
  const uint r0 = tg.y * columns;
  const GemmTile tile{t.expert * p.n, r0, ushort(min(columns, p.n - r0)), ushort(t.count)};
  sdx_gemm<false>(w, SortedRows{act + (ulong)t.first * p.x_stride, p.x_stride},
                  y + (ulong)t.first * p.y_stride, tile, p, shmem, tid, sg);
}

#define SDX_MOE_GEMM_ARGS                                                                     \
  constant SdxMatmulParams &args [[buffer(3)]], device const SdxMoeTile *tiles [[buffer(8)]], \
      threadgroup char *shmem [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],  \
      ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]

// The four kernels of one dtype. PLANES: its weight buffers, GEMV / GEMM: the loaders over them.
#define SDX_MOE_KERNELS(NAME, PLANES, GEMV, GEMM)                                              \
  kernel void k_moe_gemv_up_##NAME(device const float* x [[buffer(0)]], PLANES,                \
                                   device float* act [[buffer(2)]], SDX_MOE_GEMV_ARGS) {       \
    const SdxMatmulParams p = sdx_specialized(args);                                           \
    moe_gemv_up(GEMV, x, act, experts, probs, p, top_k, tg.y, tg.x * sgs + sg, lane);          \
  }                                                                                            \
  kernel void k_moe_gemv_down_##NAME(device const float* act [[buffer(0)]], PLANES,            \
                                     device float* y [[buffer(2)]], SDX_MOE_GEMV_ARGS) {       \
    const SdxMatmulParams p = sdx_specialized(args);                                           \
    moe_gemv_down(GEMV, act, y, experts, p, top_k, tg.y, tg.x * sgs + sg, lane);               \
  }                                                                                            \
  kernel void k_moe_gemm_up_##NAME(                                                            \
      device const float* x [[buffer(0)]], PLANES, device float* act [[buffer(2)]],            \
      device const uint* order [[buffer(7)]], constant uint& top_k [[buffer(9)]],              \
      constant uint& first [[buffer(10)]], device const float* probs [[buffer(11)]],           \
      SDX_MOE_GEMM_ARGS) {                                                                     \
    const SdxMatmulParams p = sdx_specialized(args);                                           \
    moe_gemm_up(GEMM, x, act, order, probs, tiles[tg.x], top_k, first, p, shmem, tg, tid, sg); \
  }                                                                                            \
  kernel void k_moe_gemm_down_##NAME(device const float* act [[buffer(0)]], PLANES,            \
                                     device float* y [[buffer(2)]], SDX_MOE_GEMM_ARGS) {       \
    const SdxMatmulParams p = sdx_specialized(args);                                           \
    moe_gemm_down(GEMM, act, y, tiles[tg.x], p, shmem, tg, tid, sg);                           \
  }

#define SDX_PLANES_F16 device const half* w [[buffer(1)]]
SDX_MOE_KERNELS(f16, SDX_PLANES_F16, (GemvF16{w, p.w_stride}), (GemmF16{w, p.k, p.w_stride}))

#define SDX_PLANES_Q8 device const char *qs [[buffer(1)]], device const half *scales [[buffer(4)]]
SDX_MOE_KERNELS(q8_0, SDX_PLANES_Q8, (GemvQ8{qs, scales, p.w_stride}),
                (GemmQ8{qs, scales, p.w_stride}))

#define SDX_PLANES_Q5                                                         \
  device const uchar *qs [[buffer(1)]], device const uchar *qh [[buffer(4)]], \
      device const half *scales [[buffer(5)]]
SDX_MOE_KERNELS(q5_0, SDX_PLANES_Q5, (GemvQ5{qs, qh, scales, p.w_stride}),
                (GemmQ5{qs, (device const ushort*)qh, scales, p.w_stride}))

#define SDX_PLANES_Q4K                                                            \
  device const uchar *qs [[buffer(1)]], device const uchar *scales [[buffer(4)]], \
      device const half *dm [[buffer(5)]]
SDX_MOE_KERNELS(q4_k, SDX_PLANES_Q4K,
                (GemvQ4K{(device const ushort*)qs, (device const ushort*)scales, dm, p.w_stride}),
                (GemmQ4K{qs, scales, dm, p.w_stride}))

#define SDX_PLANES_Q5K                                                            \
  device const uchar *qs [[buffer(1)]], device const uchar *qh [[buffer(4)]],     \
      device const uchar *scales [[buffer(5)]], device const half *dm [[buffer(6)]]
SDX_MOE_KERNELS(q5_k, SDX_PLANES_Q5K,
                (GemvQ5K{(device const ushort*)qs, qh, (device const ushort*)scales, dm, p.w_stride}),
                (GemmQ5K{qs, qh, scales, dm, p.w_stride}))

#define SDX_PLANES_Q6K                                                        \
  device const uchar *ql [[buffer(1)]], device const uchar *qh [[buffer(4)]], \
      device const char *scales [[buffer(5)]], device const half *d [[buffer(6)]]
SDX_MOE_KERNELS(q6_k, SDX_PLANES_Q6K, (GemvQ6K{ql, qh, scales, d, p.w_stride}),
                (GemmQ6K{ql, qh, scales, d, p.w_stride}))
