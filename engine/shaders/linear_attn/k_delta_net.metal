// Linear attention with the delta rule: a state S, a [key dim, value dim] matrix per head, that
// forgets and is corrected by what the new token says. Two kinds of layer, which differ in the
// order of a projected row and in three places (SDX_FC_DELTA_GATED):
//   "kda" (Kimi delta attention, arch-descriptor.md §4.2): a decay per key dim; sigmoid gate.
//   "gated_delta_net" (§4.5): a decay per head; silu gate; heads may share queries and keys.
//
// The carry holds S as f32 [n_heads, value dim, key dim], then the last taps - 1 rows of the inputs
// of the convolutions, [taps - 1, 3 n_heads SDX_DELTA_HEAD_DIM] in the order q, k, v. Every head
// has a copy of its own of shared queries and keys there: threadgroups that update the carry in
// place must not read what another one writes. It stays f32: what remembers for thousands of tokens
// has a factor closer to 1 than f16 can tell.
#include <metal_stdlib>

#include "sdx_half_input.h"
#include "sdx_math.h"
#include "sdx_params_delta_net.h"
#include "sdx_shared.h"

using namespace metal;

#define SDX_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint kDim = SDX_DELTA_HEAD_DIM;
constant constexpr uint kColumns = SDX_DELTA_COLUMNS;
constant constexpr uint kBlock = SDX_DELTA_BLOCK;

constant uint kGatedSet [[function_constant(SDX_FC_DELTA_GATED)]];
constant bool kGated = is_function_constant_defined(kGatedSet) && kGatedSet != 0;

// Where the parts of a projected row start.
struct DeltaRow {
  uint streams[3];  // q, k, v
  uint gate;
  uint beta;
  uint decay;
  uint stride;
};
static inline DeltaRow row_of(constant SdxDeltaParams& p) {
  const uint v = p.n_heads * kDim;
  if (kGated) {
    const uint qk = p.n_qk_heads * kDim;
    const uint heads = 2 * (qk + v);  // from here on one value per head
    return {{0, qk, 2 * qk}, 2 * qk + v, heads, heads + p.n_heads, heads + 2 * p.n_heads};
  }
  return {{0, v, 4 * v + p.n_heads}, 3 * v, 4 * v, 2 * v, 5 * v + p.n_heads};
}
// The head of stream s that head h of the values uses.
static inline uint head_of(uint s, uint h, constant SdxDeltaParams& p) {
  return kGated && s < 2 ? h % p.n_qk_heads : h;
}

static inline uint tail_at(uint heads) { return heads * kDim * kDim; }

// What a token brings to a head, 4 dims per lane.
struct DeltaInputs {
  float4 decay;
  float4 k;
  float4 q;
  float4 v;
};

static inline float beta_of(device const float* proj, uint t, uint h, constant SdxDeltaParams& p) {
  const DeltaRow row = row_of(p);
  return sigmoid(proj[(ulong)t * row.stride + row.beta + h]);
}

static inline DeltaInputs delta_inputs(device const float* proj, device const float* conv,
                                       device const float* decay_bias,
                                       device const float* decay_scale, device const float* carry,
                                       constant SdxDeltaParams& p, uint t, uint h, uint lane) {
  const DeltaRow row = row_of(p);
  const uint width = p.n_heads * kDim;
  const uint at = h * kDim + 4 * lane;
  uint from_head[3];
  SDX_UNROLL for (uint s = 0; s < 3; ++s) { from_head[s] = head_of(s, h, p) * kDim + 4 * lane; }
  // The convolutions of q, k and v lie one after another.
  const uint first_channel[3] = {0, (kGated ? p.n_qk_heads : p.n_heads) * kDim,
                                 2 * (kGated ? p.n_qk_heads : p.n_heads) * kDim};
  device const float* tail = carry + tail_at(p.n_heads);
  float4 x[3] = {0.0f, 0.0f, 0.0f};
  for (uint j = 0; j < p.taps; ++j) {  // all streams at once: a load is a wait for memory
    const int from = int(t + j) - int(p.taps - 1);
    float4 v[3] = {0.0f, 0.0f, 0.0f};
    float4 w[3];
    SDX_UNROLL for (uint s = 0; s < 3; ++s) {
      device const float* taps = conv + (first_channel[s] + from_head[s]) * p.taps + j;
      w[s] = float4(taps[0], taps[p.taps], taps[2 * p.taps], taps[3 * p.taps]);
      if (from >= 0) {
        v[s] = *(device const packed_float4*)(proj + (ulong)from * row.stride + row.streams[s] +
                                              from_head[s]);
      } else if (p.fresh == 0) {
        v[s] = *(device const packed_float4*)(tail + (t + j) * 3 * width + s * width + at);
      }
    }
    SDX_UNROLL for (uint s = 0; s < 3; ++s) { x[s] += v[s] * w[s]; }
  }
  SDX_UNROLL for (uint s = 0; s < 3; ++s) { x[s] *= sigmoid(x[s]); }
  const float2 norms = rsqrt(simd_sum(float2(dot(x[0], x[0]), dot(x[1], x[1]))) + 1e-6f);
  device const float* f = proj + (ulong)t * row.stride + row.decay;
  float4 decay;
  if (kGated) {
    decay = decay_scale[h] * softplus(f[h] + decay_bias[h]);
  } else {
    const float4 bias = *(device const packed_float4*)(decay_bias + at);
    decay =
        p.decay_floor * sigmoid(decay_scale[h] * (*(device const packed_float4*)(f + at) + bias));
  }
  return {exp(decay), x[1] * norms.y, x[0] * norms.x, x[2]};
}

// The part of S that a simdgroup holds: kColumns value dims, whose key dims are spread over the
// lanes.
struct DeltaColumns {
  float4 s[kColumns];

  // One token; `v` are its values for these columns. Returns q^T S.
  float4x2 advance(float4 decay, float4 k, float4 q, float4x2 v, float beta) thread {
    float4x2 recalled;  // k^T S
    SDX_UNROLL for (uint c = 0; c < kColumns; ++c) {
      s[c] *= decay;
      recalled[c / 2][c % 2] = dot(k, s[c]);
    }
    float4x2 read;
    SDX_UNROLL for (uint i = 0; i < kColumns / 2; ++i) {
      const float2 change = beta * (v[i] - simd_sum(recalled[i]));
      s[2 * i] += k * change.x;
      s[2 * i + 1] += k * change.y;
      read[i] = float2(dot(q, s[2 * i]), dot(q, s[2 * i + 1]));
    }
    SDX_UNROLL for (uint i = 0; i < kColumns / 2; ++i) { read[i] = simd_sum(read[i]); }
    return read;
  }

  static uint cell(uint h, uint j0, uint lane, uint c) {
    return (h * kDim + j0 + c) * (kDim / 4) + lane;
  }
  void load(device const float4* carry, uint h, uint j0, uint lane, bool fresh) thread {
    SDX_UNROLL for (uint c = 0; c < kColumns; ++c) {
      s[c] = fresh ? 0.0f : carry[cell(h, j0, lane, c)];
    }
  }
  void store(device float4* carry, uint h, uint j0, uint lane) const thread {
    SDX_UNROLL for (uint c = 0; c < kColumns; ++c) { carry[cell(h, j0, lane, c)] = s[c]; }
  }
};

static inline float4x2 columns_of(float4 a, float4 b) { return float4x2(a.xy, a.zw, b.xy, b.zw); }

// The last inputs of the convolutions of kColumns dims, a channel per lane; from the oldest on,
// since a short chunk moves those of the carry down.
static inline void store_tail(device const float* proj, device const float* carry_in,
                              device float* carry_out, constant SdxDeltaParams& p, uint h, uint j0,
                              uint lane) {
  const uint stream = lane / kColumns;
  if (stream >= 3) {
    return;
  }
  const DeltaRow row = row_of(p);
  const uint width = p.n_heads * kDim;
  const uint dim = j0 + lane % kColumns;
  const uint channel = h * kDim + dim;
  device const float* old = carry_in + tail_at(p.n_heads);
  device float* tail = carry_out + tail_at(p.n_heads);
  for (uint i = 0; i + 1 < p.taps; ++i) {
    const uint from = p.rows + i;  // counted from the oldest input of the carry
    const uint to = i * 3 * width + stream * width + channel;
    if (from >= p.taps - 1) {
      tail[to] = proj[(ulong)(from - (p.taps - 1)) * row.stride + row.streams[stream] +
                      head_of(stream, h, p) * kDim + dim];
    } else {
      tail[to] = p.fresh != 0 ? 0.0f : old[from * 3 * width + stream * width + channel];
    }
  }
}

// y = rmsnorm(x / sqrt(kDim)) * gate for one head of a token, a matmul input
// (sdx_half_input.h).
static inline void store_output(float4 x, device const float* proj, device const float4* norm,
                                device float4* y, constant SdxDeltaParams& p, uint t, uint h,
                                uint lane) {
  const uint width = p.n_heads * kDim;
  const float4 v = x * rsqrt(float(kDim));
  const float inv = precise::rsqrt(simd_sum(dot(v, v)) / float(kDim) + p.eps);
  const DeltaRow row = row_of(p);
  const float4 g =
      *(device const packed_float4*)(proj + (ulong)t * row.stride + row.gate + h * kDim + 4 * lane);
  store_input(y, ((ulong)t * width + h * kDim) / 4 + lane,
              v * inv * (norm[lane] + p.offset) * sigmoid(g) * (kGated ? g : 1.0f));
}

// Everything in one dispatch, for less than a block. Grid = n_heads threadgroups of kDim / kColumns
// simdgroups, each with its columns of S. `y` is a matmul input. `carry_out` may be `carry_in`.
kernel void k_delta_net(
    device const float* proj [[buffer(0)]], device const float* conv [[buffer(1)]],
    device const float* decay_bias [[buffer(2)]], device const float* decay_scale [[buffer(3)]],
    device const float4* norm [[buffer(4)]], device const float4* carry_in [[buffer(5)]],
    device float4* carry_out [[buffer(6)]], device float4* y [[buffer(7)]],
    constant SdxDeltaParams& p [[buffer(8)]], uint h [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  static_assert(kBlock <= kDim / kColumns, "a simdgroup per token");
  threadgroup float4 decay[kBlock][kDim / 4];
  threadgroup float4 k[kBlock][kDim / 4];
  threadgroup float4 q[kBlock][kDim / 4];
  threadgroup float4 v[kBlock][kDim / 4];
  threadgroup float4 read[kBlock][kDim / 4];
  const uint j0 = sg * kColumns;
  DeltaColumns mine;
  mine.load(carry_in, h, j0, lane, p.fresh != 0);
  if (sg < p.rows) {
    const auto in = delta_inputs(proj, conv, decay_bias, decay_scale, (device const float*)carry_in,
                                 p, sg, h, lane);
    decay[sg][lane] = in.decay;
    k[sg][lane] = in.k;
    q[sg][lane] = in.q;
    v[sg][lane] = in.v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint t = 0; t < p.rows; ++t) {
    const float4x2 out =
        mine.advance(decay[t][lane], k[t][lane], q[t][lane],
                     columns_of(v[t][j0 / 4], v[t][j0 / 4 + 1]), beta_of(proj, t, h, p));
    if (lane < 2) {
      read[t][j0 / 4 + lane] = float4(out[2 * lane], out[2 * lane + 1]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < p.rows) {
    store_output(read[sg][lane], proj, norm, y, p, sg, h, lane);
  }
  mine.store(carry_out, h, j0, lane);
  store_tail(proj, (device const float*)carry_in, (device float*)carry_out, p, h, j0, lane);
}

// The three dispatches for more tokens. Only the second one has to go through them in order, and it
// takes a block of them at a time by matrix products (SdxDeltaBlock).

// Grid = (n_heads, blocks), a simdgroup per token. Tokens after the last one change nothing.
kernel void k_delta_blocks(
    device const float* proj [[buffer(0)]], device const float* conv [[buffer(1)]],
    device const float* decay_bias [[buffer(2)]], device const float* decay_scale [[buffer(3)]],
    device const float* carry [[buffer(4)]], device SdxDeltaBlock* blocks [[buffer(5)]],
    constant SdxDeltaParams& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
    uint own [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float4 decay[kBlock][kDim / 4];
  threadgroup float4 k[kBlock][kDim / 4];
  threadgroup float4 q[kBlock][kDim / 4];
  threadgroup float beta[kBlock];
  threadgroup float before[kBlock][kBlock];  // [i][t]: k_t^T (P_t / P_i) k_i
  device SdxDeltaBlock& to = blocks[(ulong)tg.y * p.n_heads + tg.x];
  const uint t = tg.y * kBlock + own;
  DeltaInputs in = {1.0f, 0.0f, 0.0f, 0.0f};
  if (t < p.rows) {
    in = delta_inputs(proj, conv, decay_bias, decay_scale, carry, p, t, tg.x, lane);
  }
  decay[own][lane] = in.decay;
  k[own][lane] = in.k;
  q[own][lane] = in.q;
  ((device float4*)to.v[own])[lane] = in.v;
  if (lane == 0) {
    beta[own] = t < p.rows ? beta_of(proj, t, tg.x, p) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float4 faded = in.k;
  float4 carried = 1.0f;
  for (uint i = 0; i < kBlock; ++i) {
    float2 products = 0.0f;
    if (i <= own) {
      carried *= decay[i][lane];
    } else {
      faded *= decay[i][lane];
    }
    if (i >= own) {
      products = simd_sum(float2(dot(k[i][lane], faded), dot(q[i][lane], faded)));
    }
    if (lane == 0) {
      before[own][i] = products.x;
      to.now[own][i] = products.y;
    }
  }
  ((device float4*)to.faded[own])[lane] = faded;
  if (own == kBlock - 1) {
    ((device float4*)to.kept)[lane] = carried;
  }
  const float4 carried_k = carried * in.k;
  const float4 carried_q = carried * in.q;
  SDX_UNROLL for (uint i = 0; i < 4; ++i) {
    to.carried_k[4 * lane + i][own] = carried_k[i];
    to.carried_q[4 * lane + i][own] = carried_q[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (own == 0 && lane < kBlock) {  // what e becomes when only v of token `lane` is 1
    float e[kBlock];
    SDX_UNROLL for (uint i = 0; i < kBlock; ++i) {
      float rest = i == lane ? 1.0f : 0.0f;
      SDX_UNROLL for (uint j = 0; j < i; ++j) { rest -= before[j][i] * e[j]; }
      e[i] = beta[i] * rest;
      to.solve[lane][i] = e[i];
    }
  }
}

// The elements of a matrix that a lane holds, for what matrices have no operators for.
static inline thread float2& lanes_of(thread simdgroup_float8x8& m) {
  return reinterpret_cast<thread float2&>(m);
}

// Grid = (kDim / (8 kWide), n_heads), a simdgroup each: it takes kWide matrices of 8 value dims of
// S through all blocks, in registers. Most of the time goes into reading the blocks, which every
// simdgroup does. `out` [whole blocks, n_heads, kDim] receives q^T S. `carry_out` may be
// `carry_in`.
kernel void k_delta_recur(device const SdxDeltaBlock* blocks [[buffer(0)]],
                          device const float* proj [[buffer(1)]],
                          device const float* carry_in [[buffer(2)]],
                          device float* carry_out [[buffer(3)]], device float* out [[buffer(4)]],
                          constant SdxDeltaParams& p [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint kWide = SDX_DELTA_WIDE;
  const uint h = tg.y;
  const uint j0 = tg.x * 8 * kWide;
  const uint at = (h * kDim + j0) * kDim;
  simdgroup_float8x8 s[kWide][kDim / 8];  // [value dim][key dim]
  SDX_UNROLL for (uint w = 0; w < kWide; ++w) {
    SDX_UNROLL for (uint i = 0; i < kDim / 8; ++i) {
      s[w][i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
      if (p.fresh == 0) {
        simdgroup_load(s[w][i], carry_in + at + 8 * w * kDim + 8 * i, kDim);
      }
    }
  }
  for (uint t0 = 0; t0 < p.rows; t0 += kBlock) {
    device const SdxDeltaBlock& b = blocks[(ulong)(t0 / kBlock) * p.n_heads + h];
    simdgroup_float8x8 e[kWide];  // [value dim][t], as `recalled` and `read`
    simdgroup_float8x8 recalled[kWide];
    simdgroup_float8x8 read[kWide];
    SDX_UNROLL for (uint w = 0; w < kWide; ++w) {
      simdgroup_load(e[w], &b.v[0][j0 + 8 * w], kDim, 0, true);
      recalled[w] = make_filled_simdgroup_matrix<float, 8>(0.0f);
      read[w] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    simdgroup_float8x8 solve;
    simdgroup_float8x8 now;
    simdgroup_load(solve, &b.solve[0][0], kBlock);
    simdgroup_load(now, &b.now[0][0], kBlock);
    SDX_UNROLL for (uint i = 0; i < kDim / 8; ++i) {
      simdgroup_float8x8 k;
      simdgroup_float8x8 q;
      simdgroup_load(k, &b.carried_k[8 * i][0], kBlock);
      simdgroup_load(q, &b.carried_q[8 * i][0], kBlock);
      SDX_UNROLL for (uint w = 0; w < kWide; ++w) {
        simdgroup_multiply_accumulate(recalled[w], s[w][i], k, recalled[w]);
        simdgroup_multiply_accumulate(read[w], s[w][i], q, read[w]);
      }
    }
    SDX_UNROLL for (uint w = 0; w < kWide; ++w) {
      lanes_of(e[w]) -= lanes_of(recalled[w]);
      e[w] = e[w] * solve;
      simdgroup_multiply_accumulate(read[w], e[w], now, read[w]);
      simdgroup_store(read[w], out + ((ulong)t0 * p.n_heads + h) * kDim + j0 + 8 * w,
                      p.n_heads * kDim, 0, true);
    }
    SDX_UNROLL for (uint i = 0; i < kDim / 8; ++i) {
      simdgroup_float8x8 kept;  // the same in every row
      simdgroup_float8x8 faded;
      simdgroup_load(kept, &b.kept[8 * i], 0);
      simdgroup_load(faded, &b.faded[0][8 * i], kDim);
      SDX_UNROLL for (uint w = 0; w < kWide; ++w) {
        lanes_of(s[w][i]) *= lanes_of(kept);
        simdgroup_multiply_accumulate(s[w][i], e[w], faded, s[w][i]);
      }
    }
  }
  SDX_UNROLL for (uint w = 0; w < kWide; ++w) {
    SDX_UNROLL for (uint i = 0; i < kDim / 8; ++i) {
      simdgroup_store(s[w][i], carry_out + at + 8 * w * kDim + 8 * i, kDim);
    }
  }
  static_assert(kColumns == 8, "store_tail() takes 8 dims");
  for (uint w = 0; w < kWide; ++w) {
    store_tail(proj, carry_in, carry_out, p, h, j0 + 8 * w, lane);
  }
}

// In place. Grid = (n_heads, rows), a simdgroup each.
kernel void k_delta_out(device float4* y [[buffer(0)]], device const float* proj [[buffer(1)]],
                        device const float4* norm [[buffer(2)]],
                        constant SdxDeltaParams& p [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
  store_output(y[((ulong)tg.y * p.n_heads + tg.x) * kDim / 4 + lane], proj, norm, y, p, tg.y, tg.x,
               lane);
}
