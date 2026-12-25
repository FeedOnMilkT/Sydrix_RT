// Mamba-2 (arch-descriptor.md §4.6): every head has a state S, [head dim, SDX_MAMBA_STATE], that
// fades by one factor per token and takes in the product of the token's x and B; C reads it.
//
//   k_mamba2_conv   the convolutions of x, B and C, in place
//   k_mamba2_step   the state, for less than a block of tokens
//   k_mamba2_mix,   the same for more: a block of them at a time, by matrix products
//   k_mamba2_recur
//   k_mamba2_out    the gate and the norm, which spans the heads of a group
//
// The carry holds S as f32 [n_heads, head dim, SDX_MAMBA_STATE], then the last taps - 1 rows of the
// inputs of the convolutions.
#include <metal_stdlib>

#include "sdx_half_input.h"
#include "sdx_math.h"
#include "sdx_params_mamba2.h"
#include "sdx_shared.h"

using namespace metal;

#define SDX_UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint kState = SDX_MAMBA_STATE;
constant constexpr uint kBlock = SDX_MAMBA_BLOCK;

// Where the parts of a projected row start: z first, then x, B and C, whose channels have
// convolutions, then a dt per head.
struct MambaRow {
  uint width;     // of z and of x
  uint channels;  // of x, B and C together
  uint b, c, dt, stride;
};
static inline MambaRow row_of(constant SdxMambaParams& p) {
  const uint width = p.n_heads * p.head_dim;
  const uint inputs = p.n_groups * kState;
  const uint dt = 2 * (width + inputs);
  return {width, width + 2 * inputs, 2 * width, 2 * width + inputs, dt, dt + p.n_heads};
}
static inline uint tail_at(constant SdxMambaParams& p) { return p.n_heads * p.head_dim * kState; }
static inline uint group_of(uint h, constant SdxMambaParams& p) {
  return h / (p.n_heads / p.n_groups);
}

// Number `i` of the inputs of four channels, `back` of which came before the first token.
static inline float4 input_at_step(uint i, thread const float4* before, uint back,
                                   device const float* rows, uint stride) {
  return i < back ? before[i]
                  : float4(*(device const packed_float4*)(rows + (ulong)(i - back) * stride));
}

// silu(convolution + bias) of the channels, in place. Grid = channels / 4 threads, each of which
// goes from the last token to the first: what a token needs of those before it is still there. Rows
// up to the next whole block become 0. `carry_out` may be `carry_in`: no thread reads what another
// one writes.
kernel void k_mamba2_conv(device float* proj [[buffer(0)]], device const float* conv [[buffer(1)]],
                          device const packed_float4* bias [[buffer(2)]],
                          device const float* carry_in [[buffer(3)]],
                          device float* carry_out [[buffer(4)]],
                          constant SdxMambaParams& p [[buffer(5)]],
                          uint gid [[thread_position_in_grid]]) {
  const MambaRow row = row_of(p);
  const uint back = p.taps - 1;
  device float* mine = proj + row.width + 4 * gid;
  device const float* old = carry_in + tail_at(p) + 4 * gid;
  device float* tail = carry_out + tail_at(p) + 4 * gid;
  float4 w[SDX_MAMBA_MAX_TAPS];
  float4 before[SDX_MAMBA_MAX_TAPS];  // the inputs ahead of the first token, the oldest first
  for (uint i = 0; i < p.taps; ++i) {
    device const float* taps = conv + 4 * gid * p.taps + i;
    w[i] = float4(taps[0], taps[p.taps], taps[2 * p.taps], taps[3 * p.taps]);
  }
  for (uint i = 0; i < back; ++i) {
    before[i] =
        p.fresh != 0 ? 0.0f : float4(*(device const packed_float4*)(old + (ulong)i * row.channels));
  }
  float4 window[SDX_MAMBA_MAX_TAPS];  // the inputs of a token, the oldest first
  for (uint i = 0; i < p.taps; ++i) {
    window[i] = input_at_step(p.rows - 1 + i, before, back, mine, row.stride);
  }
  for (uint i = 0; i < back; ++i) {
    *(device packed_float4*)(tail + (ulong)i * row.channels) = window[i + 1];
  }
  const float4 b = p.biased != 0 ? float4(bias[gid]) : 0.0f;
  for (uint t = p.rows; t-- > 0;) {
    float4 x = b;
    for (uint i = 0; i < p.taps; ++i) {
      x += w[i] * window[i];
    }
    *(device packed_float4*)(mine + (ulong)t * row.stride) = silu(x);
    for (uint i = back; i > 0; --i) {
      window[i] = window[i - 1];
    }
    window[0] = t > 0 ? input_at_step(t - 1, before, back, mine, row.stride) : 0.0f;
  }
  for (uint t = p.rows; t % kBlock != 0; ++t) {
    *(device packed_float4*)(mine + (ulong)t * row.stride) = 0.0f;
  }
}

// Grid = n_heads threadgroups, of a simdgroup per kDims values of x. `y` [rows, heads, head dim]
// receives S C + skip x. `carry_out` may be `carry_in`, here and in k_mamba2_recur.
kernel void k_mamba2_step(
    device const float* proj [[buffer(0)]], device const float* decay_scale [[buffer(1)]],
    device const float* dt_bias [[buffer(2)]], device const float* skip [[buffer(3)]],
    device const float4* carry_in [[buffer(4)]], device float4* carry_out [[buffer(5)]],
    device float4* y [[buffer(6)]], constant SdxMambaParams& p [[buffer(7)]],
    uint h [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint kDims = SDX_MAMBA_STEP_DIMS;
  const MambaRow row = row_of(p);
  const uint first = h * p.head_dim + sg * kDims;
  const uint from = group_of(h, p) * kState + 4 * lane;
  float4 s[kDims];  // a lane has 4 values of the state of each
  SDX_UNROLL for (uint d = 0; d < kDims; ++d) {
    s[d] = p.fresh != 0 ? 0.0f : carry_in[(first + d) * (kState / 4) + lane];
  }
  for (uint t = 0; t < p.rows; ++t) {
    device const float* in = proj + (ulong)t * row.stride;
    const float dt = softplus(in[row.dt + h] + dt_bias[h]);
    const float fade = exp(dt * decay_scale[h]);
    const float4 b = dt * float4(*(device const packed_float4*)(in + row.b + from));
    const float4 c = *(device const packed_float4*)(in + row.c + from);
    float4 x[kDims / 4];
    float4 read[kDims / 4];
    SDX_UNROLL for (uint i = 0; i < kDims / 4; ++i) {
      x[i] = *(device const packed_float4*)(in + row.width + first + 4 * i);
      SDX_UNROLL for (uint d = 0; d < 4; ++d) {
        s[4 * i + d] = s[4 * i + d] * fade + x[i][d] * b;
        read[i][d] = dot(s[4 * i + d], c);
      }
    }
    SDX_UNROLL for (uint i = 0; i < kDims / 4; ++i) { read[i] = simd_sum(read[i]); }
    if (lane < kDims / 4) {
      y[((ulong)t * row.width + first) / 4 + lane] = read[lane] + skip[h] * x[lane];
    }
  }
  SDX_UNROLL for (uint d = 0; d < kDims; ++d) {
    carry_out[(first + d) * (kState / 4) + lane] = s[d];
  }
}

// mixed[block][group][i][t] = B_i . C_t of the tokens of a block. Grid = (n_groups, blocks), a
// simdgroup each.
kernel void k_mamba2_mix(device const float* proj [[buffer(0)]], device float* mixed [[buffer(1)]],
                         constant SdxMambaParams& p [[buffer(2)]],
                         uint2 tg [[threadgroup_position_in_grid]]) {
  const MambaRow row = row_of(p);
  device const float* in = proj + (ulong)tg.y * kBlock * row.stride + tg.x * kState;
  simdgroup_float8x8 sum = make_filled_simdgroup_matrix<float, 8>(0.0f);
  SDX_UNROLL for (uint i = 0; i < kState / 8; ++i) {
    simdgroup_float8x8 b;
    simdgroup_float8x8 c;
    simdgroup_load(b, in + row.b + 8 * i, row.stride);
    simdgroup_load(c, in + row.c + 8 * i, row.stride, 0, true);
    simdgroup_multiply_accumulate(sum, b, c, sum);
  }
  simdgroup_store(sum, mixed + ((ulong)tg.y * p.n_groups + tg.x) * kBlock * kBlock, kBlock);
}

// The elements of a matrix that a lane holds, for what matrices have no operators for.
static inline thread float2& lanes_of(thread simdgroup_float8x8& m) {
  return reinterpret_cast<thread float2&>(m);
}

// Takes SDX_MAMBA_RECUR_DIMS values of x of a head through all blocks, with their S in registers.
// Grid = (head dim / SDX_MAMBA_RECUR_DIMS, n_heads), a simdgroup each. With P_t the product of the
// factors of tokens 0 ... t of a block, X their x times dt, and S from before the block:
//   S_t C_t = P_t S C_t + sum over i <= t of (P_t / P_i) X_i (B_i . C_t)
//   S after it = P_7 S + sum over i of (P_7 / P_i) X_i B_i^T
kernel void k_mamba2_recur(
    device const float* proj [[buffer(0)]], device const float* decay_scale [[buffer(1)]],
    device const float* dt_bias [[buffer(2)]], device const float* skip [[buffer(3)]],
    device const float* carry_in [[buffer(4)]], device float* carry_out [[buffer(5)]],
    device float* y [[buffer(6)]], constant SdxMambaParams& p [[buffer(7)]],
    device const float* mixed [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint kWide = SDX_MAMBA_RECUR_DIMS / 8;
  // Factors as matrices, for products by element: [x dim][token], the same in every row.
  threadgroup float carried[8 * kBlock];    // P_t
  threadgroup float faded[8 * kBlock];      // dt_i P_7 / P_i
  threadgroup float onto[kBlock * kBlock];  // [i][t]: dt_i (P_t / P_i) B_i . C_t, 0 for i > t
  const MambaRow row = row_of(p);
  const uint h = tg.y;
  const uint first = h * p.head_dim + tg.x * SDX_MAMBA_RECUR_DIMS;
  const uint from = group_of(h, p) * kState;
  simdgroup_float8x8 s[kWide][kState / 8];
  SDX_UNROLL for (uint w = 0; w < kWide; ++w) {
    SDX_UNROLL for (uint i = 0; i < kState / 8; ++i) {
      s[w][i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
      if (p.fresh == 0) {
        simdgroup_load(s[w][i], carry_in + (first + 8 * w) * kState + 8 * i, kState);
      }
    }
  }
  const float skipped = skip[h];
  for (uint t0 = 0; t0 < p.rows; t0 += kBlock) {
    device const float* in = proj + (ulong)t0 * row.stride;
    device const float* dots =
        mixed + ((ulong)(t0 / kBlock) * p.n_groups + group_of(h, p)) * kBlock * kBlock;
    float dt = 0.0f;  // of token `lane`; those after the last one change nothing
    if (lane < kBlock && t0 + lane < p.rows) {
      dt = softplus(in[(ulong)lane * row.stride + row.dt + h] + dt_bias[h]);
    }
    const float log_p = simd_prefix_inclusive_sum(dt * decay_scale[h]);
    const float kept = exp(simd_shuffle(log_p, ushort(kBlock - 1)));
    SDX_UNROLL for (uint at = lane; at < kBlock * kBlock; at += 32) {
      const uint i = at / kBlock;
      const uint t = at % kBlock;
      const float log_t = simd_shuffle(log_p, ushort(t));
      const float log_i = simd_shuffle(log_p, ushort(i));
      const float log_all = simd_shuffle(log_p, ushort(kBlock - 1));
      carried[at] = exp(log_t);
      faded[at] = simd_shuffle(dt, ushort(t)) * exp(log_all - log_t);
      onto[at] = i <= t ? simd_shuffle(dt, ushort(i)) * exp(log_t - log_i) * dots[at] : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 by_carried;
    simdgroup_float8x8 by_faded;
    simdgroup_float8x8 by_onto;
    simdgroup_load(by_carried, carried, 8);
    simdgroup_load(by_faded, faded, 8);
    simdgroup_load(by_onto, onto, kBlock);

    simdgroup_float8x8 read[kWide];  // [x dim][token]
    SDX_UNROLL for (uint w = 0; w < kWide; ++w) {
      read[w] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    SDX_UNROLL for (uint i = 0; i < kState / 8; ++i) {
      simdgroup_float8x8 c;
      simdgroup_load(c, in + row.c + from + 8 * i, row.stride, 0, true);
      SDX_UNROLL for (uint w = 0; w < kWide; ++w) {
        simdgroup_multiply_accumulate(read[w], s[w][i], c, read[w]);
      }
    }
    simdgroup_float8x8 x[kWide];
    SDX_UNROLL for (uint w = 0; w < kWide; ++w) {
      simdgroup_load(x[w], in + row.width + first + 8 * w, row.stride, 0, true);
      lanes_of(read[w]) *= lanes_of(by_carried);
      simdgroup_multiply_accumulate(read[w], x[w], by_onto, read[w]);
      lanes_of(read[w]) += skipped * lanes_of(x[w]);
      simdgroup_store(read[w], y + (ulong)t0 * row.width + first + 8 * w, row.width, 0, true);
      lanes_of(x[w]) *= lanes_of(by_faded);
    }
    SDX_UNROLL for (uint i = 0; i < kState / 8; ++i) {
      simdgroup_float8x8 b;
      simdgroup_load(b, in + row.b + from + 8 * i, row.stride);
      SDX_UNROLL for (uint w = 0; w < kWide; ++w) {
        lanes_of(s[w][i]) *= kept;
        simdgroup_multiply_accumulate(s[w][i], x[w], b, s[w][i]);
      }
    }
  }
  SDX_UNROLL for (uint w = 0; w < kWide; ++w) {
    SDX_UNROLL for (uint i = 0; i < kState / 8; ++i) {
      simdgroup_store(s[w][i], carry_out + (first + 8 * w) * kState + 8 * i, kState);
    }
  }
}

// out = rmsnorm(y * silu(z)) over the heads of a group, a matmul input (sdx_half_input.h). Grid =
// (n_groups, rows), a simdgroup each. `out` may be `y` if it is f32.
kernel void k_mamba2_out(device const float4* y [[buffer(0)]],
                         device const float* proj [[buffer(1)]],
                         device const float4* norm [[buffer(2)]], device float4* out [[buffer(3)]],
                         constant SdxMambaParams& p [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const MambaRow row = row_of(p);
  const uint n = row.width / p.n_groups / 4;
  const uint first = tg.x * n;
  device const packed_float4* z =
      (device const packed_float4*)(proj + (ulong)tg.y * row.stride) + first;
  const ulong at = (ulong)tg.y * (row.width / 4) + first;
  float squares = 0.0f;
  for (uint i = lane; i < n; i += 32) {
    const float4 v = y[at + i] * silu(float4(z[i]));
    squares += dot(v, v);
  }
  const float inv = precise::rsqrt(simd_sum(squares) / float(4 * n) + p.eps);
  for (uint i = lane; i < n; i += 32) {
    store_input(out, at + i, y[at + i] * silu(float4(z[i])) * inv * (norm[first + i] + p.offset));
  }
}
