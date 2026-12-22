// Y[t, n] = X[t, :] . W[n, :] for many tokens (M >= ChipProfile::gemm_min_rows), on the
// simdgroup_matrix units. x and y are f32 with row strides (x_stride % 4 == 0), W is a .sdx
// matrix (planes of sdx-format.md §2.4). Buffer bindings as k_gemv_*: x 0, weight planes 1, 4,
// 5, 6, y 2, SdxMatmulParams 3, threadgroup memory 0 (SDX_GEMM_SHMEM_BYTES).
//
// Launch: 128 threads (4 simdgroups as 2 x 2) per threadgroup, grid (ceil(rows / 32), ceil(n /
// 64)) so neighbouring threadgroups share a weight tile. Each threadgroup owns a 64 (n) x 32
// (token) output tile and walks K in steps of 32: its threads dequantize a 64 x 32 weight tile in
// threadgroup memory (sdx_dequant.h; f32, or half with SDX_GEMM_HALF_WEIGHTS), stage a 32 x 32 x
// tile as f32 (activations are never narrowed to half), and every simdgroup multiplies its 16
// token x 32 n quarter with 8 x 8 matrices into f32 accumulators. K must be a multiple of 32
// (q8_0), 256 (q4_k, q6_k) or 4 (f16: the tail is zero-filled). Edge tiles read clamped valid rows
// and stage their output through threadgroup memory, so nothing outside [0, rows) x [0, n) is read
// or written.
//
// Structure (tile shape, 8x8 block layout in threadgroup memory, thread-to-data mapping)
// follows llama.cpp ggml-metal kernel_mul_mm (ggml/src/ggml-metal/kernels/mul_mm.metal @
// e571a692), with .sdx planes instead of GGUF blocks and an f32 x tile.
#include <metal_stdlib>

#include "sdx_dequant.h"
#include "sdx_shared.h"
#include "sdx_specialize.h"

using namespace metal;

#if SDX_GEMM_HALF_WEIGHTS
typedef half WeightT;
#else
typedef float WeightT;
#endif
typedef matrix<WeightT, 4, 4> Weight4x4;

#define SDX_UNROLL _Pragma("clang loop unroll(full)")

struct GemmF16 {
  device const half* w;
  uint k;
  uint stride;
  Weight4x4 load(uint row, uint k0) const {
    return sdx_dequant_f16<WeightT>(w + (ulong)row * stride, k0, k);
  }
};

struct GemmQ8 {
  device const char* qs;
  device const half* scales;
  uint stride;
  Weight4x4 load(uint row, uint k0) const {
    return sdx_dequant_q8_0<WeightT>(qs + (ulong)row * stride,
                                     scales + (ulong)row * (stride / 32), k0);
  }
};

struct GemmQ4K {
  device const uchar* qs;
  device const uchar* scales;
  device const half* dm;
  uint stride;
  Weight4x4 load(uint row, uint k0) const {
    const ulong nb = stride / 256;
    return sdx_dequant_q4_k<WeightT>(qs + row * nb * 128, scales + row * nb * 12, dm + row * nb * 2,
                                     k0);
  }
};

struct GemmQ6K {
  device const uchar* ql;
  device const uchar* qh;
  device const char* scales;
  device const half* d;
  uint stride;
  Weight4x4 load(uint row, uint k0) const {
    const ulong nb = stride / 256;
    return sdx_dequant_q6_k<WeightT>(ql + row * nb * 128, qh + row * nb * 64,
                                     scales + row * nb * 16, d + row * nb, k0);
  }
};

// `k_tail`: K is not a multiple of 32, so the last K step is partial (x reads past the row end are
// skipped, the loader zero-fills the weights).
template <typename Loader, bool k_tail>
static inline void sdx_gemm(Loader w, device const float* x, device float* y,
                            thread const SdxMatmulParams& p, threadgroup char* shmem, uint2 tg,
                            ushort tid, ushort sg) {
  constexpr ushort NR0 = SDX_GEMM_ROWS;
  constexpr ushort NR1 = SDX_GEMM_TOKENS;
  constexpr ushort NK = SDX_GEMM_K;

  threadgroup WeightT* sa = (threadgroup WeightT*)shmem;  // [4 k][8 n] 8x8 blocks
  threadgroup float* sb =
      (threadgroup float*)(shmem + SDX_GEMM_WEIGHT_TILE_BYTES);  // [4 k][4 token] blocks

  const uint r0 = tg.y * NR0;  // first n of the tile
  const uint r1 = tg.x * NR1;  // first token of the tile
  const ushort nr0 = ushort(min(uint(NR0), p.n - r0));
  const ushort nr1 = ushort(min(uint(NR1), p.rows - r1));

  // Thread -> data: a weight row and one of two 16-wide K chunks; a token row and an 8-wide K
  // chunk. Threads past the edge load the last valid row; their results are never stored.
  const ushort a_row = tid / 2;
  const ushort a_chunk = tid % 2;
  const ushort b_row = tid / 4;
  const ushort b_chunk = tid % 4;
  const uint wrow = r0 + min(a_row, ushort(nr0 - 1));
  device const float* xr = x + (ulong)(r1 + min(b_row, ushort(nr1 - 1))) * p.x_stride + 8 * b_chunk;

  simdgroup_matrix<WeightT, 8, 8> ma[4];
  simdgroup_float8x8 mb[2];
  simdgroup_float8x8 mc[8];
  for (short i = 0; i < 8; ++i) {
    mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
  }

  for (uint k0 = 0; k0 < p.k; k0 += NK) {
    const Weight4x4 a = w.load(wrow, k0 + 16 * a_chunk);
    float4 b0 = float4(0.0f);
    float4 b1 = float4(0.0f);
    if (!k_tail || k0 + 8 * b_chunk < p.k) {
      b0 = *(device const float4*)(xr + k0);
    }
    if (!k_tail || k0 + 8 * b_chunk + 4 < p.k) {
      b1 = *(device const float4*)(xr + k0 + 4);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8x8 blocks hold [k][n] (weights) and [token][k] (x), row-major.
    SDX_UNROLL for (short i = 0; i < 16; ++i) {
      const short ib = 8 * (2 * a_chunk + i / 8) + a_row / 8;
      sa[64 * ib + 8 * (i % 8) + a_row % 8] = a[i / 4][i % 4];
    }
    const short ib = 4 * b_chunk + b_row / 8;
    *(threadgroup float4*)(sb + 64 * ib + 8 * (b_row % 8)) = b0;
    *(threadgroup float4*)(sb + 64 * ib + 8 * (b_row % 8) + 4) = b1;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const WeightT* lsma = sa + 4 * 64 * (sg % 2);  // this simdgroup's 32 n
    threadgroup const float* lsmb = sb + 2 * 64 * (sg / 2);    // and 16 tokens
    SDX_UNROLL for (short ik = 0; ik < NK / 8; ++ik) {
      simdgroup_barrier(mem_flags::mem_none);
      SDX_UNROLL for (short i = 0; i < 4; ++i) {
        simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
      }
      simdgroup_barrier(mem_flags::mem_none);
      SDX_UNROLL for (short i = 0; i < 2; ++i) {
        simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
      }
      simdgroup_barrier(mem_flags::mem_none);
      SDX_UNROLL for (short i = 0; i < 8; ++i) {
        simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
      }
      lsma += 8 * 64;
      lsmb += 4 * 64;
    }
  }

  if (r0 + NR0 <= p.n && r1 + NR1 <= p.rows) {
    device float* c = y + (r0 + 32 * (sg & 1)) + (ulong)(r1 + 16 * (sg >> 1)) * p.y_stride;
    for (short i = 0; i < 8; ++i) {
      simdgroup_store(mc[i], c + 8 * (i % 4) + (ulong)8 * p.y_stride * (i / 4), p.y_stride, 0,
                      false);
    }
  } else {
    // Edge tile: stage the f32 tile [token][n] in threadgroup memory, then store the valid part.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* tile = (threadgroup float*)shmem;
    threadgroup float* mine = tile + 32 * (sg & 1) + (16 * (sg >> 1)) * NR0;
    for (short i = 0; i < 8; ++i) {
      simdgroup_store(mc[i], mine + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < uint(nr0) * nr1; e += SDX_GEMM_THREADS) {
      const uint j = e / nr0;
      const uint c = e % nr0;
      y[(ulong)(r1 + j) * p.y_stride + r0 + c] = tile[j * NR0 + c];
    }
  }
}

#define SDX_GEMM_ARGS                                                                        \
  constant SdxMatmulParams &args [[buffer(3)]], threadgroup char *shmem [[threadgroup(0)]],  \
      uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], \
      ushort sg [[simdgroup_index_in_threadgroup]]

kernel void k_gemm_f16(device const float* x [[buffer(0)]], device const half* w [[buffer(1)]],
                       device float* y [[buffer(2)]], SDX_GEMM_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  sdx_gemm<GemmF16, true>(GemmF16{w, p.k, p.w_stride}, x, y, p, shmem, tg, tid, sg);
}

kernel void k_gemm_q8_0(device const float* x [[buffer(0)]], device const char* qs [[buffer(1)]],
                        device float* y [[buffer(2)]], device const half* scales [[buffer(4)]],
                        SDX_GEMM_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  sdx_gemm<GemmQ8, false>(GemmQ8{qs, scales, p.w_stride}, x, y, p, shmem, tg, tid, sg);
}

kernel void k_gemm_q4_k(device const float* x [[buffer(0)]], device const uchar* qs [[buffer(1)]],
                        device float* y [[buffer(2)]], device const uchar* scales [[buffer(4)]],
                        device const half* dm [[buffer(5)]], SDX_GEMM_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  sdx_gemm<GemmQ4K, false>(GemmQ4K{qs, scales, dm, p.w_stride}, x, y, p, shmem, tg, tid, sg);
}

kernel void k_gemm_q6_k(device const float* x [[buffer(0)]], device const uchar* ql [[buffer(1)]],
                        device float* y [[buffer(2)]], device const uchar* qh [[buffer(4)]],
                        device const char* scales [[buffer(5)]], device const half* d [[buffer(6)]],
                        SDX_GEMM_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  sdx_gemm<GemmQ6K, false>(GemmQ6K{ql, qh, scales, d, p.w_stride}, x, y, p, shmem, tg, tid, sg);
}
