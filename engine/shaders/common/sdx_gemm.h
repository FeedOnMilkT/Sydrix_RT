// The simdgroup_matrix GEMM tile that k_gemm.metal (dense) and k_moe.metal (experts) share.
//
// 128 threads (4 simdgroups) own an output tile of one of three shapes (SDX_GEMM_SHAPES in
// sdx_shared.h) and walk K in steps of 32: the threads dequantize the weight tile in threadgroup
// memory (sdx_dequant.h; f32, or half with SDX_GEMM_HALF_WEIGHTS), stage the x tile as f32
// (activations are never narrowed to half), and every simdgroup multiplies its 32 n and 32 or 16
// tokens with 8 x 8 matrices into f32 accumulators. K must be a multiple of 32 (q8_0, q5_0), 256
// (q4_k, q6_k) or 4 (f16: the tail is zero-filled). Edge tiles read clamped valid rows and stage
// their output through threadgroup memory, so nothing outside the tile is read or written.
//
// Structure (tile shape, 8x8 block layout in threadgroup memory, thread-to-data mapping)
// follow llama.cpp ggml-metal kernel_mul_mm (ggml/src/ggml-metal/kernels/mul_mm.metal @
// e571a692), with .sdx planes instead of GGUF blocks and an f32 x tile.
#ifndef SYDRIX_SDX_GEMM_H
#define SYDRIX_SDX_GEMM_H

#include <metal_stdlib>

#include "sdx_dequant.h"
#include "sdx_shared.h"

using namespace metal;

#if SDX_GEMM_HALF_WEIGHTS
typedef half WeightT;
#else
typedef float WeightT;
#endif
typedef matrix<WeightT, 4, 4> Weight4x4;

#define SDX_UNROLL _Pragma("clang loop unroll(full)")

// Compiled for one shape: a pipeline that holds several is slower in each.
constant uint kGemmShapeSet [[function_constant(SDX_FC_GEMM_SHAPE)]];
constant uint kGemmShape = is_function_constant_defined(kGemmShapeSet) ? kGemmShapeSet : 0;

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
    return sdx_dequant_q8_0<WeightT>(qs + (ulong)row * stride, scales + (ulong)row * (stride / 32),
                                     k0);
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

struct GemmQ5 {
  device const uchar* qs;
  device const ushort* qh;
  device const half* scales;
  uint stride;
  Weight4x4 load(uint row, uint k0) const {
    const ulong g = (ulong)row * (stride / 32);
    return sdx_dequant_q5_0<WeightT>(qs + g * 16, qh + g * 2, scales + g, k0);
  }
};

// The tile of one threadgroup: columns [r0, r0 + nr0) of the output for nr1 tokens. The weights of
// column n are row w_row0 + n of W, the results of token j go to y + j * y_stride.
struct GemmTile {
  uint w_row0;
  uint r0;
  ushort nr0;
  ushort nr1;
};

// `x_row(j)`: the activations of the tile's token j. `k_tail`: K is not a multiple of 32, so the
// last K step is partial (x reads past the row end are skipped, the loader zero-fills the weights).
template <uint shape, bool k_tail, typename Loader, typename XRow>
static inline void gemm_tile(Loader w, XRow x_row, device float* y, GemmTile tile,
                             thread const SdxMatmulParams& p, threadgroup char* shmem, ushort tid,
                             ushort sg) {
  constexpr ushort NR0 = SDX_GEMM_ROWS(shape);
  constexpr ushort NR1 = SDX_GEMM_TOKENS(shape);
  constexpr ushort NK = SDX_GEMM_K;
  // 8x8 blocks per K step of 8: of the weight tile, of the x tile, and the x blocks of a simdgroup.
  constexpr ushort A = NR0 / 8;
  constexpr ushort B = NR1 / 8;
  constexpr ushort OWN = shape == 2 ? B : B / 2;
  // Threads that share a weight row or a token row, and the 4x4 weights or float4 each loads of it.
  constexpr ushort a_threads = SDX_GEMM_THREADS / NR0;
  constexpr ushort a_loads = NK / 16 / a_threads;
  constexpr ushort b_threads = SDX_GEMM_THREADS / NR1;
  constexpr ushort b_loads = NK / 4 / b_threads;

  threadgroup WeightT* sa = (threadgroup WeightT*)shmem;  // [4 k][A] 8x8 blocks
  threadgroup float* sb =
      (threadgroup float*)(shmem + SDX_GEMM_WEIGHT_TILE_BYTES(shape));  // [4 k][B] blocks

  const uint r0 = tile.r0;
  const ushort nr0 = tile.nr0;
  const ushort nr1 = tile.nr1;

  // Threads past the edge load the last valid row; their results are never stored.
  const ushort a_row = tid / a_threads;
  const ushort a_load = a_loads * (tid % a_threads);
  const ushort b_row = tid / b_threads;
  const ushort b_load = b_loads * (tid % b_threads);
  const ushort b_at = 4 * b_load;
  // Where they go. 8x8 blocks hold [k][n] (weights) and [token][k] (x), row-major; the offsets that
  // are left for the K loop are constants.
  threadgroup WeightT* a_to = sa + 64 * (2 * A * a_load + a_row / 8) + a_row % 8;
  threadgroup float* b_to =
      sb + 64 * (B * (b_load / 2) + b_row / 8) + 8 * (b_row % 8) + 4 * (b_load % 2);
  const uint wrow = tile.w_row0 + r0 + min(a_row, ushort(nr0 - 1));
  device const float* xr = x_row(min(b_row, ushort(nr1 - 1))) + b_at;
  // The part of the tile this simdgroup multiplies: from n = 32 sg_n and token 8 OWN sg_t on.
  const ushort sg_n = shape == 2 ? sg : sg % 2;
  const ushort sg_t = shape == 2 ? 0 : sg / 2;

  simdgroup_matrix<WeightT, 8, 8> ma[4];
  simdgroup_float8x8 mb[OWN];
  simdgroup_float8x8 mc[4 * OWN];
  for (short i = 0; i < 4 * OWN; ++i) {
    mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
  }

  for (uint k0 = 0; k0 < p.k; k0 += NK) {
    Weight4x4 a[a_loads];
    SDX_UNROLL for (short l = 0; l < a_loads; ++l) { a[l] = w.load(wrow, k0 + 16 * (a_load + l)); }
    float4 b[b_loads];
    SDX_UNROLL for (short l = 0; l < b_loads; ++l) {
      const uint at = k0 + 4 * l;
      b[l] = !k_tail || at + b_at < p.k ? *(device const float4*)(xr + at) : float4(0.0f);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    SDX_UNROLL for (short l = 0; l < a_loads; ++l) {
      SDX_UNROLL for (short i = 0; i < 16; ++i) {
        a_to[64 * A * (2 * l + i / 8) + 8 * (i % 8)] = a[l][i / 4][i % 4];
      }
    }
    SDX_UNROLL for (short l = 0; l < b_loads; ++l) {
      *(threadgroup float4*)(b_to + 64 * B * (l / 2) + 4 * (l % 2)) = b[l];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const WeightT* lsma = sa + 4 * 64 * sg_n;
    threadgroup const float* lsmb = sb + OWN * 64 * sg_t;
    SDX_UNROLL for (short ik = 0; ik < NK / 8; ++ik) {
      simdgroup_barrier(mem_flags::mem_none);
      SDX_UNROLL for (short i = 0; i < 4; ++i) {
        simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
      }
      simdgroup_barrier(mem_flags::mem_none);
      SDX_UNROLL for (short i = 0; i < OWN; ++i) {
        simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
      }
      simdgroup_barrier(mem_flags::mem_none);
      SDX_UNROLL for (short i = 0; i < 4 * OWN; ++i) {
        simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
      }
      lsma += A * 64;
      lsmb += B * 64;
    }
  }

  if (nr0 == NR0 && nr1 == NR1) {
    device float* c = y + (r0 + 32 * sg_n) + (ulong)(8 * OWN * sg_t) * p.y_stride;
    for (short i = 0; i < 4 * OWN; ++i) {
      simdgroup_store(mc[i], c + 8 * (i % 4) + (ulong)8 * p.y_stride * (i / 4), p.y_stride, 0,
                      false);
    }
  } else {
    // Edge tile: stage the f32 tile [token][n] in threadgroup memory, then store the valid part.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* staged = (threadgroup float*)shmem;
    threadgroup float* mine = staged + 32 * sg_n + 8 * OWN * sg_t * NR0;
    for (short i = 0; i < 4 * OWN; ++i) {
      simdgroup_store(mc[i], mine + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ushort c = tid % NR0;  // a column per thread or two: no division by the size of the tile
    if (c < nr0) {
      for (ushort j = tid / NR0; j < nr1; j += SDX_GEMM_THREADS / NR0) {
        y[(ulong)j * p.y_stride + r0 + c] = staged[j * NR0 + c];
      }
    }
  }
}

template <bool k_tail, typename Loader, typename XRow>
static inline void sdx_gemm(Loader w, XRow x_row, device float* y, GemmTile tile,
                            thread const SdxMatmulParams& p, threadgroup char* shmem, ushort tid,
                            ushort sg) {
  if (kGemmShape == 0) {
    gemm_tile<0, k_tail>(w, x_row, y, tile, p, shmem, tid, sg);
  } else if (kGemmShape == 1) {
    gemm_tile<1, k_tail>(w, x_row, y, tile, p, shmem, tid, sg);
  } else {
    gemm_tile<2, k_tail>(w, x_row, y, tile, p, shmem, tid, sg);
  }
}

#endif  // SYDRIX_SDX_GEMM_H
