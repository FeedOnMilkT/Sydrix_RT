// Y[t, n] = X[t, :] . W[n, :] for many tokens (M >= gemm_min_rows of the schedule), on the
// simdgroup_matrix units (sdx_gemm.h). x and y are f32 with row strides (x_stride % 4 == 0), W is a
// .sdx matrix (planes of sdx-format.md §2.4). Buffer bindings as k_gemv_*: x 0, weight planes 1, 4,
// 5, 6, y 2, SdxMatmulParams 3, threadgroup memory 0 (SDX_GEMM_SHMEM_BYTES).
//
// Launch: SDX_GEMM_THREADS per threadgroup, grid (tiles along the tokens, along n, groups) so
// neighbouring threadgroups share a weight tile.
#include <metal_stdlib>

#include "sdx_gemm.h"
#include "sdx_shared.h"
#include "sdx_specialize.h"

using namespace metal;

struct DenseRows {
  device const float* x;
  uint stride;
  device const float* operator()(ushort j) const { return x + (ulong)j * stride; }
};

template <typename Loader, bool k_tail>
static inline void dense_gemm(Loader w, device const float* x, device float* y,
                              thread const SdxMatmulParams& p, threadgroup char* shmem, uint3 tg,
                              ushort tid, ushort sg) {
  const uint tokens = SDX_GEMM_TOKENS(kGemmShape);
  const uint columns = SDX_GEMM_ROWS(kGemmShape);
  const uint r0 = tg.y * columns;  // first n of the tile
  const uint r1 = tg.x * tokens;   // first token of the tile
  const uint g = sdx_group(p, tg.z);
  x += g * p.x_group;
  y += g * p.n;
  const GemmTile tile{g * p.n, r0, ushort(min(columns, p.n - r0)),
                      ushort(min(tokens, p.rows - r1))};
  sdx_gemm<k_tail>(w, DenseRows{x + (ulong)r1 * p.x_stride, p.x_stride}, y + (ulong)r1 * p.y_stride,
                   tile, p, shmem, tid, sg);
}

// The same for 3 to SDX_GEMM_FEW_TOKENS tokens, with the tile of few tokens (gemm_few_tile).
template <typename Loader, bool k_tail>
static inline void dense_gemm_few(Loader w, device const float* x, device float* y,
                                  thread const SdxMatmulParams& p, threadgroup char* shmem,
                                  uint2 tg, ushort sg, ushort lane) {
  const uint r0 = tg.x * SDX_GEMM_FEW_ROWS;
  const uint g = sdx_group(p, tg.y);
  x += g * p.x_group;
  y += g * p.n;
  const GemmTile tile{g * p.n, r0, ushort(min(uint(SDX_GEMM_FEW_ROWS), p.n - r0)),
                      ushort(min(uint(SDX_GEMM_FEW_TOKENS), p.rows))};
  gemm_few_tile<k_tail>(w, DenseRows{x, p.x_stride}, y, tile, p, shmem, sg, lane);
}

#define SDX_GEMM_ARGS                                                                        \
  constant SdxMatmulParams &args [[buffer(3)]], threadgroup char *shmem [[threadgroup(0)]],  \
      uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], \
      ushort sg [[simdgroup_index_in_threadgroup]]

kernel void k_gemm_f16(device const float* x [[buffer(0)]], device const half* w [[buffer(1)]],
                       device float* y [[buffer(2)]], SDX_GEMM_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  dense_gemm<GemmF16, true>(GemmF16{w, p.k, p.w_stride}, x, y, p, shmem, tg, tid, sg);
}

kernel void k_gemm_q8_0(device const float* x [[buffer(0)]], device const char* qs [[buffer(1)]],
                        device float* y [[buffer(2)]], device const half* scales [[buffer(4)]],
                        SDX_GEMM_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  dense_gemm<GemmQ8, false>(GemmQ8{qs, scales, p.w_stride}, x, y, p, shmem, tg, tid, sg);
}

kernel void k_gemm_q5_0(device const float* x [[buffer(0)]], device const uchar* qs [[buffer(1)]],
                        device float* y [[buffer(2)]], device const ushort* qh [[buffer(4)]],
                        device const half* scales [[buffer(5)]], SDX_GEMM_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  dense_gemm<GemmQ5, false>(GemmQ5{qs, qh, scales, p.w_stride}, x, y, p, shmem, tg, tid, sg);
}

kernel void k_gemm_q4_k(device const float* x [[buffer(0)]], device const uchar* qs [[buffer(1)]],
                        device float* y [[buffer(2)]], device const uchar* scales [[buffer(4)]],
                        device const half* dm [[buffer(5)]], SDX_GEMM_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  dense_gemm<GemmQ4K, false>(GemmQ4K{qs, scales, dm, p.w_stride}, x, y, p, shmem, tg, tid, sg);
}

kernel void k_gemm_q5_k(device const float* x [[buffer(0)]], device const uchar* qs [[buffer(1)]],
                        device float* y [[buffer(2)]], device const uchar* qh [[buffer(4)]],
                        device const uchar* scales [[buffer(5)]],
                        device const half* dm [[buffer(6)]], SDX_GEMM_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  dense_gemm<GemmQ5K, false>(GemmQ5K{qs, qh, scales, dm, p.w_stride}, x, y, p, shmem, tg, tid, sg);
}

kernel void k_gemm_q6_k(device const float* x [[buffer(0)]], device const uchar* ql [[buffer(1)]],
                        device float* y [[buffer(2)]], device const uchar* qh [[buffer(4)]],
                        device const char* scales [[buffer(5)]], device const half* d [[buffer(6)]],
                        SDX_GEMM_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  dense_gemm<GemmQ6K, false>(GemmQ6K{ql, qh, scales, d, p.w_stride}, x, y, p, shmem, tg, tid, sg);
}

#define SDX_GEMM_FEW_ARGS                                                                   \
  constant SdxMatmulParams &args [[buffer(3)]], threadgroup char *shmem [[threadgroup(0)]], \
      uint2 tg [[threadgroup_position_in_grid]],                                            \
      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]

kernel void k_gemm_few_f16(device const float* x [[buffer(0)]], device const half* w [[buffer(1)]],
                           device float* y [[buffer(2)]], SDX_GEMM_FEW_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  dense_gemm_few<GemmF16, true>(GemmF16{w, p.k, p.w_stride}, x, y, p, shmem, tg, sg, lane);
}

kernel void k_gemm_few_q8_0(device const float* x [[buffer(0)]],
                            device const char* qs [[buffer(1)]], device float* y [[buffer(2)]],
                            device const half* scales [[buffer(4)]], SDX_GEMM_FEW_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  dense_gemm_few<GemmQ8, false>(GemmQ8{qs, scales, p.w_stride}, x, y, p, shmem, tg, sg, lane);
}

kernel void k_gemm_few_q5_0(device const float* x [[buffer(0)]],
                            device const uchar* qs [[buffer(1)]], device float* y [[buffer(2)]],
                            device const ushort* qh [[buffer(4)]],
                            device const half* scales [[buffer(5)]], SDX_GEMM_FEW_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  dense_gemm_few<GemmQ5, false>(GemmQ5{qs, qh, scales, p.w_stride}, x, y, p, shmem, tg, sg, lane);
}

kernel void k_gemm_few_q4_k(device const float* x [[buffer(0)]],
                            device const uchar* qs [[buffer(1)]], device float* y [[buffer(2)]],
                            device const uchar* scales [[buffer(4)]],
                            device const half* dm [[buffer(5)]], SDX_GEMM_FEW_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  dense_gemm_few<GemmQ4K, false>(GemmQ4K{qs, scales, dm, p.w_stride}, x, y, p, shmem, tg, sg,
                                 lane);
}

kernel void k_gemm_few_q5_k(device const float* x [[buffer(0)]],
                            device const uchar* qs [[buffer(1)]], device float* y [[buffer(2)]],
                            device const uchar* qh [[buffer(4)]],
                            device const uchar* scales [[buffer(5)]],
                            device const half* dm [[buffer(6)]], SDX_GEMM_FEW_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  dense_gemm_few<GemmQ5K, false>(GemmQ5K{qs, qh, scales, dm, p.w_stride}, x, y, p, shmem, tg, sg,
                                 lane);
}

kernel void k_gemm_few_q6_k(device const float* x [[buffer(0)]],
                            device const uchar* ql [[buffer(1)]], device float* y [[buffer(2)]],
                            device const uchar* qh [[buffer(4)]],
                            device const char* scales [[buffer(5)]],
                            device const half* d [[buffer(6)]], SDX_GEMM_FEW_ARGS) {
  const SdxMatmulParams p = sdx_specialized(args);
  dense_gemm_few<GemmQ6K, false>(GemmQ6K{ql, qh, scales, d, p.w_stride}, x, y, p, shmem, tg, sg,
                                 lane);
}
