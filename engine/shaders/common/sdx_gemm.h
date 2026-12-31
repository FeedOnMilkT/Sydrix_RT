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

// A loader is one dtype. Its Row is what a thread keeps of the weight row it unpacks: start() comes
// before the first of every 256 weights, load() returns the 16 from k0 on.
struct GemmF16 {
  device const half* w;
  uint k;
  uint stride;
  struct Row {
    device const half* w;
    uint k;
    void start(uint) thread {}
    Weight4x4 load(uint k0) const thread { return sdx_dequant_f16<WeightT>(w, k0, k); }
  };
  Row row(uint r) const { return Row{w + (ulong)r * stride, k}; }
};

struct GemmQ8 {
  device const char* qs;
  device const half* scales;
  uint stride;
  struct Row {
    device const char* qs;
    device const half* scales;
    void start(uint) thread {}
    Weight4x4 load(uint k0) const thread { return sdx_dequant_q8_0<WeightT>(qs, scales, k0); }
  };
  Row row(uint r) const { return Row{qs + (ulong)r * stride, scales + (ulong)r * (stride / 32)}; }
};

// The packed scales of q4_k and q5_k: 12 bytes for 256 weights. Taking them apart anew for every
// step of 32 cost a tenth of the product.
struct SubBlockScales {
  uint2 scale;  // 6 bits per byte: those of the 32 weights from 32 j on in byte j
  uint2 lowest;
  float d;
  float dmin;
  void start(device const packed_uint3* scales, device const half* dm, uint b) thread {
    const uint3 v = scales[b];
    const uint2 top = (v.xy & 0xC0C0C0C0u) >> 2;
    scale = uint2(v.x & 0x3F3F3F3Fu, (v.z & 0x0F0F0F0Fu) | top.x);
    lowest = uint2(v.y & 0x3F3F3F3Fu, ((v.z >> 4) & 0x0F0F0F0Fu) | top.y);
    d = dm[2 * b];
    dmin = dm[2 * b + 1];
  }
  float unit(ushort j) const thread {
    return d * float(((j < 4 ? scale.x : scale.y) >> (8 * (j % 4))) & 0xFF);
  }
  float low(ushort j) const thread {
    return dmin * float(((j < 4 ? lowest.x : lowest.y) >> (8 * (j % 4))) & 0xFF);
  }
};

struct GemmQ4K {
  device const uchar* qs;
  device const uchar* scales;
  device const half* dm;
  uint stride;
  struct Row {
    device const uchar* qs;
    device const packed_uint3* scales;
    device const half* dm;
    SubBlockScales s;
    void start(uint k0) thread { s.start(scales, dm, k0 / 256); }
    Weight4x4 load(uint k0) const thread {
      const ushort j = ushort(k0 / 32) % 8;
      const bool high = j % 2 != 0;  // the high nibbles, read in place as 16 x value
      const float unit = s.unit(j) * (high ? 1.0f / 16.0f : 1.0f);
      const float low = s.low(j);
      const ushort mask = high ? 0xF0 : 0x0F;
      device const uchar4* q =
          (device const uchar4*)(qs + k0 / 256 * 128 + 32 * (j / 2) + ushort(k0) % 32);
      Weight4x4 r;
      for (ushort i = 0; i < 4; ++i) {
        r[i] = vec<WeightT, 4>(float4(ushort4(q[i]) & mask) * unit - low);
      }
      return r;
    }
  };
  Row row(uint r) const {
    const ulong b = (ulong)r * (stride / 256);
    return Row{qs + b * 128, (device const packed_uint3*)(scales + b * 12), dm + b * 2, {}};
  }
};

struct GemmQ5K {
  device const uchar* qs;
  device const uchar* qh;
  device const uchar* scales;
  device const half* dm;
  uint stride;
  struct Row {
    device const uchar* qs;
    device const uchar* qh;
    device const packed_uint3* scales;
    device const half* dm;
    SubBlockScales s;
    void start(uint k0) thread { s.start(scales, dm, k0 / 256); }
    Weight4x4 load(uint k0) const thread {
      const ushort j = ushort(k0 / 32) % 8;
      const ushort l = ushort(k0) % 32;
      const ushort shift = 4 * (j % 2);
      const float unit = s.unit(j);
      const float low = s.low(j);
      device const uchar4* q = (device const uchar4*)(qs + k0 / 256 * 128 + 32 * (j / 2) + l);
      device const uchar4* h = (device const uchar4*)(qh + k0 / 256 * 32 + l);
      Weight4x4 r;
      for (ushort i = 0; i < 4; ++i) {
        const ushort4 value = ((ushort4(q[i]) >> shift) & 0xF) | (((ushort4(h[i]) >> j) & 1) << 4);
        r[i] = vec<WeightT, 4>(float4(value) * unit - low);
      }
      return r;
    }
  };
  Row row(uint r) const {
    const ulong b = (ulong)r * (stride / 256);
    return Row{
        qs + b * 128, qh + b * 32, (device const packed_uint3*)(scales + b * 12), dm + b * 2, {}};
  }
};

struct GemmQ6K {
  device const uchar* ql;
  device const uchar* qh;
  device const char* scales;
  device const half* d;
  uint stride;
  struct Row {
    device const uchar* ql;
    device const uchar* qh;
    device const char* scales;
    device const half* d;
    void start(uint) thread {}
    Weight4x4 load(uint k0) const thread {
      return sdx_dequant_q6_k<WeightT>(ql, qh, scales, d, k0);
    }
  };
  Row row(uint r) const {
    const ulong b = (ulong)r * (stride / 256);
    return Row{ql + b * 128, qh + b * 64, scales + b * 16, d + b};
  }
};

struct GemmQ5 {
  device const uchar* qs;
  device const ushort* qh;
  device const half* scales;
  uint stride;
  struct Row {
    device const uchar* qs;
    device const ushort* qh;
    device const half* scales;
    void start(uint) thread {}
    Weight4x4 load(uint k0) const thread { return sdx_dequant_q5_0<WeightT>(qs, qh, scales, k0); }
  };
  Row row(uint r) const {
    const ulong g = (ulong)r * (stride / 32);
    return Row{qs + g * 16, qh + g * 2, scales + g};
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

// What a tile's columns are and what becomes of them: here just the columns of the output. Another
// one may choose the weight row of a tile's column itself and take the whole tile from threadgroup
// memory (kStaged) as staged[token * NR0 + column].
struct PlainColumns {
  static constant constexpr bool kStaged = false;
  static uint weight_row(GemmTile tile, ushort column, ushort /*NR0*/) {
    return tile.w_row0 + tile.r0 + min(column, ushort(tile.nr0 - 1));
  }
  void store(threadgroup const float* staged, device float* y, GemmTile tile, uint y_stride,
             ushort NR0, ushort tid) const {
    const ushort c = tid % NR0;  // a column per thread or two: no division by the size of the tile
    if (c < tile.nr0) {
      for (ushort j = tid / NR0; j < tile.nr1; j += SDX_GEMM_THREADS / NR0) {
        y[(ulong)j * y_stride + tile.r0 + c] = staged[j * NR0 + c];
      }
    }
  }
};

// `x_row(j)`: the activations of the tile's token j. `k_tail`: K is not a multiple of 32, so the
// last K step is partial (x reads past the row end are skipped, the loader zero-fills the weights).
template <uint shape, bool k_tail, typename Loader, typename XRow, typename Columns>
static inline void gemm_tile(Loader w, XRow x_row, Columns columns, device float* y, GemmTile tile,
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
  typename Loader::Row weights = w.row(columns.weight_row(tile, a_row, NR0));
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
    if (k0 % 256 == 0) {
      weights.start(k0);
    }
    Weight4x4 a[a_loads];
    SDX_UNROLL for (short l = 0; l < a_loads; ++l) { a[l] = weights.load(k0 + 16 * (a_load + l)); }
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

  if (!Columns::kStaged && nr0 == NR0 && nr1 == NR1) {
    device float* c = y + (r0 + 32 * sg_n) + (ulong)(8 * OWN * sg_t) * p.y_stride;
    for (short i = 0; i < 4 * OWN; ++i) {
      simdgroup_store(mc[i], c + 8 * (i % 4) + (ulong)8 * p.y_stride * (i / 4), p.y_stride, 0,
                      false);
    }
  } else {
    // Stage the f32 tile [token][n] in threadgroup memory; of an edge tile only a part is valid.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* staged = (threadgroup float*)shmem;
    threadgroup float* mine = staged + 32 * sg_n + 8 * OWN * sg_t * NR0;
    for (short i = 0; i < 4 * OWN; ++i) {
      simdgroup_store(mc[i], mine + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    columns.store(staged, y, tile, p.y_stride, NR0, tid);
  }
}

// The tile of few tokens (SDX_GEMM_FEW_*): one simdgroup owns 32 weight rows by 8 tokens, and walks
// the K steps sg, sg + SPLIT, ... of 32 on its own: no barrier of the threadgroup, and a matrix with
// few output rows still fills the GPU, since K is shared out as well. Lane l unpacks row l of the
// tile (as thread l of a threadgroup does in gemm_tile) and two float4 of the x tile; the 8 x 8
// blocks sit in threadgroup memory as there. At the end the SPLIT simdgroups add their tiles.
template <bool k_tail, typename Loader, typename XRow>
static inline void gemm_few_tile(Loader w, XRow x_row, device float* y, GemmTile tile,
                                 thread const SdxMatmulParams& p, threadgroup char* shmem,
                                 ushort sg, ushort lane) {
  constexpr ushort NR0 = SDX_GEMM_FEW_ROWS;
  constexpr ushort NK = SDX_GEMM_K;
  constexpr ushort A = NR0 / 8;  // blocks of 8 weight rows
  constexpr ushort kSplit = SDX_GEMM_FEW_SPLIT;
  static_assert(2 * NK * kSplit == 256, "the simdgroups share a group of 256 between them");
  threadgroup WeightT* sa = (threadgroup WeightT*)(shmem + sg * SDX_GEMM_FEW_STEP_BYTES);
  threadgroup float* sb = (threadgroup float*)(sa + NR0 * NK);  // [4 k] blocks of [token][k]

  // This lane's row of the weights, and its two float4 of the x tile (the same token row: tokens
  // past the last one read the last one, their results are not stored).
  PlainColumns columns;
  typename Loader::Row weights = w.row(columns.weight_row(tile, lane, NR0));
  threadgroup WeightT* a_to = sa + 64 * (lane / 8) + lane % 8;
  const ushort b_token = lane / 4;  // lanes 4 t .. 4 t + 3 take the 8 float4 of token t between them
  device const float* xr = x_row(min(b_token, ushort(tile.nr1 - 1))) + 4 * (lane % 4);
  threadgroup float* b_to = sb + 64 * ((lane % 4) / 2) + 8 * b_token + 4 * (lane % 2);

  simdgroup_float8x8 mc[A];
  for (short i = 0; i < A; ++i) {
    mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
  }
  // The simdgroups take 64 weights each of every 256 (a group of the K-quants), so that they find
  // the scales of a group once, and share K evenly whatever its length.
  for (uint group = 0; group < p.k; group += 256) {
    for (uint k0 = group + sg * 2 * NK; k0 < min(group + (sg + 1) * 2 * NK, p.k); k0 += NK) {
      if (k0 == group + sg * 2 * NK) {
        weights.start(k0);
      }
      const Weight4x4 a0 = weights.load(k0);
      const Weight4x4 a1 = weights.load(k0 + 16);
      float4 b[2];
      SDX_UNROLL for (short l = 0; l < 2; ++l) {
        const uint at = k0 + 16 * l;
        b[l] = !k_tail || at + 4 * (lane % 4) < p.k ? *(device const float4*)(xr + at)
                                                    : float4(0.0f);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      SDX_UNROLL for (short i = 0; i < 16; ++i) {
        a_to[64 * A * (i / 8) + 8 * (i % 8)] = a0[i / 4][i % 4];
        a_to[64 * A * (2 + i / 8) + 8 * (i % 8)] = a1[i / 4][i % 4];
      }
      SDX_UNROLL for (short l = 0; l < 2; ++l) {
        *(threadgroup float4*)(b_to + 64 * 2 * l) = b[l];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      SDX_UNROLL for (short ik = 0; ik < NK / 8; ++ik) {
        simdgroup_float8x8 mb;
        simdgroup_load(mb, sb + 64 * ik, 8, 0, false);
        simdgroup_matrix<WeightT, 8, 8> ma[A];
        SDX_UNROLL for (short i = 0; i < A; ++i) {
          simdgroup_load(ma[i], sa + 64 * (A * ik + i), 8, 0, false);
        }
        SDX_UNROLL for (short i = 0; i < A; ++i) {
          simdgroup_multiply_accumulate(mc[i], mb, ma[i], mc[i]);
        }
      }
    }
  }
  // The tiles of the simdgroups [simdgroup][token][column], then the sum of them to y.
  threadgroup_barrier(mem_flags::mem_threadgroup);  // everyone is done with its tile of x and w
  threadgroup float* mine = (threadgroup float*)(shmem + sg * SDX_GEMM_FEW_OUT_BYTES);
  for (short i = 0; i < A; ++i) {
    simdgroup_store(mc[i], mine + 8 * i, NR0, 0, false);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup const float* parts = (threadgroup const float*)shmem;
  for (ushort i = sg * 32 + lane; i < NR0 * SDX_GEMM_FEW_TOKENS; i += 32 * kSplit) {
    const ushort token = i / NR0;
    const ushort column = i % NR0;
    if (token < tile.nr1 && column < tile.nr0) {
      float sum = 0.0f;
      for (ushort s = 0; s < kSplit; ++s) {
        sum += parts[s * (SDX_GEMM_FEW_OUT_BYTES / 4) + i];
      }
      y[(ulong)token * p.y_stride + tile.r0 + column] = sum;
    }
  }
}

template <bool k_tail, typename Loader, typename XRow, typename Columns = PlainColumns>
static inline void sdx_gemm(Loader w, XRow x_row, device float* y, GemmTile tile,
                            thread const SdxMatmulParams& p, threadgroup char* shmem, ushort tid,
                            ushort sg, Columns columns = {}) {
  if (kGemmShape == 0) {
    gemm_tile<0, k_tail>(w, x_row, columns, y, tile, p, shmem, tid, sg);
  } else if (kGemmShape == 1) {
    gemm_tile<1, k_tail>(w, x_row, columns, y, tile, p, shmem, tid, sg);
  } else {
    gemm_tile<2, k_tail>(w, x_row, columns, y, tile, p, shmem, tid, sg);
  }
}

#endif  // SYDRIX_SDX_GEMM_H
