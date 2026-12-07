// Roofline microbenchmark kernels (development-plan.md §5.2). Not part of the engine metallib.
//
// Every kernel writes something derived from its work to `sink`, guarded or not, so the compiler
// cannot drop the work. Inputs that the compiler could constant-fold are read from buffers.
#include <metal_simdgroup_matrix>
#include <metal_stdlib>

using namespace metal;

// ---------------------------------------------------------------------------------------------
// Bandwidth: grid-stride float4 streams (coalesced across a SIMD-group).
// ---------------------------------------------------------------------------------------------

kernel void k_bw_read(device const float4* src [[buffer(0)]],
                      device float* sink [[buffer(1)]],
                      constant uint& n4 [[buffer(2)]],
                      uint gid [[thread_position_in_grid]],
                      uint grid [[threads_per_grid]]) {
  float4 acc0 = 0.0f;
  float4 acc1 = 0.0f;
  uint i = gid;
  for (; i + grid < n4; i += 2 * grid) {
    acc0 += src[i];
    acc1 += src[i + grid];
  }
  if (i < n4) {
    acc0 += src[i];
  }
  const float4 acc = acc0 + acc1;
  const float s = acc.x + acc.y + acc.z + acc.w;
  if (s == 123456.0f) {  // data is zero: never taken, but the compiler cannot know
    sink[gid] = s;
  }
}

kernel void k_bw_write(device float4* dst [[buffer(0)]],
                       constant uint& n4 [[buffer(2)]],
                       uint gid [[thread_position_in_grid]],
                       uint grid [[threads_per_grid]]) {
  const float4 v = float4(float(gid));
  for (uint i = gid; i < n4; i += grid) {
    dst[i] = v;
  }
}

kernel void k_bw_copy(device const float4* src [[buffer(0)]],
                      device float4* dst [[buffer(1)]],
                      constant uint& n4 [[buffer(2)]],
                      uint gid [[thread_position_in_grid]],
                      uint grid [[threads_per_grid]]) {
  for (uint i = gid; i < n4; i += grid) {
    dst[i] = src[i];
  }
}

// ---------------------------------------------------------------------------------------------
// ALU peak: 8 independent float4/half4 FMA chains per thread -> 64 FLOP per iteration.
// x = x * b + c with b = 0.5, c = 1 converges to 2: no overflow, no denormals.
// ---------------------------------------------------------------------------------------------

template <typename T4, typename T>
inline void fma_chains(device T* sink, device const T* coef, uint iters, uint gid) {
  const T4 b = T4(coef[0]);
  const T4 c = T4(coef[1]);
  T4 x0 = T4(T(gid & 7)), x1 = x0 + T(1), x2 = x0 + T(2), x3 = x0 + T(3);
  T4 x4 = x0 + T(4), x5 = x0 + T(5), x6 = x0 + T(6), x7 = x0 + T(7);
  for (uint i = 0; i < iters; ++i) {
    x0 = fma(x0, b, c);
    x1 = fma(x1, b, c);
    x2 = fma(x2, b, c);
    x3 = fma(x3, b, c);
    x4 = fma(x4, b, c);
    x5 = fma(x5, b, c);
    x6 = fma(x6, b, c);
    x7 = fma(x7, b, c);
  }
  const T4 s = ((x0 + x1) + (x2 + x3)) + ((x4 + x5) + (x6 + x7));
  sink[gid] = s.x + s.y + s.z + s.w;
}

kernel void k_fma_f32(device float* sink [[buffer(0)]],
                      device const float* coef [[buffer(1)]],
                      constant uint& iters [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
  fma_chains<float4, float>(sink, coef, iters, gid);
}

kernel void k_fma_f16(device half* sink [[buffer(0)]],
                      device const half* coef [[buffer(1)]],
                      constant uint& iters [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
  fma_chains<half4, half>(sink, coef, iters, gid);
}

// ---------------------------------------------------------------------------------------------
// simdgroup_matrix peak (the path real GEMM kernels use): 8 independent 8x8x8 MMA chains per
// SIMD-group -> 8 * 1024 FLOP per iteration. C = A * C + C keeps a true dependency on C so
// nothing can be hoisted; A comes from a zero buffer, so values stay finite.
// ---------------------------------------------------------------------------------------------

template <typename T>
inline void mma_chains(device T* sink, device const T* a_src, uint iters, uint sg_linear) {
  simdgroup_matrix<T, 8, 8> a;
  simdgroup_load(a, a_src, 8);
  simdgroup_matrix<T, 8, 8> c0 = make_filled_simdgroup_matrix<T, 8, 8>(T(1));
  simdgroup_matrix<T, 8, 8> c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0, c6 = c0, c7 = c0;
  for (uint i = 0; i < iters; ++i) {
    simdgroup_multiply_accumulate(c0, a, c0, c0);
    simdgroup_multiply_accumulate(c1, a, c1, c1);
    simdgroup_multiply_accumulate(c2, a, c2, c2);
    simdgroup_multiply_accumulate(c3, a, c3, c3);
    simdgroup_multiply_accumulate(c4, a, c4, c4);
    simdgroup_multiply_accumulate(c5, a, c5, c5);
    simdgroup_multiply_accumulate(c6, a, c6, c6);
    simdgroup_multiply_accumulate(c7, a, c7, c7);
  }
  simdgroup_multiply_accumulate(c0, a, c1, c0);
  simdgroup_multiply_accumulate(c2, a, c3, c2);
  simdgroup_multiply_accumulate(c4, a, c5, c4);
  simdgroup_multiply_accumulate(c6, a, c7, c6);
  simdgroup_multiply_accumulate(c0, a, c2, c0);
  simdgroup_multiply_accumulate(c4, a, c6, c4);
  simdgroup_multiply_accumulate(c0, a, c4, c0);
  simdgroup_store(c0, sink + sg_linear * 64, 8);
}

kernel void k_mma_f32(device float* sink [[buffer(0)]],
                      device const float* a_src [[buffer(1)]],
                      constant uint& iters [[buffer(2)]],
                      uint tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint sgs [[simdgroups_per_threadgroup]]) {
  mma_chains<float>(sink, a_src, iters, tg * sgs + sg);
}

kernel void k_mma_f16(device half* sink [[buffer(0)]],
                      device const half* a_src [[buffer(1)]],
                      constant uint& iters [[buffer(2)]],
                      uint tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint sgs [[simdgroups_per_threadgroup]]) {
  mma_chains<half>(sink, a_src, iters, tg * sgs + sg);
}
