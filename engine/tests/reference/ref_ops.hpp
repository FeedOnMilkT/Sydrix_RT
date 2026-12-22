#pragma once
// CPU fp32 operators of the test oracle, one function per operator, over plain spans of floats.
// No engine header (and no Metal), so the Metal backend, ANE (Core ML) and CPU operators can all be
// compared against the same code. All matrices are row-major; "rows" are tokens unless noted.
// ref_forward.cpp composes these into a whole forward pass.
#include <cstddef>
#include <span>
#include <vector>

namespace sydrix::test::ref {

// y[t * ldy + n] = sum_k x[t * K + k] * w[n * K + k], x [T, K], w [N, K] (a weight stored
// [out, in]). `y` starts at column 0 of the destination block, so one fused matrix kept as row
// parts is filled part by part with y.subspan(row0) and ldy = the full output width.
// matmul uses Accelerate's cblas_sgemm (float accumulation, as fast as the golden tests need on
// a 0.6B model); matmul_naive accumulates in double and rounds once, the oracle for the oracle.
void matmul(std::span<const float> x, std::span<const float> w, std::span<float> y, size_t T,
            size_t N, size_t K, size_t ldy);
void matmul_naive(std::span<const float> x, std::span<const float> w, std::span<float> y, size_t T,
                  size_t N, size_t K, size_t ldy);

// In place: every one of `rows` vectors of `width` floats, `stride` apart, becomes
// x / sqrt(mean(x^2) + eps) * (w[i] + offset). The sum of squares is accumulated in double.
void rmsnorm_rows(std::span<float> x, size_t rows, size_t width, size_t stride,
                  std::span<const float> w, float eps, float offset);

// x[t * width + i] += bias[i] for every row t.
void add_bias(std::span<float> x, size_t T, size_t width, std::span<const float> bias);

// Per-head RMSNorm of the Q and K heads inside packed [T, qkv_w] rows laid out [Q | K | V]
// (q_w = n_heads * head_dim, qkv_w = q_w + 2 * n_kv_heads * head_dim); V is left alone.
void qk_norm(std::span<float> qkv, size_t T, size_t qkv_w, size_t n_heads, size_t n_kv_heads,
             size_t head_dim, std::span<const float> q_weight, std::span<const float> k_weight,
             float eps, float offset);

enum class RopePairing {
  kNeox,  // element i pairs with i + rotary_dim / 2 (rotate-half)
  kGptj,  // element 2i pairs with 2i + 1 (interleaved)
};

// Rotates the first rotary_dim elements of each of the first n_heads head vectors of every packed
// row (so n_heads = Q heads + K heads rotates Q and K but not V). Position of row t is t:
// angle = t * theta^(-2i / rotary_dim). The tail beyond rotary_dim is untouched (partial RoPE).
void rope(std::span<float> qkv, size_t T, size_t row_width, size_t n_heads, size_t head_dim,
          size_t rotary_dim, float theta, RopePairing pairing);

// Causal GQA attention over rows 0..T-1 (no KV cache), scale 1 / sqrt(head_dim), softmax in
// double. q [T, n_heads * head_dim] starts at row stride q_stride, k and v at kv_stride (rows of
// n_kv_heads * head_dim); for packed [Q | K | V] rows pass qkv, qkv.subspan(q_w),
// qkv.subspan(q_w + kv_w) and the packed row width for both strides. Returns [T, n_heads * hd].
std::vector<float> causal_attention(std::span<const float> q, size_t q_stride,
                                    std::span<const float> k, std::span<const float> v,
                                    size_t kv_stride, size_t T, size_t n_heads, size_t n_kv_heads,
                                    size_t head_dim);

// gate_up [T, 2 * I] holds gate in columns [0, I) and up in [I, 2I) of every row; returns
// silu(gate) * up as [T, I].
std::vector<float> swiglu(std::span<const float> gate_up, size_t T, size_t I);

}  // namespace sydrix::test::ref
