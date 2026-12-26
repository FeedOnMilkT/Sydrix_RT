#pragma once
// CPU fp32 operators of the test oracle, one function per operator, over plain spans of floats.
// No engine header (and no Metal), so the Metal backend, ANE (Core ML) and CPU operators can all be
// compared against the same code. All matrices are row-major; "rows" are tokens unless noted.
// ref_forward.cpp composes these into a whole forward pass.
#include <cstddef>
#include <span>
#include <utility>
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

// theta^(-2i / rotary_dim) for i < rotary_dim / 2.
std::vector<float> rope_freqs(size_t rotary_dim, float theta);

// The same with YaRN (transformers' _compute_yarn_parameters, without the attention factor).
std::vector<float> yarn_freqs(size_t rotary_dim, double theta, double factor,
                              double original_context, double beta_fast, double beta_slow);

// Rotates the first 2 * freqs.size() elements of each of the first n_heads head vectors of every
// packed row (so n_heads = Q heads + K heads rotates Q and K but not V). Position of row t is t:
// angle = t * freqs[i]. The tail of a head is untouched (partial RoPE).
void rope(std::span<float> qkv, size_t T, size_t row_width, size_t n_heads, size_t head_dim,
          std::span<const float> freqs, RopePairing pairing);

// Causal GQA attention over rows 0..T-1 (no KV cache): row t sees the `window` rows up to and
// including itself (0 = all); scores are multiplied by `scale`; softmax in double. q [T, n_heads *
// head_dim] starts at row stride q_stride, k and v at kv_stride (rows of n_kv_heads * head_dim);
// for packed [Q | K | V] rows pass qkv, qkv.subspan(q_w), qkv.subspan(q_w + kv_w) and the packed
// row width for both strides. Returns [T, n_heads * hd].
std::vector<float> causal_attention(std::span<const float> q, size_t q_stride,
                                    std::span<const float> k, std::span<const float> v,
                                    size_t kv_stride, size_t T, size_t n_heads, size_t n_kv_heads,
                                    size_t head_dim, float scale, size_t window = 0);

// Linear attention with the delta rule of a whole sequence, in double, with S as a [D, D] matrix
// per head. H value heads; head h reads query and key head h mod Q. conv: of q, k and v, one after
// the other, whose last weight is that of the current token. Returns [T, H * D], the input of the
// output matrix.
//   "kda" (arch-descriptor.md §4.2, Q = H): proj [T, 5 H D + H]: q, k, f, g, b, v
//   gated, "gated_delta_net" (§4.5):        proj [T, 2 Q D + 2 H D + 2 H]: q, k, v, z, b, a
struct DeltaNet {
  bool gated = false;
  size_t heads = 0, qk_heads = 0, dim = 0, taps = 0;
  double decay_floor = 0.0;  // "kda" only
  std::span<const float> conv, decay_bias, decay_scale, o_norm;
  float eps = 0.0F, offset = 0.0F;  // of the norm of the output
};
std::vector<float> delta_net(std::span<const float> proj, size_t T, const DeltaNet& p);

// Mamba-2 of a whole sequence (§4.6), in double, with S as a [D, N] matrix per head. With W = H D:
// proj [T, 2 W + 2 G N + H]: z, x, B, C, dt; conv [W + 2 G N, taps], of x, B and C. Returns [T, W],
// the input of the output matrix.
struct Mamba2 {
  size_t heads = 0, dim = 0, state = 0, groups = 0, taps = 0;
  std::span<const float> conv, conv_bias, decay_scale, dt_bias, skip,
      o_norm;                       // conv_bias: or empty
  float eps = 0.0F, offset = 0.0F;  // of the norm of the output
};
std::vector<float> mamba2(std::span<const float> proj, size_t T, const Mamba2& p);

// Gated multi-head latent attention (§4.3) with the keys and values of every head written out.
// down [T, q_rank + kv_rank + R + H] with normalized latents, q [T, H, nope + R], k_up_t [H,
// kv_rank, nope], v_up [H, v_dim, kv_rank]. Returns [T, H * v_dim].
struct GatedMla {
  size_t heads = 0, q_rank = 0, kv_rank = 0, nope = 0, v_dim = 0;
  std::span<const float> freqs;  // R / 2
  RopePairing pairing = RopePairing::kGptj;
  std::span<const float> k_up_t, v_up;
};
std::vector<float> gated_mla(std::span<const float> down, std::span<const float> q, size_t T,
                             const GatedMla& p);

// gate_up [T, 2 * I] holds gate in columns [0, I) and up in [I, 2I) of every row; returns
// silu(gate) * up as [T, I].
std::vector<float> swiglu(std::span<const float> gate_up, size_t T, size_t I);

// max(x, 0)^2 of every element.
std::vector<float> relu2(std::span<const float> x);

// x[t, i] *= sigmoid(gate[t * gate_stride + i]), x [T, width].
void sigmoid_gate(std::span<float> x, std::span<const float> gate, size_t T, size_t width,
                  size_t gate_stride);

// How the experts of a token are chosen and weighted (arch-descriptor.md §4.4): scores = softmax of
// the logits, or the sigmoid of each; the top_k largest of score + bias, with groups_used < groups
// among the groups (ranges of experts) with the largest sums of their two best; weights = scale *
// score, with `norm_topk` over the sum of the chosen scores.
struct Router {
  size_t top_k = 1;
  bool norm_topk = false;
  bool sigmoid = false;
  float scale = 1.0F;
  std::span<const float> bias = {};
  size_t groups = 1;
  size_t groups_used = 1;
};

// (expert, weight) of one token, from the logits of its experts. *margin: by how much the closest
// decision was made, between two experts or two groups.
std::vector<std::pair<size_t, double>> route(std::span<const float> logits, const Router& r,
                                             double* margin = nullptr);

// Mixture of experts, one token and one expert at a time: out = sum of p_e * down_e(silu(gate_e x)
// * up_e x) over the chosen experts, plus the `shared` last ones of the stacked weights with p = 1.
// router [E, H], gate_up [E + shared, 2 I, H] (gate rows, then up rows), down [E + shared, H, I];
// returns [T, H].
std::vector<float> moe(std::span<const float> x, std::span<const float> router,
                       std::span<const float> gate_up, std::span<const float> down, size_t T,
                       size_t H, size_t I, size_t E, const Router& r, size_t shared = 0);

}  // namespace sydrix::test::ref
