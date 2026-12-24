// CPU-only tests of the reference operators (reference/ref_ops.hpp) against small values worked
// out by hand. The oracle is only worth anything if it is itself right, and these run without a
// GPU, a model or the engine.
#include <cmath>
#include <random>
#include <vector>

#include "reference/ref_ops.hpp"
#include "support/compare.hpp"
#include "test_harness.hpp"

namespace {

namespace ref = sydrix::test::ref;
using sydrix::test::max_abs_diff;

constexpr float kTol = 1e-6F;

bool near(const std::vector<float>& got, const std::vector<float>& want, float tol = kTol) {
  if (got.size() != want.size() || !(max_abs_diff(got, want) <= tol)) {
    for (size_t i = 0; i < got.size(); ++i) {
      std::fprintf(stderr, "  [%zu] got %.8g\n", i, static_cast<double>(got[i]));
    }
    return false;
  }
  return true;
}

}  // namespace

TEST_CASE("ref_ops: matmul with a column offset, sgemm and naive agree") {
  // x [2,3], w [2,3] stored [out,in]: y = x . w^T = [[1-3, 2+2], [4-6, 8+5]].
  const std::vector<float> x = {1, 2, 3, 4, 5, 6};
  const std::vector<float> w = {1, 0, -1, 2, 1, 0};
  for (const bool naive : {false, true}) {
    // Destination is 4 wide; the block is written into columns 1..2 of each row.
    std::vector<float> y(2 * 4, -7.0F);
    const std::span<float> block = std::span<float>(y).subspan(1);
    (naive ? ref::matmul_naive : ref::matmul)(x, w, block, 2, 2, 3, 4);
    CHECK(near(y, {-7, -2, 4, -7, -7, -2, 13, -7}));
  }

  // Random shapes: float accumulation in sgemm vs double in the naive loop.
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
  for (const auto& [T, N, K] : {std::tuple<size_t, size_t, size_t>{1, 5, 3}, {7, 33, 100}}) {
    std::vector<float> a(T * K);
    std::vector<float> b(N * K);
    for (auto& v : a) {
      v = dist(rng);
    }
    for (auto& v : b) {
      v = dist(rng);
    }
    std::vector<float> fast(T * N);
    std::vector<float> slow(T * N);
    ref::matmul(a, b, fast, T, N, K, N);
    ref::matmul_naive(a, b, slow, T, N, K, N);
    CHECK(max_abs_diff(fast, slow) < 1e-4F);
    CHECK(sydrix::test::cosine(fast, slow) > 0.999999);
  }
}

TEST_CASE("ref_ops: rmsnorm applies weight + offset and respects the row stride") {
  // x = (3, 4): mean(x^2) = 12.5, 1/sqrt(12.5) = 0.28284271.
  const float inv = 1.0F / std::sqrt(12.5F);
  std::vector<float> x = {3, 4};
  ref::rmsnorm_rows(x, 1, 2, 2, std::vector<float>{1, 1}, 0.0F, 0.0F);
  CHECK(near(x, {3 * inv, 4 * inv}));

  // Offset 1 turns the weights (0, 1) into effective scales (1, 2) (Gemma-style norms).
  x = {3, 4};
  ref::rmsnorm_rows(x, 1, 2, 2, std::vector<float>{0, 1}, 0.0F, 1.0F);
  CHECK(near(x, {3 * inv, 8 * inv}));

  // Two rows of width 2 with stride 3: the element between them is not part of either row.
  x = {3, 4, 99, 0, 5};
  ref::rmsnorm_rows(x, 2, 2, 3, std::vector<float>{1, 1}, 0.0F, 0.0F);
  CHECK(x[2] == 99.0F);
  CHECK(near({x[0], x[1]}, {3 * inv, 4 * inv}));
  CHECK(near({x[3], x[4]}, {0.0F, std::sqrt(2.0F)}));  // (0, 5): mean 12.5 -> 5 / 3.5355 = sqrt 2

  // eps keeps an all-zero row finite.
  x = {0, 0};
  ref::rmsnorm_rows(x, 1, 2, 2, std::vector<float>{1, 1}, 1e-6F, 0.0F);
  CHECK(x[0] == 0.0F && x[1] == 0.0F);
}

TEST_CASE("ref_ops: add_bias and qk_norm leave V alone") {
  std::vector<float> x = {1, 2, 3, 4};  // two rows of width 2
  ref::add_bias(x, 2, 2, std::vector<float>{10, 20});
  CHECK(near(x, {11, 22, 13, 24}));

  // One row [Q (1 head) | K (1 head) | V], head_dim 2: Q and K are normalised with their own
  // weights, V is passed through.
  const float inv = 1.0F / std::sqrt(12.5F);
  std::vector<float> qkv = {3, 4, 3, 4, 7, 8};
  ref::qk_norm(qkv, 1, 6, 1, 1, 2, std::vector<float>{1, 1}, std::vector<float>{2, 2}, 0.0F, 0.0F);
  CHECK(near(qkv, {3 * inv, 4 * inv, 6 * inv, 8 * inv, 7, 8}));
}

TEST_CASE("ref_ops: rope pairs neox halves and gptj neighbours") {
  // One head of 4, rotary_dim 4, theta 10000: pair index 0 turns by t radians, pair index 1 by
  // t * 10000^(-1/2) = 0.01 t. Row 0 (t = 0) is the identity, row 1 (t = 1) is rotated.
  const std::vector<float> in = {1, 2, 3, 4, 1, 2, 3, 4};
  const double c1 = std::cos(1.0);
  const double s1 = std::sin(1.0);
  const double c2 = std::cos(0.01);
  const double s2 = std::sin(0.01);
  const auto f = [](double v) { return static_cast<float>(v); };

  auto neox = in;
  ref::rope(neox, 2, 4, 1, 4, ref::rope_freqs(4, 10000.0F), ref::RopePairing::kNeox);
  // Neox pairs (0,2) with the fast angle and (1,3) with the slow one.
  CHECK(near({neox[0], neox[1], neox[2], neox[3]}, {1, 2, 3, 4}));
  CHECK(near({neox[4], neox[5], neox[6], neox[7]},
             {f(1 * c1 - 3 * s1), f(2 * c2 - 4 * s2), f(3 * c1 + 1 * s1), f(4 * c2 + 2 * s2)}));

  auto gptj = in;
  ref::rope(gptj, 2, 4, 1, 4, ref::rope_freqs(4, 10000.0F), ref::RopePairing::kGptj);
  // GPT-J pairs (0,1) with the fast angle and (2,3) with the slow one.
  CHECK(near({gptj[0], gptj[1], gptj[2], gptj[3]}, {1, 2, 3, 4}));
  CHECK(near({gptj[4], gptj[5], gptj[6], gptj[7]},
             {f(1 * c1 - 2 * s1), f(2 * c1 + 1 * s1), f(3 * c2 - 4 * s2), f(4 * c2 + 3 * s2)}));
}

TEST_CASE("ref_ops: partial rope rotates only the head prefix and only the first n_heads") {
  // Two heads of 4 per row (width 8), rotary_dim 2: only elements 0 and 1 (neox pair (0,1)) of the
  // first head turn; the tail of the head and the whole second head (a V head here) stay.
  std::vector<float> x = {1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8};
  ref::rope(x, 2, 8, 1, 4, ref::rope_freqs(2, 10000.0F), ref::RopePairing::kNeox);
  const auto f = [](double v) { return static_cast<float>(v); };
  CHECK(near({x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]}, {1, 2, 3, 4, 5, 6, 7, 8}));
  CHECK(near({x[8], x[9]},
             {f(1 * std::cos(1.0) - 2 * std::sin(1.0)), f(2 * std::cos(1.0) + 1 * std::sin(1.0))}));
  CHECK(near({x[10], x[11], x[12], x[13], x[14], x[15]}, {3, 4, 5, 6, 7, 8}));
}

TEST_CASE("ref_ops: attention is causal and softmax weighted") {
  // head_dim 1 (scale 1), one head. With q = 0 every visible score is 0, so a row is the mean of
  // the values it may see: row 0 only sees itself (v0 = 2), row 1 sees both ((2 + 6) / 2 = 4).
  // Without the causal mask row 0 would be 4 as well.
  const std::vector<float> zero_q = {0, 0};
  const std::vector<float> k = {0, 0};
  const std::vector<float> v = {2, 6};
  CHECK(near(ref::causal_attention(zero_q, 1, k, v, 1, 2, 1, 1, 1, 1.0F), {2, 4}));
  // A window of one row sees only itself.
  CHECK(near(ref::causal_attention(zero_q, 1, k, v, 1, 2, 1, 1, 1, 1.0F, 1), {2, 6}));

  // q = (1, 1), k = (0, ln 3): row 1 scores (0, ln 3) -> weights (1/4, 3/4) -> 0.25 * 4 + 0.75 * 8.
  const std::vector<float> q = {1, 1};
  const std::vector<float> k2 = {0, std::log(3.0F)};
  const std::vector<float> v2 = {4, 8};
  CHECK(near(ref::causal_attention(q, 1, k2, v2, 1, 2, 1, 1, 1, 1.0F), {4, 7}, 1e-5F));

  // GQA: two query heads share one KV head, so equal queries give equal outputs; head h of row t
  // sits at t * q_width + h * head_dim of the result.
  const std::vector<float> q2 = {1, 1, 1, 1};  // [T=2, 2 heads * hd 1]
  const auto out = ref::causal_attention(q2, 2, k2, v2, 1, 2, 2, 1, 1, 1.0F);
  CHECK(near(out, {4, 4, 7, 7}, 1e-5F));
}

TEST_CASE("ref_ops: yarn keeps the fast frequencies and divides the slow ones") {
  // What transformers computes for Mellum2's full-attention layers: theta 500000, factor 16,
  // original context 8192, betas 32 / 1, head_dim 128. By hand: dim(32) = 128 ln(8192 / 64 pi) /
  // (2 ln 500000) = 18.08 -> low 18, dim(1) = 34.98 -> high 35.
  const auto plain = ref::rope_freqs(128, 500000.0F);
  const auto yarn = ref::yarn_freqs(128, 500000.0, 16.0, 8192.0, 32.0, 1.0);
  for (const size_t i : {0U, 10U, 18U}) {
    CHECK(near({yarn[i] / plain[i]}, {1.0F}, 1e-5F));
  }
  for (const size_t i : {35U, 50U, 63U}) {
    CHECK(near({yarn[i] / plain[i]}, {1.0F / 16.0F}, 1e-5F));
  }
  const float ramp = 9.0F / 17.0F;  // i = 27
  CHECK(near({yarn[27] / plain[27]}, {1.0F - ramp + ramp / 16.0F}, 1e-5F));
}

TEST_CASE("ref_ops: moe mixes the most likely experts by their probability") {
  // H = 1, I = 1, three experts with router weights ln 1, ln 3, ln 4 at x = 1: p = 1/8, 3/8, 4/8.
  // gate = 0 for expert 0; silu(1) * up * down = s, 2 s for experts 1 and 2.
  const std::vector<float> router = {0.0F, std::log(3.0F), std::log(4.0F)};
  const std::vector<float> gate_up = {0, 1, 1, 1, 1, 2};
  const std::vector<float> down = {1, 1, 1};
  const std::vector<float> x = {1.0F};
  const float s = 1.0F / (1.0F + std::exp(-1.0F));
  const ref::Router two{.top_k = 2};
  const ref::Router normed{.top_k = 2, .norm_topk = true};
  CHECK(near(ref::moe(x, router, gate_up, down, 1, 1, 1, 3, two), {s * (3 + 8) / 8}));
  CHECK(near(ref::moe(x, router, gate_up, down, 1, 1, 1, 3, normed), {s * (3 + 8) / 7}));
  // The third as a shared expert: p = 1/4 and 3/4 for the first two, 1 for it.
  CHECK(near(ref::moe(x, std::span(router).first(2), gate_up, down, 1, 1, 1, 2, two, 1),
             {s * (0.75F + 2)}));
}

TEST_CASE("ref_ops: a sigmoid router chooses by score + bias within the best groups") {
  // Scores 0.8, 0.5, 0.75, 0.6, 0.9, 0.1 in three groups of two: sums 1.3, 1.35, 1.0.
  std::vector<float> logits;
  for (const float s : {0.8F, 0.5F, 0.75F, 0.6F, 0.9F, 0.1F}) {
    logits.push_back(std::log(s / (1.0F - s)));
  }
  const auto chosen = [&](const ref::Router& r) {
    std::vector<float> flat;
    for (const auto& [e, p] : ref::route(logits, r)) {
      flat.push_back(static_cast<float>(e));
      flat.push_back(static_cast<float>(p));
    }
    return flat;
  };
  ref::Router r{.top_k = 2, .sigmoid = true, .scale = 2.0F};
  CHECK(near(chosen(r), {4, 1.8F, 0, 1.6F}));
  r.groups = 3;
  r.groups_used = 2;  // without the group of the best expert
  CHECK(near(chosen(r), {0, 1.6F, 2, 1.5F}));
  r.norm_topk = true;
  CHECK(near(chosen(r), {0, 2 * 0.8F / 1.55F, 2, 2 * 0.75F / 1.55F}));
  const std::vector<float> bias = {0, 0, 0, 0.5F, 0, 0};
  r.bias = bias;  // moves expert 3 to the front, but not its weight
  CHECK(near(chosen(r), {3, 2 * 0.6F / 1.4F, 0, 2 * 0.8F / 1.4F}));
}

TEST_CASE("ref_ops: swiglu takes gate from the first half and up from the second") {
  // Rows of [gate0, gate1 | up0, up1], I = 2: silu(g) * u, silu(x) = x / (1 + e^-x).
  const std::vector<float> gate_up = {0, 1, 5, 2,  //
                                      2, 0, 3, 7};
  const float silu1 = 1.0F / (1.0F + std::exp(-1.0F));  // 0.7310586
  const float silu2 = 2.0F / (1.0F + std::exp(-2.0F));  // 1.7615942
  CHECK(near(ref::swiglu(gate_up, 2, 2), {0.0F, silu1 * 2.0F, silu2 * 3.0F, 0.0F}));
}
