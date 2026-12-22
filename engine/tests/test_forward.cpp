// P1.4/P1.5 on synthetic models: GPU forward vs the CPU fp32 reference for every kernel variant,
// KV-cache consistency, session semantics and the zero-allocation decode loop.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "reference/ref_forward.hpp"
#include "runtime/model.hpp"
#include "runtime/runtime.hpp"
#include "runtime/session.hpp"
#include "support/tiny_model.hpp"
#include "sydrix/sydrix.h"
#include "test_harness.hpp"

namespace {

using sydrix::Code;
using sydrix::format::SdxDtype;
using sydrix::runtime::Model;
using sydrix::runtime::Runtime;
using sydrix::runtime::Session;
using sydrix::runtime::SessionOptions;
using sydrix::test::TinyConfig;

struct Fixture {
  std::unique_ptr<Runtime> runtime;
  std::unique_ptr<Model> model;
  std::vector<uint8_t> file;  // raw bytes for the CPU reference
};

std::unique_ptr<Fixture> load(const TinyConfig& c, const std::string& name,
                              const sydrix::backends::metal::ChipProfile& chip = {}) {
  const auto path = sydrix::test::write_tiny_model(c, name);
  auto fx = std::make_unique<Fixture>();
  sydrix::runtime::RuntimeConfig cfg;
  cfg.metallib_path = SYDRIX_TEST_METALLIB;
  cfg.chip = chip;
  auto rt = Runtime::create(cfg);
  if (!rt.is_ok()) {
    return nullptr;
  }
  fx->runtime = std::move(rt.value());
  // Keep synthetic 1 MiB kernel tests independent of host desktop memory pressure.
  constexpr uint64_t kGiB = 1ULL << 30;
  sydrix::runtime::SystemMemorySnapshot healthy;
  healthy.valid = true;
  healthy.total_bytes = 16 * kGiB;
  healthy.reclaimable_bytes = 10 * kGiB;
  fx->runtime->watchdog().set_probe([healthy]() { return healthy; });
  fx->runtime->watchdog().evaluate_now(healthy, sydrix::runtime::monotonic_seconds() + 10.0);
  fx->runtime->memory().set_system_policy([healthy]() { return healthy; }, 2 * kGiB);
  fx->runtime->memory().set_growth_veto(false);
  auto model = Model::load(*fx->runtime, path, {});
  if (!model.is_ok()) {
    // A synthetic model that does not load is a bug, not a missing GPU: fail, then skip.
    std::fprintf(stderr, "  load failed: %s\n", model.status().message().c_str());
    CHECK(false);
    return nullptr;
  }
  fx->model = std::move(model.value());
  std::ifstream in(path, std::ios::binary);
  fx->file.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  return fx;
}

std::vector<int32_t> token_seq(size_t n, uint32_t vocab, uint32_t seed) {
  std::vector<int32_t> t(n);
  for (size_t i = 0; i < n; ++i) {
    t[i] = static_cast<int32_t>((i * 37 + seed * 11 + (i * i) % 7) % vocab);
  }
  return t;
}

class Collect : public sydrix::runtime::ForwardTap {
 public:
  void on_tensor(std::string_view name, const float* data, uint32_t rows, uint32_t width) override {
    taps[std::string(name)].assign(data, data + static_cast<size_t>(rows) * width);
  }
  std::map<std::string, std::vector<float>> taps;
};

int argmax(std::span<const float> v) {
  return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

std::unique_ptr<Session> session(Model& m, uint32_t max_ctx, uint32_t chunk = 512,
                                 uint32_t logit_rows = 1) {
  SessionOptions o;
  o.max_context = max_ctx;
  o.max_chunk = chunk;
  o.max_logit_rows = logit_rows;
  auto s = Session::create(m, o);
  return s.is_ok() ? std::move(s.value()) : nullptr;
}

// Taps (single chunk) and all-row logits (several chunks) against the CPU reference.
void check_against_reference(const TinyConfig& c, const std::string& name) {
  auto fx = load(c, name);
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto& plan = fx->model->plan();
  const auto tokens = token_seq(37, c.vocab, static_cast<uint32_t>(c.seed));
  const auto ref = sydrix::test::ref_forward(plan, fx->file.data(), tokens, true);

  // 1. One chunk with taps: every intermediate activation.
  auto s = session(*fx->model, 128);
  CHECK(s != nullptr);
  Collect tap;
  s->set_tap(&tap);
  CHECK(s->prefill(tokens).is_ok());
  double worst = 1.0;
  std::string worst_name;
  for (const auto& [tap_name, want] : ref.taps) {
    if (tap.taps.count(tap_name) == 0) {
      std::fprintf(stderr, "  missing tap %s\n", tap_name.c_str());
      CHECK(false);
      continue;
    }
    std::span<const float> ref_rows(want);
    if (tap_name == "output_norm") {  // normal prefill normalises the last row only
      ref_rows = ref_rows.last(c.hidden);
    }
    const double cos = sydrix::test::min_row_cosine(tap.taps[tap_name], ref_rows, c.hidden);
    if (cos < worst) {
      worst = cos;
      worst_name = tap_name;
    }
  }
  std::fprintf(stderr, "  [%s] worst tap cosine %.7f (%s)\n", name.c_str(), worst,
               worst_name.c_str());
  CHECK(worst >= 0.9999);
  const auto last = s->pending_logits();
  const std::span<const float> ref_last(ref.logits.data() + (tokens.size() - 1) * c.vocab, c.vocab);
  CHECK(sydrix::test::cosine(last, ref_last) >= 0.9999);
  CHECK(argmax(last) == argmax(ref_last));

  // 2. Teacher-forced logits over several chunks (8 rows each, 37 tokens).
  auto tf = session(*fx->model, 128, 512, 8);
  CHECK(tf != nullptr);
  double worst_logits = 1.0;
  size_t agree = 0;
  CHECK(tf->prefill_all_logits(tokens, [&](size_t first, uint32_t rows, const float* logits) {
            for (uint32_t r = 0; r < rows; ++r) {
              const std::span<const float> got(logits + static_cast<size_t>(r) * c.vocab, c.vocab);
              const std::span<const float> want(ref.logits.data() + (first + r) * c.vocab, c.vocab);
              worst_logits = std::min(worst_logits, sydrix::test::cosine(got, want));
              agree += argmax(got) == argmax(want) ? 1 : 0;
            }
          }).is_ok());
  std::fprintf(stderr, "  [%s] all-logits worst cosine %.7f, top-1 %zu/%zu\n", name.c_str(),
               worst_logits, agree, tokens.size());
  CHECK(worst_logits >= 0.9999);
  CHECK(agree >= tokens.size() - 1);
  CHECK(tf->n_tokens() == tokens.size());
}

}  // namespace

TEST_CASE("forward: gptj partial rope, qkv bias, untied head vs CPU reference") {
  TinyConfig c;  // defaults: q8_0, gptj, rotary_dim 16 of 32, bias, qk_norm, untied
  check_against_reference(c, "fwd_gptj.sdx");
}

TEST_CASE("forward: neox half rope, tied head, MQA, norm offset vs CPU reference") {
  TinyConfig c;
  c.rope = "neox";
  c.rotary_dim = 32;
  c.bias = false;
  c.tie_embeddings = true;
  c.n_kv_heads = 1;
  c.head_dim = 64;
  c.norm_offset = 1.0F;
  c.seed = 7;
  check_against_reference(c, "fwd_neox.sdx");
}

TEST_CASE("forward: no rope, no qk-norm, wide heads vs CPU reference") {
  TinyConfig c;
  c.rope = "none";
  c.qk_norm = false;
  c.n_heads = 2;
  c.n_kv_heads = 2;
  c.head_dim = 256;
  c.hidden = 128;
  c.n_layers = 3;
  c.seed = 3;
  check_against_reference(c, "fwd_norope.sdx");
}

TEST_CASE("forward: f16 matrices (F16 tensors inside a quantized GGUF) vs CPU reference") {
  TinyConfig c;  // gptj partial rope, bias; every matrix f16 incl. tok_embd and lm_head
  c.matrix_dtype = SdxDtype::kF16;
  c.seed = 11;
  check_against_reference(c, "fwd_f16.sdx");
}

TEST_CASE("forward: q8_0 tied embedding as output head vs CPU reference") {
  TinyConfig c;
  c.rope = "neox";
  c.rotary_dim = 32;
  c.bias = false;
  c.tie_embeddings = true;
  c.seed = 13;
  check_against_reference(c, "fwd_q8_0_tied.sdx");
}

// K-quant super-blocks are 256 wide: every matmul inner dim (hidden, n_heads·head_dim,
// intermediate) must be a multiple of 256.
TinyConfig k_quant_config() {
  TinyConfig c;
  c.hidden = 256;
  c.n_heads = 4;
  c.n_kv_heads = 2;
  c.head_dim = 64;
  c.intermediate = 512;
  c.rotary_dim = 64;
  return c;
}

TEST_CASE("forward: q4_k_m-like mix (q4_k, q6_k V rows / down / untied head) vs CPU reference") {
  TinyConfig c = k_quant_config();  // gptj rope, bias; qkv stored as q4_k + q6_k row parts
  c.matrix_dtype = SdxDtype::kQ4K;
  c.v_dtype = SdxDtype::kQ6K;
  c.down_dtype = SdxDtype::kQ6K;
  c.head_dtype = SdxDtype::kQ6K;
  c.seed = 17;
  check_against_reference(c, "fwd_q4_k_m.sdx");
}

TEST_CASE("forward: q6_k / q4_k tied embedding as output head vs CPU reference") {
  for (const SdxDtype dtype : {SdxDtype::kQ6K, SdxDtype::kQ4K}) {
    TinyConfig c = k_quant_config();
    c.matrix_dtype = dtype;
    c.rope = "neox";
    c.bias = false;
    c.tie_embeddings = true;
    c.seed = 19;
    const std::string name(sydrix::format::traits(dtype).name);
    check_against_reference(c, "fwd_tied_" + name + ".sdx");
  }
}

TEST_CASE("forward: prefill logits match the last row of all-row evaluation") {
  // prefill() runs the last FFN on the last row only.
  TinyConfig c;
  auto fx = load(c, "last_row.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto tokens = token_seq(60, c.vocab, 23);
  const std::span<const int32_t> all(tokens);
  for (const size_t n : {2, 9, 40, 60}) {
    auto last = session(*fx->model, 64);
    auto every = session(*fx->model, 64, 512, 64);  // one chunk: same kernels up to the last FFN
    CHECK(last != nullptr && every != nullptr);
    CHECK(last->prefill(all.first(n)).is_ok());
    std::vector<float> want;
    CHECK(every
              ->prefill_all_logits(all.first(n),
                                   [&](size_t, uint32_t rows, const float* l) {
                                     want.assign(l + static_cast<size_t>(rows - 1) * c.vocab,
                                                 l + static_cast<size_t>(rows) * c.vocab);
                                   })
              .is_ok());
    const auto got = last->pending_logits();
    CHECK(got.size() == want.size());
    float max_diff = 0.0F;
    for (size_t i = 0; i < got.size(); ++i) {
      const float d = std::fabs(got[i] - want[i]);
      max_diff = std::isfinite(d) ? std::max(max_diff, d) : INFINITY;
    }
    // The last FFN and the head see one row here and n there, so GEMV (f32 weights) is compared
    // with GEMM (half weights), about 1e-3 apart; logits of a wrong row differ by about 1.
    CHECK(max_diff < 5e-3F);
  }
}

TEST_CASE("attention: decode kernel matches the prefill kernel over long contexts") {
  // Head widths on both code paths of k_attention_decode, GQA and MQA; depths around the points
  // where the simdgroup count changes and past its maximum; every query count it serves.
  struct Shape {
    uint32_t head_dim, n_heads, n_kv_heads;
  };
  for (const auto& shape : {Shape{32, 4, 2}, Shape{64, 4, 1}, Shape{128, 4, 2}, Shape{256, 2, 2}}) {
    TinyConfig c;
    c.head_dim = shape.head_dim;
    c.n_heads = shape.n_heads;
    c.n_kv_heads = shape.n_kv_heads;
    c.context_length = 1024;
    std::vector<std::vector<float>> logits[2];
    for (const bool decode_kernel : {false, true}) {
      sydrix::backends::metal::ChipProfile chip;
      chip.attention_decode_max_rows = decode_kernel ? 8 : 0;
      auto fx = load(c, "attn_decode.sdx", chip);
      if (!fx) {
        SKIP("GPU runtime / metallib unavailable");
      }
      auto s = session(*fx->model, 1024);
      CHECK(s != nullptr);
      const auto tokens = token_seq(900, c.vocab, 5);
      const std::span<const int32_t> all(tokens);
      size_t at = 0;
      for (const size_t depth : {0, 7, 127, 130, 511, 850}) {
        if (depth > at) {
          CHECK(s->prefill(all.subspan(at, depth - at)).is_ok());
          at = depth;
        }
        for (const size_t rows : {1, 2, 5, 8}) {
          if (depth == 0 && rows > 2) {
            break;
          }
          CHECK(s->prefill(all.subspan(at, rows)).is_ok());
          at += rows;
          const auto l = s->pending_logits();
          logits[decode_kernel ? 1 : 0].emplace_back(l.begin(), l.end());
        }
      }
    }
    float max_diff = 0.0F;
    for (size_t i = 0; i < logits[0].size(); ++i) {
      for (size_t j = 0; j < logits[0][i].size(); ++j) {
        const float d = std::fabs(logits[0][i][j] - logits[1][i][j]);
        max_diff = std::isfinite(d) ? std::max(max_diff, d) : INFINITY;
      }
    }
    std::fprintf(stderr, "  head_dim %u: %zu steps, max |logit diff| %.2e\n", shape.head_dim,
                 logits[0].size(), static_cast<double>(max_diff));
    CHECK(logits[0].size() == logits[1].size());
    CHECK(max_diff < 1e-3F);
  }
}

TEST_CASE("attention: matrix prefill kernel matches the per-token kernel") {
  // Chunks around the 32-query and 128-key block edges, deep contexts, GQA and MQA, and a cache
  // whose end is not a multiple of 8 (where the op must fall back to k_attention).
  for (const uint32_t n_kv_heads : {1U, 2U, 4U}) {
    TinyConfig c;
    c.head_dim = 128;
    c.n_heads = 4;
    c.n_kv_heads = n_kv_heads;
    c.context_length = 1024;
    std::vector<std::vector<float>> logits[2];
    for (const bool matrix : {false, true}) {
      sydrix::backends::metal::ChipProfile chip;
      chip.attention_prefill_min_rows = matrix ? 9 : 100000;
      auto fx = load(c, "attn_prefill.sdx", chip);
      if (!fx) {
        SKIP("GPU runtime / metallib unavailable");
      }
      auto s = session(*fx->model, 1021, 512, 300);
      CHECK(s != nullptr);
      const auto tokens = token_seq(1021, c.vocab, 9);
      const std::span<const int32_t> all(tokens);
      size_t at = 0;
      for (const size_t rows : {9, 32, 33, 53, 1, 128, 129, 31, 300, 64, 200, 41}) {
        std::vector<float> l(rows * c.vocab);
        const auto collect = [&](size_t first, uint32_t n, const float* data) {
          std::copy_n(data, static_cast<size_t>(n) * c.vocab, l.data() + first * c.vocab);
        };
        CHECK(s->prefill_all_logits(all.subspan(at, rows), collect).is_ok());
        at += rows;
        logits[matrix ? 1 : 0].push_back(std::move(l));
      }
      CHECK(at == 1021);
    }
    float max_diff = 0.0F;
    for (size_t i = 0; i < logits[0].size(); ++i) {
      for (size_t j = 0; j < logits[0][i].size(); ++j) {
        const float d = std::fabs(logits[0][i][j] - logits[1][i][j]);
        max_diff = std::isfinite(d) ? std::max(max_diff, d) : INFINITY;
      }
    }
    std::fprintf(stderr, "  %u kv heads: max |logit diff| %.2e over 1021 rows\n", n_kv_heads,
                 static_cast<double>(max_diff));
    CHECK(max_diff < 5e-3F);
  }
}

TEST_CASE("session: incremental KV cache matches one-shot prefill") {
  TinyConfig c;
  c.rope = "neox";
  c.rotary_dim = 32;
  // Keep every chunk size on exact matmul kernels: k_gemm rounds weights to half, which would
  // drown the cache errors this test looks for.
  sydrix::backends::metal::ChipProfile chip;
  chip.gemm_min_rows.fill(100000);
  auto fx = load(c, "kv_tiny.sdx", chip);
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto tokens = token_seq(70, c.vocab, 5);
  auto whole = session(*fx->model, 128);
  CHECK(whole->prefill(tokens).is_ok());
  const std::vector<float> want(whole->pending_logits().begin(), whole->pending_logits().end());

  // Chunk size 16 with a ragged split, then one token at a time (decode-shaped forwards).
  auto parts = session(*fx->model, 128, 16);
  const std::span<const int32_t> all(tokens);
  CHECK(parts->prefill(all.first(45)).is_ok());
  for (size_t i = 45; i < tokens.size(); ++i) {
    CHECK(parts->prefill(all.subspan(i, 1)).is_ok());
  }
  const auto got = parts->pending_logits();
  float max_diff = 0.0F;
  for (size_t i = 0; i < want.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(got[i] - want[i]));
  }
  std::fprintf(stderr, "  incremental vs one-shot max |dlogit| %.3g\n", max_diff);
  CHECK(max_diff < 1e-3F);
}

TEST_CASE("session: truncate, context limit and argument errors") {
  TinyConfig c;
  auto fx = load(c, "sess_tiny.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto tokens = token_seq(12, c.vocab, 9);
  const auto ref = sydrix::test::ref_forward(fx->model->plan(), fx->file.data(), tokens, false);
  auto s = session(*fx->model, 16);
  const sydrix::sampling::SamplingParams greedy;

  CHECK(s->decode(greedy, {}).status().code() == Code::kInvalidArgument);  // nothing prefilled
  CHECK(s->prefill(tokens).is_ok());
  // Truncate to 6 tokens: the next greedy token is the argmax at position 5.
  CHECK(s->truncate(6).is_ok());
  CHECK(s->pending_logits().empty());
  const auto t = s->decode(greedy, {});
  CHECK(t.is_ok());
  CHECK(t.value() == argmax(std::span<const float>(ref.logits.data() + 5 * c.vocab, c.vocab)));
  CHECK(s->n_tokens() == 7);
  CHECK(s->truncate(8).code() == Code::kInvalidArgument);

  // Fill to the limit: prefill 9 more -> 16 = max_context; then everything is CONTEXT_FULL.
  CHECK(s->prefill(std::span<const int32_t>(tokens).first(9)).is_ok());
  CHECK(s->n_tokens() == 16);
  CHECK(s->decode(greedy, {}).status().code() == Code::kContextFull);
  const int32_t one = 1;
  CHECK(s->prefill(std::span<const int32_t>(&one, 1)).code() == Code::kContextFull);
  CHECK(s->n_tokens() == 16);
  CHECK(!s->pending_logits().empty());

  CHECK(s->truncate(4).is_ok());
  const int32_t bad = static_cast<int32_t>(c.vocab);
  CHECK(s->prefill(std::span<const int32_t>(&bad, 1)).code() == Code::kInvalidArgument);
  CHECK(s->n_tokens() == 4);

  // Mask allowing a single token forces it.
  std::vector<uint32_t> mask((c.vocab + 31) / 32, 0U);
  mask[17 / 32] |= 1U << (17 % 32);
  const auto forced = s->decode(greedy, mask);
  CHECK(forced.is_ok() && forced.value() == 17);
  std::vector<uint32_t> short_mask(1, ~0U);
  CHECK(s->decode(greedy, short_mask).status().code() == Code::kInvalidArgument);
}

TEST_CASE("session: one request seed draws a different random number per position") {
  // Flat-ish logits and a high temperature: with one shared draw the tokens would follow a single
  // quantile; compare against re-running the same position, which must reproduce.
  using sydrix::sampling::step_seed;
  CHECK(step_seed(42, 10) == step_seed(42, 10));
  CHECK(step_seed(42, 10) != step_seed(42, 11));
  CHECK(step_seed(42, 10) != step_seed(43, 10));
  constexpr uint32_t kVocab = 1024;
  sydrix::sampling::Sampler sampler(kVocab);
  sydrix::sampling::SamplingParams p;
  p.temperature = 1.0F;
  std::vector<int32_t> seen;
  for (uint64_t pos = 0; pos < 64; ++pos) {
    std::vector<float> uniform(kVocab, 0.0F);
    p.seed = step_seed(7, pos);
    const auto t = sampler.sample(uniform, p, {}, {});
    CHECK(t.is_ok());
    seen.push_back(t.value());
  }
  std::sort(seen.begin(), seen.end());
  seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
  CHECK(seen.size() > 50);  // 64 draws from 1024 equally likely tokens
}

TEST_CASE("session: decode loop performs no heap allocation") {
  TinyConfig c;
  auto fx = load(c, "alloc_tiny.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto s = session(*fx->model, 128);
  const auto tokens = token_seq(8, c.vocab, 2);
  CHECK(s->prefill(tokens).is_ok());
  sydrix::sampling::SamplingParams sampled;
  sampled.temperature = 0.8F;
  sampled.top_k = 20;
  sampled.top_p = 0.9F;
  sampled.min_p = 0.01F;
  sampled.repetition_penalty = 1.1F;
  const auto buffers = s->state_pool().buffer_count();
  CHECK(s->decode(sampled, {}).is_ok());  // warm-up (pipeline/driver first use)

  sydrix::test::classify_allocations(true);
  const auto before_all = sydrix::test::heap_allocations();
  const auto before_own = sydrix::test::own_heap_allocations();
  for (int i = 0; i < 32; ++i) {
    sampled.seed = static_cast<uint64_t>(i);
    CHECK(s->decode(sampled, {}).is_ok());
  }
  const auto own = sydrix::test::own_heap_allocations() - before_own;
  const auto all = sydrix::test::heap_allocations() - before_all;
  sydrix::test::classify_allocations(false);
  // The Metal driver allocates internally per command buffer and per bound resource; that is
  // outside our control. Everything Sydrix itself does on the decode path must not allocate.
  std::fprintf(stderr,
               "  32 decode steps: %llu engine heap allocations, %llu in system "
               "frameworks\n",
               own, all - own);
  CHECK(own == 0);

  // generate(): the pipelined GPU path (greedy, temperature + top_k) and the CPU sampler fallback
  // (repetition penalty) allocate nothing in their loops either, the callback included.
  sydrix::sampling::SamplingParams gpu_topk;
  gpu_topk.temperature = 0.8F;
  gpu_topk.top_k = 20;
  gpu_topk.top_p = 0.9F;
  gpu_topk.min_p = 0.01F;
  for (const auto& [name, params] :
       {std::pair{"greedy (GPU)", sydrix::sampling::SamplingParams{}},
        std::pair{"top_k 20 (GPU)", gpu_topk}, std::pair{"penalty (CPU)", sampled}}) {
    sydrix::runtime::GenerateOptions options;
    options.sampling = params;
    options.max_tokens = 4;
    uint32_t seen = 0;
    auto on_token = [&seen](int32_t) {
      ++seen;
      return true;
    };
    sydrix::runtime::GenerateResult result;
    CHECK(s->generate(options, on_token, result).is_ok());  // warm-up
    options.max_tokens = 16;
    sydrix::test::classify_allocations(true);
    const auto gen_before = sydrix::test::own_heap_allocations();
    const auto status = s->generate(options, on_token, result);
    const auto gen_own = sydrix::test::own_heap_allocations() - gen_before;
    sydrix::test::classify_allocations(false);
    CHECK(status.is_ok());
    CHECK(result.n_tokens == 16);
    std::fprintf(stderr, "  generate, 16 tokens, %s: %llu engine heap allocations\n", name,
                 gen_own);
    CHECK(gen_own == 0);
  }

  // The classifier itself must see allocations made from our code.
  sydrix::test::classify_allocations(true);
  const auto probe_before = sydrix::test::own_heap_allocations();
  auto probe = std::make_unique<std::vector<int>>(100);
  const auto probe_count = sydrix::test::own_heap_allocations() - probe_before;
  sydrix::test::classify_allocations(false);
  CHECK(probe_count >= 1);
  CHECK(s->state_pool().buffer_count() == buffers);
}

TEST_CASE("capi: session lifecycle, greedy decode and stats") {
  TinyConfig c;
  const auto path = sydrix::test::write_tiny_model(c, "capi_tiny.sdx");
  sdx_runtime_config cfg;
  sdx_runtime_config_init(&cfg);
  sdx_runtime* rt = nullptr;
  CHECK(sdx_runtime_create(&cfg, &rt) == SDX_OK);
  sdx_model* model = nullptr;
  if (sdx_model_load(rt, path.c_str(), nullptr, &model) != SDX_OK) {
    sdx_runtime_destroy(rt);
    SKIP("model load failed (metallib?)");
  }
  sdx_session_options so;
  sdx_session_options_init(&so);
  so.max_context = 64;
  sdx_session* s = nullptr;
  CHECK(sdx_session_create(model, &so, &s) == SDX_OK);
  so.kv_dtype = SDX_KV_Q8;
  sdx_session* q8 = nullptr;
  CHECK(sdx_session_create(model, &so, &q8) == SDX_ERR_UNSUPPORTED);
  so.kv_dtype = SDX_KV_F16;
  so.max_context = c.context_length + 1;
  CHECK(sdx_session_create(model, &so, &q8) == SDX_ERR_INVALID_ARGUMENT);

  const auto tokens = token_seq(10, c.vocab, 4);
  CHECK(sdx_session_prefill(s, tokens.data(), tokens.size()) == SDX_OK);
  sdx_sampling greedy;
  sdx_sampling_init(&greedy);
  int32_t a = -1;
  int32_t b = -1;
  CHECK(sdx_session_decode(s, &greedy, nullptr, 0, &a) == SDX_OK);
  CHECK(sdx_session_n_tokens(s) == 11);
  // Same prefix again via truncate -> same greedy token.
  CHECK(sdx_session_truncate(s, 10) == SDX_OK);
  CHECK(sdx_session_decode(s, nullptr, nullptr, 0, &b) == SDX_OK);
  CHECK(a == b);

  // Seeded sampling is reproducible.
  sdx_sampling hot;
  sdx_sampling_init(&hot);
  hot.temperature = 1.5F;
  hot.seed = 1234;
  CHECK(sdx_session_truncate(s, 10) == SDX_OK);
  CHECK(sdx_session_decode(s, &hot, nullptr, 0, &a) == SDX_OK);
  CHECK(sdx_session_truncate(s, 10) == SDX_OK);
  CHECK(sdx_session_decode(s, &hot, nullptr, 0, &b) == SDX_OK);
  CHECK(a == b);
  hot.top_p = 0.0F;
  CHECK(sdx_session_decode(s, &hot, nullptr, 0, &b) == SDX_ERR_INVALID_ARGUMENT);

  sdx_stats stats;
  CHECK(sdx_runtime_stats(rt, &stats, 1) == SDX_OK);
  CHECK(stats.prefill_tokens == 10);
  CHECK(stats.decode_tokens == 4);
  CHECK(stats.resident_bytes > 0);
  CHECK(stats.unit_busy_fraction[1] > 0.0);
  CHECK(sdx_runtime_stats(rt, &stats, 0) == SDX_OK);
  CHECK(stats.decode_tokens == 0);

  sdx_session_destroy(s);
  sdx_model_destroy(model);
  CHECK(sdx_runtime_stats(rt, &stats, 0) == SDX_OK);
  CHECK(stats.resident_bytes == 0);
  sdx_runtime_destroy(rt);
}
