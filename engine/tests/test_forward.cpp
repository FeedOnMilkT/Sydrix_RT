// P1.4/P1.5 on synthetic models: GPU forward vs the CPU fp32 reference for every kernel variant,
// KV-cache consistency, session semantics and the zero-allocation decode loop.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "backends/metal/ops_latent.hpp"
#include "blocks/ffn/moe.hpp"
#include "reference/ref_forward.hpp"
#include "support/compare.hpp"
#include "support/engine_fixture.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::Code;
using sydrix::format::SdxDtype;
using sydrix::test::argmax;
using sydrix::test::CollectTap;
using sydrix::test::load_tiny;
using sydrix::test::make_session;
using sydrix::test::TinyConfig;
using sydrix::test::token_seq;

// The token with the highest logit is that of the reference, or so close to it there that rounding
// decides: random models have many near ties.
bool same_choice(std::span<const float> got, std::span<const float> want) {
  double squares = 0.0;
  for (const float v : want) {
    squares += static_cast<double>(v) * v;
  }
  const double rms = std::sqrt(squares / static_cast<double>(want.size()));
  return want[static_cast<size_t>(argmax(want))] - want[static_cast<size_t>(argmax(got))] <=
         0.02 * rms;
}

// By how much each token's experts were chosen, in the layer where that was the closest. The scores
// are in 0 ... 1; below kRouteTie the rounding of the layers before can decide, and what is left of
// such a token has other experts.
constexpr double kRouteTie = 2e-3;
std::vector<double> closest_choices(const sydrix::runtime::ExecutionPlan& plan,
                                    std::span<const uint8_t> file,
                                    const sydrix::test::RefOutput& ref, size_t n_tokens) {
  std::vector<double> closest(n_tokens, std::numeric_limits<double>::infinity());
  for (size_t li = 0; li < plan.layers.size(); ++li) {
    if (plan.layers[li].ffn == nullptr ||
        plan.layers[li].ffn->kind() != sydrix::blocks::MoeBlock::kKind) {
      continue;
    }
    auto x = ref.taps.at(li == 0 ? "embd" : "layers." + std::to_string(li - 1) + ".out");
    if (plan.layers[li].mixer != nullptr) {  // else the FFN reads what the layer before left
      std::ranges::transform(x, ref.taps.at("layers." + std::to_string(li) + ".attn_out"),
                             x.begin(), std::plus<>());
    }
    std::ranges::transform(sydrix::test::route_margins(plan, file.data(), li, x), closest,
                           closest.begin(), [](double a, double b) { return std::min(a, b); });
  }
  return closest;
}

// Taps (single chunk) and all-row logits (several chunks) against the CPU reference; `chunks` are
// the sizes of the chunks of the second part, at most 512.
void check_against_reference(const TinyConfig& c, const std::string& name,
                             const sydrix::format::Schedule& schedule = {}, size_t n_tokens = 37,
                             const std::vector<uint32_t>& chunks = {8U, 4U, 3U, 2U, 1U}) {
  auto fx = load_tiny(c, name, schedule);
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto& plan = fx->model->plan();
  const auto max_context = static_cast<uint32_t>(std::max<size_t>(128, n_tokens));
  const auto tokens = token_seq(n_tokens, c.vocab, static_cast<uint32_t>(c.seed));
  const auto ref = sydrix::test::ref_forward(plan, fx->file.data(), tokens, true);

  // 1. One chunk with taps: every intermediate activation.
  auto s = make_session(*fx->model, max_context);
  REQUIRE(s != nullptr);
  CollectTap tap;
  s->set_tap(&tap);
  const size_t tapped = std::min<size_t>(tokens.size(), 64);  // more would be another chunk
  CHECK(s->prefill(std::span(tokens).first(tapped)).is_ok());
  double worst = 1.0;
  std::string worst_name;
  for (const auto& [tap_name, want] : ref.taps) {
    if (tap.taps.count(tap_name) == 0) {
      std::fprintf(stderr, "  missing tap %s\n", tap_name.c_str());
      CHECK(false);
      continue;
    }
    auto ref_rows = std::span<const float>(want).first(tapped * c.hidden);
    if (tap_name == "output_norm") {  // normal prefill normalises the last row only
      ref_rows = ref_rows.last(c.hidden);
    }
    const double cos = sydrix::test::min_row_cosine(tap.taps[tap_name], ref_rows, c.hidden);
    if (cos < worst) {  // min_row_cosine never returns NaN, so a failing row cannot be skipped
      worst = cos;
      worst_name = tap_name;
    }
  }
  std::fprintf(stderr, "  [%s] worst tap cosine %.7f (%s)\n", name.c_str(), worst,
               worst_name.c_str());
  CHECK(worst >= 0.9999);
  const auto last = s->pending_logits();
  const std::span<const float> ref_last(ref.logits.data() + (tapped - 1) * c.vocab, c.vocab);
  CHECK(sydrix::test::cosine(last, ref_last) >= 0.9999);
  CHECK(same_choice(last, ref_last));

  // 2. Teacher-forced logits in chunks of 8, and of 4 to 1 tokens as in decode (half inputs), up
  // to a token that got other experts because of a tie: the later ones read what it left behind.
  const auto closest = closest_choices(plan, fx->file, ref, tokens.size());
  for (const uint32_t rows_per_chunk : chunks) {
    auto tf = make_session(*fx->model, max_context, 512, rows_per_chunk);
    REQUIRE(tf != nullptr);
    double worst_logits = 1.0;
    size_t agree = 0;
    size_t same = 0;
    size_t compared = 0;
    bool tied = false;
    CHECK(tf->prefill_all_logits(tokens, [&](size_t first, uint32_t rows, const float* logits) {
              for (uint32_t r = 0; r < rows && !tied; ++r) {
                const size_t vocab = c.vocab;
                const std::span<const float> got(logits + r * vocab, vocab);
                const std::span<const float> want(ref.logits.data() + (first + r) * vocab, vocab);
                const double cos = sydrix::test::cosine(got, want);
                tied = cos < 0.9999 && closest[first + r] < kRouteTie;
                if (tied) {
                  break;
                }
                compared += 1;
                worst_logits = std::min(worst_logits, cos);
                agree += argmax(got) == argmax(want) ? 1 : 0;
                same += same_choice(got, want) ? 1 : 0;
              }
            }).is_ok());
    std::fprintf(stderr, "  [%s] logits by %u tokens: worst cosine %.7f, top-1 %zu/%zu\n",
                 name.c_str(), rows_per_chunk, worst_logits, agree, compared);
    CHECK(worst_logits >= 0.9999);
    CHECK(same == compared);
    CHECK(compared >= tokens.size() / 2);
    CHECK(tf->n_tokens() == tokens.size());
  }
}

// Chunks of the recurrent mixers: 8 tokens make a block, so these end below it, on it and above it
// (7, 8, 9), and in the middle of one with another chunk behind (5, 13 = 8 + 5, 9 = 8 + 1), which
// goes on from the state and the convolutions' inputs that the one before left.
const std::vector<uint32_t> kBlockChunks = {8U, 4U, 3U, 2U, 1U, 13U, 5U, 7U, 9U};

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

TEST_CASE("forward: mixture of experts vs CPU reference, both expert paths, every dtype") {
  struct Case {
    SdxDtype matrix, down;
    uint32_t n_experts, top_k;
    bool norm_topk;
    uint32_t inter = 256;  // == hidden
    uint32_t groups = 0;
    uint32_t n_shared = 0;
  };
  for (const auto& k : {Case{SdxDtype::kQ4K, SdxDtype::kQ5_0, 8, 2, true},
                        Case{SdxDtype::kQ4K, SdxDtype::kQ8_0, 64, 8, true, 96},
                        Case{SdxDtype::kQ8_0, SdxDtype::kQ8_0, 5, 3, false},
                        Case{SdxDtype::kQ5_0, SdxDtype::kQ4K, 16, 1, true, 512},
                        Case{SdxDtype::kQ6K, SdxDtype::kQ6K, 4, 4, true},
                        Case{SdxDtype::kF16, SdxDtype::kF16, 8, 2, false},
                        Case{SdxDtype::kQ4K, SdxDtype::kQ8_0, 10, 3, true, 96, 0, 2},
                        Case{SdxDtype::kQ4K, SdxDtype::kQ6K, 128, 8, true, 256, 8, 1},
                        Case{SdxDtype::kQ4K, SdxDtype::kQ4K, 12, 3, false, 256, 3, 1}}) {
    for (const bool sorted : {false, true}) {
      TinyConfig c = k_quant_config();
      c.intermediate = k.inter;
      c.matrix_dtype = k.matrix;
      c.down_dtype = k.down;
      c.n_experts = k.n_experts;
      c.top_k = k.top_k;
      c.norm_topk = k.norm_topk;
      c.expert_groups = k.groups;
      c.n_shared = k.n_shared;
      // A seed without near ties between the last expert chosen and the next one: rounding may pick
      // either, and in a random model that shows in the logits.
      c.seed = 30;
      sydrix::format::Schedule schedule;
      schedule.add("matmul", {{"gemm_min_rows", sorted ? 1 : 100000}});
      schedule.set("moe", "sort_min_rows", sorted ? 1 : 100000);
      check_against_reference(
          c, "fwd_moe_" + std::to_string(k.n_experts) + (sorted ? "_gemm" : "_gemv") + ".sdx",
          schedule);
    }
  }
}

TEST_CASE("forward: sliding windows and a YaRN layer vs CPU reference") {
  for (const uint32_t window : {1U, 5U, 13U, 16U, 36U, 200U}) {
    TinyConfig c = k_quant_config();
    c.rope = "neox";
    c.n_layers = 3;
    c.window = window;
    c.seed = 31;
    check_against_reference(c, "fwd_window" + std::to_string(window) + ".sdx");
  }
}

TEST_CASE("forward: Kimi delta attention vs CPU reference") {
  // Chunks of one and two tokens are shorter than what the convolutions look back at.
  TinyConfig c;
  c.mixers = {"kda"};
  c.seed = 41;
  check_against_reference(c, "fwd_kda.sdx", {}, 37, kBlockChunks);
  TinyConfig k = k_quant_config();
  k.matrix_dtype = SdxDtype::kQ4K;
  k.mixers = {"kda"};
  k.norm_offset = 1.0F;  // the norm of the output stays plain: it has an offset of its own
  k.n_heads = 8;
  k.context_length = 512;
  k.seed = 42;
  check_against_reference(k, "fwd_kda_q4k.sdx", {}, 300, kBlockChunks);
}

TEST_CASE("forward: gated delta nets and Mamba-2 vs CPU reference") {
  uint32_t seed = 80;
  for (const char* mixer : {"gated_delta_net", "mamba2"}) {
    TinyConfig c;
    c.mixers = {mixer};
    c.seed = seed++;
    check_against_reference(c, std::string("fwd_") + mixer + ".sdx", {}, 37, kBlockChunks);
    TinyConfig k = k_quant_config();
    k.matrix_dtype = SdxDtype::kQ5K;
    k.mixers = {mixer};
    k.bias = !c.bias;      // of the convolutions of Mamba-2
    k.norm_offset = 1.0F;  // of the norms of the layers, not of the one of the output (plain) ...
    k.o_norm_offset = std::string(mixer) == "mamba2" ? 0.5F : 0.0F;  // ... or with its own
    k.n_heads = 8;
    k.context_length = 512;
    k.seed = seed++;
    check_against_reference(k, std::string("fwd_") + mixer + "_q5k.sdx", {}, 300, kBlockChunks);
  }
}

TEST_CASE("forward: a delta net over more blocks of tokens than one group holds") {
  // 32 heads: DeltaNetSpec::blocks_per_group() is 30, 240 tokens, so that chunks of 250 and 500
  // are 240 and 10, and 240, 240 and 20: the state, the convolutions' inputs and the blocks'
  // scratch go from one group to the next.
  uint32_t seed = 100;
  for (const char* mixer : {"kda", "gated_delta_net"}) {
    TinyConfig c;
    c.mixers = {mixer};
    c.n_heads = 32;
    c.context_length = 1024;
    c.seed = seed++;
    check_against_reference(c, std::string("fwd_groups_") + mixer + ".sdx", {}, 500, {500, 250});
  }
}

TEST_CASE("forward: attention with an output gate vs CPU reference") {
  // Wide heads of which a quarter rotates, with and without a bias, which the gate has, too.
  for (const bool bias : {false, true}) {
    TinyConfig c = k_quant_config();
    c.output_gate = true;
    c.rope = "neox";
    c.head_dim = 256;
    c.rotary_dim = 64;
    c.bias = bias;
    c.seed = 90;
    check_against_reference(c, bias ? "fwd_gate_bias.sdx" : "fwd_gate.sdx");
  }
}

TEST_CASE("forward: FFNs without a gate vs CPU reference") {
  TinyConfig c;
  c.ffn_gate = false;
  c.seed = 92;
  check_against_reference(c, "fwd_relu2.sdx");
}

TEST_CASE("forward: a hybrid with a sub-block per layer vs CPU reference") {
  TinyConfig c = k_quant_config();
  c.mixers = {"mamba2", "gqa", "gated_delta_net"};
  c.layer_parts = {"mixer", "ffn", "mixer", "mixer", "ffn"};
  c.n_layers = 7;
  c.rope = "none";
  c.ffn_gate = false;
  c.seed = 93;
  check_against_reference(c, "fwd_hybrid_parts.sdx", {}, 37, kBlockChunks);
}

TEST_CASE("forward: gated latent attention vs CPU reference") {
  for (const char* rope : {"gptj", "neox"}) {
    // 4 and 16 heads: one token fills a part of a tile, or a whole one. Enough tokens for several
    // steps through the keys, which passes of few tokens cut into slices.
    for (const uint32_t heads : {4U, 16U}) {
      TinyConfig c = heads == 4 ? TinyConfig{} : k_quant_config();
      c.matrix_dtype = heads == 4 ? SdxDtype::kQ8_0 : SdxDtype::kQ4K;
      c.mixers = {"gated_mla"};
      c.rope = rope;
      c.n_heads = heads;
      c.context_length = 1024;
      c.seed = 43 + heads;
      const std::string name = "fwd_mla_" + std::string(rope) + std::to_string(heads);
      check_against_reference(c, name + ".sdx");
      check_against_reference(c, name + "_long.sdx", {}, 300);
    }
  }
}

TEST_CASE("forward: latent attention with unfolded keys agrees with the other way, slab by slab") {
  const sydrix::backends::metal::LatentSpec spec{.n_heads = 16,
                                                 .q_rank = sydrix::test::kTinyQRank,
                                                 .kv_rank = sydrix::test::kTinyKvRank,
                                                 .nope_dim = sydrix::test::kTinyNopeDim,
                                                 .v_dim = sydrix::test::kTinyVDim,
                                                 .rotary_dim = sydrix::test::kTinyLatentRotary};
  // One slab, one and a part of the next, and more. The first way is the one that the test above
  // compares with the CPU, for few tokens.
  constexpr uint32_t kFew = 64;
  const uint32_t lengths[] = {900, 1300, 2500};
  REQUIRE(!spec.unfolds(kFew, lengths[2]));
  TinyConfig c = k_quant_config();
  c.matrix_dtype = SdxDtype::kQ4K;
  c.mixers = {"gated_mla"};
  c.n_heads = spec.n_heads;
  c.context_length = 4096;
  c.seed = 61;
  auto fx = load_tiny(c, "fwd_mla_slabs.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto tokens = token_seq(lengths[2], c.vocab, 62);
  auto few = make_session(*fx->model, 4096, 1024, kFew);
  auto many = make_session(*fx->model, 4096, 1024);
  REQUIRE(few && many);
  uint32_t at = 0;
  for (const uint32_t end : lengths) {
    const auto next = std::span<const int32_t>(tokens).subspan(at, end - at);
    CHECK(spec.unfolds(end - at, at));
    REQUIRE(few->prefill(next).is_ok());
    REQUIRE(many->prefill(next).is_ok());
    const double cos = sydrix::test::cosine(few->pending_logits(), many->pending_logits());
    std::fprintf(stderr, "  %u tokens: cosine %.7f\n", end, cos);
    CHECK(cos >= 0.99999);
    CHECK(same_choice(many->pending_logits(), few->pending_logits()));
    at = end;
  }
}

TEST_CASE("forward: recurrent, latent and ordinary attention in one model vs CPU reference") {
  TinyConfig c = k_quant_config();
  c.matrix_dtype = SdxDtype::kQ4K;
  c.mixers = {"kda", "gated_mla", "gqa"};
  c.n_layers = 4;
  c.n_experts = 16;
  c.top_k = 4;
  c.expert_groups = 4;
  c.n_shared = 1;
  c.intermediate = 256;
  c.seed = 48;
  check_against_reference(c, "fwd_hybrid.sdx");
}

// Mixers and FFNs in any order, as in a model whose layers hold one of the two: two mixers or two
// FFNs in a row, an FFN first, a mixer last (nothing then trims the last FFN to one row).
TEST_CASE("forward: layers with only a mixer or only an FFN vs CPU reference") {
  using Parts = std::vector<std::string>;
  struct Case {
    const char* name;
    Parts parts;
    std::vector<std::string> mixers;
    uint32_t n_experts;
  };
  const Parts mixer_first = {"mixer", "ffn", "mixer", "mixer", "both"};
  const Parts ffn_first = {"ffn", "mixer", "ffn", "ffn", "mixer"};
  uint32_t seed = 60;
  for (const auto& k :
       {Case{"gqa", mixer_first, {"gqa"}, 0}, Case{"gqa_ffn_first", ffn_first, {"gqa"}, 0},
        Case{"kda", mixer_first, {"kda", "gqa"}, 0},
        Case{"kda_ffn_first", ffn_first, {"gqa", "kda"}, 0},
        Case{"moe", ffn_first, {"gqa", "kda"}, 8}}) {
    TinyConfig c;
    c.n_layers = 5;
    c.layer_parts = k.parts;
    c.mixers = k.mixers;
    c.n_experts = k.n_experts;
    c.seed = seed++;
    check_against_reference(c, std::string("fwd_parts_") + k.name + ".sdx");
  }
}

// What the last FFN skips (all rows but the one the head reads) is not what a last mixer may skip.
TEST_CASE("forward: prefill logits of layers with one Block match all-row evaluation") {
  for (const char* last : {"ffn", "mixer"}) {
    TinyConfig c;
    c.n_layers = 4;
    c.mixers = {"kda", "gqa"};
    c.layer_parts = {"mixer", "ffn", "both", last};
    c.seed = 70;
    auto fx = load_tiny(c, std::string("last_row_") + last + ".sdx");
    if (!fx) {
      SKIP("GPU runtime / metallib unavailable");
    }
    const auto tokens = token_seq(40, c.vocab, 29);
    const std::span<const int32_t> all(tokens);
    for (const size_t n : {1, 9, 40}) {
      auto one = make_session(*fx->model, 64);
      auto every = make_session(*fx->model, 64, 512, 64);
      REQUIRE(one != nullptr && every != nullptr);
      CHECK(one->prefill(all.first(n)).is_ok());
      std::vector<float> want;
      CHECK(every
                ->prefill_all_logits(all.first(n),
                                     [&](size_t, uint32_t rows, const float* l) {
                                       want.assign(l + static_cast<size_t>(rows - 1) * c.vocab,
                                                   l + static_cast<size_t>(rows) * c.vocab);
                                     })
                .is_ok());
      CHECK(sydrix::test::max_abs_diff(one->pending_logits(), want) < 5e-3F);
    }
  }
}

TEST_CASE("forward: a tap sees which experts a mixture chose") {
  struct Tap final : sydrix::runtime::ForwardTap {
    void on_tensor(std::string_view, const float*, uint32_t, uint32_t) override {}
    void on_routes(std::span<const uint32_t> chosen, uint32_t per_token, uint32_t n) override {
      ++calls;
      CHECK(per_token == 5);
      CHECK(n == 17);
      CHECK(chosen.size() % per_token == 0);
      rows += chosen.size() / per_token;
      for (size_t at = 0; at + per_token <= chosen.size(); at += per_token) {
        const auto token = chosen.subspan(at, per_token);
        CHECK(token[4] == 16);  // the shared one
        std::set<uint32_t> experts(token.begin(), token.end() - 1);
        std::set<uint32_t> groups;
        for (const uint32_t e : experts) {
          groups.insert(e / 4);
        }
        CHECK(experts.size() == 4 && *experts.rbegin() < 16);
        CHECK(groups.size() <= 2);
      }
    }
    size_t calls = 0, rows = 0;
  };
  TinyConfig c;
  c.n_experts = 16;
  c.top_k = 4;
  c.expert_groups = 4;  // of which two may be used
  c.n_shared = 1;
  auto fx = load_tiny(c, "tap_routes.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  for (const size_t n : {3U, 60U}) {  // expert by expert, and sorted
    auto s = make_session(*fx->model, 128);
    REQUIRE(s != nullptr);
    Tap tap;
    s->set_tap(&tap);
    CHECK(s->prefill(token_seq(n, c.vocab, 7)).is_ok());
    CHECK(tap.calls == c.n_layers);
    CHECK(tap.rows == n * c.n_layers);
  }
}

TEST_CASE("forward: prefill logits match the last row of all-row evaluation") {
  // prefill() runs the last FFN on the last row only.
  TinyConfig c;
  auto fx = load_tiny(c, "last_row.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto tokens = token_seq(60, c.vocab, 23);
  const std::span<const int32_t> all(tokens);
  for (const size_t n : {2, 9, 40, 60}) {
    auto last = make_session(*fx->model, 64);
    auto every =
        make_session(*fx->model, 64, 512, 64);  // one chunk: same kernels up to the last FFN
    REQUIRE(last != nullptr && every != nullptr);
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
    const float max_diff = sydrix::test::max_abs_diff(got, want);
    // The last FFN and the head see one row here and n there, so GEMV (f32 weights) is compared
    // with GEMM (half weights), about 1e-3 apart; logits of a wrong row differ by about 1.
    CHECK(max_diff < 5e-3F);
  }
}

TEST_CASE("attention: decode kernel matches the prefill kernel over long contexts") {
  // Head widths on both code paths of k_attention_decode, GQA and MQA; depths around the points
  // where the simdgroup count changes and past its maximum; every query count it serves. Then a
  // single token again with the matrix kernel, which takes up to 8 query heads of a KV head
  // together: 5, 8, 9, and windows that begin within a block of keys.
  struct Shape {
    uint32_t head_dim, n_heads, n_kv_heads, window;
  };
  for (const auto& shape : {Shape{32, 4, 2, 0}, Shape{64, 4, 1, 0}, Shape{128, 4, 2, 0},
                            Shape{256, 2, 2, 0}, Shape{128, 4, 2, 131}, Shape{128, 5, 1, 0},
                            Shape{128, 8, 1, 131}, Shape{256, 8, 2, 0}, Shape{128, 9, 1, 0}}) {
    TinyConfig c;
    c.head_dim = shape.head_dim;
    c.n_heads = shape.n_heads;
    c.n_kv_heads = shape.n_kv_heads;
    c.context_length = 1024;
    c.window = shape.window;
    c.rotary_dim = shape.window != 0 ? shape.head_dim : 16;
    const auto tokens = token_seq(900, c.vocab, 5);
    const std::span<const int32_t> all(tokens);

    // The prefill kernel, for every position. Eight tokens at a time: passes of one or two always
    // take the decode kernel, with half inputs.
    sydrix::format::Schedule schedule;
    schedule.set("attention", "decode_max_rows", 0);
    auto reference = load_tiny(c, "attn_decode.sdx", schedule);
    if (!reference) {
      SKIP("GPU runtime / metallib unavailable");
    }
    auto whole = make_session(*reference->model, 1024, 512, 8);
    REQUIRE(whole != nullptr);
    std::vector<float> want(tokens.size() * c.vocab);
    CHECK(whole
              ->prefill_all_logits(all,
                                   [&](size_t first, uint32_t rows, const float* l) {
                                     std::copy_n(l, size_t{rows} * c.vocab,
                                                 want.begin() + first * c.vocab);
                                   })
              .is_ok());

    schedule.set("attention", "decode_max_rows", 8);
    for (const bool matrix : {false, true}) {
      schedule.set("attention", "matrix_min_keys", matrix ? 1 : 100000);
      auto fx = load_tiny(c, "attn_decode.sdx", schedule);
      REQUIRE(fx != nullptr);
      auto s = make_session(*fx->model, 1024);
      REQUIRE(s != nullptr);
      float max_diff = 0.0F;
      size_t at = 0;
      // The first step takes 3 tokens: a gap of 5 or more after it, as passes of 3 or 4 take half
      // inputs as well and would add their rounding to the cache.
      for (const size_t depth : {0, 8, 127, 130, 511, 850}) {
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
          const std::span<const float> row(want.data() + (at - 1) * c.vocab, c.vocab);
          max_diff = std::max(max_diff, sydrix::test::max_abs_diff(s->pending_logits(), row));
        }
      }
      std::fprintf(stderr, "  %u heads of %u dims, %u KV heads%s: max |logit diff| %.2e\n",
                   shape.n_heads, shape.head_dim, shape.n_kv_heads, matrix ? ", matrix kernel" : "",
                   static_cast<double>(max_diff));
      // Rounding to half (weights in GEMM, inputs in decode) gives up to 4e-3; a wrong key about 1.
      CHECK(max_diff < 5e-3F);
    }
  }
}

TEST_CASE("attention: matrix prefill kernel matches the per-token kernel") {
  // Chunks around the 32-query and 128-key block edges, deep contexts, GQA and MQA, and a cache
  // whose end is not a multiple of 8 (where the op must fall back to k_attention).
  // A window below, inside and above a 128-key block; 0 = none.
  for (const auto& [n_kv_heads, window] :
       {std::pair{1U, 0U}, std::pair{2U, 0U}, std::pair{4U, 0U}, std::pair{2U, 45U},
        std::pair{2U, 128U}, std::pair{4U, 333U}}) {
    TinyConfig c;
    c.window = window;
    c.head_dim = 128;
    c.rotary_dim = window != 0 ? 128 : 16;
    c.n_heads = 4;
    c.n_kv_heads = n_kv_heads;
    c.context_length = 1024;
    std::vector<std::vector<float>> logits[2];
    for (const bool matrix : {false, true}) {
      sydrix::format::Schedule schedule;
      schedule.set("attention", "prefill_min_rows", matrix ? 9 : 100000);
      auto fx = load_tiny(c, "attn_prefill.sdx", schedule);
      if (!fx) {
        SKIP("GPU runtime / metallib unavailable");
      }
      auto s = make_session(*fx->model, 1021, 512, 300);
      REQUIRE(s != nullptr);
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
    float max_diff = logits[0].size() == logits[1].size() ? 0.0F : INFINITY;
    for (size_t i = 0; i < logits[0].size() && i < logits[1].size(); ++i) {
      max_diff = std::max(max_diff, sydrix::test::max_abs_diff(logits[0][i], logits[1][i]));
    }
    std::fprintf(stderr, "  %u kv heads, window %u: max |logit diff| %.2e over 1021 rows\n",
                 n_kv_heads, window, static_cast<double>(max_diff));
    CHECK(max_diff < 5e-3F);
  }
}

TEST_CASE("session: incremental KV cache matches one-shot prefill") {
  TinyConfig c;
  c.rope = "neox";
  c.rotary_dim = 32;
  // Keep every chunk size on exact matmul kernels: k_gemm rounds weights to half, and passes of up
  // to four tokens their inputs, which would drown the cache errors this test looks for.
  sydrix::format::Schedule schedule;
  schedule.add("matmul", {{"gemm_min_rows", 100000}});
  auto fx = load_tiny(c, "kv_tiny.sdx", schedule);
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto tokens = token_seq(70, c.vocab, 5);
  auto whole = make_session(*fx->model, 128);
  CHECK(whole->prefill(tokens).is_ok());
  const std::vector<float> want(whole->pending_logits().begin(), whole->pending_logits().end());

  // Chunk size 16 with a ragged split, then five tokens at a time (the decode attention kernel;
  // passes of up to four take their inputs as half).
  auto parts = make_session(*fx->model, 128, 16);
  const std::span<const int32_t> all(tokens);
  CHECK(parts->prefill(all.first(45)).is_ok());
  for (size_t i = 45; i < tokens.size(); i += 5) {
    CHECK(parts->prefill(all.subspan(i, 5)).is_ok());
  }
  const auto got = parts->pending_logits();
  const float max_diff = sydrix::test::max_abs_diff(got, want);
  std::fprintf(stderr, "  incremental vs one-shot max |dlogit| %.3g\n", max_diff);
  CHECK(max_diff < 1e-3F);
}

TEST_CASE("session: truncate, context limit and argument errors") {
  TinyConfig c;
  auto fx = load_tiny(c, "sess_tiny.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto tokens = token_seq(12, c.vocab, 9);
  const auto ref = sydrix::test::ref_forward(fx->model->plan(), fx->file.data(), tokens, false);
  auto s = make_session(*fx->model, 16);
  const sydrix::sampling::SamplingParams greedy;

  CHECK(s->decode(greedy, {}).status().code() == Code::kInvalidArgument);  // nothing prefilled
  CHECK(s->prefill(tokens).is_ok());
  // Truncate to 6 tokens: the next greedy token is the argmax at position 5.
  CHECK(s->truncate(6).is_ok());
  CHECK(s->pending_logits().empty());
  const auto t = s->decode(greedy, {});
  REQUIRE(t.is_ok());
  CHECK(t.value() == argmax(std::span<const float>(ref.logits.data() + 5 * c.vocab, c.vocab)));
  CHECK(s->n_tokens() == 7);
  CHECK(s->truncate(8).status().code() == Code::kInvalidArgument);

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
    REQUIRE(t.is_ok());
    seen.push_back(t.value());
  }
  std::sort(seen.begin(), seen.end());
  seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
  CHECK(seen.size() > 50);  // 64 draws from 1024 equally likely tokens
}

TEST_CASE("session: decode loop performs no heap allocation") {
  TinyConfig c;
  auto fx = load_tiny(c, "alloc_tiny.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto s = make_session(*fx->model, 128);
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
