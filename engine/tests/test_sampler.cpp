// Sampler (CPU, P1): greedy, mask, penalty, truncation filters and seeded determinism.
#include <cmath>
#include <map>
#include <vector>

#include "sampling/sampler.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::sampling::Sampler;
using sydrix::sampling::SamplingParams;

std::vector<float> logits_fixture() { return {1.0F, 3.0F, 2.5F, -1.0F, 3.0F, 0.0F, 2.9F, 0.5F}; }

int32_t pick(Sampler& s, const SamplingParams& p, std::vector<uint32_t> mask = {},
             std::vector<int32_t> history = {}) {
  auto l = logits_fixture();
  auto r = s.sample(l, p, mask, history);
  return r.is_ok() ? r.value() : -1;
}

}  // namespace

TEST_CASE("sampler: greedy, ties, mask and repetition penalty") {
  Sampler s(8);
  const SamplingParams greedy;
  CHECK(pick(s, greedy) == 1);                 // first of the tied maxima, like torch.argmax
  CHECK(pick(s, greedy, {0b11101101U}) == 6);  // 1 and 4 masked out
  CHECK(pick(s, greedy, {0U}) == -1);          // everything masked

  SamplingParams pen;
  pen.repetition_penalty = 2.0F;
  // 1 and 4 seen (several times) -> 3.0 / 2 = 1.5 each, so 6 (2.9) wins.
  CHECK(pick(s, pen, {}, {1, 4, 4, 1, 1}) == 6);
  // Penalty state does not leak into the next call.
  CHECK(pick(s, greedy) == 1);
}

TEST_CASE("sampler: top-k 1 equals greedy; seeds are reproducible; filters bound the support") {
  Sampler s(8);
  SamplingParams p;
  p.temperature = 1.0F;
  p.top_k = 1;
  for (uint64_t seed = 0; seed < 20; ++seed) {
    p.seed = seed;
    CHECK(pick(s, p) == 1);
  }

  SamplingParams hot;
  hot.temperature = 2.0F;
  std::map<int32_t, int> counts;
  for (uint64_t seed = 0; seed < 2000; ++seed) {
    hot.seed = seed;
    const int32_t a = pick(s, hot);
    const int32_t b = pick(s, hot);
    CHECK(a == b);
    ++counts[a];
  }
  CHECK(counts.size() == 8);  // every token reachable at T=2

  // top_p 0.5 over sorted probs: only the strongest few survive.
  SamplingParams nucleus;
  nucleus.temperature = 1.0F;
  nucleus.top_p = 0.5F;
  std::map<int32_t, int> kept;
  for (uint64_t seed = 0; seed < 500; ++seed) {
    nucleus.seed = seed;
    ++kept[pick(s, nucleus)];
  }
  for (const auto& [tok, n] : kept) {
    CHECK(tok == 1 || tok == 4 || tok == 6);
  }

  // min_p 0.5: tokens below half the top probability are dropped (2.5 -> e^-0.5 = 0.61 kept,
  // 1.0 -> e^-2 dropped).
  SamplingParams minp;
  minp.temperature = 1.0F;
  minp.min_p = 0.5F;
  for (uint64_t seed = 0; seed < 500; ++seed) {
    minp.seed = seed;
    const auto t = pick(s, minp);
    CHECK(t == 1 || t == 2 || t == 4 || t == 6);
  }
}

TEST_CASE("sampler: parameter validation") {
  Sampler s(8);
  auto l = logits_fixture();
  SamplingParams bad;
  bad.temperature = -1.0F;
  CHECK(s.sample(l, bad, {}, {}).status().code() == sydrix::Code::kInvalidArgument);
  bad = {};
  bad.top_p = 1.5F;
  CHECK(s.sample(l, bad, {}, {}).status().code() == sydrix::Code::kInvalidArgument);
  bad = {};
  bad.repetition_penalty = 0.0F;
  CHECK(s.sample(l, bad, {}, {}).status().code() == sydrix::Code::kInvalidArgument);
  bad = {};
  const std::vector<uint32_t> two_words = {~0U, ~0U};
  CHECK(s.sample(l, bad, two_words, {}).status().code() == sydrix::Code::kInvalidArgument);
}
