#include "sampling/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace sydrix::sampling {

namespace {

constexpr float kMasked = -std::numeric_limits<float>::infinity();
// Candidates further than this below the best logit (after temperature) have probability
// < e^-40 each and are dropped before sorting; their total mass is < 1e-11 for any vocabulary
// we support, so top-p / min-p results are unaffected in practice.
constexpr float kLogitWindow = 40.0F;

uint64_t splitmix64(uint64_t& state) {
  uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

double uniform01(uint64_t& state) {
  return static_cast<double>(splitmix64(state) >> 11) * 0x1.0p-53;  // [0, 1)
}

}  // namespace

uint64_t step_seed(uint64_t seed, uint64_t position) {
  uint64_t state = seed ^ (position * 0xD1B54A32D192ED03ULL);
  return splitmix64(state);
}

double step_uniform(uint64_t seed, uint64_t position) {
  uint64_t state = step_seed(seed, position);
  return uniform01(state);
}

Status validate(const SamplingParams& p) {
  if (!(p.temperature >= 0.0F) || !std::isfinite(p.temperature)) {
    return {Code::kInvalidArgument, "sampling: temperature must be >= 0"};
  }
  if (!(p.top_p > 0.0F && p.top_p <= 1.0F)) {
    return {Code::kInvalidArgument, "sampling: top_p must be in (0, 1]"};
  }
  if (!(p.min_p >= 0.0F && p.min_p <= 1.0F)) {
    return {Code::kInvalidArgument, "sampling: min_p must be in [0, 1]"};
  }
  if (!(p.repetition_penalty > 0.0F) || !std::isfinite(p.repetition_penalty)) {
    return {Code::kInvalidArgument, "sampling: repetition_penalty must be > 0"};
  }
  return Status::ok();
}

Sampler::Sampler(uint32_t vocab_size)
    : vocab_(vocab_size),
      candidates_(vocab_size),
      probs_(vocab_size),
      seen_((vocab_size + 31) / 32, 0U) {}

Result<int32_t> Sampler::sample(std::span<float> logits, const SamplingParams& p,
                                std::span<const uint32_t> mask, std::span<const int32_t> history) {
  if (logits.size() != vocab_) {
    return Status(Code::kInternal, "sampler: logits size mismatch");
  }
  if (auto st = validate(p); !st.is_ok()) {
    return st;
  }
  if (!mask.empty()) {
    if (mask.size() != seen_.size()) {
      return Status(Code::kInvalidArgument, "allowed_mask must have ceil(vocab_size / 32) words");
    }
    for (uint32_t t = 0; t < vocab_; ++t) {
      if ((mask[t / 32] >> (t % 32) & 1U) == 0) {
        logits[t] = kMasked;
      }
    }
  }
  if (p.repetition_penalty != 1.0F) {
    for (const int32_t t : history) {
      const auto u = static_cast<uint32_t>(t);
      if (u >= vocab_ || (seen_[u / 32] >> (u % 32) & 1U) != 0) {
        continue;
      }
      seen_[u / 32] |= 1U << (u % 32);
      float& l = logits[u];
      l = l > 0.0F ? l / p.repetition_penalty : l * p.repetition_penalty;
    }
    for (const int32_t t : history) {  // clear only the bits we set
      const auto u = static_cast<uint32_t>(t);
      if (u < vocab_) {
        seen_[u / 32] = 0;
      }
    }
  }

  // Argmax (first index wins ties, like torch.argmax).
  uint32_t best = 0;
  for (uint32_t t = 1; t < vocab_; ++t) {
    if (logits[t] > logits[best]) {
      best = t;
    }
  }
  if (logits[best] == kMasked) {
    return Status(Code::kInvalidArgument, "allowed_mask excludes every token");
  }
  if (p.temperature == 0.0F) {
    return static_cast<int32_t>(best);
  }

  const float inv_t = 1.0F / p.temperature;
  const float top = logits[best] * inv_t;
  size_t n = 0;
  for (uint32_t t = 0; t < vocab_; ++t) {
    if (logits[t] != kMasked && logits[t] * inv_t >= top - kLogitWindow) {
      candidates_[n++] = static_cast<int32_t>(t);
    }
  }
  auto by_logit = [&](int32_t x, int32_t y) {
    return logits[static_cast<size_t>(x)] > logits[static_cast<size_t>(y)] ||
           (logits[static_cast<size_t>(x)] == logits[static_cast<size_t>(y)] && x < y);
  };
  const auto first = candidates_.begin();
  if (p.top_k > 0 && p.top_k < n) {
    std::nth_element(first, first + p.top_k, first + static_cast<std::ptrdiff_t>(n), by_logit);
    n = p.top_k;
  }
  std::sort(first, first + static_cast<std::ptrdiff_t>(n), by_logit);

  double total = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const auto e =
        std::exp(static_cast<double>(logits[static_cast<size_t>(candidates_[i])]) * inv_t -
                 static_cast<double>(top));
    probs_[i] = static_cast<float>(e);
    total += e;
  }
  if (p.top_p < 1.0F) {
    double cum = 0.0;
    size_t keep = n;
    for (size_t i = 0; i < n; ++i) {
      cum += probs_[i] / total;
      if (cum >= p.top_p) {
        keep = i + 1;
        break;
      }
    }
    n = keep;
  }
  if (p.min_p > 0.0F) {
    const float threshold = p.min_p * probs_[0];  // probs_[0] is the largest
    size_t keep = 1;
    while (keep < n && probs_[keep] >= threshold) {
      ++keep;
    }
    n = keep;
  }
  total = 0.0;
  for (size_t i = 0; i < n; ++i) {
    total += probs_[i];
  }

  uint64_t state = p.seed;
  const double r = uniform01(state) * total;
  double acc = 0.0;
  for (size_t i = 0; i < n; ++i) {
    acc += probs_[i];
    if (r < acc) {
      return candidates_[i];
    }
  }
  return candidates_[n - 1];
}

}  // namespace sydrix::sampling
