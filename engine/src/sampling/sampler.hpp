#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "core/status.hpp"

namespace sydrix::sampling {

// Same fields and defaults as sdx_sampling (c-abi.md §4.4).
struct SamplingParams {
  float temperature = 0.0F;  // 0 = greedy
  float top_p = 1.0F;
  uint32_t top_k = 0;
  float min_p = 0.0F;
  float repetition_penalty = 1.0F;
  uint64_t seed = 0;
};

Status validate(const SamplingParams& params);

// Seed of the draw at context position `position` for a request seeded with `seed`.
uint64_t step_seed(uint64_t seed, uint64_t position);

// The uniform draw in [0, 1) the sampler makes at context position `position` (its first random
// number from step_seed). The GPU sampler gets it as a parameter, so both share one stream.
double step_uniform(uint64_t seed, uint64_t position);

// Largest top_k the GPU sampler handles (SDX_SAMPLE_MAX_K in sdx_shared.h).
inline constexpr uint32_t kGpuMaxTopK = 64;

// Whether the GPU sampler can draw with `params`: greedy, or temperature sampling with top_k in
// [1, kGpuMaxTopK]; any repetition penalty needs the CPU sampler.
inline bool gpu_sampling_supported(const SamplingParams& params) {
  if (params.repetition_penalty != 1.0F) {
    return false;
  }
  return params.temperature == 0.0F || (params.top_k >= 1 && params.top_k <= kGpuMaxTopK);
}

// Picks one token from a row of logits. Order: allowed-mask -> repetition penalty (HF style,
// once per distinct token in `history`) -> greedy argmax, or temperature -> top-k -> top-p ->
// min-p -> draw with a splitmix64 stream seeded by `seed`.
//
// This is the reference implementation, on the CPU over the logits in shared memory (zero copy);
// Session::generate() draws on the GPU (k_sample.metal) whenever gpu_sampling_supported() and
// falls back to this otherwise. All scratch is allocated in the constructor: sample() never
// allocates.
class Sampler {
 public:
  explicit Sampler(uint32_t vocab_size);

  // `logits` is modified in place. mask: empty = unconstrained, otherwise ceil(vocab / 32) words,
  // bit (t % 32) of word (t / 32) set = token t allowed.
  Result<int32_t> sample(std::span<float> logits, const SamplingParams& params,
                         std::span<const uint32_t> mask, std::span<const int32_t> history);

 private:
  uint32_t vocab_;
  std::vector<int32_t> candidates_;
  std::vector<float> probs_;
  std::vector<uint32_t> seen_;  // bitmap for the repetition penalty
};

}  // namespace sydrix::sampling
