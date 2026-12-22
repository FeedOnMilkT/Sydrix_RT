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

// Picks one token from a row of logits. Order: allowed-mask -> repetition penalty (HF style,
// once per distinct token in `history`) -> greedy argmax, or temperature -> top-k -> top-p ->
// min-p -> draw with a splitmix64 stream seeded by `seed`.
//
// P1 runs this on the CPU over the logits in shared memory (zero copy); moving it onto the GPU
// is P2 work. All scratch is allocated in the constructor: sample() never allocates.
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
