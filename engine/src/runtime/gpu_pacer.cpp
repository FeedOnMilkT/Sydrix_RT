#include "runtime/gpu_pacer.hpp"

#include <algorithm>

namespace sydrix::runtime {

namespace {

constexpr uint32_t kFirstChunk = 64;
constexpr double kTargetFraction = 0.8;  // of the limit, leaves room for timing noise

double smoothed(double average, double sample) {
  return average == 0.0 ? sample : 0.7 * average + 0.3 * sample;
}

}  // namespace

GpuPacer::GpuPacer(uint32_t n_layers, uint32_t max_rows)
    : n_layers_(std::max(1U, n_layers)),
      max_rows_(max_rows),
      prefill_chunk_(std::min(kFirstChunk, max_rows)) {}

uint32_t GpuPacer::layers_per_cb(uint32_t rows, double budget_s) const {
  if (budget_s <= 0.0) {
    return 0;
  }
  const bool decode = rows == 1;
  const double layer_s = decode ? decode_layer_s_ : prefill_layer_tok_s_ * rows;
  if (layer_s > 0.0) {
    const auto layers = static_cast<uint32_t>(kTargetFraction * budget_s / layer_s);
    return layers >= n_layers_ ? 0U : std::max(1U, layers);
  }
  // Nothing measured yet. One layer per command buffer keeps the first prefill chunk of a 4B+
  // model under the limit; decode only needs splitting under a tight limit.
  if (decode) {
    return budget_s <= 0.01 && n_layers_ >= 8 ? 2U : 0U;
  }
  return n_layers_ >= 4 ? 1U : 0U;
}

bool GpuPacer::observe(uint32_t rows, const backends::metal::GpuTiming& timing, double budget_s) {
  if (timing.gpu_seconds > 0.0) {
    if (rows == 1) {
      decode_layer_s_ = smoothed(decode_layer_s_, timing.gpu_seconds / n_layers_);
    } else {
      prefill_layer_tok_s_ = smoothed(prefill_layer_tok_s_,
                                      timing.gpu_seconds / (static_cast<double>(n_layers_) * rows));
      if (budget_s > 0.0) {
        const auto safe_rows =
            static_cast<uint32_t>(std::max(1.0, kTargetFraction * budget_s / prefill_layer_tok_s_));
        prefill_chunk_ = std::max(1U, std::min({max_rows_, safe_rows, prefill_chunk_ * 2U}));
      }
    }
  }
  const bool far_over = budget_s > 0.0 && timing.max_cb_gpu_seconds > 10.0 * budget_s;
  if (timing.impacting_interactivity || far_over) {
    prefill_chunk_ = std::max(1U, prefill_chunk_ / 2U);
    return true;
  }
  return false;
}

}  // namespace sydrix::runtime
