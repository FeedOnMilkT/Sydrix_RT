#include "runtime/gpu_pacer.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <thread>

#include "core/clock.hpp"

namespace sydrix::runtime {

namespace {

constexpr uint32_t kFirstChunk = 64;
constexpr double kTargetFraction = 0.8;  // of the limit, leaves room for timing noise
// A layer of a shared chunk may take this many times the limit: it does the work of several small
// chunks, and an app in front loses less to it than to those (ADR-012).
constexpr double kSharedSlack = 2.0;
constexpr uint32_t kPassesAlone = 16;

double smoothed(double average, double sample) {
  return average == 0.0 ? sample : 0.7 * average + 0.3 * sample;
}

size_t size_class(uint32_t chunk) {
  return std::min<size_t>(std::bit_width(chunk), GpuPacer::kSizeClasses) - 1;
}

}  // namespace

GpuPacer::GpuPacer(uint32_t n_layers, uint32_t max_rows, std::span<const format::PassTime> measured,
                   double budget_s)
    : n_layers_(std::max(1U, n_layers)),
      max_rows_(max_rows),
      prefill_chunk_(std::min(kFirstChunk, max_rows)) {
  for (const auto& t : measured) {
    double& cost = prefill_layer_tok_s_[size_class(t.tokens)];
    cost = std::max(cost, t.ms * 1e-3 / (static_cast<double>(n_layers_) * t.tokens));
  }
  if (budget_s <= 0.0 || prefill_cost(prefill_chunk_) <= 0.0) {
    return;
  }
  uint32_t before = 0;
  do {
    before = prefill_chunk_;
    prefill_chunk_ = safe_chunk(budget_s);
  } while (prefill_chunk_ > before);
}

uint32_t GpuPacer::safe_chunk(double budget_s) const {
  const double rows = kTargetFraction * budget_s / prefill_cost(prefill_chunk_);
  return std::max(1U, static_cast<uint32_t>(std::min<double>(rows, max_rows_)));
}

double GpuPacer::prefill_cost(uint32_t chunk) const {
  // Without a sample of this size a smaller one is the safe guess, then the next larger one.
  const size_t own = size_class(chunk);
  for (size_t i = own + 1; i-- > 0;) {
    if (prefill_layer_tok_s_[i] > 0.0) {
      return prefill_layer_tok_s_[i];
    }
  }
  for (size_t i = own + 1; i < kSizeClasses; ++i) {
    if (prefill_layer_tok_s_[i] > 0.0) {
      return prefill_layer_tok_s_[i];
    }
  }
  return 0.0;
}

double GpuPacer::layer_seconds(const Pass& pass) const {
  switch (pass.kind) {
    case Kind::kDecode:
      // Reading the weights once, so many tokens never take longer than one after another.
      return decode_layer_s_[pass.rows - 1] > 0.0 ? decode_layer_s_[pass.rows - 1]
                                                  : decode_layer_s_[0] * pass.rows;
    case Kind::kPrefill:
      return prefill_cost(pass.chunk) * pass.chunk;
    case Kind::kShared:
      return shared_layer_tok_s_ * pass.chunk;
  }
  return 0.0;
}

uint32_t GpuPacer::layers_per_cb(const Pass& pass, double budget_s) const {
  if (budget_s <= 0.0) {
    return 0;
  }
  // The first prefill pass may have to read the weights from disk, which the measured times leave
  // out: several layers in one command buffer would then hold the GPU for seconds.
  const bool may_read_weights = pass.kind == Kind::kPrefill && !prefilled_;
  const double layer_s = may_read_weights ? 0.0 : layer_seconds(pass);
  if (layer_s > 0.0) {
    const auto layers = static_cast<uint32_t>(kTargetFraction * budget_s / layer_s);
    return layers >= n_layers_ ? 0U : std::max(1U, layers);
  }
  // Nothing measured yet. One layer per command buffer keeps the first prefill chunk of a 4B+
  // model under the limit; decode only needs splitting under a tight limit.
  if (pass.kind == Kind::kDecode) {
    return budget_s <= 0.01 && n_layers_ >= 8 ? 2U : 0U;
  }
  return n_layers_ >= 4 ? 1U : 0U;
}

void GpuPacer::pause_sharing() {
  shared_layer_tok_s_ = 0.0;
  passes_alone_ = kPassesAlone;
}

bool GpuPacer::observe(const Pass& pass, const backends::metal::GpuTiming& timing,
                       double budget_s) {
  // While it waits for the Neural Engine the GPU is free for others.
  const double busy_s = timing.gpu_seconds - timing.event_wait_seconds;
  if (busy_s > 0.0) {
    const double layer_tok_s = busy_s / (static_cast<double>(n_layers_) * pass.rows);
    if (pass.kind == Kind::kDecode) {
      double& cost = decode_layer_s_[pass.rows - 1];
      cost = smoothed(cost, busy_s / n_layers_);
    } else if (pass.kind == Kind::kShared) {
      shared_layer_tok_s_ = smoothed(shared_layer_tok_s_, layer_tok_s);
      if (budget_s > 0.0 && layer_seconds(pass) > kSharedSlack * budget_s) {
        pause_sharing();
      }
    } else {
      prefilled_ = true;
      passes_alone_ -= std::min(passes_alone_, 1U);
      double& cost = prefill_layer_tok_s_[size_class(pass.chunk)];
      cost = smoothed(cost, layer_tok_s);
      if (budget_s > 0.0) {
        const uint32_t step = overran_ ? prefill_chunk_ * 2U : max_rows_;
        prefill_chunk_ = std::max(1U, std::min(safe_chunk(budget_s), step));
      }
    }
  }
  const bool far_over = budget_s > 0.0 && timing.max_cb_gpu_seconds > 10.0 * budget_s;
  if (timing.impacting_interactivity || far_over) {
    if (pass.kind == Kind::kShared) {
      pause_sharing();
    } else {
      prefill_chunk_ = std::max(1U, prefill_chunk_ / 2U);
      overran_ = true;
    }
    return true;
  }
  return false;
}

void DutyCycle::wait_turn(uint32_t pct) {
  if (pct >= 100) {
    return;
  }
  const double due = last_start_ + gpu_s_ * 100.0 / pct;
  const double now = core::monotonic_seconds();
  if (now < due) {
    std::this_thread::sleep_for(std::chrono::duration<double>(due - now));
  }
  last_start_ = std::max(now, due);
}

}  // namespace sydrix::runtime
