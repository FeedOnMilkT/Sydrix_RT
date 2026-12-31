#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "backends/metal/command_stream.hpp"
#include "format/pass_time.hpp"
#include "runtime/execution_plan.hpp"

namespace sydrix::runtime {

// Keeps command buffers under the duration limit (ADR-007 ⑤): how many layers go into one, and
// how many tokens into one prefill chunk. Starts from what calibration measured, if there is any,
// and learns the cost of a layer from finished passes; plain arithmetic, no locks and no
// allocation, so it costs nothing on the decode path.
class GpuPacer {
 public:
  // The cost of a prefill token is learned by chunk size, in powers of two: it falls with the size,
  // steeply with experts, whose matrix tiles only fill up in large chunks.
  static constexpr size_t kSizeClasses = 12;
  // Decode passes take a token, or a few with drafts, and are learned by their number.
  static constexpr uint32_t kDecodeRows = kMaxDraftRows;

  // `measured`: how long prefill passes take that are one chunk, with the weights in memory.
  // Without it the first chunk is a small one, whose cost says how large the next may be.
  // `budget_s` as below, at the start.
  GpuPacer(uint32_t n_layers, uint32_t max_rows, std::span<const format::PassTime> measured = {},
           double budget_s = 0.0);

  // What a layer costs the GPU is learned for each kind by itself.
  enum class Kind : uint8_t { kDecode, kPrefill, kShared };  // kShared: with the Neural Engine
  struct Pass {
    Kind kind = Kind::kDecode;
    uint32_t rows = 1;   // tokens
    uint32_t chunk = 1;  // tokens that go through a layer at once
  };

  // Layers per command buffer of a pass; 0 = the whole pass in one. `budget_s`: the duration limit
  // of a command buffer, 0 = none.
  [[nodiscard]] uint32_t layers_per_cb(const Pass& pass, double budget_s) const;
  // Learns from a finished pass. True when a command buffer ran so far over the limit that prefill
  // got smaller chunks, or is not shared for a while.
  bool observe(const Pass& pass, const backends::metal::GpuTiming& timing, double budget_s);
  // How long the GPU takes for a decode pass of `rows` tokens; 0 until there has been one.
  [[nodiscard]] double decode_seconds(uint32_t rows) const {
    return decode_layer_s_[rows - 1] * n_layers_;
  }
  // Tokens of the next prefill chunk on the GPU alone.
  [[nodiscard]] uint32_t prefill_chunk() const { return prefill_chunk_; }
  // Whether the next chunk may be shared with the Neural Engine. The graphs fix its size, so when
  // the GPU's part runs too long the alternative is smaller chunks without them. That is tried
  // again after some of those: another program on the GPU makes a pass look longer than it is.
  [[nodiscard]] bool may_share() const { return passes_alone_ == 0; }

 private:
  [[nodiscard]] double layer_seconds(const Pass& pass) const;
  [[nodiscard]] double prefill_cost(uint32_t chunk) const;  // seconds per layer and token
  // The tokens of which a layer stays under the limit, by the cost of the present chunk. A small
  // chunk overrates the cost of large ones, so what it allows is safe at once.
  [[nodiscard]] uint32_t safe_chunk(double budget_s) const;
  void pause_sharing();

  uint32_t n_layers_;
  uint32_t max_rows_;
  uint32_t prefill_chunk_;     // adapts from GPU timing
  bool overran_ = false;       // a command buffer did once: from then on chunks at most double
  bool prefilled_ = false;     // a prefill pass has finished, so the weights are in memory
  uint32_t passes_alone_ = 0;  // prefill passes to go until sharing is tried again
  std::array<double, kSizeClasses> prefill_layer_tok_s_{};  // by size_class(chunk), 0 = unknown
  double shared_layer_tok_s_ = 0.0;
  std::array<double, kDecodeRows> decode_layer_s_{};
};

// Keeps the GPU's share of the time under a limit by spacing out the starts of the passes. Pausing
// after a pass would not do: decode always has a second one queued, which fills the pause.
class DutyCycle {
 public:
  // Sleeps until the next pass may start; `pct` of 100 never does.
  void wait_turn(uint32_t pct);
  // A pass took this long on the GPU.
  void note(double gpu_seconds) { gpu_s_ = gpu_seconds; }

 private:
  double gpu_s_ = 0.0;
  double last_start_ = 0.0;
};

}  // namespace sydrix::runtime
