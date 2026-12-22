#pragma once

#include <cstdint>

#include "backends/metal/command_stream.hpp"

namespace sydrix::runtime {

// Keeps command buffers under the duration limit (ADR-007 ⑤): how many layers go into one, and
// how many tokens into one prefill chunk. Learns the cost of a layer from finished passes; plain
// arithmetic, no locks and no allocation, so it costs nothing on the decode path.
class GpuPacer {
 public:
  GpuPacer(uint32_t n_layers, uint32_t max_rows);

  // Layers per command buffer of a pass over `rows` tokens; 0 = the whole pass in one.
  // `budget_s`: the duration limit of a command buffer, 0 = none.
  [[nodiscard]] uint32_t layers_per_cb(uint32_t rows, double budget_s) const;
  // Learns from a finished pass over `rows` tokens. True when a command buffer ran so far over
  // the limit that the prefill chunk was halved.
  bool observe(uint32_t rows, const backends::metal::GpuTiming& timing, double budget_s);
  // Tokens of the next prefill chunk.
  [[nodiscard]] uint32_t prefill_chunk() const { return prefill_chunk_; }

 private:
  uint32_t n_layers_;
  uint32_t max_rows_;
  uint32_t prefill_chunk_;  // starts conservative, adapts from GPU timing
  double prefill_layer_tok_s_ = 0.0;
  double decode_layer_s_ = 0.0;
};

}  // namespace sydrix::runtime
