#include "runtime/state_layout.hpp"

#include <algorithm>
#include <limits>

#include "common/sdx_params_attention.h"
#include "common/sdx_shared.h"

namespace sydrix::runtime {

namespace {

// A slot of recurrent state starts at a multiple of this.
constexpr uint64_t kCarryAlign = 256;

// Positions that a Block with this footprint keeps.
uint32_t block_capacity(const blocks::BlockFootprint& block, const StateShape& shape) {
  const uint32_t all = position_capacity(shape.max_ctx);
  if (block.state_window == 0) {
    return all;
  }
  constexpr uint64_t kBlock = SDX_ATTN_MMA_KEY_BLOCK;
  const uint64_t more = std::max(uint64_t{kPassChunks} * shape.max_rows, uint64_t{shape.rewind});
  const uint64_t ring = (block.state_window + more + kBlock - 1) / kBlock * kBlock;
  return static_cast<uint32_t>(std::min<uint64_t>(ring, all));
}

BlockState block_state(const blocks::BlockFootprint& block, const StateShape& shape) {
  return {.bytes_per_position = block.state_bytes_per_position,
          .run_bytes = block.state_run_bytes,
          .window = block.state_window,
          .capacity = block_capacity(block, shape),
          .carry_bytes = block.carry_bytes};
}

}  // namespace

uint32_t position_capacity(uint32_t max_ctx) { return (max_ctx + 7) / 8 * 8; }

LayerStateLayout state_layout(const LayerPlan& layer, const StateShape& shape) {
  LayerStateLayout out;
  // A Block that the layer lacks keeps nothing: all zeros, and a layer without state has no buffer.
  if (layer.mixer != nullptr) {
    out.mixer = block_state(layer.mixer->footprint(), shape);
  }
  if (layer.ffn != nullptr) {
    out.ffn = block_state(layer.ffn->footprint(), shape);
  }
  out.ffn.offset = out.mixer.bytes_per_position * out.mixer.capacity;
  out.ffn.carry_offset = out.mixer.carry_bytes;
  out.carry_offset = out.ffn.offset + out.ffn.bytes_per_position * out.ffn.capacity;
  const uint64_t carry = out.mixer.carry_bytes + out.ffn.carry_bytes;
  out.carry_stride = (carry + kCarryAlign - 1) / kCarryAlign * kCarryAlign;
  out.bytes = out.carry_offset + out.carry_stride * shape.carry_slots;
  return out;
}

LayerStateLayout draft_head_layout(const DraftHead& head, const StateShape& shape) {
  return state_layout(head.layer, {.max_ctx = std::numeric_limits<uint32_t>::max() - 7,
                                   .max_rows = shape.draft_rows,
                                   .rewind = 0,
                                   .carry_slots = 0});
}

}  // namespace sydrix::runtime
