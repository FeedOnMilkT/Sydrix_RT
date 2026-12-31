#pragma once

#include <cstdint>

#include "runtime/execution_plan.hpp"

namespace sydrix::runtime {

// Chunks one pass can take through the layers side by side (RunOptions::chunk_rows).
inline constexpr uint32_t kPassChunks = 2;

// The next prompt of a conversation differs from what the session holds in the last reply at
// most, usually in a few dozen tokens: chat templates render tool calls anew. A pass may write
// that many positions anyway, so this costs nothing.
inline constexpr uint32_t kDefaultRewind = 1024;
// In a conversation of five turns with tool calls, 3 and 4 slots kept as much as 8; with 2, one
// prompt had to be computed from the start. The fourth is for going back further than usual.
inline constexpr uint32_t kDefaultCarrySlots = 4;

// What the state of a session depends on besides the plan.
struct StateShape {
  uint32_t max_ctx = 0;
  uint32_t max_rows = 0;        // tokens per forward chunk
  uint32_t max_logit_rows = 1;  // rows of logits kept (1 = last token only)
  // How far a session can always go back (Session::truncate()) in layers that read a window.
  uint32_t rewind = kDefaultRewind;
  // Copies of the recurrent state, for models that have one: two for the passes, the others to go
  // back to (CarryBook).
  uint32_t carry_slots = kDefaultCarrySlots;
  // Most tokens of a pass of generate() with drafts, ExecutionPlan::draft_rows at most. 1: the
  // session takes none, and nothing is allocated for them.
  uint32_t draft_rows = 1;
};

// Positions allocated for a context of max_ctx: whole groups of 8, as the matrix attention kernel
// reads the keys. Without this a prefill into the last, partial group needs the slow kernel.
uint32_t position_capacity(uint32_t max_ctx);

// Where the state of one Block lies in its layer's buffer.
struct BlockState {
  // Of its per-position state, which is bytes_per_position / run_bytes arrays one after another,
  // each [capacity, run_bytes] with position p at p % capacity (BlockFootprint::state_run_bytes).
  uint64_t offset = 0;
  uint64_t bytes_per_position = 0;
  uint64_t run_bytes = 0;
  // Positions the Block reads (0 = all), and positions that its arrays hold: no more than a ring
  // of the window, the positions that a pass writes before it reads, and those to go back to
  // (ADR-016).
  uint32_t window = 0;
  uint32_t capacity = 0;
  // Of its recurrent state in a slot, which is carry_bytes long.
  uint64_t carry_offset = 0;
  uint64_t carry_bytes = 0;
};

// The state of a layer's Blocks in one buffer: the mixer's per-position state, then the FFN's,
// then the slots of recurrent state. The single place that works this out; the pool allocates by
// it, the forward pass and the export of a session address by it.
struct LayerStateLayout {
  BlockState mixer, ffn;
  uint64_t carry_offset = 0;  // of slot 0
  uint64_t carry_stride = 0;  // from one slot to the next, a multiple of 256
  uint64_t bytes = 0;         // of the whole buffer; 0 = the layer keeps no state
};

LayerStateLayout state_layout(const LayerPlan& layer, const StateShape& shape);
// The same for the layer of the draft head (ExecutionPlan::draft_head) in a session of `shape`. It
// counts its tokens itself, and a guess is only ever written over.
LayerStateLayout draft_head_layout(const DraftHead& head, const StateShape& shape);

}  // namespace sydrix::runtime
