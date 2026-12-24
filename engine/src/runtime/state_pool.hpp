#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "backends/metal/metal_device.hpp"
#include "core/status.hpp"
#include "resource/memory.hpp"
#include "runtime/execution_plan.hpp"
#include "runtime/gpu_forward.hpp"

namespace sydrix::runtime {

// Every buffer a session needs (per-layer Block state such as the KV cache, activations, Block
// scratch, logits), allocated once at session creation (development-plan.md §3: zero allocation
// on the decode path). Sizes come from the ExecutionPlan, i.e. from the Blocks' footprints, and
// are reserved in the MemoryLedger before anything is allocated (ADR-007 ①).
class StatePool {
 public:
  struct Shape {
    uint32_t max_ctx = 0;
    uint32_t max_rows = 0;        // tokens per forward chunk
    uint32_t max_logit_rows = 1;  // rows of logits kept (1 = last token only)
    // How far a session can always go back (Session::truncate()) in layers that read a window.
    uint32_t rewind = kRewind;
    // Copies of the recurrent state, for models that have one: two for the passes, the others to go
    // back to (CarryBook).
    uint32_t carry_slots = kCarrySlots;
  };
  // The next prompt of a conversation differs from what the session holds in the last reply at
  // most, usually in a few dozen tokens: chat templates render tool calls anew. A pass may write
  // that many positions anyway, so this costs nothing.
  static constexpr uint32_t kRewind = 1024;
  // In a conversation of five turns with tool calls, 3 and 4 slots kept as much as 8; with 2, one
  // prompt had to be computed from the start. The fourth is for going back further than usual.
  static constexpr uint32_t kCarrySlots = 4;

  // Bytes of everything but the per-position state: activations, Block scratch, logits, RoPE
  // table (independent of max_ctx).
  static uint64_t fixed_bytes(const ExecutionPlan& plan, const Shape& shape);
  // Positions allocated for a context of max_ctx: whole groups of 8, as the matrix attention kernel
  // reads the keys. Without this a prefill into the last, partial group needs the slow kernel.
  static uint32_t capacity(uint32_t max_ctx) { return (max_ctx + 7) / 8 * 8; }
  // The same for the state of one Block: no more than a ring of its window, the positions that a
  // pass writes before it reads, and those to go back (ADR-016).
  static uint32_t capacity(const blocks::BlockFootprint& block, const Shape& shape);
  // State of every layer: per position, and the slots of the recurrent one.
  static uint64_t state_bytes(const ExecutionPlan& plan, const Shape& shape);
  // A Block that reads the latest `window` positions and keeps `capacity` of them.
  struct Window {
    uint32_t window = 0;
    uint32_t capacity = 0;
    bool operator==(const Window&) const = default;
  };
  // Every different one of the plan; empty when all Blocks read all positions.
  [[nodiscard]] std::span<const Window> windows() const { return windows_; }
  // What a session of this shape cannot do without. If its context may be clamped, that is one of
  // kEssentialContext positions.
  static constexpr uint32_t kEssentialContext = 4096;
  static uint64_t essential_bytes(const ExecutionPlan& plan, const Shape& wanted, bool clamp);
  // Largest max_ctx (<= the model's context_length) whose pool fits in `available` bytes; 0 when
  // not even the fixed part fits. The one place that sizes a context (ADR-007 ③).
  static uint32_t fit_context(const ExecutionPlan& plan, const Shape& shape, uint64_t available);

  // The shape a session gets when it asks for `wanted` (max_ctx 0 = as long as fits; rows are cut
  // to the context). `clamp`: shorten a context that does not fit instead of failing.
  struct Sizing {
    Shape shape;
    uint32_t fit_context = 0;  // longest context that fits
    bool fits = false;
  };
  // kInvalidArgument for a context beyond the model's context_length.
  static Result<Sizing> size(const ExecutionPlan& plan, const Shape& wanted, bool clamp,
                             uint64_t available);

  static Result<std::unique_ptr<StatePool>> create(backends::metal::MetalDevice& gpu,
                                                   resource::MemoryLedger& ledger,
                                                   const ExecutionPlan& plan, const Shape& shape,
                                                   std::span<const float> rope_inv_freq);

  [[nodiscard]] const runtime::GpuState& gpu_state() const { return state_; }
  [[nodiscard]] size_t buffer_count() const { return buffers_.size(); }

 private:
  StatePool() = default;
  Result<MTL::Buffer*> add(backends::metal::MetalDevice& gpu, uint64_t bytes);

  resource::Reservation fixed_;  // activations, scratch, logits, RoPE table
  resource::Reservation state_reservation_;
  std::vector<NS::SharedPtr<MTL::Buffer>> buffers_;
  std::vector<runtime::LayerState> layer_state_;
  std::vector<Window> windows_;
  runtime::GpuState state_;
};

}  // namespace sydrix::runtime
