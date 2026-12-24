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
#include "runtime/state_layout.hpp"

namespace sydrix::runtime {

// Every buffer a session needs (per-layer Block state such as the KV cache, activations, Block
// scratch, logits), allocated once at session creation (development-plan.md §3: zero allocation
// on the decode path). Sizes come from the ExecutionPlan, i.e. from the Blocks' footprints, and
// are reserved in the MemoryLedger before anything is allocated (ADR-007 ①).
class StatePool {
 public:
  using Shape = StateShape;
  static constexpr uint32_t kRewind = kDefaultRewind;
  static constexpr uint32_t kCarrySlots = kDefaultCarrySlots;

  // Bytes of everything but the per-position state: activations, Block scratch, logits, RoPE
  // table (independent of max_ctx).
  static uint64_t fixed_bytes(const ExecutionPlan& plan, const Shape& shape);
  // State of every layer: the sum of their layouts' bytes.
  static uint64_t state_bytes(const ExecutionPlan& plan, const Shape& shape);
  // A Block that reads the latest `window` positions and keeps `capacity` of them (BlockState).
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

  // The shape of the session that a model is loaded for: whatever context fits, in the chunks that
  // suit the plan.
  static Shape default_shape(const ExecutionPlan& plan) {
    return {.max_ctx = 0, .max_rows = plan.prefill_rows};
  }

  // What the ledger is asked for a pool of `shape`: its activations, then its state, the two that
  // create() takes.
  static std::vector<resource::MemoryLedger::Part> parts(const ExecutionPlan& plan,
                                                         const Shape& shape);
  // `activations` and `state` are what the ledger granted for parts(); the pool gives them back
  // when it is destroyed. kInvalidArgument if they are not what that says.
  static Result<std::unique_ptr<StatePool>> create(backends::metal::MetalDevice& gpu,
                                                   const ExecutionPlan& plan, const Shape& shape,
                                                   std::span<const float> rope_inv_freq,
                                                   resource::Reservation activations,
                                                   resource::Reservation state);

  [[nodiscard]] const runtime::GpuState& gpu_state() const { return state_; }
  [[nodiscard]] size_t buffer_count() const { return buffers_.size(); }

 private:
  StatePool() = default;
  Result<MTL::Buffer*> add(backends::metal::MetalDevice& gpu, uint64_t bytes);

  resource::Reservation activations_;  // activations, scratch, logits, RoPE table
  resource::Reservation state_reservation_;
  std::vector<NS::SharedPtr<MTL::Buffer>> buffers_;
  std::vector<runtime::LayerState> layer_state_;
  std::vector<Window> windows_;
  runtime::GpuState state_;
};

}  // namespace sydrix::runtime
