#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "backends/metal/gpu_forward.hpp"
#include "backends/metal/metal_device.hpp"
#include "core/status.hpp"
#include "runtime/execution_plan.hpp"
#include "runtime/memory.hpp"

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
  };

  // Bytes of everything but the per-position state: activations, Block scratch, logits, RoPE
  // table (independent of max_ctx).
  static uint64_t fixed_bytes(const ExecutionPlan& plan, const Shape& shape);
  // Per-position state of every layer for max_ctx positions.
  static uint64_t state_bytes(const ExecutionPlan& plan, uint32_t max_ctx);
  // Largest max_ctx (<= the model's context_length) whose pool fits in `available` bytes; 0 when
  // not even the fixed part fits. The one place that sizes a context (ADR-007 ③).
  static uint32_t fit_context(const ExecutionPlan& plan, const Shape& shape, uint64_t available);

  static Result<std::unique_ptr<StatePool>> create(backends::metal::MetalDevice& gpu,
                                                   MemoryLedger& ledger, const ExecutionPlan& plan,
                                                   const Shape& shape,
                                                   std::span<const float> rope_inv_freq);

  [[nodiscard]] const backends::metal::GpuState& gpu_state() const { return state_; }
  [[nodiscard]] size_t buffer_count() const { return buffers_.size(); }

 private:
  StatePool() = default;
  Result<MTL::Buffer*> add(backends::metal::MetalDevice& gpu, uint64_t bytes);

  Reservation fixed_;  // activations, scratch, logits, RoPE table
  Reservation state_reservation_;
  std::vector<NS::SharedPtr<MTL::Buffer>> buffers_;
  std::vector<MTL::Buffer*> layer_state_;
  backends::metal::GpuState state_;
};

}  // namespace sydrix::runtime
