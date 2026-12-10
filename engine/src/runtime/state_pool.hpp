#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "backends/metal/gpu_forward.hpp"
#include "backends/metal/metal_device.hpp"
#include "core/status.hpp"
#include "runtime/execution_plan.hpp"

namespace sydrix::runtime {

// Every buffer a session needs (KV cache, activation scratch, logits), allocated once at session
// creation (development-plan.md §3: zero allocation on the decode path).
class StatePool {
 public:
  struct Shape {
    uint32_t max_ctx = 0;
    uint32_t max_rows = 0;        // tokens per forward chunk
    uint32_t max_logit_rows = 1;  // rows of logits kept (1 = last token only)
  };

  static uint64_t kv_bytes(const ExecutionPlan& plan, uint32_t max_ctx);
  static uint64_t scratch_bytes(const ExecutionPlan& plan, const Shape& shape);

  static Result<std::unique_ptr<StatePool>> create(backends::metal::MetalDevice& gpu,
                                                   const ExecutionPlan& plan, const Shape& shape,
                                                   std::span<const float> rope_inv_freq);

  [[nodiscard]] const backends::metal::GpuState& gpu_state() const { return state_; }
  [[nodiscard]] uint64_t bytes() const { return bytes_; }
  [[nodiscard]] size_t buffer_count() const { return buffers_.size(); }

 private:
  StatePool() = default;
  Result<MTL::Buffer*> add(backends::metal::MetalDevice& gpu, uint64_t bytes);

  std::vector<NS::SharedPtr<MTL::Buffer>> buffers_;
  std::vector<uint64_t> kv_offsets_;
  backends::metal::GpuState state_;
  uint64_t bytes_ = 0;
};

}  // namespace sydrix::runtime
