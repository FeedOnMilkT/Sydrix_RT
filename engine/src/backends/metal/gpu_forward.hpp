#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

#include "backends/metal/metal_device.hpp"
#include "backends/metal/ops.hpp"
#include "core/status.hpp"
#include "runtime/chip_profile.hpp"
#include "runtime/execution_plan.hpp"

namespace sydrix::backends::metal {

// Debug/test hook: receives intermediate activations (f32, row-major) after the GPU has finished
// them. Names follow the golden dumps: "embd", "layers.{i}.attn_out", "layers.{i}.ffn_out",
// "layers.{i}.out", "output_norm". Every tap point ends the command buffer and waits for it.
class ForwardTap {
 public:
  virtual ~ForwardTap() = default;
  virtual void on_tensor(std::string_view name, const float* data, uint32_t rows,
                         uint32_t width) = 0;
};

// Per-session GPU buffers, all allocated once by runtime::StatePool. Activation buffers hold up
// to max_rows tokens; logits hold max_logit_rows rows of vocab_size.
struct GpuState {
  MTL::Buffer* tokens = nullptr;         // int32 [max_rows]
  MTL::Buffer* x = nullptr;              // residual [max_rows, hidden]
  MTL::Buffer* xn = nullptr;             // normed [max_rows, hidden]
  MTL::Buffer* mix_out = nullptr;        // mixer output [max_rows, hidden]
  MTL::Buffer* ffn_out = nullptr;        // ffn output [max_rows, hidden]
  MTL::Buffer* scratch = nullptr;        // Block scratch, max_rows * plan.scratch_bytes_per_row
  MTL::Buffer* logits = nullptr;         // [max_logit_rows, vocab]
  MTL::Buffer* rope_inv_freq = nullptr;  // f32 [plan.rotary_dim / 2]
  std::span<MTL::Buffer* const> layer_state;  // per layer; null when its Blocks keep no state
  uint32_t max_ctx = 0;
  uint32_t max_rows = 0;
  uint32_t max_logit_rows = 0;
};

// Timing and GPU watchdog observations from one GpuForward::run() call (ADR-007 ⑤).
struct ForwardMetrics {
  double gpu_seconds = 0.0;
  double max_cb_gpu_seconds = 0.0;
  double cb_gap_seconds = 0.0;
  uint32_t cb_count = 0;
  bool impacting_interactivity = false;
};

// How one GpuForward::run() call executes; none of it changes the results.
struct RunOptions {
  bool all_logits = false;     // logits of every token instead of the last one
  ForwardTap* tap = nullptr;   // disables command buffer splitting
  uint32_t layers_per_cb = 0;  // commit every N layers (0 = one command buffer)
  OpProfiler* profiler = nullptr;
};

// Runs the ExecutionPlan on the GPU: embedding, then per layer
// { norm; mixer; add; norm; ffn; add }, then the output head. Model structure lives in the Blocks,
// kernels and launch geometry in MetalOps. Immutable after creation, so sessions share it.
class GpuForward {
 public:
  static Result<std::unique_ptr<GpuForward>> create(MetalDevice& gpu,
                                                    const runtime::ExecutionPlan& plan,
                                                    MTL::Buffer* weights,
                                                    const runtime::ChipProfile& profile);

  // Runs `rows` tokens (already written to state.tokens) at positions pos0 ... and writes the
  // logits of the last token to state.logits row 0, or of every token when
  // options.all_logits (rows must then be <= max_logit_rows). Blocks until the GPU is done;
  // accumulates into *metrics if set.
  Status run(const GpuState& state, uint32_t rows, uint32_t pos0, const RunOptions& options,
             ForwardMetrics* metrics) const;

 private:
  GpuForward(MetalDevice& gpu, const runtime::ExecutionPlan& plan, MTL::Buffer* weights,
             const Kernels& kernels, const runtime::ChipProfile& profile)
      : gpu_(gpu), plan_(plan), weights_(weights), kernels_(kernels), profile_(profile) {}

  Status encode(MetalOps& ops, const GpuState& s, uint32_t rows, uint32_t pos0, bool all_logits,
                ForwardTap* tap) const;

  MetalDevice& gpu_;
  const runtime::ExecutionPlan& plan_;
  MTL::Buffer* weights_;
  Kernels kernels_;
  runtime::ChipProfile profile_;
};

}  // namespace sydrix::backends::metal
