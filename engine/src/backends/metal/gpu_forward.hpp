#pragma once

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "backends/metal/metal_device.hpp"
#include "core/status.hpp"
#include "format/dtype.hpp"
#include "runtime/execution_plan.hpp"

namespace sydrix::backends::metal {

// Debug/test hook: receives intermediate activations (f32, row-major) after the GPU has finished
// them. Names follow the golden dumps: "embd", "layers.{i}.attn_out", "layers.{i}.ffn_out",
// "layers.{i}.out", "output_norm". Tapping splits the forward into one command buffer per layer.
class ForwardTap {
 public:
  virtual ~ForwardTap() = default;
  virtual void on_tensor(std::string_view name, const float* data, uint32_t rows,
                         uint32_t width) = 0;
};

// Per-session GPU buffers, all allocated once by runtime::StatePool. Activation buffers hold up
// to max_rows tokens; logits hold max_logit_rows rows of vocab_size.
struct GpuState {
  MTL::Buffer* tokens = nullptr;   // int32 [max_rows]
  MTL::Buffer* x = nullptr;        // residual [max_rows, hidden]
  MTL::Buffer* xn = nullptr;       // normed [max_rows, hidden]
  MTL::Buffer* qkv = nullptr;      // [max_rows, max_qkv_width]
  MTL::Buffer* attn = nullptr;     // [max_rows, max_q_width]
  MTL::Buffer* mix_out = nullptr;  // [max_rows, hidden]
  MTL::Buffer* ffn_out = nullptr;  // [max_rows, hidden]
  MTL::Buffer* gate_up = nullptr;  // [max_rows, 2 * max_intermediate]
  MTL::Buffer* act = nullptr;      // [max_rows, max_intermediate]
  MTL::Buffer* logits = nullptr;   // [max_logit_rows, vocab]
  MTL::Buffer* k_cache = nullptr;  // f16, per layer [n_kv_heads, max_ctx, head_dim]
  MTL::Buffer* v_cache = nullptr;
  MTL::Buffer* inv_freq = nullptr;                    // f32 [rotary_dim / 2]
  const std::vector<uint64_t>* kv_offsets = nullptr;  // per-layer byte offset in k/v_cache
  uint32_t max_ctx = 0;
  uint32_t max_rows = 0;
  uint32_t max_logit_rows = 0;
};

// Encodes and runs the ExecutionPlan on the GPU (P1: single compute unit, f16 weights, f32
// activations, f16 KV cache). Pipelines are resolved once at creation.
class GpuForward {
 public:
  static Result<std::unique_ptr<GpuForward>> create(MetalDevice& gpu,
                                                    const runtime::ExecutionPlan& plan,
                                                    MTL::Buffer* weights);

  // f32 inverse frequencies for the plan's rotary_dim (HF semantics); empty without RoPE.
  [[nodiscard]] std::vector<float> rope_inv_freq() const;

  // Runs `rows` tokens (already written to state.tokens) at positions pos0 ... and writes the
  // logits of the last token to state.logits row 0, or of every token when all_logits (rows must
  // then be <= max_logit_rows). Blocks until the GPU is done; adds GPU time to *gpu_seconds.
  Status run(const GpuState& state, uint32_t rows, uint32_t pos0, bool all_logits, ForwardTap* tap,
             double* gpu_seconds) const;

 private:
  struct Pipelines {
    // Per weight dtype, indexed by weight_kind() in the .cpp: f16, q8_0, q4_k, q6_k.
    // Indexed by format::index_of(dtype); set for dtypes with matrix_kernels.
    MTL::ComputePipelineState* embed[format::kDtypeCount] = {};
    MTL::ComputePipelineState* matmul[format::kDtypeCount] = {};
    MTL::ComputePipelineState* rmsnorm = nullptr;
    MTL::ComputePipelineState* bias = nullptr;
    MTL::ComputePipelineState* rope = nullptr;
    MTL::ComputePipelineState* kv_store = nullptr;
    MTL::ComputePipelineState* attention = nullptr;
    MTL::ComputePipelineState* add = nullptr;
    MTL::ComputePipelineState* swiglu = nullptr;
  };

  GpuForward(MetalDevice& gpu, const runtime::ExecutionPlan& plan, MTL::Buffer* weights)
      : gpu_(gpu), plan_(plan), weights_(weights) {}

  MetalDevice& gpu_;
  const runtime::ExecutionPlan& plan_;
  MTL::Buffer* weights_;
  Pipelines pso_;
  uint32_t rotary_dim_ = 0;
};

}  // namespace sydrix::backends::metal
