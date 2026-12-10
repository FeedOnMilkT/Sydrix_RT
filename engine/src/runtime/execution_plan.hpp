#pragma once

#include <cstdint>
#include <vector>

#include "blocks/registry.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"
#include "format/sdx_file.hpp"

namespace sydrix::runtime {

// Location of one weight tensor inside the mapped .sdx file.
struct WeightRef {
  uint64_t offset = 0;  // absolute file offset (data_offset + tensor offset)
  uint64_t bytes = 0;
  format::SdxDtype dtype = format::SdxDtype::kF32;
  bool present = false;
};

struct LayerPlan {
  blocks::LayerBlocks blocks;
  WeightRef attn_norm, qkv, qkv_bias, q_norm, k_norm, o;
  WeightRef ffn_norm, gate_up, down;
};

// Fixed at load time (development-plan.md §4): resolved Blocks, every weight bound to its place
// in the file, and the sizes StatePool needs. P1 runs it on the GPU only.
struct ExecutionPlan {
  core::ArchDescriptor arch;
  WeightRef tok_embd;
  WeightRef output_norm;  // present iff arch.final_norm
  WeightRef lm_head;      // == tok_embd when arch.tie_embeddings
  std::vector<LayerPlan> layers;

  uint32_t max_qkv_width = 0;
  uint32_t max_q_width = 0;
  uint32_t max_intermediate = 0;
  uint32_t max_head_dim = 0;
  uint64_t kv_bytes_per_token = 0;  // f16 K+V over all layers
};

// arch-descriptor.md §6 rules 2–4 plus the limits of the current kernels. kUnsupported for
// features not implemented yet, kFormat for a missing or mis-shaped tensor.
Result<ExecutionPlan> build_execution_plan(const format::SdxHeader& header);

}  // namespace sydrix::runtime
