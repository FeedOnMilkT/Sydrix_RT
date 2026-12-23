#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "blocks/block.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"
#include "format/ane_manifest.hpp"
#include "format/sdx_file.hpp"
#include "format/weight_ref.hpp"

namespace sydrix::runtime {

struct LayerPlan {
  format::WeightRef attn_norm, ffn_norm;  // pre-norms, applied by the layer loop
  std::unique_ptr<blocks::Block> mixer;
  std::unique_ptr<blocks::Block> ffn;
  bool ffn_shared = false;  // the Neural Engine takes part in `ffn` or all of it
  std::unique_ptr<blocks::Block> ffn_gpu_share;  // what is left to the GPU then; null = nothing
  uint64_t state_bytes_per_position = 0;  // mixer state, then ffn state
};

// Fixed at load time (development-plan.md §4): Blocks created from the ArchDescriptor, every
// weight bound to its place in the file, and the sizes StatePool needs (summed / maxed over the
// Blocks' footprints). The GPU runs all of
// it; prefill may share FFNs with the Neural Engine (ADR-010).
struct ExecutionPlan {
  core::ArchDescriptor arch;
  format::WeightRef tok_embd;
  format::WeightRef output_norm;  // present iff arch.final_norm
  format::MatrixRef lm_head;      // one part == tok_embd when arch.tie_embeddings
  std::vector<LayerPlan> layers;
  // Distinct shapes of every matrix above and in the Blocks; the backend compiles kernels for each.
  std::vector<format::MatrixShape> matrix_shapes;
  // Distinct attention head geometries of the mixers, likewise.
  std::vector<format::HeadShape> head_shapes;

  uint64_t state_bytes_per_position = 0;  // every layer
  uint64_t scratch_bytes_per_row = 0;     // largest Block scratch
  uint32_t rotary_dim = 0;                // shared RoPE table (0 = none)
};

// arch-descriptor.md §6 rules 2–4 plus the limits of the current kernels. kUnsupported for
// features not implemented yet, kFormat for a missing or mis-shaped tensor.
// `split`: the Neural Engine graphs to share FFNs with; an error if they do not fit the model.
Result<ExecutionPlan> build_execution_plan(const format::SdxHeader& header,
                                           const format::AneManifest* split = nullptr);

// f32 inverse frequencies of the plan's rotary table (HF semantics); empty without RoPE.
std::vector<float> rope_inv_freq(const ExecutionPlan& plan);

}  // namespace sydrix::runtime
