#pragma once

#include <cstdint>
#include <memory>
#include <optional>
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
  // What the Neural Engine can take over of `ffn`, if anything, and what is left to the GPU then;
  // null = nothing.
  std::optional<format::AnePart> ffn_shared;
  std::unique_ptr<blocks::Block> ffn_gpu_share;
  bool mixer_projected = false;           // the Neural Engine can do the mixer's input_projection()
  uint64_t state_bytes_per_position = 0;  // mixer state, then ffn state
  uint32_t rope_offset = 0;               // where the mixer's table starts in rope_inv_freq()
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

  // Where in the file the last tensor of the plan ends. What follows, such as the weights of an MTP
  // head (arch-descriptor.md §4.1), is neither mapped nor counted.
  uint64_t weights_end = 0;
  uint64_t state_bytes_per_position = 0;  // every layer
  uint64_t scratch_bytes_per_row = 0;     // largest Block scratch
  uint64_t scratch_bytes_fixed = 0;
  std::vector<core::RopeDesc> ropes;  // distinct rotary tables
  bool side_lane = false;             // two chunks of a prefill run at the same time (ADR-015)
  uint32_t prefill_rows = 512;        // most tokens of a chunk, unless a session asks for others
};

// arch-descriptor.md §6 rules 2–4 plus the limits of the current kernels. kUnsupported for
// features not implemented yet, kFormat for a missing or mis-shaped tensor.
// `split`: the Neural Engine graphs to share layers with; an error if they do not fit the model.
Result<ExecutionPlan> build_execution_plan(const format::SdxHeader& header,
                                           const format::AneManifest* split = nullptr);

// f32 inverse frequencies of the plan's rotary tables, one after another (HF semantics); empty
// without RoPE.
std::vector<float> rope_inv_freq(const ExecutionPlan& plan);

}  // namespace sydrix::runtime
