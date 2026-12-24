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

// A layer is a mixer, an FFN or both, in that order, each behind a pre-norm of its own. What the
// layer lacks is null, and so is its norm: every use of the Blocks below goes through
// each_block() or tests the pointer.
struct LayerPlan {
  format::WeightRef attn_norm, ffn_norm;  // pre-norms, applied by the layer loop; bound iff the
                                          // mixer / the FFN is there
  std::unique_ptr<blocks::Block> mixer;
  std::unique_ptr<blocks::Block> ffn;
  // What the Neural Engine can take over of `ffn`, if anything, and what is left to the GPU then;
  // null = nothing.
  std::optional<format::AnePart> ffn_shared;
  std::unique_ptr<blocks::Block> ffn_gpu_share;
  bool mixer_projected = false;           // the Neural Engine can do the mixer's input_projection()
  uint64_t state_bytes_per_position = 0;  // mixer state, then ffn state
  uint32_t rope_offset = 0;               // where the mixer's table starts in rope_inv_freq()

  // `fn(const Block&)` for each Block of the layer, the mixer first.
  template <typename Fn>
  void each_block(Fn&& fn) const {
    if (mixer != nullptr) {
      fn(*mixer);
    }
    if (ffn != nullptr) {
      fn(*ffn);
    }
  }
};

// Chunks of 512 tokens fill the tiles of any dense matrix. Longer ones only cost memory unless a
// Block asks for them, and the GpuPacer shortens those that keep the GPU from other programs.
inline constexpr uint32_t kMinPrefillRows = 512;
inline constexpr uint32_t kMaxPrefillRows = 1024;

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
  backends::metal::OpSets op_sets = 0;  // that the Blocks use

  // Where in the file the last tensor of the plan ends. What follows, such as the weights of an MTP
  // head (arch-descriptor.md §4.1), is neither mapped nor counted.
  uint64_t weights_end = 0;
  uint64_t state_bytes_per_position = 0;  // every layer
  uint64_t carry_bytes = 0;               // recurrent state of every layer
  std::vector<core::RopeDesc> ropes;      // distinct rotary tables
  // Most tokens of a chunk, unless a session asks for others. Blocks can raise it.
  uint32_t prefill_rows = kMinPrefillRows;

  // For any chunk of 1 ... `rows` tokens: the Blocks run one after another in the same buffer, so
  // it is as large as the neediest one asks for (Block::scratch_bytes()), which can be another one
  // for few rows than for many.
  [[nodiscard]] uint64_t scratch_bytes(uint32_t rows) const;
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
