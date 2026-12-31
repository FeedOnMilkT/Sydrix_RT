#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "backends/metal/kernels.hpp"
#include "blocks/block.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"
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
  uint64_t state_bytes_per_position = 0;  // mixer state, then ffn state
  uint32_t rope_offset = 0;               // where the mixer's table starts in rope_inv_freq()
  // Where the layer's part of what is kept of a pass starts, in bytes for each token of the pass:
  // the mixer's, then the FFN's (BlockFootprint::kept_bytes_per_token).
  uint64_t kept_offset = 0;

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
// A pass with drafts is the next token and up to two more. A third draft costs Qwen3.5-4B more time
// than it saves: 1.35x with two and 1.34x with three on the replies of an agent (ADR-025).
inline constexpr uint32_t kMaxDraftRows = 3;

// Fixed at load time: Blocks created from the ArchDescriptor, every
// weight bound to its place in the file, and the sizes StatePool needs (summed / maxed over the
// Blocks' footprints). The GPU runs all of it; prefill may leave matrix products to the Neural
// Engine (ADR-015).
struct ExecutionPlan {
  core::ArchDescriptor arch;
  format::WeightRef tok_embd;
  format::WeightRef output_norm;  // present iff arch.final_norm
  format::MatrixRef lm_head;      // one part == tok_embd when arch.tie_embeddings
  std::vector<LayerPlan> layers;
  backends::metal::KernelNeeds kernels;  // of the matrices above and of the Blocks

  // Where in the file the last tensor of the plan ends. What follows, such as the weights of an MTP
  // head (arch-descriptor.md §4.1), is neither mapped nor counted.
  uint64_t weights_end = 0;
  uint64_t state_bytes_per_position = 0;  // every layer
  uint64_t carry_bytes = 0;               // recurrent state of every layer
  uint64_t kept_bytes_per_token = 0;      // every layer
  std::vector<core::RopeDesc> ropes;      // distinct rotary tables
  // Most tokens of a chunk, unless a session asks for others. Blocks can raise it.
  uint32_t prefill_rows = kMinPrefillRows;
  // Most tokens of a pass whose matmul inputs are half: what all Blocks take.
  uint32_t half_input_rows = backends::metal::MetalOps::kHalfInputRowsMax;
  // Most tokens of a pass that may turn out to be wrong from some place on (ADR-025): those that
  // read the weights once, if every recurrent state can be brought back to that place. 1: none.
  uint32_t draft_rows = 1;

  // For any chunk of 1 ... `rows` tokens: the Blocks run one after another in the same buffer, so
  // it is as large as the neediest one asks for (Block::scratch_bytes()), which can be another one
  // for few rows than for many.
  [[nodiscard]] uint64_t scratch_bytes(uint32_t rows) const;
};

// arch-descriptor.md §6 rules 2–4 plus the limits of the current kernels. kUnsupported for
// features not implemented yet, kFormat for a missing or mis-shaped tensor.
Result<ExecutionPlan> build_execution_plan(const format::SdxHeader& header);

// f32 inverse frequencies of the plan's rotary tables, one after another (HF semantics); empty
// without RoPE.
std::vector<float> rope_inv_freq(const ExecutionPlan& plan);

}  // namespace sydrix::runtime
