#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

#include "backends/metal/ops_attention.hpp"
#include "blocks/block.hpp"
#include "blocks/regions.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"

namespace sydrix::blocks {

// mixer kinds "gqa" and "swa" (arch-descriptor.md §4): grouped-query attention over everything
// before, or over a sliding window, with optional per-head QK RMSNorm, QKV bias and output gate,
// rotary embedding (core::rope_of) and an f16 KV cache as state.
struct GqaParams {
  uint32_t n_heads = 0;
  uint32_t n_kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t window = SDX_ATTN_NO_WINDOW;  // positions attended, the query's own included
  core::RopeDesc rope;                   // rotary_dim resolved: 0 when kind == none, else never 0
  bool qk_norm = false;
  bool bias = false;
  bool output_gate = false;  // the attention output is multiplied by the sigmoid of a projection

  [[nodiscard]] format::HeadShape heads() const {
    format::HeadShape h{n_heads, n_kv_heads, head_dim};
    h.lead = output_gate ? h.q_width() : 0;  // the gate
    return h;
  }
  // Multiplies the scores. YaRN's factor applies to Q and K, that is to their product twice.
  [[nodiscard]] float scale() const;
};

struct GqaWeights {
  format::MatrixRef qkv;             // [row_width, hidden], rows (gate |) Q | K | V
  format::WeightRef bias;            // [row_width], when params.bias
  format::WeightRef q_norm, k_norm;  // [head_dim], when params.qk_norm
  format::MatrixRef o;               // [hidden, q_width]
};

// Largest head_dim the attention kernel handles (8 values per SIMD lane).
inline constexpr uint32_t kMaxHeadDim = 256;

// Parses and validates the "gqa" / "swa" parameters, including the limits of the current kernels
// (kUnsupported) — Block::validate() in development-plan.md §4.
Result<GqaParams> parse_gqa(const core::SubBlockDesc& mixer, const core::ArchDescriptor& arch);

class GqaBlock final : public Block {
 public:
  static constexpr std::string_view kKind = "gqa";
  static Result<std::unique_ptr<Block>> create(const core::SubBlockDesc& desc,
                                               const core::ArchDescriptor& arch);

  [[nodiscard]] std::string_view kind() const override { return kKind; }
  [[nodiscard]] BlockFootprint footprint() const override;
  Status bind(WeightBinder& binder, const std::string& layer) override;
  void encode(backends::metal::MetalOps& ops, const BlockIo& io) const override;
  [[nodiscard]] uint64_t scratch_bytes(uint32_t rows) const override;
  [[nodiscard]] uint32_t input_projection() const override { return heads_.row_width(); }

  [[nodiscard]] const GqaParams& params() const { return p_; }
  [[nodiscard]] const GqaWeights& weights() const { return w_; }

 private:
  struct Layout;  // the regions of the scratch

  GqaBlock(const GqaParams& p, const core::ArchDescriptor& arch);
  [[nodiscard]] Layout layout(uint32_t rows, Regions& scratch) const;

  GqaParams p_;
  GqaWeights w_;
  format::HeadShape heads_;
  uint32_t hidden_;
  backends::metal::NormSpec norm_;  // QK-norm
};

}  // namespace sydrix::blocks
