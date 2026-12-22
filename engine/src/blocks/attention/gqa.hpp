#pragma once

#include <cstdint>
#include <memory>

#include "blocks/block.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"

namespace sydrix::blocks {

// mixer kind "gqa" (arch-descriptor.md §4): grouped-query attention with optional per-head
// QK RMSNorm and QKV bias, rotary embedding from ArchDescriptor::rope, f16 KV cache as state.
struct GqaParams {
  uint32_t n_heads = 0;
  uint32_t n_kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t rotary_dim = 0;  // resolved: rope.rotary_dim or head_dim; 0 when rope.kind == none
  bool qk_norm = false;
  bool bias = false;

  [[nodiscard]] backends::metal::HeadShape heads() const { return {n_heads, n_kv_heads, head_dim}; }
};

struct GqaWeights {
  runtime::MatrixRef qkv;             // [qkv_width, hidden], rows Q | K | V
  runtime::WeightRef bias;            // [qkv_width], when params.bias
  runtime::WeightRef q_norm, k_norm;  // [head_dim], when params.qk_norm
  runtime::MatrixRef o;               // [hidden, q_width]
};

// Largest head_dim the attention kernel handles (8 values per SIMD lane).
inline constexpr uint32_t kMaxHeadDim = 256;

// Parses and validates the "gqa" parameters, including the limits of the current kernels
// (kUnsupported) — Block::validate() in development-plan.md §4.
Result<GqaParams> parse_gqa(const core::SubBlockDesc& mixer, const core::ArchDescriptor& arch);

class GqaBlock final : public Block {
 public:
  static constexpr BlockKind kKind = BlockKind::kGqa;
  static Result<std::unique_ptr<Block>> create(const core::SubBlockDesc& desc,
                                               const core::ArchDescriptor& arch);

  [[nodiscard]] BlockKind kind() const override { return kKind; }
  [[nodiscard]] BlockFootprint footprint() const override;
  Status bind(WeightBinder& binder, uint32_t layer) override;
  void encode(backends::metal::MetalOps& ops, const BlockIo& io) const override;

  [[nodiscard]] const GqaParams& params() const { return p_; }
  [[nodiscard]] const GqaWeights& weights() const { return w_; }

 private:
  GqaBlock(const GqaParams& p, const core::ArchDescriptor& arch);

  GqaParams p_;
  GqaWeights w_;
  backends::metal::HeadShape heads_;
  uint32_t hidden_;
  backends::metal::NormSpec norm_;  // QK-norm
  bool neox_;
};

}  // namespace sydrix::blocks
