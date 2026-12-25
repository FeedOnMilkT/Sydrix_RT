#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

#include "backends/metal/ops_latent.hpp"
#include "blocks/block.hpp"
#include "blocks/regions.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"

namespace sydrix::blocks {

// mixer kind "gated_mla" (arch-descriptor.md §4.3): multi-head latent attention with a gate per
// head. The cache holds the latent and the rotated key of a position, which all heads share.
struct GatedMlaParams {
  uint32_t n_heads = 0;
  uint32_t q_rank = 0;
  uint32_t kv_rank = 0;
  uint32_t nope_dim = 0;
  uint32_t v_dim = 0;
  core::RopeDesc rope;  // rotary_dim: of the rotated part of a head

  // q latent, kv latent, rotary key, gates
  [[nodiscard]] uint32_t down_width() const { return q_rank + kv_rank + rope.rotary_dim + n_heads; }
  [[nodiscard]] uint32_t head_dim() const { return nope_dim + rope.rotary_dim; }
  [[nodiscard]] uint32_t q_width() const { return n_heads * head_dim(); }
  [[nodiscard]] uint32_t v_width() const { return n_heads * v_dim; }
  [[nodiscard]] uint32_t cache_width() const { return kv_rank + rope.rotary_dim; }
};

struct GatedMlaWeights {
  format::MatrixRef down;             // [down_width, hidden]
  format::WeightRef q_norm, kv_norm;  // [q_rank], [kv_rank]
  format::MatrixRef q_up;             // [q_width, q_rank]
  format::MatrixPart k_up_t;          // n_heads times [kv_rank, nope_dim]
  format::MatrixPart v_up;            // n_heads times [v_dim, kv_rank]
  format::MatrixRef o;                // [hidden, v_width]
};

Result<GatedMlaParams> parse_gated_mla(const core::SubBlockDesc& mixer,
                                       const core::ArchDescriptor& arch);

class GatedMlaBlock final : public Block {
 public:
  static constexpr std::string_view kKind = "gated_mla";
  static Result<std::unique_ptr<Block>> create(const core::SubBlockDesc& desc,
                                               const core::ArchDescriptor& arch);

  [[nodiscard]] std::string_view kind() const override { return kKind; }
  [[nodiscard]] BlockFootprint footprint() const override;
  Status bind(WeightBinder& binder, const std::string& layer) override;
  void encode(backends::metal::MetalOps& ops, const BlockIo& io) const override;
  [[nodiscard]] uint64_t scratch_bytes(uint32_t rows) const override;

  [[nodiscard]] const GatedMlaParams& params() const { return p_; }
  [[nodiscard]] const GatedMlaWeights& weights() const { return w_; }

 private:
  struct Layout;  // the regions of the scratch

  GatedMlaBlock(const GatedMlaParams& p, const core::ArchDescriptor& arch);
  // `unfolded`: the attention goes the way of MetalOps::latent_attention_unfolded().
  [[nodiscard]] Layout layout(uint32_t rows, bool unfolded, Regions& scratch) const;

  GatedMlaParams p_;
  GatedMlaWeights w_;
  uint32_t hidden_;
  backends::metal::LatentSpec spec_;
};

}  // namespace sydrix::blocks
