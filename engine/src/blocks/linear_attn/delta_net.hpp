#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

#include "backends/metal/ops_delta_net.hpp"
#include "blocks/block.hpp"
#include "blocks/regions.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"

namespace sydrix::blocks {

// mixer kinds "kda" (Kimi delta attention, arch-descriptor.md §4.2) and "gated_delta_net" (§4.5):
// linear attention with the delta rule. No cache; its state, a matrix per head and the last inputs
// of the convolutions, is recurrent (BlockFootprint::carry_bytes).
struct DeltaNetParams {
  bool gated = false;  // "gated_delta_net"
  uint32_t n_heads = 0;
  uint32_t n_qk_heads = 0;  // of the queries and keys; "kda": n_heads
  uint32_t head_dim = 0;
  uint32_t conv_kernel = 0;
  float decay_floor = 0.0F;  // "kda" only
  // Of the norm of the output, which has plain weights in the models that have one: no relation
  // to the offset of the norms of the model.
  float o_norm_offset = 0.0F;

  [[nodiscard]] uint32_t width() const { return n_heads * head_dim; }
  // "kda": q, k, f, g, b, v; "gated_delta_net": q, k, v, z, b, a
  [[nodiscard]] uint32_t proj_width() const {
    return gated ? 2 * (n_qk_heads * head_dim + width() + n_heads) : 5 * width() + n_heads;
  }
  // q, k and v have one each.
  [[nodiscard]] uint32_t convolutions() const { return 2 * n_qk_heads * head_dim + width(); }
};

struct DeltaNetWeights {
  format::MatrixRef proj;                     // [proj_width, hidden]
  backends::metal::DeltaNetWeightRefs state;  // f32
  format::MatrixRef o;                        // [hidden, width]
};

Result<DeltaNetParams> parse_delta_net(const core::SubBlockDesc& mixer);

class DeltaNetBlock final : public Block {
 public:
  static constexpr std::string_view kKind = "delta_net";
  static Result<std::unique_ptr<Block>> create(const core::SubBlockDesc& desc,
                                               const core::ArchDescriptor& arch);

  [[nodiscard]] std::string_view kind() const override { return kKind; }
  [[nodiscard]] BlockFootprint footprint() const override;
  Status bind(WeightBinder& binder, const std::string& layer) override;
  void encode(backends::metal::MetalOps& ops, const BlockIo& io) const override;
  void replay(backends::metal::MetalOps& ops, const BlockIo& io) const override;
  [[nodiscard]] uint64_t scratch_bytes(uint32_t rows) const override;

  [[nodiscard]] const DeltaNetParams& params() const { return p_; }
  [[nodiscard]] const DeltaNetWeights& weights() const { return w_; }

 private:
  struct Layout;  // the regions of the scratch

  DeltaNetBlock(const DeltaNetParams& p, const core::ArchDescriptor& arch);
  [[nodiscard]] Layout layout(uint32_t rows, Regions& scratch) const;

  DeltaNetParams p_;
  DeltaNetWeights w_;
  uint32_t hidden_;
  backends::metal::DeltaNetSpec spec_;
};

}  // namespace sydrix::blocks
