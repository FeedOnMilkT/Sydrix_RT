#pragma once

#include <cstdint>
#include <memory>

#include "blocks/block.hpp"
#include "blocks/regions.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"

namespace sydrix::blocks {

// mixer kind "kda" (arch-descriptor.md §4.2): Kimi delta attention. No cache; its state, a matrix
// per head and the last inputs of the convolutions, is recurrent (BlockFootprint::carry_bytes).
struct KdaParams {
  uint32_t n_heads = 0;
  uint32_t head_dim = 0;
  uint32_t conv_kernel = 0;
  float decay_floor = 0.0F;

  [[nodiscard]] uint32_t width() const { return n_heads * head_dim; }
  // q, k, f, g, b, v
  [[nodiscard]] uint32_t proj_width() const { return 5 * width() + n_heads; }
};

struct KdaWeights {
  format::MatrixRef proj;                // [proj_width, hidden]
  backends::metal::KdaWeightRefs state;  // f32
  format::MatrixRef o;                   // [hidden, width]
};

Result<KdaParams> parse_kda(const core::SubBlockDesc& mixer);

class KdaBlock final : public Block {
 public:
  static constexpr BlockKind kKind = BlockKind::kKda;
  static Result<std::unique_ptr<Block>> create(const core::SubBlockDesc& desc,
                                               const core::ArchDescriptor& arch);

  [[nodiscard]] BlockKind kind() const override { return kKind; }
  [[nodiscard]] BlockFootprint footprint() const override;
  Status bind(WeightBinder& binder, const std::string& layer) override;
  void encode(backends::metal::MetalOps& ops, const BlockIo& io) const override;
  [[nodiscard]] uint64_t scratch_bytes(uint32_t rows) const override;

  [[nodiscard]] const KdaParams& params() const { return p_; }
  [[nodiscard]] const KdaWeights& weights() const { return w_; }

 private:
  struct Layout;  // the regions of the scratch

  KdaBlock(const KdaParams& p, const core::ArchDescriptor& arch);
  [[nodiscard]] Layout layout(uint32_t rows, Regions& scratch) const;

  KdaParams p_;
  KdaWeights w_;
  uint32_t hidden_;
  backends::metal::KdaSpec spec_;
};

}  // namespace sydrix::blocks
