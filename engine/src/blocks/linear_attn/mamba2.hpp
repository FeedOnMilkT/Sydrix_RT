#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

#include "backends/metal/ops_mamba2.hpp"
#include "blocks/block.hpp"
#include "blocks/regions.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"

namespace sydrix::blocks {

// mixer kind "mamba2" (arch-descriptor.md §4.6): a selective state space model. No cache; its
// state, [head_dim, d_state] per head and the last inputs of the convolutions, is recurrent
// (BlockFootprint::carry_bytes).
struct Mamba2Params {
  uint32_t n_heads = 0;
  uint32_t head_dim = 0;
  uint32_t d_state = 0;
  uint32_t n_groups = 0;
  uint32_t conv_kernel = 0;
  bool conv_bias = false;
  // Of the norm of the output, which has plain weights in the models that have one: no relation
  // to the offset of the norms of the model.
  float o_norm_offset = 0.0F;

  [[nodiscard]] uint32_t width() const { return n_heads * head_dim; }
  [[nodiscard]] uint32_t channels() const { return width() + 2 * n_groups * d_state; }
  // z, x, B, C, dt
  [[nodiscard]] uint32_t proj_width() const { return width() + channels() + n_heads; }
};

struct Mamba2Weights {
  format::MatrixRef proj;                   // [proj_width, hidden]
  backends::metal::Mamba2WeightRefs state;  // f32
  format::MatrixRef o;                      // [hidden, width]
};

Result<Mamba2Params> parse_mamba2(const core::SubBlockDesc& mixer);

class Mamba2Block final : public Block {
 public:
  static constexpr std::string_view kKind = "mamba2";
  static Result<std::unique_ptr<Block>> create(const core::SubBlockDesc& desc,
                                               const core::ArchDescriptor& arch);

  [[nodiscard]] std::string_view kind() const override { return kKind; }
  [[nodiscard]] BlockFootprint footprint() const override;
  Status bind(WeightBinder& binder, const std::string& layer) override;
  void encode(backends::metal::MetalOps& ops, const BlockIo& io) const override;
  [[nodiscard]] uint64_t scratch_bytes(uint32_t rows) const override;

  [[nodiscard]] const Mamba2Params& params() const { return p_; }
  [[nodiscard]] const Mamba2Weights& weights() const { return w_; }

 private:
  struct Layout;  // the regions of the scratch

  Mamba2Block(const Mamba2Params& p, const core::ArchDescriptor& arch);
  [[nodiscard]] Layout layout(uint32_t rows, Regions& scratch) const;

  Mamba2Params p_;
  Mamba2Weights w_;
  uint32_t hidden_;
  backends::metal::Mamba2Spec spec_;
};

}  // namespace sydrix::blocks
