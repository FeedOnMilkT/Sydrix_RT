#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

#include "blocks/block.hpp"
#include "blocks/regions.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"

namespace sydrix::blocks {

// ffn kind "dense" (arch-descriptor.md §4): down(act(up(x))), without a gate. The only activation
// so far is "relu2", max(x, 0)^2.
struct DenseParams {
  uint32_t intermediate = 0;
};

struct DenseWeights {
  format::MatrixRef up;    // [intermediate, hidden]
  format::MatrixRef down;  // [hidden, intermediate]
};

Result<DenseParams> parse_dense(const core::SubBlockDesc& ffn);

class DenseBlock final : public Block {
 public:
  static constexpr std::string_view kKind = "dense";
  static Result<std::unique_ptr<Block>> create(const core::SubBlockDesc& desc,
                                               const core::ArchDescriptor& arch);

  [[nodiscard]] std::string_view kind() const override { return kKind; }
  [[nodiscard]] BlockFootprint footprint() const override {
    return {.half_input_rows = backends::metal::MetalOps::kHalfInputRowsMax};
  }
  Status bind(WeightBinder& binder, const std::string& layer) override;
  void encode(backends::metal::MetalOps& ops, const BlockIo& io) const override;
  [[nodiscard]] uint64_t scratch_bytes(uint32_t rows) const override;

  [[nodiscard]] const DenseParams& params() const { return p_; }
  [[nodiscard]] const DenseWeights& weights() const { return w_; }

 private:
  struct Layout;  // the regions of the scratch

  DenseBlock(const DenseParams& p, uint32_t hidden) : p_(p), hidden_(hidden) {}
  [[nodiscard]] Layout layout(uint32_t rows, Regions& scratch) const;

  DenseParams p_;
  DenseWeights w_;
  uint32_t hidden_;
};

}  // namespace sydrix::blocks
