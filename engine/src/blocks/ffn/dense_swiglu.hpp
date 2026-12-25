#pragma once

#include <cstdint>
#include <memory>
#include <string_view>

#include "blocks/block.hpp"
#include "blocks/regions.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"

namespace sydrix::blocks {

// ffn kind "dense_swiglu" (arch-descriptor.md §4): down(silu(gate(x)) * up(x)), gate/up fused.
struct DenseSwigluParams {
  uint32_t intermediate = 0;
};

struct DenseSwigluWeights {
  format::MatrixRef gate_up;  // [2 * intermediate, hidden], rows gate | up
  format::MatrixRef down;     // [hidden, intermediate]
};

Result<DenseSwigluParams> parse_dense_swiglu(const core::SubBlockDesc& ffn);

class DenseSwigluBlock final : public Block {
 public:
  static constexpr std::string_view kKind = "dense_swiglu";
  static Result<std::unique_ptr<Block>> create(const core::SubBlockDesc& desc,
                                               const core::ArchDescriptor& arch);

  [[nodiscard]] std::string_view kind() const override { return kKind; }
  [[nodiscard]] BlockFootprint footprint() const override;
  Status bind(WeightBinder& binder, const std::string& layer) override;
  void encode(backends::metal::MetalOps& ops, const BlockIo& io) const override;
  [[nodiscard]] uint64_t scratch_bytes(uint32_t rows) const override;
  Result<std::unique_ptr<Block>> without_last_units(uint32_t units,
                                                    WeightBinder& binder) const override;

  [[nodiscard]] const DenseSwigluParams& params() const { return p_; }
  [[nodiscard]] const DenseSwigluWeights& weights() const { return w_; }

 private:
  struct Layout;  // the regions of the scratch

  DenseSwigluBlock(const DenseSwigluParams& p, uint32_t hidden) : p_(p), hidden_(hidden) {}
  [[nodiscard]] Layout layout(uint32_t rows, Regions& scratch) const;

  DenseSwigluParams p_;
  DenseSwigluWeights w_;
  uint32_t hidden_;
};

}  // namespace sydrix::blocks
