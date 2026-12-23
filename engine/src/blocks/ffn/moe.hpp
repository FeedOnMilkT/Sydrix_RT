#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "blocks/block.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"

namespace sydrix::blocks {

// ffn kind "moe" (arch-descriptor.md §4): a softmax router sends every token to top_k of n_experts
// SwiGLU experts, whose outputs are summed with the router's probabilities.
struct MoeParams {
  uint32_t n_experts = 0;
  uint32_t top_k = 0;
  uint32_t expert_intermediate = 0;
  bool norm_topk = false;  // the probabilities of the chosen experts are scaled to sum up to 1
};

struct MoeWeights {
  format::WeightRef router;    // f32 [n_experts, hidden]
  format::MatrixPart gate_up;  // per expert [2 * expert_intermediate, hidden], rows gate | up
  format::MatrixPart down;     // per expert [hidden, expert_intermediate]
};

Result<MoeParams> parse_moe(const core::SubBlockDesc& ffn);

class MoeBlock final : public Block {
 public:
  static constexpr BlockKind kKind = BlockKind::kMoe;
  static Result<std::unique_ptr<Block>> create(const core::SubBlockDesc& desc,
                                               const core::ArchDescriptor& arch);

  [[nodiscard]] BlockKind kind() const override { return kKind; }
  [[nodiscard]] BlockFootprint footprint() const override;
  Status bind(WeightBinder& binder, const std::string& layer) override;
  void encode(backends::metal::MetalOps& ops, const BlockIo& io) const override;
  Result<std::unique_ptr<Block>> without_experts(std::span<const uint32_t> experts) const override;
  void route(backends::metal::MetalOps& ops, const BlockIo& io, backends::metal::BufView rows,
             uint32_t stride) const override;

  [[nodiscard]] const MoeParams& params() const { return p_; }
  [[nodiscard]] const MoeWeights& weights() const { return w_; }

 private:
  struct Regions;  // of the scratch

  MoeBlock(const MoeParams& p, uint32_t hidden) : p_(p), hidden_(hidden) {}
  [[nodiscard]] Regions regions(const BlockIo& io) const;
  [[nodiscard]] backends::metal::MoeSpec spec() const;

  MoeParams p_;
  MoeWeights w_;
  uint32_t hidden_;
  std::vector<uint32_t> missing_;  // the experts that another compute unit has
};

}  // namespace sydrix::blocks
