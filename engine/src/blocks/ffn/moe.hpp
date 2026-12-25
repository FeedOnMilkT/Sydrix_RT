#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "backends/metal/ops_moe.hpp"
#include "blocks/block.hpp"
#include "blocks/regions.hpp"
#include "core/arch_descriptor.hpp"
#include "core/status.hpp"

namespace sydrix::blocks {

// ffn kind "moe" (arch-descriptor.md §4): a router sends every token to top_k of n_experts SwiGLU
// experts, whose outputs are summed with the router's probabilities; n_shared others take part in
// every token as they are.
struct MoeParams {
  uint32_t n_experts = 0;
  uint32_t top_k = 0;
  uint32_t n_shared = 0;
  uint32_t expert_intermediate = 0;
  // The router (arch-descriptor.md §4.4).
  bool sigmoid = false;    // scores: of each logit, otherwise softmax
  bool norm_topk = false;  // the probabilities of the chosen experts are scaled to sum up to 1
  float scale = 1.0F;
  bool bias = false;
  uint32_t groups = 1;
  uint32_t groups_used = 1;

  // With the shared ones, which the weights and the kernels treat like the others.
  [[nodiscard]] uint32_t stacked() const { return n_experts + n_shared; }
  [[nodiscard]] uint32_t per_token() const { return top_k + n_shared; }
};

struct MoeWeights {
  format::WeightRef router;       // f32 [n_experts, hidden]
  format::WeightRef router_bias;  // [n_experts], absent without MoeParams::bias
  format::MatrixPart gate_up;     // per stacked expert [2 * expert_intermediate, hidden], gate | up
  format::MatrixPart down;        // and [hidden, expert_intermediate]
};

Result<MoeParams> parse_moe(const core::SubBlockDesc& ffn);

class MoeBlock final : public Block {
 public:
  static constexpr std::string_view kKind = "moe";
  static Result<std::unique_ptr<Block>> create(const core::SubBlockDesc& desc,
                                               const core::ArchDescriptor& arch);

  [[nodiscard]] std::string_view kind() const override { return kKind; }
  [[nodiscard]] BlockFootprint footprint() const override;
  Status bind(WeightBinder& binder, const std::string& layer) override;
  void encode(backends::metal::MetalOps& ops, const BlockIo& io) const override;
  [[nodiscard]] uint64_t scratch_bytes(uint32_t rows) const override;
  Result<std::unique_ptr<Block>> without_experts(std::span<const uint32_t> experts) const override;
  void route(backends::metal::MetalOps& ops, const BlockIo& io, backends::metal::BufView rows,
             uint32_t stride) const override;
  [[nodiscard]] Routes routes(const BlockIo& io) const override;

  [[nodiscard]] const MoeParams& params() const { return p_; }
  [[nodiscard]] const MoeWeights& weights() const { return w_; }

 private:
  struct Layout;  // the regions of the scratch

  MoeBlock(const MoeParams& p, uint32_t hidden) : p_(p), hidden_(hidden) {}
  [[nodiscard]] Layout layout(uint32_t rows, Regions& scratch) const;
  [[nodiscard]] backends::metal::MoeSpec spec() const;

  MoeParams p_;
  MoeWeights w_;
  uint32_t hidden_;
  std::vector<uint32_t> missing_;  // the experts that another compute unit has
};

}  // namespace sydrix::blocks
