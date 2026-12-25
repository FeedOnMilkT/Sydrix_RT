#pragma once

#include <array>
#include <cstdint>
#include <span>

#include "backends/metal/ops.hpp"
#include "common/sdx_params_moe.h"

// Mixtures of experts (engine/shaders/moe).
namespace sydrix::backends::metal {

extern const OpFamily kMoeOps;

// A mixture-of-experts FFN (k_moe.metal). The last n_shared of the n_experts stacked matrices are
// not up to the router: they take the last n_shared of a token's top_k entries.
struct MoeSpec {
  uint32_t n_experts = 0;
  uint32_t top_k = 0;
  uint32_t hidden = 0;
  uint32_t inter = 0;  // units of one expert
  // The router, see SdxMoeParams.
  uint32_t n_shared = 0;
  bool norm_topk = false;
  bool sigmoid = false;
  uint32_t groups = 1;
  uint32_t groups_used = 1;
  float scale = 1.0F;
  // Bit e: expert e is left out of moe_ffn_sorted(), and another compute unit adds its share.
  std::array<uint32_t, SDX_MOE_MAX_EXPERTS / 32> absent{};
  // The busiest experts of a chunk leave their first entries to another compute unit:
  // moe_sort() picks them, moe_gather() and moe_add_picked() are the way there and back.
  uint32_t picks = 0;
  uint32_t pick_tokens = 0;
  uint32_t head = 0;  // eighths of the product with gate | up before a CommandStream::yield()
};

// Where the tokens of a chunk go: `entries` = rows * top_k pairs of a token and a chosen expert.
struct MoeRouting {
  BufView logits;   // f32 [rows, n_experts - n_shared]
  BufView experts;  // uint32 [entries]
  BufView probs;    // f32 [entries]
  // Filled by moe_sort() only.
  BufView order;   // uint32 [entries]: sorted by expert
  BufView place;   // uint32 [entries]: its inverse
  BufView tiles;   // SdxMoeTile, sdx_moe_tiles_at(entries, n_experts, SDX_GEMM_SHAPES) of them
  BufView grids;   // indirect dispatch grids, see SDX_MOE_GRID_*
  BufView picked;  // SdxMoeTile [MoeSpec::picks]
  static constexpr uint32_t kGridBytes = 3 * sizeof(uint32_t);
  static constexpr uint32_t kGridsBytes = SDX_MOE_GRID_SETS * SDX_GEMM_SHAPES * kGridBytes;
};

// Surfaces of another compute unit, f16 in channel rows: [experts, channels, tokens].
struct ExpertRows {
  BufView rows;
  uint32_t stride = 0;
  uint32_t experts = 0;     // of one call
  uint32_t first_pick = 0;  // the first of them in MoeRouting::picked
  float shrink = 1.0F;      // the results are smaller by this factor, to stay in range
};

// Mixture of experts. route() fills `r` for x[rows, hidden]; `router` is f32 [n_experts -
// n_shared, hidden], `bias` (which may be absent) one value for each of its rows.
void moe_route(MetalOps& ops, BufView x, const format::WeightRef& router,
               const format::WeightRef& bias, const MoeRouting& r, const MoeSpec& spec,
               uint32_t rows);
// Whether `rows` tokens are worth sorting by expert. If not: moe_gate_up() and moe_down().
// Otherwise: moe_sort() and moe_ffn_sorted().
bool moe_sorts(const MetalOps& ops, uint32_t rows);
// act[entries, inter] = p * silu(gate x) * up x, then out[rows, hidden] = sum of down act.
void moe_gate_up(MetalOps& ops, BufView x, const format::MatrixPart& gate_up, const MoeRouting& r,
                 BufView act, const MoeSpec& spec, uint32_t rows);
void moe_down(MetalOps& ops, BufView act, const format::MatrixPart& down, const MoeRouting& r,
              BufView out, const MoeSpec& spec, uint32_t rows);
void moe_sort(MetalOps& ops, const MoeRouting& r, const MoeSpec& spec, uint32_t rows);
// For another compute unit that has the shares of `experts`: how likely each token goes to each
// of them (0: not chosen), f16 [experts, stride] in channel rows.
void moe_channel_rows(MetalOps& ops, const MoeRouting& r, std::span<const uint32_t> experts,
                      BufView y, const MoeSpec& spec, uint32_t rows, uint32_t stride);
// The whole FFN after moe_sort(). act: f32 [entries, inter], results: f32 [entries, hidden].
void moe_ffn_sorted(MetalOps& ops, BufView x, const format::MatrixPart& gate_up,
                    const format::MatrixPart& down, const MoeRouting& r, BufView act,
                    BufView results, BufView out, const MoeSpec& spec, uint32_t rows);
// For the unit that has picked experts, after moe_sort(): the activations of their entries, and
// out[rows, hidden] += its results times the probabilities.
void moe_gather(MetalOps& ops, BufView x, const MoeRouting& r, const ExpertRows& y,
                const MoeSpec& spec, uint32_t rows);
void moe_add_picked(MetalOps& ops, const ExpertRows& y, const MoeRouting& r, BufView out,
                    const MoeSpec& spec, uint32_t rows);

}  // namespace sydrix::backends::metal
