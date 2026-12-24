// MetalOps of Kimi delta attention (k_kda.metal).
#include "backends/metal/encode.hpp"
#include "backends/metal/ops.hpp"

namespace sydrix::backends::metal {

void MetalOps::kda(BufView proj, const KdaWeightRefs& w, BufView carry_in, BufView carry_out,
                   BufView scratch, BufView y, const KdaSpec& spec, uint32_t rows, bool fresh) {
  const SdxKdaParams params{
      rows,          spec.n_heads,    spec.taps, fresh ? 1U : 0U, spec.decay_floor,
      spec.norm.eps, spec.norm.offset};
  constexpr uint32_t kColumnGroups = SDX_KDA_HEAD_DIM / SDX_KDA_COLUMNS;
  // The state goes through memory once each way; per token S is scaled, read, corrected and read.
  const uint64_t cells = uint64_t{spec.n_heads} * SDX_KDA_HEAD_DIM * SDX_KDA_HEAD_DIM;
  const uint64_t state_bytes = 2 * cells * sizeof(float);
  const uint64_t flops = 7 * cells * rows;
  if (rows < SDX_KDA_BLOCK) {
    auto* e = stream_.begin("kda", state_bytes, flops);
    set(e, proj, 0);
    e->setBuffer(weights_, w.conv.offset, 1);
    e->setBuffer(weights_, w.decay_bias.offset, 2);
    e->setBuffer(weights_, w.decay_scale.offset, 3);
    e->setBuffer(weights_, w.o_norm.offset, 4);
    set(e, carry_in, 5);
    set(e, carry_out, 6);
    set(e, y, 7);
    set_params(e, params, 8);
    e->setComputePipelineState(k_.kda.get(half_inputs_));
    e->dispatchThreadgroups(MTL::Size(spec.n_heads, 1, 1),
                            MTL::Size(kColumnGroups * kSimdWidth, 1, 1));
    return;
  }
  auto* e = stream_.begin("kda_blocks");
  set(e, proj, 0);
  e->setBuffer(weights_, w.conv.offset, 1);
  e->setBuffer(weights_, w.decay_bias.offset, 2);
  e->setBuffer(weights_, w.decay_scale.offset, 3);
  set(e, carry_in, 4);
  set(e, scratch, 5);
  set_params(e, params, 6);
  e->setComputePipelineState(k_.kda_blocks);
  e->dispatchThreadgroups(MTL::Size(spec.n_heads, ceil_div(rows, SDX_KDA_BLOCK), 1),
                          MTL::Size(SDX_KDA_BLOCK * kSimdWidth, 1, 1));

  e = stream_.begin("kda_recur", state_bytes, flops);
  set(e, scratch, 0);
  set(e, proj, 1);
  set(e, carry_in, 2);
  set(e, carry_out, 3);
  set(e, y, 4);
  set_params(e, params, 5);
  e->setComputePipelineState(k_.kda_recur);
  e->dispatchThreadgroups(MTL::Size(SDX_KDA_HEAD_DIM / (8 * SDX_KDA_WIDE), spec.n_heads, 1),
                          MTL::Size(kSimdWidth, 1, 1));

  e = stream_.begin("kda_out");
  set(e, y, 0);
  set(e, proj, 1);
  e->setBuffer(weights_, w.o_norm.offset, 2);
  set_params(e, params, 3);
  e->setComputePipelineState(k_.kda_out);
  e->dispatchThreadgroups(MTL::Size(spec.n_heads, rows, 1), MTL::Size(kSimdWidth, 1, 1));
}

}  // namespace sydrix::backends::metal
