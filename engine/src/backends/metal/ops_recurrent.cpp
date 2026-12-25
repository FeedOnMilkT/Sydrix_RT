// MetalOps of the mixers with a recurrent state: linear attention with the delta rule
// (k_delta_net.metal) and Mamba-2 (k_mamba2.metal).
#include "backends/metal/encode.hpp"
#include "backends/metal/ops.hpp"

namespace sydrix::backends::metal {

void MetalOps::delta_net(BufView proj, const DeltaNetWeightRefs& w, BufView carry_in,
                         BufView carry_out, BufView scratch, BufView y, const DeltaNetSpec& spec,
                         uint32_t rows, bool fresh) {
  const auto& kernels = k_.delta_net[spec.gated ? 1 : 0];
  constexpr uint32_t kColumnGroups = SDX_DELTA_HEAD_DIM / SDX_DELTA_COLUMNS;
  // The state goes through memory once each way; per token S is scaled, read, corrected and read.
  const uint64_t cells = uint64_t{spec.n_heads} * SDX_DELTA_HEAD_DIM * SDX_DELTA_HEAD_DIM;
  const uint64_t state_bytes = 2 * cells * sizeof(float);
  const auto params = [&](uint32_t n, bool first) {
    return SdxDeltaParams{n,
                          spec.n_heads,
                          spec.n_qk_heads,
                          spec.taps,
                          first && fresh,
                          spec.decay_floor,
                          spec.norm.eps,
                          spec.norm.offset};
  };
  if (rows < SDX_DELTA_BLOCK) {
    auto* e = stream_.begin("delta_net", state_bytes, 7 * cells * rows);
    set(e, proj, 0);
    set(e, weights_.at(w.conv.offset), 1);
    set(e, weights_.at(w.decay_bias.offset), 2);
    set(e, weights_.at(w.decay_scale.offset), 3);
    set(e, weights_.at(w.o_norm.offset), 4);
    set(e, carry_in, 5);
    set(e, carry_out, 6);
    set(e, y, 7);
    set_params(e, params(rows, true), 8);
    e->setComputePipelineState(kernels.few.get(half_inputs_));
    e->dispatchThreadgroups(MTL::Size(spec.n_heads, 1, 1),
                            MTL::Size(kColumnGroups * kSimdWidth, 1, 1));
    return;
  }
  // Groups of blocks, so that `scratch` holds only so many (DeltaNetSpec::kGroupBytes). A group
  // goes on from the state that the one before it left in `carry_out`, as the chunks of a context
  // do; each of its three ops waits for the one before it (begin()), which the next group's first
  // one needs for `scratch`, too.
  const uint32_t group_rows = spec.blocks_per_group() * SDX_DELTA_BLOCK;
  const uint32_t width = spec.n_heads * SDX_DELTA_HEAD_DIM;
  for (uint32_t first = 0; first < rows; first += group_rows) {
    const uint32_t n = std::min(group_rows, rows - first);
    const SdxDeltaParams group = params(n, first == 0);
    const BufView in = first == 0 ? carry_in : carry_out;
    const BufView group_proj = proj.f32_at(uint64_t{first} * spec.proj_width);
    const BufView group_y = y.f32_at(uint64_t{first} * width);

    auto* e = stream_.begin("delta_net_blocks");
    set(e, group_proj, 0);
    set(e, weights_.at(w.conv.offset), 1);
    set(e, weights_.at(w.decay_bias.offset), 2);
    set(e, weights_.at(w.decay_scale.offset), 3);
    set(e, in, 4);
    set(e, scratch, 5);
    set_params(e, group, 6);
    e->setComputePipelineState(kernels.blocks);
    e->dispatchThreadgroups(MTL::Size(spec.n_heads, ceil_div(n, SDX_DELTA_BLOCK), 1),
                            MTL::Size(SDX_DELTA_BLOCK * kSimdWidth, 1, 1));

    e = stream_.begin("delta_net_recur", state_bytes, 7 * cells * n);
    set(e, scratch, 0);
    set(e, group_proj, 1);
    set(e, in, 2);
    set(e, carry_out, 3);
    set(e, group_y, 4);
    set_params(e, group, 5);
    e->setComputePipelineState(kernels.recur);
    e->dispatchThreadgroups(MTL::Size(SDX_DELTA_HEAD_DIM / (8 * SDX_DELTA_WIDE), spec.n_heads, 1),
                            MTL::Size(kSimdWidth, 1, 1));

    e = stream_.begin("delta_net_out");
    set(e, group_y, 0);
    set(e, group_proj, 1);
    set(e, weights_.at(w.o_norm.offset), 2);
    set_params(e, group, 3);
    e->setComputePipelineState(kernels.out);
    e->dispatchThreadgroups(MTL::Size(spec.n_heads, n, 1), MTL::Size(kSimdWidth, 1, 1));
  }
}

void MetalOps::mamba2(BufView proj, const Mamba2WeightRefs& w, BufView carry_in, BufView carry_out,
                      BufView scratch, BufView y, const Mamba2Spec& spec, uint32_t rows,
                      bool fresh) {
  const SdxMambaParams params{rows,
                              spec.n_heads,
                              spec.head_dim,
                              spec.n_groups,
                              spec.taps,
                              fresh ? 1U : 0U,
                              w.conv_bias.present ? 1U : 0U,
                              spec.norm.eps,
                              spec.norm.offset};
  auto* e = stream_.begin("mamba2_conv");
  set(e, proj, 0);
  set(e, weights_.at(w.conv.offset), 1);
  set(e, weights_.at(w.conv_bias.offset), 2);  // absent: 0, bound but never read
  set(e, carry_in, 3);
  set(e, carry_out, 4);
  set_params(e, params, 5);
  e->setComputePipelineState(k_.mamba2_conv);
  e->dispatchThreads(MTL::Size(spec.channels() / 4, 1, 1), MTL::Size(kSimdWidth, 1, 1));

  const bool few = rows < SDX_MAMBA_BLOCK;
  if (!few) {
    e = stream_.begin("mamba2_mix");
    set(e, proj, 0);
    set(e, scratch, 1);
    set_params(e, params, 2);
    e->setComputePipelineState(k_.mamba2_mix);
    e->dispatchThreadgroups(MTL::Size(spec.n_groups, ceil_div(rows, SDX_MAMBA_BLOCK), 1),
                            MTL::Size(kSimdWidth, 1, 1));
  }
  // The state goes through memory once each way; per token it fades, takes in x B and is read.
  const uint64_t cells = uint64_t{spec.width()} * SDX_MAMBA_STATE;
  const BufView read = few ? scratch : y;
  e = stream_.begin(few ? "mamba2_step" : "mamba2_recur", 2 * cells * sizeof(float),
                    5 * cells * rows);
  set(e, proj, 0);
  set(e, weights_.at(w.decay_scale.offset), 1);
  set(e, weights_.at(w.dt_bias.offset), 2);
  set(e, weights_.at(w.skip.offset), 3);
  set(e, carry_in, 4);
  set(e, carry_out, 5);
  set(e, read, 6);
  set_params(e, params, 7);
  if (few) {
    e->setComputePipelineState(k_.mamba2_step);
    e->dispatchThreadgroups(MTL::Size(spec.n_heads, 1, 1),
                            MTL::Size(spec.head_dim / SDX_MAMBA_STEP_DIMS * kSimdWidth, 1, 1));
  } else {
    set(e, scratch, 8);
    e->setComputePipelineState(k_.mamba2_recur);
    e->dispatchThreadgroups(MTL::Size(spec.head_dim / SDX_MAMBA_RECUR_DIMS, spec.n_heads, 1),
                            MTL::Size(kSimdWidth, 1, 1));
  }

  e = stream_.begin("mamba2_out");
  set(e, read, 0);
  set(e, proj, 1);
  set(e, weights_.at(w.o_norm.offset), 2);
  set(e, y, 3);
  set_params(e, params, 4);
  e->setComputePipelineState(k_.mamba2_out.get(half_inputs_));
  e->dispatchThreadgroups(MTL::Size(spec.n_groups, rows, 1), MTL::Size(kSimdWidth, 1, 1));
}

}  // namespace sydrix::backends::metal
