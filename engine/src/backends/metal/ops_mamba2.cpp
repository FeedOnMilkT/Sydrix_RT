#include "backends/metal/ops_mamba2.hpp"

#include <algorithm>

#include "backends/metal/encode.hpp"
#include "common/sdx_shared.h"

namespace sydrix::backends::metal {

namespace {

struct Mamba2Kernels {
  MTL::ComputePipelineState* conv = nullptr;
  MTL::ComputePipelineState* step = nullptr;  // for less than SDX_MAMBA_BLOCK tokens
  MTL::ComputePipelineState* mix = nullptr;   // these two for more
  MTL::ComputePipelineState* recur = nullptr;
  InputKernel out;
};

void load(KernelLoader& l, format::Params& /*tuning*/, Mamba2Kernels& k) {
  l.get("k_mamba2_conv", kSimdWidth, k.conv);
  l.get("k_mamba2_step", SDX_MAMBA_MAX_HEAD_DIM / SDX_MAMBA_STEP_DIMS * kSimdWidth, k.step);
  l.get("k_mamba2_mix", kSimdWidth, k.mix);
  l.get("k_mamba2_recur", kSimdWidth, k.recur);
  l.get("k_mamba2_out", kSimdWidth, k.out);
}

}  // namespace

const OpFamily kMamba2Ops = {"mamba2", &load_family<Mamba2Kernels, &load>};

void mamba2(MetalOps& ops, BufView proj, const Mamba2WeightRefs& w, BufView carry_in,
            BufView carry_out, BufView scratch, BufView y, const Mamba2Spec& spec, uint32_t rows,
            bool fresh) {
  const auto& k = ops.kernels<Mamba2Kernels>(kMamba2Ops);
  const SdxMambaParams params{rows,
                              spec.n_heads,
                              spec.head_dim,
                              spec.n_groups,
                              spec.taps,
                              fresh ? 1U : 0U,
                              w.conv_bias.present ? 1U : 0U,
                              spec.norm.eps,
                              spec.norm.offset};
  auto* e = ops.begin("mamba2_conv");
  set(e, proj, 0);
  set(e, ops.weight(w.conv), 1);
  set(e, ops.weight(w.conv_bias), 2);  // absent: 0, bound but never read
  set(e, carry_in, 3);
  set(e, carry_out, 4);
  set_params(e, params, 5);
  e->setComputePipelineState(k.conv);
  e->dispatchThreads(MTL::Size(spec.channels() / 4, 1, 1), MTL::Size(kSimdWidth, 1, 1));

  const bool few = rows < SDX_MAMBA_BLOCK;
  if (!few) {
    e = ops.begin("mamba2_mix");
    set(e, proj, 0);
    set(e, scratch, 1);
    set_params(e, params, 2);
    e->setComputePipelineState(k.mix);
    e->dispatchThreadgroups(MTL::Size(spec.n_groups, ceil_div(rows, SDX_MAMBA_BLOCK), 1),
                            MTL::Size(kSimdWidth, 1, 1));
  }
  // The state goes through memory once each way; per token it fades, takes in x B and is read.
  const uint64_t cells = uint64_t{spec.width()} * SDX_MAMBA_STATE;
  const BufView read = few ? scratch : y;
  e = ops.begin(few ? "mamba2_step" : "mamba2_recur", 2 * cells * sizeof(float), 5 * cells * rows);
  set(e, proj, 0);
  set(e, ops.weight(w.decay_scale), 1);
  set(e, ops.weight(w.dt_bias), 2);
  set(e, ops.weight(w.skip), 3);
  set(e, carry_in, 4);
  set(e, carry_out, 5);
  set(e, read, 6);
  set_params(e, params, 7);
  if (few) {
    e->setComputePipelineState(k.step);
    e->dispatchThreadgroups(MTL::Size(spec.n_heads, 1, 1),
                            MTL::Size(spec.head_dim / SDX_MAMBA_STEP_DIMS * kSimdWidth, 1, 1));
  } else {
    set(e, scratch, 8);
    e->setComputePipelineState(k.recur);
    e->dispatchThreadgroups(MTL::Size(spec.head_dim / SDX_MAMBA_RECUR_DIMS, spec.n_heads, 1),
                            MTL::Size(kSimdWidth, 1, 1));
  }

  e = ops.begin("mamba2_out");
  set(e, read, 0);
  set(e, proj, 1);
  set(e, ops.weight(w.o_norm), 2);
  set(e, y, 3);
  set_params(e, params, 4);
  e->setComputePipelineState(k.out.get(ops.half_inputs()));
  e->dispatchThreadgroups(MTL::Size(spec.n_groups, rows, 1), MTL::Size(kSimdWidth, 1, 1));
}

}  // namespace sydrix::backends::metal
