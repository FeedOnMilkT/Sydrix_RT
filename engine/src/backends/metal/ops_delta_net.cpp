#include "backends/metal/ops_delta_net.hpp"

#include <algorithm>

#include "backends/metal/encode.hpp"
#include "common/sdx_shared.h"

namespace sydrix::backends::metal {

namespace {

struct DeltaNetKernels {
  InputKernel few;  // for less than SDX_DELTA_BLOCK tokens, the next three for more
  MTL::ComputePipelineState* blocks = nullptr;
  MTL::ComputePipelineState* recur = nullptr;
  MTL::ComputePipelineState* out = nullptr;
};

template <uint32_t Gated>
void load(KernelLoader& l, format::Params& /*tuning*/, DeltaNetKernels& k) {
  const KernelLoader::Constants kind = {{SDX_FC_DELTA_GATED, Gated}};
  l.get("k_delta_net", SDX_DELTA_HEAD_DIM / SDX_DELTA_COLUMNS * kSimdWidth, k.few, kind);
  l.get("k_delta_blocks", SDX_DELTA_BLOCK * kSimdWidth, k.blocks, kind);
  l.get("k_delta_recur", kSimdWidth, k.recur, kind);
  l.get("k_delta_out", kSimdWidth, k.out, kind);
}

}  // namespace

const OpFamily kKdaOps = {"kda", &load_family<DeltaNetKernels, &load<0>>};
const OpFamily kGatedDeltaNetOps = {"gated_delta_net", &load_family<DeltaNetKernels, &load<1>>};

void delta_net(MetalOps& ops, BufView proj, const DeltaNetWeightRefs& w, BufView carry_in,
               BufView carry_out, BufView scratch, BufView y, const DeltaNetSpec& spec,
               uint32_t rows, bool fresh) {
  const auto& kernels = ops.kernels<DeltaNetKernels>(spec.gated ? kGatedDeltaNetOps : kKdaOps);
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
    auto* e = ops.begin("delta_net", state_bytes, 7 * cells * rows);
    set(e, proj, 0);
    set(e, ops.weight(w.conv), 1);
    set(e, ops.weight(w.decay_bias), 2);
    set(e, ops.weight(w.decay_scale), 3);
    set(e, ops.weight(w.o_norm), 4);
    set(e, carry_in, 5);
    set(e, carry_out, 6);
    set(e, y, 7);
    set_params(e, params(rows, true), 8);
    e->setComputePipelineState(kernels.few.get(ops.half_inputs()));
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

    auto* e = ops.begin("delta_net_blocks");
    set(e, group_proj, 0);
    set(e, ops.weight(w.conv), 1);
    set(e, ops.weight(w.decay_bias), 2);
    set(e, ops.weight(w.decay_scale), 3);
    set(e, in, 4);
    set(e, scratch, 5);
    set_params(e, group, 6);
    e->setComputePipelineState(kernels.blocks);
    e->dispatchThreadgroups(MTL::Size(spec.n_heads, ceil_div(n, SDX_DELTA_BLOCK), 1),
                            MTL::Size(SDX_DELTA_BLOCK * kSimdWidth, 1, 1));

    e = ops.begin("delta_net_recur", state_bytes, 7 * cells * n);
    set(e, scratch, 0);
    set(e, group_proj, 1);
    set(e, in, 2);
    set(e, carry_out, 3);
    set(e, group_y, 4);
    set_params(e, group, 5);
    e->setComputePipelineState(kernels.recur);
    e->dispatchThreadgroups(MTL::Size(SDX_DELTA_HEAD_DIM / (8 * SDX_DELTA_WIDE), spec.n_heads, 1),
                            MTL::Size(kSimdWidth, 1, 1));

    e = ops.begin("delta_net_out");
    set(e, group_y, 0);
    set(e, group_proj, 1);
    set(e, ops.weight(w.o_norm), 2);
    set_params(e, group, 3);
    e->setComputePipelineState(kernels.out);
    e->dispatchThreadgroups(MTL::Size(spec.n_heads, n, 1), MTL::Size(kSimdWidth, 1, 1));
  }
}

}  // namespace sydrix::backends::metal
