#include "backends/metal/ops_moe.hpp"

#include <algorithm>
#include <bit>

#include "backends/metal/encode.hpp"
#include "common/sdx_shared.h"

namespace sydrix::backends::metal {

namespace {

// Simdgroups of the threadgroup of k_moe_topk, at most: one for each 32 experts.
constexpr uint32_t kTopkMaxSgs = 4;

struct MoeKernels {
  // From this many tokens on, the experts run as matrix products over their sorted tokens
  // (k_moe_gemm_*); below, one GEMV per token and expert. Measured on real text: even at 8 of 64
  // experts and at 9 of 129, which differ fourfold in size.
  uint32_t sort_min_rows = 16;
  InputKernel logits;
  MTL::ComputePipelineState* logits_tiles = nullptr;
  MTL::ComputePipelineState* topk = nullptr;
  MTL::ComputePipelineState* sort = nullptr;
  MTL::ComputePipelineState* sum = nullptr;
  MTL::ComputePipelineState* channel_rows = nullptr;
  MTL::ComputePipelineState* gather = nullptr;
  MTL::ComputePipelineState* add_picked = nullptr;
};

void load(KernelLoader& l, format::Params& tuning, MoeKernels& k) {
  tuning.number("sort_min_rows", k.sort_min_rows);  // no trial: it takes real text
  const uint32_t line = l.line_threads();
  l.get("k_moe_logits", SDX_MOE_ROUTE_SGS * kSimdWidth, k.logits);
  l.get("k_moe_logits_tiles", kSimdWidth, k.logits_tiles);
  l.get("k_moe_topk", kTopkMaxSgs * kSimdWidth, k.topk);
  l.get("k_moe_sort", SDX_MOE_MAX_EXPERTS, k.sort);
  l.get("k_moe_sum", line, k.sum);
  l.get("k_moe_channel_rows", line, k.channel_rows);
  l.get("k_moe_gather", SDX_CHANNEL_ROWS_SIDE * SDX_CHANNEL_ROWS_SIDE, k.gather);
  l.get("k_moe_add_picked", line, k.add_picked);
}

const MoeKernels& of(const MetalOps& ops) { return ops.kernels<MoeKernels>(kMoeOps); }

SdxMoeParams moe_params(const MoeSpec& s, uint32_t rows) {
  SdxMoeParams p{.rows = rows,
                 .n_experts = s.n_experts,
                 .top_k = s.top_k,
                 .hidden = s.hidden,
                 .inter = s.inter,
                 .norm_topk = s.norm_topk ? 1U : 0U,
                 .absent = {},
                 .picks = s.picks,
                 .pick_tokens = s.pick_tokens,
                 .head = s.head,
                 .n_shared = s.n_shared,
                 .sigmoid = s.sigmoid ? 1U : 0U,
                 .biased = 0,
                 .groups = s.groups,
                 .groups_used = s.groups_used,
                 .scale = s.scale};
  std::ranges::copy(s.absent, p.absent);
  return p;
}

SdxMoePickParams pick_params(const MoeSpec& s, const ExpertRows& y, uint32_t rows) {
  return {rows, s.top_k, s.hidden, y.experts, y.first_pick, s.pick_tokens, y.stride, y.shrink};
}

}  // namespace

const OpFamily kMoeOps = {"moe", &load_family<MoeKernels, &load>};

void moe_route(MetalOps& ops, BufView x, const format::WeightRef& router,
               const format::WeightRef& bias, const MoeRouting& r, const MoeSpec& spec,
               uint32_t rows) {
  // Many tokens fill the GPU by themselves.
  const uint32_t sgs = ops.half_inputs() ? SDX_MOE_ROUTE_SGS : 1;
  const uint32_t experts = spec.n_experts - spec.n_shared;
  auto params = moe_params(spec, rows);
  params.biased = bias.present ? 1U : 0U;
  auto* e = ops.begin("moe_logits", router.bytes, 2ULL * rows * experts * spec.hidden);
  set(e, ops.weight(router), 1);
  set_params(e, params, 3);
  const auto bind_from = [&](uint64_t token) {
    set(e, x.f32_at(token * spec.hidden), 0);
    set(e, r.logits.f32_at(token * experts), 2);
  };
  const bool tiled =
      !ops.half_inputs() && experts % SDX_MOE_TILE_EXPERTS == 0 && spec.hidden % 8 == 0;
  const uint32_t tiles = tiled ? rows / SDX_MOE_TILE_TOKENS : 0;
  if (tiles != 0) {
    bind_from(0);
    e->setComputePipelineState(of(ops).logits_tiles);
    e->dispatchThreadgroups(MTL::Size(experts / SDX_MOE_TILE_EXPERTS, tiles, 1),
                            MTL::Size(kSimdWidth, 1, 1));
  }
  if (const uint32_t done = tiles * SDX_MOE_TILE_TOKENS; done < rows) {
    bind_from(done);
    e->setComputePipelineState(of(ops).logits.get(ops.half_inputs()));
    e->dispatchThreadgroups(MTL::Size(ceil_div(experts, SDX_MOE_ROUTE_EXPERTS), rows - done, 1),
                            MTL::Size(sgs * kSimdWidth, 1, 1));
  }
  e = ops.begin("moe_topk");
  set(e, r.logits, 0);
  set(e, r.experts, 1);
  set(e, r.probs, 2);
  set_params(e, params, 3);
  set(e, ops.weight(bias), 4);  // absent: 0, bound but never read
  e->setComputePipelineState(of(ops).topk);
  const uint32_t topk_sgs =
      ops.half_inputs() ? std::min(ceil_div(experts, kSimdWidth), kTopkMaxSgs) : 1;
  e->dispatchThreadgroups(MTL::Size(rows, 1, 1), MTL::Size(topk_sgs * kSimdWidth, 1, 1));
}

bool moe_sorts(const MetalOps& ops, uint32_t rows) {
  return !ops.half_inputs() && rows >= of(ops).sort_min_rows;
}

// `reads`: experts read, for the profile.
static OpEncoder* begin_experts(MetalOps& ops, const MatmulKernel& kernel, uint32_t reads,
                                const format::MatrixPart& w, BufView x, BufView y,
                                const MoeSpec& spec, uint32_t rows) {
  // The host does not know how many tokens the absent experts have; counted as an average share.
  uint32_t present = spec.n_experts;
  for (const uint32_t bits : spec.absent) {
    present -= std::popcount(bits);
  }
  auto* e = ops.begin(kernel.name.c_str(), std::min(reads, present) * (w.w.bytes / spec.n_experts),
                      2ULL * rows * spec.top_k * w.rows * w.stored_cols * present / spec.n_experts);
  set(e, x, 0);
  ops.bind_weight(e, w.w, static_cast<uint64_t>(w.stored_rows) * w.stored_cols);
  set(e, y, 2);
  const uint32_t k = w.stored_cols;
  set_params(e, SdxMatmulParams{rows, w.rows, k, k, w.rows, k, 1, k}, 3);
  return e;
}

// The products of all entries with the experts stacked in `w`: few tokens entry by entry, or the
// tiles of a sorted chunk.
static void moe_gemv(MetalOps& ops, format::MatrixUse use, const format::MatrixPart& w, BufView x,
                     BufView y, const MoeRouting& r, const MoeSpec& spec, uint32_t rows) {
  const auto& kernel = ops.few_rows(ops.matmul_kernels(w), rows);
  const uint32_t entries = rows * spec.top_k;
  auto* e = begin_experts(ops, kernel, entries, w, x, y, spec, rows);
  e->setComputePipelineState(kernel.pso);
  set(e, r.experts, 7);
  set(e, r.probs, 8);
  set_params(e, spec.top_k, 9);
  // `down` of two tokens is one job per output row.
  const uint32_t jobs =
      use == format::MatrixUse::kExpertGateUp ? entries : (ops.half_inputs() ? 1 : rows);
  e->dispatchThreadgroups(MTL::Size(ceil_div(w.rows, kernel.rows_per_tg), jobs, 1),
                          MTL::Size(kernel.threads_per_tg, 1, 1));
}

// `grids`: SDX_MOE_GRID_*.
static void moe_gemm(MetalOps& ops, uint32_t grids, const format::MatrixPart& w, BufView x,
                     BufView y, const MoeRouting& r, const MoeSpec& spec, uint32_t rows) {
  const auto& kernels = ops.matmul_kernels(w).gemm;
  const uint32_t entries = rows * spec.top_k;
  auto* e = begin_experts(ops, kernels[0], std::min(entries, spec.n_experts), w, x, y, spec, rows);
  if (grids != SDX_MOE_GRID_DOWN) {
    set(e, r.order, 7);
    set_params(e, spec.top_k, 9);
    set(e, r.probs, 11);
  }
  for (uint32_t shape = 0; shape < SDX_GEMM_SHAPES; ++shape) {
    e->setComputePipelineState(kernels[shape].pso);
    e->setThreadgroupMemoryLength(kernels[shape].threadgroup_bytes, 0);
    if (grids != SDX_MOE_GRID_DOWN) {
      set_params(e, grids == SDX_MOE_GRID_REST ? sdx_moe_head(w.rows, shape, spec.head) : 0U, 10);
    }
    set(e, r.tiles.bytes_at(sdx_moe_tiles_at(entries, spec.n_experts, shape) * sizeof(SdxMoeTile)),
        8);
    e->dispatchThreadgroups(
        r.grids.buf, r.grids.offset + (grids * SDX_GEMM_SHAPES + shape) * MoeRouting::kGridBytes,
        MTL::Size(kernels[shape].threads_per_tg, 1, 1));
  }
}

void moe_gate_up(MetalOps& ops, BufView x, const format::MatrixPart& gate_up, const MoeRouting& r,
                 BufView act, const MoeSpec& spec, uint32_t rows) {
  moe_gemv(ops, format::MatrixUse::kExpertGateUp, gate_up, x, act, r, spec, rows);
}

void moe_down(MetalOps& ops, BufView act, const format::MatrixPart& down, const MoeRouting& r,
              BufView out, const MoeSpec& spec, uint32_t rows) {
  moe_gemv(ops, format::MatrixUse::kExpertDown, down, act, out, r, spec, rows);
}

void moe_sort(MetalOps& ops, const MoeRouting& r, const MoeSpec& spec, uint32_t rows) {
  auto* e = ops.begin("moe_sort");
  set(e, r.experts, 0);
  set(e, r.order, 1);
  set(e, r.place, 2);
  set(e, r.tiles, 3);
  set(e, r.grids, 4);
  set_params(e, moe_params(spec, rows), 5);
  set(e, r.picked, 6);
  e->setComputePipelineState(of(ops).sort);
  e->dispatchThreadgroups(MTL::Size(1, 1, 1), MTL::Size(spec.n_experts, 1, 1));
}

void moe_channel_rows(MetalOps& ops, const MoeRouting& r, std::span<const uint32_t> experts,
                      BufView y, const MoeSpec& spec, uint32_t rows, uint32_t stride) {
  auto* e = ops.begin("moe_channel_rows");
  set(e, r.experts, 0);
  set(e, r.probs, 1);
  set(e, y, 2);
  set_params(e, SdxMoeChannelRowsParams{spec.top_k, stride}, 3);
  e->setBytes(experts.data(), experts.size_bytes(), 4);
  e->setComputePipelineState(of(ops).channel_rows);
  e->dispatchThreads(MTL::Size(rows, experts.size(), 1), ops.line(rows));
}

void moe_gather(MetalOps& ops, BufView x, const MoeRouting& r, const ExpertRows& y,
                const MoeSpec& spec, uint32_t rows) {
  auto* e = ops.begin("moe_gather");
  set(e, x, 0);
  set(e, y.rows, 1);
  set(e, r.order, 2);
  set(e, r.picked, 3);
  set_params(e, pick_params(spec, y, rows), 4);
  e->setComputePipelineState(of(ops).gather);
  e->dispatchThreads(MTL::Size(spec.pick_tokens, spec.hidden, y.experts),
                     MTL::Size(SDX_CHANNEL_ROWS_SIDE, SDX_CHANNEL_ROWS_SIDE, 1));
}

void moe_add_picked(MetalOps& ops, const ExpertRows& y, const MoeRouting& r, BufView out,
                    const MoeSpec& spec, uint32_t rows) {
  auto* e = ops.begin("moe_add_picked");
  set(e, y.rows, 0);
  set(e, out, 1);
  set(e, r.place, 2);
  set(e, r.probs, 3);
  set_params(e, pick_params(spec, y, rows), 4);
  e->setComputePipelineState(of(ops).add_picked);
  e->dispatchThreads(MTL::Size(spec.hidden / 4, rows, 1), ops.line(spec.hidden / 4));
}

void moe_ffn_sorted(MetalOps& ops, BufView x, const format::MatrixPart& gate_up,
                    const format::MatrixPart& down, const MoeRouting& r, BufView act,
                    BufView results, BufView out, const MoeSpec& spec, uint32_t rows) {
  if (spec.head != 0) {
    moe_gemm(ops, SDX_MOE_GRID_HEAD, gate_up, x, act, r, spec, rows);
    ops.yield();
  }
  moe_gemm(ops, SDX_MOE_GRID_REST, gate_up, x, act, r, spec, rows);
  moe_gemm(ops, SDX_MOE_GRID_DOWN, down, act, results, r, spec, rows);
  auto* e = ops.begin("moe_sum");
  set(e, results, 0);
  set(e, out, 1);
  set(e, r.place, 2);
  set_params(e, moe_params(spec, rows), 3);
  e->setComputePipelineState(of(ops).sum);
  e->dispatchThreads(MTL::Size(spec.hidden / 4, rows, 1), ops.line(spec.hidden / 4));
}

}  // namespace sydrix::backends::metal
