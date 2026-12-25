#include "backends/metal/ops_latent.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <string>

#include "backends/metal/encode.hpp"
#include "common/sdx_shared.h"

namespace sydrix::backends::metal {

namespace {

struct LatentKernels {
  InputKernel prep;
  MTL::ComputePipelineState* queries = nullptr;
  // By 16 or 32 rows per tile; `few`: for few rows, with the keys in slices.
  std::array<MTL::ComputePipelineState*, 2> attention{};
  std::array<MTL::ComputePipelineState*, 2> attention_few{};
  InputKernel merge;
  MTL::ComputePipelineState* unfolded_queries = nullptr;
  MTL::ComputePipelineState* unfold = nullptr;
  MTL::ComputePipelineState* unfolded_attention = nullptr;
  MTL::ComputePipelineState* weights[format::kDtypeCount] = {};
};

void load(KernelLoader& l, format::Params& /*tuning*/, LatentKernels& k) {
  constexpr uint32_t kThreads = SDX_LATENT_SGS * kSimdWidth;
  const uint32_t line = l.line_threads();
  l.get("k_latent_prep", kSimdWidth, k.prep);
  l.get("k_latent_queries", line, k.queries);
  l.get("k_latent_attention_16", kThreads, k.attention[0]);
  l.get("k_latent_attention_32", kThreads, k.attention[1]);
  l.get("k_latent_attention_few_16", kThreads, k.attention_few[0]);
  l.get("k_latent_attention_few_32", kThreads, k.attention_few[1]);
  l.get("k_latent_merge", kSimdWidth, k.merge);
  l.get("k_latent_unfolded_queries", line, k.unfolded_queries);
  l.get("k_latent_unfold", kSimdWidth, k.unfold);
  l.get("k_latent_unfolded_attention", kThreads, k.unfolded_attention);
  for (const auto dtype : l.dtypes()) {
    l.get("k_latent_weights_" + std::string(format::traits(dtype).name), kSimdWidth,
          k.weights[format::index_of(dtype)]);
  }
}

const LatentKernels& of(const MetalOps& ops) {
  return ops.kernels<LatentKernels>(kLatentAttentionOps);
}

// Up to so many tiles of rows do not keep the GPU busy, whatever the number of keys.
constexpr uint32_t kFewTiles = 4;

SdxLatentParams params_of(const LatentSpec& s, uint32_t rows, uint32_t pos0) {
  return {.rows = rows,
          .pos0 = pos0,
          .n_heads = s.n_heads,
          .q_rank = s.q_rank,
          .kv_rank = s.kv_rank,
          .nope_dim = s.nope_dim,
          .rotary_dim = s.rotary_dim,
          .neox = s.neox ? 1U : 0U,
          .eps = s.norm.eps,
          .offset = s.norm.offset,
          .scale = s.scale,
          .tile_rows = s.tile_rows(rows),
          .slices = 1,
          .slice_keys = 0,
          .partial = 0,
          .slab_begin = 0,
          .slab_end = 0};
}

// Pairs of a query and one of the first `keys` keys that a causal attention looks at, for one head.
uint64_t pairs_below(uint32_t rows, uint32_t pos0, uint32_t keys) {
  if (keys <= pos0) {
    return uint64_t{rows} * keys;
  }
  const uint64_t own = keys - pos0;  // of the queries themselves: query i sees i + 1 of them
  return uint64_t{rows} * pos0 + own * (own + 1) / 2 + (rows - own) * own;
}
uint64_t pairs_of(uint32_t rows, uint32_t pos0) { return pairs_below(rows, pos0, pos0 + rows); }

}  // namespace

const OpFamily kLatentAttentionOps = {"latent_attention", &load_family<LatentKernels, &load>};

bool LatentSpec::unfolds(uint32_t rows, uint32_t pos0) const {
  const uint64_t folded = 2ULL * kv_rank + rotary_dim;  // multiplications per pair
  const uint64_t unfolded = uint64_t{nope_dim} + rotary_dim + v_dim;
  const uint64_t per_key = uint64_t{kv_rank} * (nope_dim + v_dim);
  // The kernels take head widths in blocks.
  return v_dim == SDX_LATENT_UNFOLDED_V && nope_dim % 32 == 0 && kv_rank % 8 == 0 &&
         rotary_dim % 8 == 0 && unfolded < folded &&
         pairs_of(rows, pos0) * (folded - unfolded) > (uint64_t{pos0} + rows) * per_key;
}

uint32_t LatentSpec::max_folded_rows() const {
  // The first tokens of a context need the most rows, as half of their pairs are masked out.
  if (!unfolds(1U << 20, 0)) {
    return std::numeric_limits<uint32_t>::max();
  }
  uint32_t rows = 0;
  while (!unfolds(rows + 1, 0)) {
    ++rows;
  }
  return rows;
}

uint64_t LatentSpec::unfolded_bytes_fixed() const {
  const uint64_t width = uint64_t{n_heads} * (nope_dim + v_dim);
  return width * (kv_rank * sizeof(float) + SDX_LATENT_SLAB * sizeof(uint16_t));
}

void latent_prep(MetalOps& ops, BufView down, const format::WeightRef& q_norm,
                 const format::WeightRef& kv_norm, BufView inv_freq, BufView cache,
                 BufView q_latent, const LatentSpec& spec, uint32_t rows, uint32_t pos0) {
  auto* e = ops.begin("latent_prep");
  set(e, down, 0);
  set(e, ops.weight(q_norm), 1);
  set(e, ops.weight(kv_norm), 2);
  set(e, inv_freq, 3);
  set(e, cache, 4);
  set(e, q_latent, 5);
  set_params(e, params_of(spec, rows, pos0), 6);
  e->setComputePipelineState(of(ops).prep.get(ops.half_inputs()));
  e->dispatchThreadgroups(MTL::Size(rows, 1, 1), MTL::Size(kSimdWidth, 1, 1));
}

void latent_queries(MetalOps& ops, BufView latent, BufView q, BufView inv_freq, BufView tiles,
                    const LatentSpec& spec, uint32_t rows, uint32_t pos0) {
  auto* e = ops.begin("latent_queries");
  set(e, latent, 0);
  set(e, q, 1);
  set(e, inv_freq, 2);
  set(e, tiles, 3);
  set_params(e, params_of(spec, rows, pos0), 4);
  e->setComputePipelineState(of(ops).queries);
  const uint32_t width = spec.kv_rank + spec.rotary_dim / 2;
  e->dispatchThreads(MTL::Size(width, spec.padded_rows(rows), 1), ops.line(width));
}

void latent_attention(MetalOps& ops, BufView tiles, BufView cache, BufView down, BufView parts,
                      BufView out, const LatentSpec& spec, uint32_t rows, uint32_t pos0) {
  auto p = params_of(spec, rows, pos0);
  // One token's rows are a single tile, so with few of them the keys are what keeps the cores busy.
  const uint32_t tiles_n = ceil_div(rows * spec.n_heads, p.tile_rows);
  const uint32_t keys = pos0 + rows;
  const bool few = tiles_n <= kFewTiles;
  const uint32_t step = few ? SDX_LATENT_FEW_KEYS : SDX_LATENT_KEYS(p.tile_rows);
  const uint32_t steps = ceil_div(keys, step);
  p.slices = std::clamp(SDX_LATENT_MAX_GROUPS / tiles_n, 1U, few ? steps : 1U);
  const uint32_t steps_per_slice = ceil_div(steps, p.slices);
  p.slices = ceil_div(steps, steps_per_slice);
  p.slice_keys = steps_per_slice * step;
  p.partial = p.slices > 1 || ops.half_inputs() ? 1U : 0U;

  // Per row and key: a score over all dims of the cache, a sum over those of the latent.
  const uint64_t dims = spec.kv_rank + spec.rotary_dim;
  const uint64_t pairs = spec.n_heads * pairs_of(rows, pos0);
  auto* e = ops.begin("latent_attention", keys * dims * sizeof(uint16_t),
                      2 * pairs * (dims + spec.kv_rank));
  const BufView stats =
      parts.f32_at(uint64_t{SDX_LATENT_MAX_GROUPS} * LatentSpec::kMaxTileRows * spec.kv_rank);
  set(e, tiles, 0);
  set(e, cache, 1);
  set(e, down, 2);
  set(e, p.partial != 0 ? parts : out, 3);
  set(e, stats, 4);
  set_params(e, p, 5);
  const auto& kernels = few ? of(ops).attention_few : of(ops).attention;
  e->setComputePipelineState(kernels[p.tile_rows == 16 ? 0 : 1]);
  e->dispatchThreadgroups(MTL::Size(tiles_n, p.slices, 1),
                          MTL::Size(SDX_LATENT_SGS * kSimdWidth, 1, 1));
  if (p.partial == 0) {
    return;
  }
  e = ops.begin("latent_merge");
  set(e, parts, 0);
  set(e, stats, 1);
  set(e, down, 2);
  set(e, out, 3);
  set_params(e, p, 4);
  e->setComputePipelineState(of(ops).merge.get(ops.half_inputs()));
  e->dispatchThreadgroups(MTL::Size(spec.kv_rank / 16, rows * spec.n_heads, 1),
                          MTL::Size(kSimdWidth, 1, 1));
}

// Dequantizes the matrix of every head.
static void latent_weights(MetalOps& ops, const format::MatrixPart& w, BufView y,
                           const SdxLatentWeightsParams& p, uint32_t heads) {
  const uint64_t rows = uint64_t{p.rows} * heads;
  auto* e = ops.begin("latent_weights", w.w.bytes);
  ops.bind_weight(e, w.w, rows * p.w_stride);
  set(e, y, 2);
  set_params(e, p, 3);
  e->setComputePipelineState(of(ops).weights[format::index_of(w.w.dtype)]);
  e->dispatchThreadgroups(MTL::Size(rows, 1, 1), MTL::Size(kSimdWidth, 1, 1));
}

void latent_attention_unfolded(MetalOps& ops, BufView q, const format::MatrixPart& k_up_t,
                               const format::MatrixPart& v_up, BufView inv_freq, BufView cache,
                               BufView down, BufView scratch, BufView out, const LatentSpec& spec,
                               uint32_t rows, uint32_t pos0) {
  const uint32_t width = spec.nope_dim + spec.v_dim;
  const uint32_t per_head = spec.kv_rank * width;
  const uint32_t tiles_n = ceil_div(rows, SDX_LATENT_UNFOLDED_ROWS);
  const auto weights = scratch;
  const auto slab = weights.f32_at(uint64_t{spec.n_heads} * per_head);
  const auto tiles = weights.bytes_at(spec.unfolded_bytes_fixed());
  const auto stats = tiles.bytes_at(uint64_t{tiles_n} * SDX_LATENT_UNFOLDED_ROWS * spec.n_heads *
                                    (spec.nope_dim + spec.rotary_dim) * sizeof(uint16_t));

  // [head][latent dim][nope_dim for the keys | v_dim for the values]
  latent_weights(ops, k_up_t, weights,
                 {spec.kv_rank, spec.nope_dim, k_up_t.stored_cols, per_head, width, 1},
                 spec.n_heads);
  latent_weights(ops, v_up, weights.f32_at(spec.nope_dim),
                 {spec.v_dim, spec.kv_rank, v_up.stored_cols, per_head, 1, width}, spec.n_heads);

  auto p = params_of(spec, rows, pos0);
  auto* e = ops.begin("latent_queries");
  set(e, q, 0);
  set(e, inv_freq, 1);
  set(e, tiles, 2);
  set_params(e, p, 3);
  e->setComputePipelineState(of(ops).unfolded_queries);
  const uint32_t threads = spec.nope_dim + spec.rotary_dim / 2;
  e->dispatchThreads(
      MTL::Size(threads, uint64_t{tiles_n} * SDX_LATENT_UNFOLDED_ROWS * spec.n_heads, 1),
      ops.line(threads));

  const uint32_t keys = pos0 + rows;
  for (; p.slab_end < keys; p.slab_begin = p.slab_end) {
    p.slab_end = std::min(keys, p.slab_begin + SDX_LATENT_SLAB);
    const uint32_t slab_keys = p.slab_end - p.slab_begin;
    e = ops.begin("latent_unfold", uint64_t{slab_keys} * spec.kv_rank * sizeof(uint16_t),
                  2ULL * slab_keys * spec.n_heads * per_head);
    set(e, cache, 0);
    set(e, weights, 1);
    set(e, slab, 2);
    set_params(e, p, 3);
    e->setComputePipelineState(of(ops).unfold);
    e->dispatchThreadgroups(MTL::Size(ceil_div(slab_keys, 32), width / 32, spec.n_heads),
                            MTL::Size(kSimdWidth, 1, 1));

    const uint64_t pairs =
        pairs_below(rows, pos0, p.slab_end) - pairs_below(rows, pos0, p.slab_begin);
    e = ops.begin("latent_attention", 0,
                  2 * pairs * spec.n_heads * (spec.nope_dim + spec.rotary_dim + spec.v_dim));
    set(e, tiles, 0);
    set(e, cache, 1);
    set(e, slab, 2);
    set(e, down, 3);
    set(e, out, 4);
    set(e, stats, 5);
    set_params(e, p, 6);
    e->setComputePipelineState(of(ops).unfolded_attention);
    e->dispatchThreadgroups(MTL::Size(tiles_n, spec.n_heads, 1),
                            MTL::Size(SDX_LATENT_SGS * kSimdWidth, 1, 1));
  }
}

}  // namespace sydrix::backends::metal
