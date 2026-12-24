// MetalOps of gated multi-head latent attention (k_latent.metal).
#include <algorithm>
#include <limits>

#include "backends/metal/encode.hpp"
#include "backends/metal/ops.hpp"

namespace sydrix::backends::metal {

namespace {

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

void MetalOps::latent_prep(BufView down, const format::WeightRef& q_norm,
                           const format::WeightRef& kv_norm, BufView inv_freq, BufView cache,
                           BufView q_latent, const LatentSpec& spec, uint32_t rows, uint32_t pos0) {
  auto* e = stream_.begin("latent_prep");
  set(e, down, 0);
  e->setBuffer(weights_, q_norm.offset, 1);
  e->setBuffer(weights_, kv_norm.offset, 2);
  set(e, inv_freq, 3);
  set(e, cache, 4);
  set(e, q_latent, 5);
  set_params(e, params_of(spec, rows, pos0), 6);
  e->setComputePipelineState(k_.latent_prep.get(half_inputs_));
  e->dispatchThreadgroups(MTL::Size(rows, 1, 1), MTL::Size(kSimdWidth, 1, 1));
}

void MetalOps::latent_queries(BufView latent, BufView q, BufView inv_freq, BufView tiles,
                              const LatentSpec& spec, uint32_t rows, uint32_t pos0) {
  auto* e = stream_.begin("latent_queries");
  set(e, latent, 0);
  set(e, q, 1);
  set(e, inv_freq, 2);
  set(e, tiles, 3);
  set_params(e, params_of(spec, rows, pos0), 4);
  e->setComputePipelineState(k_.latent_queries);
  const uint32_t width = spec.kv_rank + spec.rotary_dim / 2;
  e->dispatchThreads(MTL::Size(width, spec.padded_rows(rows), 1), line(width));
}

void MetalOps::latent_attention(BufView tiles, BufView cache, BufView down, BufView parts,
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
  p.partial = p.slices > 1 || half_inputs_ ? 1U : 0U;

  // Per row and key: a score over all dims of the cache, a sum over those of the latent.
  const uint64_t dims = spec.kv_rank + spec.rotary_dim;
  const uint64_t pairs = spec.n_heads * pairs_of(rows, pos0);
  auto* e = stream_.begin("latent_attention", keys * dims * sizeof(uint16_t),
                          2 * pairs * (dims + spec.kv_rank));
  const BufView stats =
      parts.f32_at(uint64_t{SDX_LATENT_MAX_GROUPS} * LatentSpec::kMaxTileRows * spec.kv_rank);
  set(e, tiles, 0);
  set(e, cache, 1);
  set(e, down, 2);
  set(e, p.partial != 0 ? parts : out, 3);
  set(e, stats, 4);
  set_params(e, p, 5);
  const auto& kernels = few ? k_.latent_attention_few : k_.latent_attention;
  e->setComputePipelineState(kernels[p.tile_rows == 16 ? 0 : 1]);
  e->dispatchThreadgroups(MTL::Size(tiles_n, p.slices, 1),
                          MTL::Size(SDX_LATENT_SGS * kSimdWidth, 1, 1));
  if (p.partial == 0) {
    return;
  }
  e = stream_.begin("latent_merge");
  set(e, parts, 0);
  set(e, stats, 1);
  set(e, down, 2);
  set(e, out, 3);
  set_params(e, p, 4);
  e->setComputePipelineState(k_.latent_merge.get(half_inputs_));
  e->dispatchThreadgroups(MTL::Size(spec.kv_rank / 16, rows * spec.n_heads, 1),
                          MTL::Size(kSimdWidth, 1, 1));
}

void MetalOps::latent_weights(const format::MatrixPart& w, BufView y,
                              const SdxLatentWeightsParams& p, uint32_t heads) {
  const uint64_t rows = uint64_t{p.rows} * heads;
  auto* e = stream_.begin("latent_weights", w.w.bytes);
  bind_weight(e, w.w, rows * p.w_stride);
  set(e, y, 2);
  set_params(e, p, 3);
  e->setComputePipelineState(k_.latent_weights[format::index_of(w.w.dtype)]);
  e->dispatchThreadgroups(MTL::Size(rows, 1, 1), MTL::Size(kSimdWidth, 1, 1));
}

void MetalOps::latent_attention_unfolded(BufView q, const format::MatrixPart& k_up_t,
                                         const format::MatrixPart& v_up, BufView inv_freq,
                                         BufView cache, BufView down, BufView scratch, BufView out,
                                         const LatentSpec& spec, uint32_t rows, uint32_t pos0) {
  const uint32_t width = spec.nope_dim + spec.v_dim;
  const uint32_t per_head = spec.kv_rank * width;
  const uint32_t tiles_n = ceil_div(rows, SDX_LATENT_UNFOLDED_ROWS);
  const auto weights = scratch;
  const auto slab = weights.f32_at(uint64_t{spec.n_heads} * per_head);
  const auto tiles = weights.bytes_at(spec.unfolded_bytes_fixed());
  const auto stats = tiles.bytes_at(uint64_t{tiles_n} * SDX_LATENT_UNFOLDED_ROWS * spec.n_heads *
                                    (spec.nope_dim + spec.rotary_dim) * sizeof(uint16_t));

  // [head][latent dim][nope_dim for the keys | v_dim for the values]
  latent_weights(k_up_t, weights,
                 {spec.kv_rank, spec.nope_dim, k_up_t.stored_cols, per_head, width, 1},
                 spec.n_heads);
  latent_weights(v_up, weights.f32_at(spec.nope_dim),
                 {spec.v_dim, spec.kv_rank, v_up.stored_cols, per_head, 1, width}, spec.n_heads);

  auto p = params_of(spec, rows, pos0);
  auto* e = stream_.begin("latent_queries");
  set(e, q, 0);
  set(e, inv_freq, 1);
  set(e, tiles, 2);
  set_params(e, p, 3);
  e->setComputePipelineState(k_.latent_unfolded_queries);
  const uint32_t threads = spec.nope_dim + spec.rotary_dim / 2;
  e->dispatchThreads(
      MTL::Size(threads, uint64_t{tiles_n} * SDX_LATENT_UNFOLDED_ROWS * spec.n_heads, 1),
      line(threads));

  const uint32_t keys = pos0 + rows;
  for (; p.slab_end < keys; p.slab_begin = p.slab_end) {
    p.slab_end = std::min(keys, p.slab_begin + SDX_LATENT_SLAB);
    const uint32_t slab_keys = p.slab_end - p.slab_begin;
    e = stream_.begin("latent_unfold", uint64_t{slab_keys} * spec.kv_rank * sizeof(uint16_t),
                      2ULL * slab_keys * spec.n_heads * per_head);
    set(e, cache, 0);
    set(e, weights, 1);
    set(e, slab, 2);
    set_params(e, p, 3);
    e->setComputePipelineState(k_.latent_unfold);
    e->dispatchThreadgroups(MTL::Size(ceil_div(slab_keys, 32), width / 32, spec.n_heads),
                            MTL::Size(kSimdWidth, 1, 1));

    const uint64_t pairs =
        pairs_below(rows, pos0, p.slab_end) - pairs_below(rows, pos0, p.slab_begin);
    e = stream_.begin("latent_attention", 0,
                      2 * pairs * spec.n_heads * (spec.nope_dim + spec.rotary_dim + spec.v_dim));
    set(e, tiles, 0);
    set(e, cache, 1);
    set(e, slab, 2);
    set(e, down, 3);
    set(e, out, 4);
    set(e, stats, 5);
    set_params(e, p, 6);
    e->setComputePipelineState(k_.latent_unfolded_attention);
    e->dispatchThreadgroups(MTL::Size(tiles_n, spec.n_heads, 1),
                            MTL::Size(SDX_LATENT_SGS * kSimdWidth, 1, 1));
  }
}

}  // namespace sydrix::backends::metal
