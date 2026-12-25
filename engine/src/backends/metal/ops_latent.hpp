#pragma once

#include <cstdint>

#include "backends/metal/ops.hpp"
#include "common/sdx_params_latent.h"

// Gated multi-head latent attention (k_latent.metal).
namespace sydrix::backends::metal {

extern const OpFamily kLatentAttentionOps;

// Gated multi-head latent attention (k_latent.metal), see SdxLatentParams.
struct LatentSpec {
  uint32_t n_heads = 0;
  uint32_t q_rank = 0;
  uint32_t kv_rank = 0;
  uint32_t nope_dim = 0;
  uint32_t v_dim = 0;
  uint32_t rotary_dim = 0;
  bool neox = false;  // as QkSpec::neox
  NormSpec norm;      // of both latents
  float scale = 0.0F;

  static constexpr uint32_t kMaxTileRows = 32;
  // Attention rows (a head of a token each) per tile, for `rows` tokens, and those of all tiles.
  [[nodiscard]] uint32_t tile_rows(uint32_t rows) const {
    return rows * n_heads <= 16 ? 16 : kMaxTileRows;
  }
  [[nodiscard]] uint32_t padded_rows(uint32_t rows) const {
    const uint32_t tile = tile_rows(rows);
    return (rows * n_heads + tile - 1) / tile * tile;
  }
  // What latent_attention() needs for unfinished results: sums, then a maximum and a total per row.
  [[nodiscard]] uint64_t parts_bytes() const {
    return uint64_t{SDX_LATENT_MAX_GROUPS} * kMaxTileRows * (kv_rank + 2) * sizeof(float);
  }

  // Whether latent_attention_unfolded() is less work for `rows` tokens behind pos0 others: every
  // pair of a query and a key costs less, but every key has to be unfolded.
  [[nodiscard]] bool unfolds(uint32_t rows, uint32_t pos0) const;
  // The most tokens for which it may be more.
  [[nodiscard]] uint32_t max_folded_rows() const;
  // Of its scratch: per token, and for the matrices and a slab.
  [[nodiscard]] uint64_t unfolded_bytes_per_row() const {
    return uint64_t{n_heads} * ((nope_dim + rotary_dim) * sizeof(uint16_t) + 2 * sizeof(float));
  }
  [[nodiscard]] uint64_t unfolded_bytes_fixed() const;
};

// Gated multi-head latent attention of `rows` tokens at pos0 ..., whose `down` rows are query
// latent, key latent, rotary key and gates. latent_prep(): normalizes the first into q_latent
// [rows, q_rank], a matmul input, and the second into the cache, f16 [positions, kv_rank +
// rotary_dim], next to the rotated third.
void latent_prep(MetalOps& ops, BufView down, const format::WeightRef& q_norm,
                 const format::WeightRef& kv_norm, BufView inv_freq, BufView cache,
                 BufView q_latent, const LatentSpec& spec, uint32_t rows, uint32_t pos0);
// The queries as the cache is laid out, f16 [padded rows, kv_rank + rotary_dim] in tiles: from
// `latent` [rows * heads, kv_rank] and the rotary part of q [rows, heads, nope_dim + rotary_dim].
void latent_queries(MetalOps& ops, BufView latent, BufView q, BufView inv_freq, BufView tiles,
                    const LatentSpec& spec, uint32_t rows, uint32_t pos0);
// out[padded rows, kv_rank] = gate * softmax(scale * queries . keys) . latents, a matmul input.
void latent_attention(MetalOps& ops, BufView tiles, BufView cache, BufView down, BufView parts,
                      BufView out, const LatentSpec& spec, uint32_t rows, uint32_t pos0);
// The same up to and including the value matrix, from q and `down`, if spec.unfolds(): out[rows,
// heads, v_dim]. scratch: spec.unfolded_bytes_*, for `rows` rounded up to whole
// SDX_LATENT_UNFOLDED_ROWS.
void latent_attention_unfolded(MetalOps& ops, BufView q, const format::MatrixPart& k_up_t,
                               const format::MatrixPart& v_up, BufView inv_freq, BufView cache,
                               BufView down, BufView scratch, BufView out, const LatentSpec& spec,
                               uint32_t rows, uint32_t pos0);

}  // namespace sydrix::backends::metal
