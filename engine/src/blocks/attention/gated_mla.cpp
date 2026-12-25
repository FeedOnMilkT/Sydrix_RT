#include "blocks/attention/gated_mla.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "blocks/params.hpp"

namespace sydrix::blocks {

namespace {

Status bad(const std::string& what) { return {Code::kFormat, "gated_mla: " + what}; }
Status unsupported(const std::string& what) { return {Code::kUnsupported, "gated_mla: " + what}; }

}  // namespace

Result<GatedMlaParams> parse_gated_mla(const core::SubBlockDesc& mixer,
                                       const core::ArchDescriptor& arch) {
  GatedMlaParams p;
  const auto& j = mixer.params;
  if (auto st = check_keys(j, {"kind", "n_heads", "q_rank", "kv_rank", "nope_dim", "v_dim", "rope"},
                           "gated_mla");
      !st.is_ok()) {
    return st;
  }
  if (!read_u32(j, "n_heads", p.n_heads) || !read_u32(j, "q_rank", p.q_rank) ||
      !read_u32(j, "kv_rank", p.kv_rank) || !read_u32(j, "nope_dim", p.nope_dim) ||
      !read_u32(j, "v_dim", p.v_dim)) {
    return bad("n_heads, q_rank, kv_rank, nope_dim and v_dim must be positive integers");
  }
  auto rope = core::rope_of(mixer, arch);
  if (!rope.is_ok()) {
    return rope.status();
  }
  p.rope = rope.value();
  if (p.rope.kind == core::RopeKind::kNone || p.rope.rotary_dim == 0) {
    return bad("needs a rope with a rotary_dim");
  }
  if (p.rope.yarn) {
    return unsupported("YaRN is not implemented");
  }
  // Limits of k_latent.metal and of the matmul kernels.
  if (p.n_heads % 4 != 0 || p.kv_rank % 256 != 0 || p.rope.rotary_dim % 32 != 0 ||
      p.q_rank % 32 != 0 || p.nope_dim % 32 != 0 || p.v_dim % 32 != 0) {
    return unsupported(
        "the kernels need a multiple of 4 heads, of 256 for kv_rank and of 32 for the other "
        "widths");
  }
  return p;
}

Result<std::unique_ptr<Block>> GatedMlaBlock::create(const core::SubBlockDesc& desc,
                                                     const core::ArchDescriptor& arch) {
  auto p = parse_gated_mla(desc, arch);
  if (!p.is_ok()) {
    return p.status();
  }
  return std::unique_ptr<Block>(new GatedMlaBlock(p.value(), arch));
}

GatedMlaBlock::GatedMlaBlock(const GatedMlaParams& p, const core::ArchDescriptor& arch)
    : p_(p),
      hidden_(arch.hidden),
      spec_{.n_heads = p.n_heads,
            .q_rank = p.q_rank,
            .kv_rank = p.kv_rank,
            .nope_dim = p.nope_dim,
            .v_dim = p.v_dim,
            .rotary_dim = p.rope.rotary_dim,
            .neox = p.rope.kind == core::RopeKind::kNeox,
            .norm = {arch.norm.eps, arch.norm.offset},
            .scale = 1.0F / std::sqrt(static_cast<float>(p.head_dim()))} {}

BlockFootprint GatedMlaBlock::footprint() const {
  return {
      .state_bytes_per_position = p_.cache_width() * sizeof(uint16_t),
      .state_run_bytes = p_.cache_width() * sizeof(uint16_t),
      .rope = p_.rope,
  };
}

struct GatedMlaBlock::Layout {
  backends::metal::BufView down;      // [rows, down_width]
  backends::metal::BufView q_latent;  // [rows, q_rank]
  backends::metal::BufView q;         // [rows, q_width]
  backends::metal::BufView v;         // [rows, v_width]
  // Folded: the queries in the space of the latent, [padded rows, kv_rank] f32, which the attention
  // overwrites with its result; then [padded rows, cache_width] f16; then the unfinished results.
  backends::metal::BufView latent;
  backends::metal::BufView tiles;
  backends::metal::BufView parts;
  // Unfolded: whatever latent_attention_unfolded() needs.
  backends::metal::BufView unfolded;
};

GatedMlaBlock::Layout GatedMlaBlock::layout(uint32_t rows, bool unfolded, Regions& scratch) const {
  Layout l;
  l.down = scratch.take_f32(uint64_t{rows} * p_.down_width());
  l.q_latent = scratch.take_f32(uint64_t{rows} * p_.q_rank);
  l.q = scratch.take_f32(uint64_t{rows} * p_.q_width());
  l.v = scratch.take_f32(uint64_t{rows} * p_.v_width());
  if (unfolded) {
    // The op works on whole tiles of tokens.
    const uint64_t tiles =
        (uint64_t{rows} + SDX_LATENT_UNFOLDED_ROWS - 1) / SDX_LATENT_UNFOLDED_ROWS;
    l.unfolded = scratch.take(spec_.unfolded_bytes_fixed() +
                              tiles * SDX_LATENT_UNFOLDED_ROWS * spec_.unfolded_bytes_per_row());
    return l;
  }
  const uint64_t padded = spec_.padded_rows(rows);
  l.latent = scratch.take_f32(padded * p_.kv_rank);
  l.tiles = scratch.take(padded * p_.cache_width() * sizeof(uint16_t));
  l.parts = scratch.take(spec_.parts_bytes());
  return l;
}

uint64_t GatedMlaBlock::scratch_bytes(uint32_t rows) const {
  // A chunk of more than `few` tokens goes the unfolded way at any position, so the folded layout
  // is needed for `few` tokens at most. The unfolded one is the only one that grows with `rows`.
  const uint32_t few = spec_.max_folded_rows();
  uint64_t most = counted_bytes(
      [&](Regions& regions) { return layout(std::min(rows, few), /*unfolded=*/false, regions); });
  if (few != std::numeric_limits<uint32_t>::max()) {
    most = std::max(most, counted_bytes([&](Regions& regions) {
                      return layout(rows, /*unfolded=*/true, regions);
                    }));
  }
  return most;
}

Status GatedMlaBlock::bind(WeightBinder& binder, const std::string& layer) {
  const std::string prefix = layer + "attn.";
  binder.uses(backends::metal::kLatentAttentionOps);
  if (auto st = binder.matrix(prefix + "down", p_.down_width(), hidden_, w_.down); !st.is_ok()) {
    return st;
  }
  if (auto st = binder.vector(prefix + "q_norm", p_.q_rank, w_.q_norm); !st.is_ok()) {
    return st;
  }
  if (auto st = binder.vector(prefix + "kv_norm", p_.kv_rank, w_.kv_norm); !st.is_ok()) {
    return st;
  }
  if (auto st = binder.matrix(prefix + "q_up", p_.q_width(), p_.q_rank, w_.q_up); !st.is_ok()) {
    return st;
  }
  // Of the queries of a head only the first part goes through k_up_t.
  if (auto st = binder.grouped(prefix + "k_up_t",
                               {p_.n_heads, p_.kv_rank, p_.nope_dim, p_.head_dim()}, w_.k_up_t);
      !st.is_ok()) {
    return st;
  }
  if (auto st =
          binder.grouped(prefix + "v_up", {p_.n_heads, p_.v_dim, p_.kv_rank, p_.kv_rank}, w_.v_up);
      !st.is_ok()) {
    return st;
  }
  return binder.matrix(prefix + "o", hidden_, p_.v_width(), w_.o);
}

void GatedMlaBlock::encode(backends::metal::MetalOps& ops, const BlockIo& io) const {
  const bool unfolds = spec_.unfolds(io.rows, io.pos0);
  Regions scratch(io.scratch);
  const Layout l = layout(io.rows, unfolds, scratch);

  product(ops, io, io.in, w_.down, l.down, p_.down_width(), hidden_);
  // A chunk next to this one waits for what goes into the cache, not for the attention.
  if (io.unit != nullptr) {
    io.unit->begin_state();
  }
  latent_prep(ops, l.down, w_.q_norm, w_.kv_norm, io.rope_inv_freq, io.state, l.q_latent, spec_,
              io.rows, io.pos0);
  if (io.unit != nullptr) {
    io.unit->end_state();
  }
  ops.matmul(l.q_latent, w_.q_up, l.q, io.rows, p_.q_width(), p_.q_rank);
  using backends::metal::Input;
  if (unfolds) {
    latent_attention_unfolded(ops, l.q, w_.k_up_t, w_.v_up, io.rope_inv_freq, io.state, l.down,
                              l.unfolded, l.v, spec_, io.rows, io.pos0);
  } else {
    ops.grouped_matmul(l.q, w_.k_up_t, {p_.n_heads, p_.kv_rank, p_.nope_dim, p_.head_dim()},
                       l.latent, io.rows, Input::kF32);
    latent_queries(ops, l.latent, l.q, io.rope_inv_freq, l.tiles, spec_, io.rows, io.pos0);
    const auto attended = l.latent;  // done with
    latent_attention(ops, l.tiles, io.state, l.down, l.parts, attended, spec_, io.rows, io.pos0);
    ops.grouped_matmul(attended, w_.v_up, {p_.n_heads, p_.v_dim, p_.kv_rank, p_.kv_rank}, l.v,
                       io.rows);
  }
  product(ops, io, l.v, w_.o, io.out, hidden_, p_.v_width(), Input::kF32);
}

}  // namespace sydrix::blocks
