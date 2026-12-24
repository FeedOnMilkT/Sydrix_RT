#include "blocks/linear_attn/mamba2.hpp"

#include <algorithm>
#include <string>
#include <tuple>

#include "blocks/params.hpp"

namespace sydrix::blocks {

namespace {

Status bad(const std::string& what) { return {Code::kFormat, "mamba2: " + what}; }
Status unsupported(const std::string& what) { return {Code::kUnsupported, "mamba2: " + what}; }

}  // namespace

Result<Mamba2Params> parse_mamba2(const core::SubBlockDesc& mixer) {
  Mamba2Params p;
  const auto& j = mixer.params;
  if (auto st = check_keys(j,
                           {"kind", "n_heads", "head_dim", "d_state", "n_groups", "conv_kernel",
                            "conv_bias", "o_norm_offset"},
                           "mamba2");
      !st.is_ok()) {
    return st;
  }
  if (!read_u32(j, "n_heads", p.n_heads) || !read_u32(j, "head_dim", p.head_dim) ||
      !read_u32(j, "d_state", p.d_state) || !read_u32(j, "n_groups", p.n_groups) ||
      !read_u32(j, "conv_kernel", p.conv_kernel) || p.conv_kernel < 2) {
    return bad(
        "n_heads, head_dim, d_state, n_groups and conv_kernel (>= 2) must be positive integers");
  }
  if (!read_bool(j, "conv_bias", false, p.conv_bias)) {
    return bad("conv_bias must be a boolean");
  }
  if (!read_float(j, "o_norm_offset", 0.0F, p.o_norm_offset)) {
    return bad("o_norm_offset must be a number");
  }
  if (p.n_heads % p.n_groups != 0) {
    return bad("n_heads is not a multiple of n_groups");
  }
  // Limits of k_mamba2.metal; the last one is that of the matmul kernels.
  if (p.d_state != SDX_MAMBA_STATE || p.head_dim % SDX_MAMBA_RECUR_DIMS != 0) {
    return unsupported("the kernels need a d_state of " + std::to_string(SDX_MAMBA_STATE) +
                       " and a head_dim that is a multiple of " +
                       std::to_string(SDX_MAMBA_RECUR_DIMS));
  }
  if (p.head_dim > SDX_MAMBA_MAX_HEAD_DIM || p.conv_kernel > SDX_MAMBA_MAX_TAPS) {
    return unsupported("head_dim can be " + std::to_string(SDX_MAMBA_MAX_HEAD_DIM) +
                       " and conv_kernel " + std::to_string(SDX_MAMBA_MAX_TAPS) + " at most");
  }
  return p;
}

Result<std::unique_ptr<Block>> Mamba2Block::create(const core::SubBlockDesc& desc,
                                                   const core::ArchDescriptor& arch) {
  auto p = parse_mamba2(desc);
  if (!p.is_ok()) {
    return p.status();
  }
  return std::unique_ptr<Block>(new Mamba2Block(p.value(), arch));
}

Mamba2Block::Mamba2Block(const Mamba2Params& p, const core::ArchDescriptor& arch)
    : p_(p),
      hidden_(arch.hidden),
      spec_{.n_heads = p.n_heads,
            .head_dim = p.head_dim,
            .n_groups = p.n_groups,
            .taps = p.conv_kernel,
            .norm = {arch.norm.eps, p.o_norm_offset}} {}

BlockFootprint Mamba2Block::footprint() const {
  return {
      // The state and the rows that the convolutions look back at.
      .carry_bytes =
          (uint64_t{p_.width()} * p_.d_state + uint64_t{p_.conv_kernel - 1} * p_.channels()) *
          sizeof(float),
  };
}

struct Mamba2Block::Layout {
  backends::metal::BufView proj;    // [whole blocks of tokens, proj_width]
  backends::metal::BufView y;       // [whole blocks of tokens, width]
  backends::metal::BufView blocks;  // what MetalOps::mamba2() needs
};

Mamba2Block::Layout Mamba2Block::layout(uint32_t rows, Regions& scratch) const {
  const uint64_t blocks = (uint64_t{rows} + SDX_MAMBA_BLOCK - 1) / SDX_MAMBA_BLOCK;
  Layout l;
  // Whole blocks: the convolution zero-fills the rows of x, B and C up to the block's end.
  l.proj = scratch.take_f32(blocks * SDX_MAMBA_BLOCK * p_.proj_width());
  l.y = scratch.take_f32(blocks * SDX_MAMBA_BLOCK * p_.width());
  l.blocks = scratch.take(std::max(blocks * spec_.block_bytes(),
                                   std::min(rows, SDX_MAMBA_BLOCK - 1U) * spec_.token_bytes()));
  return l;
}

uint64_t Mamba2Block::scratch_bytes(uint32_t rows) const {
  return counted_bytes([&](Regions& regions) { return layout(rows, regions); });
}

Status Mamba2Block::bind(WeightBinder& binder, const std::string& layer) {
  const std::string prefix = layer + "attn.";
  binder.uses(backends::metal::OpSet::kMamba2);
  if (auto st = binder.matrix(prefix + "proj", p_.proj_width(), hidden_, w_.proj); !st.is_ok()) {
    return st;
  }
  if (auto st = binder.f32_matrix(prefix + "conv", p_.channels(), p_.conv_kernel, w_.state.conv);
      !st.is_ok()) {
    return st;
  }
  if (p_.conv_bias) {
    if (auto st = binder.vector(prefix + "conv_bias", p_.channels(), w_.state.conv_bias);
        !st.is_ok()) {
      return st;
    }
  }
  for (const auto& [name, length, ref] :
       {std::tuple{"decay_scale", p_.n_heads, &w_.state.decay_scale},
        std::tuple{"dt_bias", p_.n_heads, &w_.state.dt_bias},
        std::tuple{"skip", p_.n_heads, &w_.state.skip},
        std::tuple{"o_norm", p_.width(), &w_.state.o_norm}}) {
    if (auto st = binder.vector(prefix + name, length, *ref); !st.is_ok()) {
      return st;
    }
  }
  return binder.matrix(prefix + "o", hidden_, p_.width(), w_.o);
}

void Mamba2Block::encode(backends::metal::MetalOps& ops, const BlockIo& io) const {
  Regions regions(io.scratch);
  const auto [proj, y, scratch] = layout(io.rows, regions);

  product(ops, io, io.in, w_.proj, proj, p_.proj_width(), hidden_);
  if (io.unit != nullptr) {
    io.unit->begin_state();
  }
  ops.mamba2(proj, w_.state, io.carry_in, io.carry_out, scratch, y, spec_, io.rows, io.pos0 == 0);
  if (io.unit != nullptr) {
    io.unit->end_state();
  }
  product(ops, io, y, w_.o, io.out, hidden_, p_.width());
}

}  // namespace sydrix::blocks
