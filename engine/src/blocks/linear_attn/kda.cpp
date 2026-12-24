#include "blocks/linear_attn/kda.hpp"

#include <string>

#include "blocks/params.hpp"

namespace sydrix::blocks {

namespace {

Status bad(const std::string& what) { return {Code::kFormat, "kda: " + what}; }
Status unsupported(const std::string& what) { return {Code::kUnsupported, "kda: " + what}; }

}  // namespace

Result<KdaParams> parse_kda(const core::SubBlockDesc& mixer) {
  KdaParams p;
  const auto& j = mixer.params;
  if (!read_u32(j, "n_heads", p.n_heads) || !read_u32(j, "head_dim", p.head_dim) ||
      !read_u32(j, "conv_kernel", p.conv_kernel) || p.conv_kernel < 2) {
    return bad("n_heads, head_dim and conv_kernel (>= 2) must be positive integers");
  }
  const auto floor = j.find("decay_floor");
  if (floor == j.end() || !floor->is_number() || !(floor->get<double>() < 0.0)) {
    return bad("decay_floor must be a negative number");
  }
  p.decay_floor = floor->get<float>();
  // Limits of k_kda.metal.
  if (p.head_dim != SDX_KDA_HEAD_DIM || p.n_heads % 4 != 0) {
    return unsupported("the kernels need a head_dim of " + std::to_string(SDX_KDA_HEAD_DIM) +
                       " and a multiple of 4 heads");
  }
  if (p.conv_kernel > SDX_KDA_MAX_TAPS) {
    return unsupported("conv_kernel can be " + std::to_string(SDX_KDA_MAX_TAPS) + " at most");
  }
  return p;
}

Result<std::unique_ptr<Block>> KdaBlock::create(const core::SubBlockDesc& desc,
                                                const core::ArchDescriptor& arch) {
  auto p = parse_kda(desc);
  if (!p.is_ok()) {
    return p.status();
  }
  return std::unique_ptr<Block>(new KdaBlock(p.value(), arch));
}

KdaBlock::KdaBlock(const KdaParams& p, const core::ArchDescriptor& arch)
    : p_(p),
      hidden_(arch.hidden),
      spec_{p.n_heads, p.conv_kernel, p.decay_floor, {arch.norm.eps, arch.norm.offset}} {}

BlockFootprint KdaBlock::footprint() const {
  const uint64_t width = p_.width();
  const uint64_t per_block = SDX_KDA_BLOCK * width * sizeof(float) + spec_.block_bytes();
  return {
      // A [head_dim, head_dim] matrix per head and the rows that the convolutions look back at.
      .carry_bytes = (width * p_.head_dim + (p_.conv_kernel - 1) * 3 * width) * sizeof(float),
      // The regions of encode(); the last two are for whole blocks of tokens.
      .scratch_bytes_per_row = p_.proj_width() * sizeof(float) + per_block / SDX_KDA_BLOCK,
      .scratch_bytes_fixed = per_block,
  };
}

Status KdaBlock::bind(WeightBinder& binder, const std::string& layer) {
  const std::string prefix = layer + "attn.";
  binder.uses(backends::metal::OpSet::kKda);
  if (auto st = binder.matrix(prefix + "proj", p_.proj_width(), hidden_, w_.proj); !st.is_ok()) {
    return st;
  }
  if (auto st =
          binder.f32_matrix(prefix + "conv", 3ULL * p_.width(), p_.conv_kernel, w_.state.conv);
      !st.is_ok()) {
    return st;
  }
  if (auto st = binder.vector(prefix + "decay_bias", p_.width(), w_.state.decay_bias);
      !st.is_ok()) {
    return st;
  }
  if (auto st = binder.vector(prefix + "decay_scale", p_.n_heads, w_.state.decay_scale);
      !st.is_ok()) {
    return st;
  }
  if (auto st = binder.vector(prefix + "o_norm", p_.head_dim, w_.state.o_norm); !st.is_ok()) {
    return st;
  }
  return binder.matrix(prefix + "o", hidden_, p_.width(), w_.o);
}

void KdaBlock::encode(backends::metal::MetalOps& ops, const BlockIo& io) const {
  const auto proj = io.scratch;
  const uint64_t blocks = (uint64_t{io.rows} + SDX_KDA_BLOCK - 1) / SDX_KDA_BLOCK;
  const auto y = proj.f32_at(uint64_t{io.rows} * p_.proj_width());
  const auto scratch = y.f32_at(blocks * SDX_KDA_BLOCK * p_.width());

  product(ops, io, io.in, w_.proj, proj, p_.proj_width(), hidden_);
  if (io.unit != nullptr) {
    io.unit->begin_state();
  }
  ops.kda(proj, w_.state, io.carry_in, io.carry_out, scratch, y, spec_, io.rows, io.pos0 == 0);
  if (io.unit != nullptr) {
    io.unit->end_state();
  }
  product(ops, io, y, w_.o, io.out, hidden_, p_.width());
}

}  // namespace sydrix::blocks
