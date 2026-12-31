#include "blocks/linear_attn/delta_net.hpp"

#include <algorithm>
#include <string>
#include <tuple>

#include "blocks/params.hpp"

namespace sydrix::blocks {

Result<DeltaNetParams> parse_delta_net(const core::SubBlockDesc& mixer) {
  const auto bad = [&](const std::string& what) {
    return Status(Code::kFormat, mixer.kind + ": " + what);
  };
  const auto unsupported = [&](const std::string& what) {
    return Status(Code::kUnsupported, mixer.kind + ": " + what);
  };
  DeltaNetParams p;
  p.gated = mixer.kind == "gated_delta_net";
  const auto& j = mixer.params;
  std::vector<std::string_view> known = {"kind", "n_heads", "head_dim", "conv_kernel",
                                         "o_norm_offset"};
  for (const auto key : p.gated ? std::vector<std::string_view>{"n_qk_heads", "qk_layout"}
                                : std::vector<std::string_view>{"decay_floor"}) {
    known.push_back(key);
  }
  if (auto st = check_keys(j, known, mixer.kind); !st.is_ok()) {
    return st;
  }
  if (!read_u32(j, "n_heads", p.n_heads) || !read_u32(j, "head_dim", p.head_dim) ||
      !read_u32(j, "conv_kernel", p.conv_kernel) || p.conv_kernel < 2) {
    return bad("n_heads, head_dim and conv_kernel (>= 2) must be positive integers");
  }
  if (p.gated) {
    if (!read_u32(j, "n_qk_heads", p.n_qk_heads) || p.n_heads % p.n_qk_heads != 0) {
      return bad("n_qk_heads must be a divisor of n_heads");
    }
    // Which q/k head a value head reads (arch-descriptor.md 4.5); k_delta_net.metal has one.
    const auto order = j.find("qk_layout");
    if (order != j.end() && !order->is_string()) {
      return bad("qk_layout must be a string");
    }
    if (order != j.end() && order->get<std::string>() != "tiled") {
      return unsupported("qk_layout \"" + order->get<std::string>() +
                         "\": only \"tiled\" is implemented (value head h reads q/k head " +
                         "h mod n_qk_heads)");
    }
  } else {
    p.n_qk_heads = p.n_heads;
    const auto floor = j.find("decay_floor");
    if (floor == j.end() || !floor->is_number() || !(floor->get<double>() < 0.0)) {
      return bad("decay_floor must be a negative number");
    }
    p.decay_floor = floor->get<float>();
  }
  if (!read_float(j, "o_norm_offset", 0.0F, p.o_norm_offset)) {
    return bad("o_norm_offset must be a number");
  }
  // Limits of k_delta_net.metal.
  if (p.head_dim != SDX_DELTA_HEAD_DIM || p.n_heads % 4 != 0) {
    return unsupported("the kernels need a head_dim of " + std::to_string(SDX_DELTA_HEAD_DIM) +
                       " and a multiple of 4 heads");
  }
  if (p.conv_kernel > SDX_DELTA_MAX_TAPS) {
    return unsupported("conv_kernel can be " + std::to_string(SDX_DELTA_MAX_TAPS) + " at most");
  }
  return p;
}

Result<std::unique_ptr<Block>> DeltaNetBlock::create(const core::SubBlockDesc& desc,
                                                     const core::ArchDescriptor& arch) {
  auto p = parse_delta_net(desc);
  if (!p.is_ok()) {
    return p.status();
  }
  return std::unique_ptr<Block>(new DeltaNetBlock(p.value(), arch));
}

DeltaNetBlock::DeltaNetBlock(const DeltaNetParams& p, const core::ArchDescriptor& arch)
    : p_(p),
      hidden_(arch.hidden),
      spec_{.gated = p.gated,
            .n_heads = p.n_heads,
            .n_qk_heads = p.n_qk_heads,
            .taps = p.conv_kernel,
            .decay_floor = p.decay_floor,
            .norm = {arch.norm.eps, p.o_norm_offset},
            .proj_width = p.proj_width()} {}

BlockFootprint DeltaNetBlock::footprint() const {
  const uint64_t width = p_.width();
  return {
      // A [head_dim, head_dim] matrix per head and the rows that the convolutions look back at,
      // with a q and a k for every head (k_delta_net.metal).
      .carry_bytes = (width * p_.head_dim + (p_.conv_kernel - 1) * 3 * width) * sizeof(float),
      // The projected row: all that the kernels read of a token.
      .kept_bytes_per_token = p_.proj_width() * sizeof(float),
      .half_input_rows = backends::metal::MetalOps::kHalfInputRowsMax,
  };
}

struct DeltaNetBlock::Layout {
  backends::metal::BufView proj;  // [rows, proj_width]
  backends::metal::BufView y;     // [whole blocks of tokens, width]
  // per block of tokens and head, a DeltaNetSpec::block_bytes(), for a group of blocks at most
  backends::metal::BufView blocks;
};

DeltaNetBlock::Layout DeltaNetBlock::layout(uint32_t rows, Regions& scratch) const {
  const uint64_t blocks = (uint64_t{rows} + SDX_DELTA_BLOCK - 1) / SDX_DELTA_BLOCK;
  Layout l;
  // No more than the rows: nothing of the kernels reads or writes past the last token.
  l.proj = scratch.take_f32(uint64_t{rows} * p_.proj_width());
  l.y = scratch.take_f32(blocks * SDX_DELTA_BLOCK * p_.width());
  const uint64_t grouped = std::min<uint64_t>(blocks, spec_.blocks_per_group());
  l.blocks = scratch.take(grouped * spec_.block_bytes());
  return l;
}

uint64_t DeltaNetBlock::scratch_bytes(uint32_t rows) const {
  return counted_bytes([&](Regions& regions) { return layout(rows, regions); });
}

Status DeltaNetBlock::bind(WeightBinder& binder, const std::string& layer) {
  const std::string prefix = layer + "attn.";
  binder.uses(p_.gated ? backends::metal::kGatedDeltaNetOps : backends::metal::kKdaOps);
  if (auto st = binder.matrix(prefix + "proj", p_.proj_width(), hidden_, w_.proj); !st.is_ok()) {
    return st;
  }
  if (auto st =
          binder.f32_matrix(prefix + "conv", p_.convolutions(), p_.conv_kernel, w_.state.conv);
      !st.is_ok()) {
    return st;
  }
  for (const auto& [name, length, ref] :
       {std::tuple{"decay_bias", p_.gated ? p_.n_heads : p_.width(), &w_.state.decay_bias},
        std::tuple{"decay_scale", p_.n_heads, &w_.state.decay_scale},
        std::tuple{"o_norm", p_.head_dim, &w_.state.o_norm}}) {
    if (auto st = binder.vector(prefix + name, length, *ref); !st.is_ok()) {
      return st;
    }
  }
  return binder.matrix(prefix + "o", hidden_, p_.width(), w_.o);
}

void DeltaNetBlock::encode(backends::metal::MetalOps& ops, const BlockIo& io) const {
  Regions regions(io.scratch);
  const auto [own_proj, y, scratch] = layout(io.rows, regions);
  const auto proj = io.kept.buf != nullptr ? io.kept : own_proj;

  product(ops, io, io.in, w_.proj, proj, p_.proj_width(), hidden_);
  if (io.unit != nullptr) {
    io.unit->begin_state();
  }
  delta_net(ops, proj, w_.state, io.carry_in, io.carry_out, scratch, y, spec_, io.rows,
            io.pos0 == 0);
  if (io.unit != nullptr) {
    io.unit->end_state();
  }
  product(ops, io, y, w_.o, io.out, hidden_, p_.width());
}

void DeltaNetBlock::replay(backends::metal::MetalOps& ops, const BlockIo& io) const {
  Regions regions(io.scratch);
  const auto [_, y, scratch] = layout(io.rows, regions);  // y: computed again, and not needed
  delta_net(ops, io.kept, w_.state, io.carry_in, io.carry_out, scratch, y, spec_, io.rows,
            io.pos0 == 0);
}

}  // namespace sydrix::blocks
