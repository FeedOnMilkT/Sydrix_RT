#include "blocks/attention/gqa.hpp"

#include <cmath>
#include <memory>
#include <string>

#include "blocks/params.hpp"

namespace sydrix::blocks {

namespace {

Status bad(const std::string& what) { return {Code::kFormat, "gqa: " + what}; }
Status unsupported(const std::string& what) { return {Code::kUnsupported, "gqa: " + what}; }

}  // namespace

Result<GqaParams> parse_gqa(const core::SubBlockDesc& mixer, const core::ArchDescriptor& arch) {
  GqaParams p;
  const auto& j = mixer.params;
  std::vector<std::string_view> known = {"kind",    "n_heads", "n_kv_heads",  "head_dim",
                                         "qk_norm", "bias",    "output_gate", "rope"};
  if (mixer.kind == "swa") {
    known.push_back("window");
  }
  if (auto st = check_keys(j, known, mixer.kind); !st.is_ok()) {
    return st;
  }
  if (!read_u32(j, "n_heads", p.n_heads) || !read_u32(j, "n_kv_heads", p.n_kv_heads) ||
      !read_u32(j, "head_dim", p.head_dim)) {
    return bad("n_heads, n_kv_heads and head_dim must be positive integers");
  }
  if (!read_bool(j, "qk_norm", false, p.qk_norm) || !read_bool(j, "bias", false, p.bias) ||
      !read_bool(j, "output_gate", false, p.output_gate)) {
    return bad("qk_norm, bias and output_gate must be booleans");
  }
  if (p.n_heads % p.n_kv_heads != 0) {
    return bad("n_heads (" + std::to_string(p.n_heads) + ") is not a multiple of n_kv_heads (" +
               std::to_string(p.n_kv_heads) + ")");
  }
  if (mixer.kind == "swa" && !read_u32(j, "window", p.window)) {
    return bad("swa needs a positive \"window\"");
  }
  auto rope = core::rope_of(mixer, arch);
  if (!rope.is_ok()) {
    return rope.status();
  }
  p.rope = rope.value();
  if (p.rope.kind == core::RopeKind::kNone) {
    p.rope = {.kind = core::RopeKind::kNone, .rotary_dim = 0, .yarn = {}};
  } else {
    if (p.rope.rotary_dim == 0) {
      p.rope.rotary_dim = p.head_dim;
    }
    if (p.rope.rotary_dim > p.head_dim || p.rope.rotary_dim % 2 != 0) {
      return bad("rope.rotary_dim must be even and <= head_dim");
    }
    if (p.rope.yarn && p.rope.rotary_dim != p.head_dim) {
      return unsupported("YaRN with a partial rotary_dim");
    }
  }
  // Limits of the current Metal kernels: attention keeps head_dim / 32 values per lane (this also
  // makes every matmul inner dimension here a multiple of 4, as the matmul kernels need).
  if (p.head_dim % 32 != 0 || p.head_dim > kMaxHeadDim) {
    return unsupported("head_dim " + std::to_string(p.head_dim) +
                       " (kernels need a multiple of 32, at most " + std::to_string(kMaxHeadDim) +
                       ")");
  }
  return p;
}

Result<std::unique_ptr<Block>> GqaBlock::create(const core::SubBlockDesc& desc,
                                                const core::ArchDescriptor& arch) {
  auto p = parse_gqa(desc, arch);
  if (!p.is_ok()) {
    return p.status();
  }
  return std::unique_ptr<Block>(new GqaBlock(p.value(), arch));
}

GqaBlock::GqaBlock(const GqaParams& p, const core::ArchDescriptor& arch)
    : p_(p), heads_(p.heads()), hidden_(arch.hidden), norm_{arch.norm.eps, arch.norm.offset} {}

float GqaParams::scale() const {
  const double yarn = rope.yarn ? rope.yarn->attention_factor : 1.0;
  return static_cast<float>(yarn * yarn / std::sqrt(static_cast<double>(head_dim)));
}

BlockFootprint GqaBlock::footprint() const {
  const auto h = p_.heads();
  return {
      // f16 K and V rows of every KV head.
      .state_bytes_per_position = 2ULL * h.kv_width() * sizeof(uint16_t),
      .state_run_bytes = h.head_dim * sizeof(uint16_t),
      .state_window = p_.window == SDX_ATTN_NO_WINDOW ? 0 : p_.window,
      .half_input_rows = backends::metal::MetalOps::kHalfInputRowsMax,
      .rope = p_.rope,
  };
}

struct GqaBlock::Layout {
  backends::metal::BufView qkv;   // [rows, row_width], the first region: the projection's output
  backends::metal::BufView attn;  // [rows, q_width]
  backends::metal::BufView partials;  // of a single row, for MetalOps::attention_token()
};

GqaBlock::Layout GqaBlock::layout(uint32_t rows, Regions& scratch) const {
  Layout l;
  l.qkv = scratch.take_f32(uint64_t{rows} * heads_.row_width());
  l.attn = scratch.take_f32(uint64_t{rows} * heads_.q_width());
  l.partials = scratch.take(backends::metal::attention_partial_bytes(heads_));
  return l;
}

uint64_t GqaBlock::scratch_bytes(uint32_t rows) const {
  return counted_bytes([&](Regions& regions) { return layout(rows, regions); });
}

Status GqaBlock::bind(WeightBinder& binder, const std::string& layer) {
  const std::string prefix = layer + "attn.";
  binder.uses(backends::metal::kAttentionOps);
  binder.heads(heads_);
  const auto& h = heads_;
  if (auto st = binder.matrix(prefix + "qkv", h.row_width(), hidden_, w_.qkv); !st.is_ok()) {
    return st;
  }
  if (p_.bias) {
    if (auto st = binder.vector(prefix + "qkv_bias", h.row_width(), w_.bias); !st.is_ok()) {
      return st;
    }
  }
  if (p_.qk_norm) {
    if (auto st = binder.vector(prefix + "q_norm", p_.head_dim, w_.q_norm); !st.is_ok()) {
      return st;
    }
    if (auto st = binder.vector(prefix + "k_norm", p_.head_dim, w_.k_norm); !st.is_ok()) {
      return st;
    }
  }
  return binder.matrix(prefix + "o", hidden_, h.q_width(), w_.o);
}

void GqaBlock::encode(backends::metal::MetalOps& ops, const BlockIo& io) const {
  const auto& h = heads_;
  Regions scratch(io.scratch);
  const auto [projected, attn, partials] = layout(io.rows, scratch);
  const auto qkv = projected.f32_at(h.lead);
  // State layout: the K cache, then the V cache.
  const backends::metal::KvView kv{
      io.state,
      io.state.bytes_at(static_cast<uint64_t>(h.kv_width()) * io.state_capacity * sizeof(uint16_t)),
      io.state_capacity};

  product(ops, io, io.in, w_.qkv, projected, h.row_width(), hidden_);
  if (p_.bias) {
    ops.add_bias(projected, w_.bias, io.rows, h.row_width());
  }
  // Absent norm weights (no QK norm) and rotary_dim 0 (no RoPE) switch those steps off.
  const backends::metal::QkSpec spec{w_.q_norm, w_.k_norm, norm_, p_.rope.rotary_dim,
                                     p_.rope.kind == core::RopeKind::kNeox};
  if (io.unit != nullptr) {
    io.unit->begin_state();
  }
  if (io.rows != 1 || !attention_token(ops, qkv, h, spec, io.rope_inv_freq, kv, partials, attn,
                                       io.pos0, p_.scale(), p_.window)) {
    qk_prep(ops, qkv, h, spec, io.rope_inv_freq, kv, io.rows, io.pos0);
    attention(ops, qkv, h, kv, attn, io.rows, io.pos0, p_.scale(), p_.window);
  }
  if (io.unit != nullptr) {
    io.unit->end_state();
  }
  if (p_.output_gate) {
    ops.sigmoid_gate(attn, projected, io.rows, h.q_width(), h.row_width());
  }
  product(ops, io, attn, w_.o, io.out, hidden_, h.q_width());
}

}  // namespace sydrix::blocks
