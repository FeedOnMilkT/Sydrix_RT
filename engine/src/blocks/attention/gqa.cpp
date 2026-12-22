#include "blocks/attention/gqa.hpp"

#include <limits>
#include <memory>
#include <string>

namespace sydrix::blocks {

namespace {

using nlohmann::json;

Status bad(const std::string& what) { return {Code::kFormat, "gqa: " + what}; }
Status unsupported(const std::string& what) { return {Code::kUnsupported, "gqa: " + what}; }

bool read_u32(const json& obj, const char* key, uint32_t& out) {
  const auto it = obj.find(key);
  if (it == obj.end() || !it->is_number_integer()) {
    return false;
  }
  const auto v = it->get<int64_t>();
  if (v <= 0 || v > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  out = static_cast<uint32_t>(v);
  return true;
}

bool read_bool(const json& obj, const char* key, bool fallback, bool& out) {
  const auto it = obj.find(key);
  if (it == obj.end()) {
    out = fallback;
    return true;
  }
  if (!it->is_boolean()) {
    return false;
  }
  out = it->get<bool>();
  return true;
}

}  // namespace

Result<GqaParams> parse_gqa(const core::SubBlockDesc& mixer, const core::ArchDescriptor& arch) {
  GqaParams p;
  const auto& j = mixer.params;
  if (!read_u32(j, "n_heads", p.n_heads) || !read_u32(j, "n_kv_heads", p.n_kv_heads) ||
      !read_u32(j, "head_dim", p.head_dim)) {
    return bad("n_heads, n_kv_heads and head_dim must be positive integers");
  }
  if (!read_bool(j, "qk_norm", false, p.qk_norm) || !read_bool(j, "bias", false, p.bias)) {
    return bad("qk_norm and bias must be booleans");
  }
  if (p.n_heads % p.n_kv_heads != 0) {
    return bad("n_heads (" + std::to_string(p.n_heads) + ") is not a multiple of n_kv_heads (" +
               std::to_string(p.n_kv_heads) + ")");
  }
  if (arch.rope.kind != core::RopeKind::kNone) {
    p.rotary_dim = arch.rope.rotary_dim == 0 ? p.head_dim : arch.rope.rotary_dim;
    if (p.rotary_dim > p.head_dim || p.rotary_dim % 2 != 0) {
      return bad("rope.rotary_dim must be even and <= head_dim");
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
    : p_(p),
      hidden_(arch.hidden),
      norm_{arch.norm.eps, arch.norm.offset},
      neox_(arch.rope.kind == core::RopeKind::kNeox) {}

BlockFootprint GqaBlock::footprint() const {
  const auto h = p_.heads();
  return {
      // f16 K and V rows of every KV head.
      .state_bytes_per_position = 2ULL * h.kv_width() * sizeof(uint16_t),
      // Fused QKV rows, then the attention output rows.
      .scratch_bytes_per_row = (static_cast<uint64_t>(h.qkv_width()) + h.q_width()) * sizeof(float),
      .rotary_dim = p_.rotary_dim,
  };
}

Status GqaBlock::bind(WeightBinder& binder, uint32_t layer) {
  const std::string prefix = "layers." + std::to_string(layer) + ".attn.";
  const auto h = p_.heads();
  if (auto st = binder.matrix(prefix + "qkv", h.qkv_width(), hidden_, w_.qkv); !st.is_ok()) {
    return st;
  }
  if (p_.bias) {
    if (auto st = binder.vector(prefix + "qkv_bias", h.qkv_width(), w_.bias); !st.is_ok()) {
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
  const auto h = p_.heads();
  const auto qkv = io.scratch;
  const auto attn = io.scratch.f32_at(static_cast<uint64_t>(io.rows) * h.qkv_width());
  // State layout: the K cache, then the V cache.
  const backends::metal::KvView kv{
      io.state,
      io.state.bytes_at(static_cast<uint64_t>(h.kv_width()) * io.max_ctx * sizeof(uint16_t)),
      io.max_ctx};

  ops.matmul(io.in, w_.qkv, qkv, io.rows, h.qkv_width(), hidden_);
  if (p_.bias) {
    ops.add_bias(qkv, w_.bias, io.rows, h.qkv_width());
  }
  if (p_.qk_norm) {
    ops.head_rmsnorm(qkv, w_.q_norm, norm_, io.rows, h.n_heads, h.head_dim, h.qkv_width());
    ops.head_rmsnorm(qkv.f32_at(h.q_width()), w_.k_norm, norm_, io.rows, h.n_kv_heads, h.head_dim,
                     h.qkv_width());
  }
  if (p_.rotary_dim != 0) {
    ops.rope(qkv, io.rope_inv_freq, h, p_.rotary_dim, neox_, io.rows, io.pos0);
  }
  ops.kv_store(qkv, h, kv, io.rows, io.pos0);
  ops.attention(qkv, h, kv, attn, io.rows, io.pos0);
  ops.matmul(attn, w_.o, io.out, io.rows, hidden_, h.q_width());
}

}  // namespace sydrix::blocks
