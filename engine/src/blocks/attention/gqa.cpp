#include "blocks/attention/gqa.hpp"

#include <limits>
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
  // Limits of the current Metal kernels (attention: head_dim/32 values per lane).
  if (p.head_dim % 32 != 0 || p.head_dim > kMaxHeadDim) {
    return unsupported("head_dim " + std::to_string(p.head_dim) +
                       " (kernels need a multiple of 32, at most " + std::to_string(kMaxHeadDim) +
                       ")");
  }
  return p;
}

void gqa_tensors(const GqaParams& p, uint32_t hidden, uint32_t layer,
                 std::vector<TensorRequirement>& out) {
  const std::string prefix = "layers." + std::to_string(layer) + ".attn.";
  out.push_back({prefix + "qkv", {p.qkv_width(), hidden}});
  if (p.bias) {
    out.push_back({prefix + "qkv_bias", {p.qkv_width()}});
  }
  if (p.qk_norm) {
    out.push_back({prefix + "q_norm", {p.head_dim}});
    out.push_back({prefix + "k_norm", {p.head_dim}});
  }
  out.push_back({prefix + "o", {hidden, p.q_width()}});
}

}  // namespace sydrix::blocks
