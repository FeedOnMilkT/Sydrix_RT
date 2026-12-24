#include "core/arch_descriptor.hpp"

#include <cmath>
#include <limits>
#include <optional>
#include <tuple>

namespace sydrix::core {

namespace {

using nlohmann::json;

constexpr uint64_t kMaxLayers = 4096;  // no real model comes near; bounds a corrupt "repeat"

Status bad(const std::string& what) { return {Code::kFormat, "arch descriptor: " + what}; }

const json* find(const json& obj, const char* key) {
  const auto it = obj.find(key);
  return it == obj.end() ? nullptr : &*it;
}

std::optional<uint32_t> as_u32(const json* v) {
  if (v == nullptr || !v->is_number_integer()) {
    return std::nullopt;
  }
  const auto x = v->get<int64_t>();
  if (x < 0 || x > std::numeric_limits<uint32_t>::max()) {
    return std::nullopt;
  }
  return static_cast<uint32_t>(x);
}

std::optional<double> as_number(const json* v) {
  if (v == nullptr || !v->is_number()) {
    return std::nullopt;
  }
  return v->get<double>();
}

std::optional<bool> as_bool(const json* v) {
  if (v == nullptr || !v->is_boolean()) {
    return std::nullopt;
  }
  return v->get<bool>();
}

Status required_u32(const json& obj, const char* key, uint32_t& out, bool positive = true) {
  const auto v = as_u32(find(obj, key));
  if (!v || (positive && *v == 0)) {
    return bad(std::string("\"") + key + "\" must be a " + (positive ? "positive " : "") +
               "integer");
  }
  out = *v;
  return Status::ok();
}

Status required_bool(const json& obj, const char* key, bool& out) {
  const auto v = as_bool(find(obj, key));
  if (!v) {
    return bad(std::string("\"") + key + "\" must be a boolean");
  }
  out = *v;
  return Status::ok();
}

// A missing key and null both leave `out` empty: the layer has no such sub-block.
Status parse_sub_block(const json* v, const char* where, SubBlockDesc& out) {
  if (v == nullptr || v->is_null()) {
    return Status::ok();
  }
  if (!v->is_object()) {
    return bad(std::string("layer \"") + where + "\" must be an object or null");
  }
  const json* kind = find(*v, "kind");
  if (kind == nullptr || !kind->is_string() || kind->get_ref<const std::string&>().empty()) {
    return bad(std::string("layer \"") + where + "\" needs a string \"kind\"");
  }
  out.kind = kind->get<std::string>();
  out.params = *v;
  return Status::ok();
}

Status parse_layer(const json& v, LayerDesc& out) {
  if (!v.is_object()) {
    return bad("each layer must be an object");
  }
  if (auto st = parse_sub_block(find(v, "mixer"), "mixer", out.mixer); !st.is_ok()) {
    return st;
  }
  if (auto st = parse_sub_block(find(v, "ffn"), "ffn", out.ffn); !st.is_ok()) {
    return st;
  }
  if (!out.mixer.present() && !out.ffn.present()) {
    return bad("a layer needs a \"mixer\", an \"ffn\" or both");
  }
  for (auto [key, dst, sub] : {std::tuple{"post_mixer_norm", &out.post_mixer_norm, &out.mixer},
                               std::tuple{"post_ffn_norm", &out.post_ffn_norm, &out.ffn}}) {
    if (const json* f = find(v, key); f != nullptr) {
      const auto b = as_bool(f);
      if (!b) {
        return bad(std::string("\"") + key + "\" must be a boolean");
      }
      if (*b && !sub->present()) {
        return bad(std::string("\"") + key + "\" needs the sub-block it follows");
      }
      *dst = *b;
    }
  }
  return Status::ok();
}

Status parse_layers(const json* v, std::vector<LayerDesc>& out) {
  if (v == nullptr) {
    return bad("\"layers\" is required");
  }
  std::vector<LayerDesc> pattern;
  uint32_t repeat = 1;
  const json* items = v;
  if (v->is_object()) {
    items = find(*v, "pattern");
    if (auto st = required_u32(*v, "repeat", repeat); !st.is_ok()) {
      return st;
    }
  }
  if (items == nullptr || !items->is_array() || items->empty()) {
    return bad("\"layers\" must be a non-empty array or {pattern: [...], repeat: n}");
  }
  for (const auto& item : *items) {
    LayerDesc layer;
    if (auto st = parse_layer(item, layer); !st.is_ok()) {
      return st;
    }
    pattern.push_back(std::move(layer));
  }
  if (static_cast<uint64_t>(pattern.size()) * repeat > kMaxLayers) {
    return bad("\"layers\" expands to more than " + std::to_string(kMaxLayers) + " layers");
  }
  out.clear();
  out.reserve(pattern.size() * repeat);
  for (uint32_t r = 0; r < repeat; ++r) {
    out.insert(out.end(), pattern.begin(), pattern.end());
  }
  return Status::ok();
}

Status parse_norm(const json* v, NormDesc& out) {
  if (v == nullptr || !v->is_object()) {
    return bad("\"norm\" must be an object");
  }
  const json* kind = find(*v, "kind");
  if (kind == nullptr || !kind->is_string()) {
    return bad("\"norm.kind\" must be a string");
  }
  const auto& k = kind->get_ref<const std::string&>();
  if (k == "rmsnorm") {
    out.kind = NormKind::kRmsNorm;
  } else if (k == "layernorm") {
    out.kind = NormKind::kLayerNorm;
  } else {
    return {Code::kUnsupported, "arch descriptor: unknown norm kind \"" + k + "\""};
  }
  const auto eps = as_number(find(*v, "eps"));
  if (!eps || !(*eps > 0.0)) {
    return bad("\"norm.eps\" must be a positive number");
  }
  out.eps = static_cast<float>(*eps);
  if (const json* off = find(*v, "offset"); off != nullptr) {
    const auto o = as_number(off);
    if (!o) {
      return bad("\"norm.offset\" must be a number");
    }
    out.offset = static_cast<float>(*o);
  }
  return Status::ok();
}

Status parse_scaling(const json& v, RopeDesc& out) {
  const json* kind = v.is_object() ? find(v, "kind") : nullptr;
  if (kind == nullptr || !kind->is_string()) {
    return bad("\"rope.scaling\" must be null or an object with \"kind\"");
  }
  if (kind->get_ref<const std::string&>() != "yarn") {
    return {Code::kUnsupported, "arch descriptor: rope scaling \"" + kind->get<std::string>() +
                                    "\" is not implemented"};
  }
  YarnDesc y;
  const auto factor = as_number(find(v, "factor"));
  if (!factor || !(*factor >= 1.0)) {
    return bad("\"rope.scaling.factor\" must be a number >= 1");
  }
  y.factor = *factor;
  y.attention_factor = 0.1 * std::log(y.factor) + 1.0;
  if (auto st = required_u32(v, "original_context", y.original_context); !st.is_ok()) {
    return st;
  }
  for (auto [key, dst] :
       {std::pair{"beta_fast", &y.beta_fast}, std::pair{"beta_slow", &y.beta_slow},
        std::pair{"attention_factor", &y.attention_factor}}) {
    if (const json* f = find(v, key); f != nullptr) {
      const auto x = as_number(f);
      if (!x || !(*x > 0.0)) {
        return bad(std::string("\"rope.scaling.") + key + "\" must be a positive number");
      }
      *dst = *x;
    }
  }
  out.yarn = y;
  return Status::ok();
}

Status parse_rope(const json* v, RopeDesc& out) {
  if (v == nullptr || !v->is_object()) {
    return bad("\"rope\" must be an object");
  }
  const json* kind = find(*v, "kind");
  if (kind == nullptr || !kind->is_string()) {
    return bad("\"rope.kind\" must be a string");
  }
  const auto& k = kind->get_ref<const std::string&>();
  if (k == "neox") {
    out.kind = RopeKind::kNeox;
  } else if (k == "gptj") {
    out.kind = RopeKind::kGptj;
  } else if (k == "none") {
    out.kind = RopeKind::kNone;
    return Status::ok();
  } else {
    return {Code::kUnsupported, "arch descriptor: unknown rope kind \"" + k + "\""};
  }
  const auto theta = as_number(find(*v, "theta"));
  if (!theta || !(*theta > 0.0)) {
    return bad("\"rope.theta\" must be a positive number");
  }
  out.theta = *theta;
  if (const json* rd = find(*v, "rotary_dim"); rd != nullptr) {
    const auto r = as_u32(rd);
    if (!r || *r == 0 || *r % 2 != 0) {
      return bad("\"rope.rotary_dim\" must be a positive even integer");
    }
    out.rotary_dim = *r;
  }
  if (const json* sc = find(*v, "scaling"); sc != nullptr && !sc->is_null()) {
    return parse_scaling(*sc, out);
  }
  return Status::ok();
}

}  // namespace

Result<ArchDescriptor> parse_arch_descriptor(const json& arch) {
  if (!arch.is_object()) {
    return bad("not an object");
  }
  ArchDescriptor d;
  const auto version = as_u32(find(arch, "arch_version"));
  if (!version) {
    return bad("\"arch_version\" must be an integer");
  }
  if (*version > static_cast<uint32_t>(kArchVersion) || *version == 0) {
    return Status(Code::kUnsupported,
                  "arch descriptor version " + std::to_string(*version) + " is not supported");
  }
  d.arch_version = static_cast<int>(*version);

  for (auto [key, dst] :
       {std::pair{"vocab_size", &d.vocab_size}, std::pair{"hidden", &d.hidden},
        std::pair{"n_layers", &d.n_layers}, std::pair{"context_length", &d.context_length}}) {
    if (auto st = required_u32(arch, key, *dst); !st.is_ok()) {
      return st;
    }
  }
  if (auto st = required_bool(arch, "tie_embeddings", d.tie_embeddings); !st.is_ok()) {
    return st;
  }
  if (auto st = required_bool(arch, "final_norm", d.final_norm); !st.is_ok()) {
    return st;
  }
  if (auto st = parse_norm(find(arch, "norm"), d.norm); !st.is_ok()) {
    return st;
  }
  if (auto st = parse_rope(find(arch, "rope"), d.rope); !st.is_ok()) {
    return st;
  }
  if (auto st = parse_layers(find(arch, "layers"), d.layers); !st.is_ok()) {
    return st;
  }
  if (d.layers.size() != d.n_layers) {
    return bad("\"layers\" expands to " + std::to_string(d.layers.size()) +
               " layers but n_layers is " + std::to_string(d.n_layers));
  }

  const json* heads = find(arch, "heads");
  if (heads == nullptr || !heads->is_object()) {
    return bad("\"heads\" must be an object");
  }
  if (const json* mtp = find(*heads, "mtp"); mtp != nullptr && !mtp->is_null()) {
    if (!mtp->is_object()) {
      return bad("\"heads.mtp\" must be null or an object");
    }
    if (auto st = parse_layers(find(*mtp, "layers"), d.mtp_layers); !st.is_ok()) {
      return Status(st.code(), st.message() + " (heads.mtp)");
    }
  }
  if (const json* act = find(arch, "activation_dtype"); act != nullptr) {
    if (!act->is_string()) {
      return bad("\"activation_dtype\" must be a string");
    }
    d.activation_dtype = act->get<std::string>();
    if (d.activation_dtype != "bf16" && d.activation_dtype != "f16" &&
        d.activation_dtype != "f32") {
      return bad("\"activation_dtype\" must be bf16, f16 or f32");
    }
  }
  return d;
}

Result<RopeDesc> rope_of(const SubBlockDesc& mixer, const ArchDescriptor& arch) {
  const json* own = find(mixer.params, "rope");
  if (own == nullptr || own->is_null()) {
    return arch.rope;
  }
  RopeDesc rope;
  if (auto st = parse_rope(own, rope); !st.is_ok()) {
    return st;
  }
  return rope;
}

}  // namespace sydrix::core
