#include "format/ane_manifest.hpp"

#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <unordered_map>
#include <utility>

namespace sydrix::format {

namespace {

using nlohmann::json;

Status bad(const std::filesystem::path& path, const std::string& what) {
  return {Code::kFormat, path.string() + ": " + what};
}

// A non-negative integer field that fits `out`.
template <typename T>
bool read_uint(const json& j, const char* key, T& out) {
  const auto it = j.find(key);
  if (it == j.end() || !it->is_number_unsigned() ||
      it->get<uint64_t>() > std::numeric_limits<T>::max()) {
    return false;
  }
  out = static_cast<T>(it->get<uint64_t>());
  return true;
}

bool read_string(const json& j, const char* key, std::string& out) {
  const auto it = j.find(key);
  if (it == j.end() || !it->is_string()) {
    return false;
  }
  out = it->get<std::string>();
  return !out.empty();
}

bool read_layer(const json& j, AneLayer& out) {
  if (!j.is_object() || !read_uint(j, "layer", out.layer) || !read_string(j, "file", out.file)) {
    return false;
  }
  const auto sources = j.find("sources");
  if (sources == j.end() || !sources->is_object() || sources->empty()) {
    return false;
  }
  for (const auto& [name, hash] : sources->items()) {
    if (!hash.is_string()) {
      return false;
    }
    out.sources.emplace(name, hash.get<std::string>());
  }
  // A plain name inside the manifest's directory.
  return out.file.find('/') == std::string::npos && out.file != "..";
}

}  // namespace

Result<AneManifest> read_ane_manifest(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return Status(Code::kIo, "cannot open " + path.string());
  }
  const json j = json::parse(in, nullptr, /*allow_exceptions=*/false);
  std::string format;
  if (!j.is_object() || !read_string(j, "format", format) || format != "sydrix-ane-ffn") {
    return bad(path, "not a Neural Engine manifest");
  }
  uint32_t version = 0;
  if (!read_uint(j, "version", version) || version != kAneManifestVersion) {
    return Status(Code::kUnsupported, path.string() + ": unsupported manifest version");
  }
  AneManifest m;
  if (!read_string(j, "framework", m.framework) || !read_uint(j, "weight_bits", m.weight_bits) ||
      !read_uint(j, "tokens", m.tokens) || !read_uint(j, "hidden", m.hidden) ||
      !read_uint(j, "units", m.units) || !read_uint(j, "weight_bytes", m.weight_bytes) ||
      m.tokens < 2 || m.hidden == 0 || m.units == 0) {
    return bad(path, "missing or invalid field");
  }
  m.min_tokens = m.tokens;  // unless it was measured
  if (j.contains("min_tokens") && (!read_uint(j, "min_tokens", m.min_tokens) ||
                                   m.min_tokens < 2 || m.min_tokens > m.tokens)) {
    return bad(path, "invalid min_tokens");
  }
  m.min_tokens_asleep = 2 * m.tokens;
  if (j.contains("min_tokens_asleep") &&
      (!read_uint(j, "min_tokens_asleep", m.min_tokens_asleep) ||
       m.min_tokens_asleep < m.min_tokens)) {
    return bad(path, "invalid min_tokens_asleep");
  }
  const auto layers = j.find("layers");
  if (layers == j.end() || !layers->is_array() || layers->empty()) {
    return bad(path, "no layers");
  }
  for (const auto& entry : *layers) {
    AneLayer layer;
    if (!read_layer(entry, layer) || (!m.layers.empty() && layer.layer <= m.layers.back().layer)) {
      return bad(path, "invalid layer entry");
    }
    m.layers.push_back(std::move(layer));
  }
  return m;
}

Status check_ane_sources(const AneManifest& manifest, const SdxHeader& header) {
  std::unordered_map<std::string, const SdxTensor*> by_name;
  for (const auto& t : header.tensors) {
    by_name.emplace(t.name, &t);
  }
  for (const auto& layer : manifest.layers) {
    const std::string ffn = "layers." + std::to_string(layer.layer) + ".ffn.";
    for (const auto& t : header.tensors) {
      if (t.name.starts_with(ffn) && layer.sources.count(t.name) == 0) {
        return {Code::kFormat, "tensor \"" + t.name + "\" is not among its sources"};
      }
    }
    for (const auto& [name, hash] : layer.sources) {
      const auto it = by_name.find(name);
      if (it == by_name.end() || it->second->xxh64 != hash) {
        return {Code::kFormat, "built from other weights (tensor \"" + name + "\")"};
      }
    }
  }
  return Status::ok();
}

}  // namespace sydrix::format
