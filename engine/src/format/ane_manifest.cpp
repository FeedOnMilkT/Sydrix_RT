#include "format/ane_manifest.hpp"

#include <algorithm>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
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

constexpr AnePart kParts[] = {AnePart::kQkv, AnePart::kFfn, AnePart::kExperts};

bool read_share(const json& j, AnePart part, const AneManifest& m, AneShare& out) {
  out.part = part;
  out.inputs = m.hidden;
  out.outputs = m.hidden;
  out.min_tokens = m.tokens;  // unless it was measured
  if (!j.is_object() || (j.contains("min_tokens") &&
                         (!read_uint(j, "min_tokens", out.min_tokens) || out.min_tokens < 2 ||
                          out.min_tokens > uint64_t{2} * m.tokens))) {
    return false;
  }
  if (part == AnePart::kQkv) {
    return read_uint(j, "outputs", out.outputs) && out.outputs != 0;
  }
  uint32_t experts = 0;
  if (part == AnePart::kExperts) {
    if (!read_uint(j, "max_experts", experts) || experts == 0 || experts > m.hidden) {
      return false;
    }
    out.inputs += experts;
  }
  return read_uint(j, "units", out.units) && out.units != 0;
}

bool read_graph(const json& j, const AneManifest& m, AneGraph& out) {
  std::string part;
  if (!j.is_object() || !read_string(j, "part", part) || !read_uint(j, "layer", out.layer) ||
      !read_string(j, "file", out.file) || !read_uint(j, "bytes", out.bytes)) {
    return false;
  }
  const auto share =
      std::ranges::find_if(m.shares, [&](const auto& s) { return ane_part_name(s.part) == part; });
  if (share == m.shares.end()) {
    return false;
  }
  out.share = static_cast<uint32_t>(share - m.shares.begin());
  if (share->part == AnePart::kExperts) {
    const auto experts = j.find("experts");
    if (experts == j.end() || !experts->is_array() || experts->empty() ||
        experts->size() > share->inputs - m.hidden) {
      return false;
    }
    for (const auto& e : *experts) {
      if (!e.is_number_unsigned() || e.get<uint64_t>() > std::numeric_limits<uint32_t>::max() ||
          (!out.experts.empty() && e.get<uint32_t>() <= out.experts.back())) {
        return false;
      }
      out.experts.push_back(e.get<uint32_t>());
    }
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
  // One graph per part of a layer, in a plain file inside the manifest's directory.
  return out.file.find('/') == std::string::npos && out.file != ".." &&
         std::ranges::none_of(
             m.graphs, [&](const auto& g) { return g.share == out.share && g.layer == out.layer; });
}

// Whether a graph of `part` of the layer whose tensors start with `prefix` has to be built from the
// tensor `name`. A matrix may be stored in row parts; the bias of the projections is not in the
// graphs, and neither is the router.
bool is_source(AnePart part, const std::string& prefix, const std::string& name) {
  switch (part) {
    case AnePart::kQkv:
      return name == prefix + "attn.qkv" || name.starts_with(prefix + "attn.qkv.part");
    case AnePart::kFfn:
      return name.starts_with(prefix + "ffn.");
    case AnePart::kExperts:
      return name.starts_with(prefix + "ffn.experts.");
  }
  return false;
}

}  // namespace

std::string_view ane_part_name(AnePart part) {
  switch (part) {
    case AnePart::kQkv:
      return "qkv";
    case AnePart::kFfn:
      return "ffn";
    case AnePart::kExperts:
      return "experts";
  }
  return "?";
}

uint64_t AneManifest::bytes() const {
  return std::accumulate(graphs.begin(), graphs.end(), fixed_bytes,
                         [](uint64_t sum, const auto& g) { return sum + g.bytes; });
}

Result<AneManifest> read_ane_manifest(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return Status(Code::kIo, "cannot open " + path.string());
  }
  const json j = json::parse(in, nullptr, /*allow_exceptions=*/false);
  std::string format;
  if (!j.is_object() || !read_string(j, "format", format) || format != "sydrix-ane") {
    return bad(path, "not a Neural Engine manifest");
  }
  uint32_t version = 0;
  if (!read_uint(j, "version", version) || version != kAneManifestVersion) {
    return Status(Code::kUnsupported, path.string() + ": unsupported manifest version");
  }
  AneManifest m;
  if (!read_string(j, "framework", m.framework) || !read_uint(j, "weight_bits", m.weight_bits) ||
      !read_uint(j, "tokens", m.tokens) || !read_uint(j, "hidden", m.hidden) || m.tokens < 2 ||
      m.tokens > (1U << 20) || m.hidden == 0 || m.hidden > (1U << 20)) {
    return bad(path, "missing or invalid field");
  }
  const auto shares = j.find("shares");
  if (shares == j.end() || !shares->is_object()) {
    return bad(path, "no shares");
  }
  uint32_t least = 0;
  for (const AnePart part : kParts) {
    if (const auto it = shares->find(ane_part_name(part)); it != shares->end()) {
      if (!read_share(*it, part, m, m.shares.emplace_back())) {
        return bad(path, "invalid share \"" + it.key() + "\"");
      }
      const uint32_t min_tokens = m.shares.back().min_tokens;
      least = m.shares.size() == 1 ? min_tokens : std::min(least, min_tokens);
    }
  }
  if (m.shares.empty() || m.shares.size() != shares->size()) {
    return bad(path, "unknown share");
  }
  m.min_tokens_asleep = std::max(2 * m.tokens, least);
  if (j.contains("min_tokens_asleep") &&
      (!read_uint(j, "min_tokens_asleep", m.min_tokens_asleep) || m.min_tokens_asleep < least)) {
    return bad(path, "invalid min_tokens_asleep");
  }
  if (j.contains("fixed_bytes") && !read_uint(j, "fixed_bytes", m.fixed_bytes)) {
    return bad(path, "invalid fixed_bytes");
  }
  const auto graphs = j.find("graphs");
  if (graphs == j.end() || !graphs->is_array() || graphs->empty()) {
    return bad(path, "no graphs");
  }
  for (const auto& entry : *graphs) {
    AneGraph graph;
    if (!read_graph(entry, m, graph)) {
      return bad(path, "invalid graph entry");
    }
    m.graphs.push_back(std::move(graph));
  }
  return m;
}

Status check_ane_sources(const AneManifest& manifest, const SdxHeader& header) {
  std::unordered_map<std::string, const SdxTensor*> by_name;
  for (const auto& t : header.tensors) {
    by_name.emplace(t.name, &t);
  }
  for (const auto& graph : manifest.graphs) {
    const std::string prefix = "layers." + std::to_string(graph.layer) + ".";
    for (const auto& t : header.tensors) {
      if (is_source(manifest.shares[graph.share].part, prefix, t.name) &&
          graph.sources.count(t.name) == 0) {
        return {Code::kFormat, "tensor \"" + t.name + "\" is not among its sources"};
      }
    }
    for (const auto& [name, hash] : graph.sources) {
      const auto it = by_name.find(name);
      if (it == by_name.end() || it->second->xxh64 != hash) {
        return {Code::kFormat, "built from other weights (tensor \"" + name + "\")"};
      }
    }
  }
  return Status::ok();
}

}  // namespace sydrix::format
