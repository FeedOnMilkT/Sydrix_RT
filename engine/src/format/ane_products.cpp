#include "format/ane_products.hpp"

#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>

namespace sydrix::format {

namespace {

using nlohmann::json;

// Positive and small enough that no product of two of them overflows 64 bits.
bool read_size(const json& j, const char* key, uint32_t& out) {
  const auto it = j.find(key);
  if (it == j.end() || !it->is_number_unsigned() || it->get<uint64_t>() == 0 ||
      it->get<uint64_t>() > (1U << 20)) {
    return false;
  }
  out = it->get<uint32_t>();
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

bool read_graph(const json& j, AneProduct& g) {
  std::string kind;
  if (!j.is_object() || !read_string(j, "kind", kind) || !read_size(j, "tokens", g.tokens) ||
      !read_string(j, "file", g.file) || g.file.find('/') != std::string::npos || g.file == "..") {
    return false;
  }
  if (const auto it = j.find("bytes"); it != j.end()) {
    if (!it->is_number_unsigned()) {
      return false;
    }
    g.bytes = it->get<uint64_t>();
  }
  if (kind == "product") {
    g.kind = AneProduct::Kind::kProduct;
    if (!read_size(j, "rows", g.rows) || !read_size(j, "cols", g.cols)) {
      return false;
    }
    g.of = g.rows;
    if (j.contains("of") && (!read_size(j, "of", g.of) || g.of < g.rows)) {
      return false;
    }
    // Every block needs a row at least.
    return !j.contains("groups") || (read_size(j, "groups", g.groups) && g.groups <= g.rows);
  }
  g.kind = AneProduct::Kind::kExperts;
  return kind == "experts" && read_size(j, "experts", g.experts) &&
         read_size(j, "hidden", g.hidden) && read_size(j, "inter", g.inter) &&
         read_size(j, "calls", g.calls) && read_size(j, "shrink", g.shrink);
}

bool read_time(const json& j, double& out) {
  if (!j.is_number() || !(j.get<double>() >= 0.0) || j.get<double>() > 1e6) {
    return false;
  }
  out = j.get<double>();
  return true;
}

// [[tokens, ms], ...]
bool read_times(const json& j, const char* key, std::vector<PassTime>& out) {
  const auto it = j.find(key);
  if (it == j.end() || !it->is_array() || it->empty()) {
    return false;
  }
  for (const auto& entry : *it) {
    const uint32_t smaller = out.empty() ? 0 : out.back().tokens;
    PassTime& t = out.emplace_back();
    if (!entry.is_array() || entry.size() != 2 || !entry[0].is_number_unsigned() ||
        entry[0].get<uint64_t>() > (1U << 20) || !read_time(entry[1], t.ms)) {
      return false;
    }
    t.tokens = entry[0].get<uint32_t>();
    if (t.tokens <= smaller) {
      return false;
    }
  }
  return true;
}

bool read_set(const json& j, AneProductSet& s) {
  if (!j.is_object() || !read_size(j, "tokens", s.tokens) || !read_times(j, "pass_ms", s.times) ||
      s.times.back().tokens > 2 * s.tokens) {
    return false;
  }
  const auto context = j.find("context_ms");
  if (context == j.end() || !read_time(*context, s.context_ms)) {
    return false;
  }
  const auto head = j.find("experts_head");
  if (head == j.end() || !head->is_number_unsigned() || head->get<uint64_t>() > 8) {
    return false;
  }
  s.experts_head = head->get<uint32_t>();
  const auto graphs = j.find("graphs");
  if (graphs == j.end() || !graphs->is_array() || graphs->empty()) {
    return false;
  }
  for (const auto& entry : *graphs) {
    if (!read_graph(entry, s.graphs.emplace_back()) ||
        (s.graphs.back().kind == AneProduct::Kind::kProduct && s.graphs.back().tokens < s.tokens)) {
      return false;
    }
  }
  return true;
}

}  // namespace

Result<AneProducts> read_ane_products(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return Status(Code::kIo, "cannot open " + path.string());
  }
  const json j = json::parse(in, nullptr, /*allow_exceptions=*/false);
  std::string format;
  uint32_t version = 0;
  if (!j.is_object() || !read_string(j, "format", format) || format != "sydrix-ane-products" ||
      !read_size(j, "version", version) || version < kOldestAneProductsVersion ||
      version > kAneProductsVersion) {
    return Status(Code::kFormat, path.string() +
                                     ": not a manifest of Neural Engine products, version " +
                                     std::to_string(kAneProductsVersion) +
                                     " (scripts/dev ane-calibrate makes one)");
  }
  AneProducts m;
  const auto sets = j.find("sets");
  const auto wake = j.find("wake_ms");
  const auto context = j.find("context_ms");
  const auto first = j.find("exact_first_tokens");
  if (!read_string(j, "framework", m.framework) || !read_times(j, "alone_ms", m.alone) ||
      wake == j.end() || !read_time(*wake, m.wake_ms) || context == j.end() ||
      !read_time(*context, m.context_ms) || first == j.end() || !first->is_number_unsigned() ||
      first->get<uint64_t>() > (1U << 20) || sets == j.end() || !sets->is_array() ||
      sets->empty()) {
    return Status(Code::kFormat, path.string() + ": missing or invalid field");
  }
  m.exact_first_tokens = first->get<uint32_t>();
  for (const auto& entry : *sets) {
    const uint32_t smaller = m.sets.empty() ? 0 : m.sets.back().tokens;
    if (!read_set(entry, m.sets.emplace_back()) || m.sets.back().tokens < smaller) {
      return Status(Code::kFormat, path.string() + ": invalid set of graphs");
    }
  }
  return m;
}

}  // namespace sydrix::format
