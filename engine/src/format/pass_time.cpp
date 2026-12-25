#include "format/pass_time.hpp"

namespace sydrix::format {

using nlohmann::json;

bool read_milliseconds(const json& j, double& out) {
  if (!j.is_number() || !(j.get<double>() >= 0.0) || j.get<double>() > 1e6) {
    return false;
  }
  out = j.get<double>();
  return true;
}

bool read_pass_times(const json& j, std::vector<PassTime>& out) {
  out.clear();
  if (!j.is_array() || j.empty()) {
    return false;
  }
  for (const auto& entry : j) {
    const uint32_t smaller = out.empty() ? 0 : out.back().tokens;
    PassTime& t = out.emplace_back();
    if (!entry.is_array() || entry.size() != 2 || !entry[0].is_number_unsigned() ||
        entry[0].get<uint64_t>() > (1U << 20) || !read_milliseconds(entry[1], t.ms)) {
      return false;
    }
    t.tokens = entry[0].get<uint32_t>();
    if (t.tokens <= smaller) {
      return false;
    }
  }
  return true;
}

json to_json(const std::vector<PassTime>& times) {
  json out = json::array();
  for (const PassTime& t : times) {
    out.push_back({t.tokens, t.ms});
  }
  return out;
}

}  // namespace sydrix::format
