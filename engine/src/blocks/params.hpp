#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "core/status.hpp"

// Reading the parameters of a kind (arch-descriptor.md §4) from its JSON object.
namespace sydrix::blocks {

// Refuses a key of `obj` that is not in `known`: a misspelt optional key would silently take its
// default. kUnsupported, because a parameter this engine does not know is one it cannot honour.
inline Status check_keys(const nlohmann::json& obj, const std::vector<std::string_view>& known,
                         const std::string& where) {
  for (const auto& [key, value] : obj.items()) {
    if (std::find(known.begin(), known.end(), key) == known.end()) {
      std::string all;
      for (const auto name : known) {
        all += (all.empty() ? "" : ", ") + std::string(name);
      }
      return {Code::kUnsupported,
              where + ": unknown parameter \"" + key + "\" (it has " + all + ")"};
    }
  }
  return Status::ok();
}

// False unless `key` is there and a positive integer.
inline bool read_u32(const nlohmann::json& obj, const char* key, uint32_t& out) {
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

// `fallback` without `key`; false if it is there but no bool.
inline bool read_bool(const nlohmann::json& obj, const char* key, bool fallback, bool& out) {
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

// `fallback` without `key`; false if it is there but no finite number.
inline bool read_float(const nlohmann::json& obj, const char* key, float fallback, float& out) {
  const auto it = obj.find(key);
  if (it == obj.end()) {
    out = fallback;
    return true;
  }
  if (!it->is_number()) {
    return false;
  }
  out = it->get<float>();
  return std::isfinite(out);
}

}  // namespace sydrix::blocks
