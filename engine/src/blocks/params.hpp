#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>

// Reading the parameters of a kind (arch-descriptor.md §4) from its JSON object.
namespace sydrix::blocks {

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
