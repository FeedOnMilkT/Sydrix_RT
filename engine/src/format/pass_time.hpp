#pragma once

#include <cstdint>
#include <nlohmann/json.hpp>
#include <vector>

namespace sydrix::format {

// How long a pass over so many tokens takes at the start of a context, as calibration measured it.
struct PassTime {
  uint32_t tokens = 0;
  double ms = 0.0;
};

// [[tokens, ms], ...] by increasing tokens, at least one. False if it is anything else.
bool read_pass_times(const nlohmann::json& j, std::vector<PassTime>& out);
nlohmann::json to_json(const std::vector<PassTime>& times);
// Milliseconds: a number from 0 to 1e6.
bool read_milliseconds(const nlohmann::json& j, double& out);

}  // namespace sydrix::format
