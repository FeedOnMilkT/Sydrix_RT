#include "backends/metal/command_log.hpp"

#include <utility>

namespace sydrix::backends::metal {

namespace {

std::string text(MTL::Size s) {
  return std::to_string(s.width) + "x" + std::to_string(s.height) + "x" + std::to_string(s.depth);
}

std::string prefix(uint32_t stream) { return std::to_string(stream) + " "; }

}  // namespace

void CommandLog::encoder(uint32_t /*stream*/, MTL::DispatchType type, bool timed) {
  encoder_ = type == MTL::DispatchTypeSerial ? "serial" : "concurrent";
  encoder_ += timed ? " timed encoder: " : " encoder: ";
}

void CommandLog::op(uint32_t stream, const char* name, bool beside) {
  std::string how = std::exchange(encoder_, {});
  if (how.empty()) {
    how = beside ? "beside: " : "then: ";
  }
  lines_.push_back({prefix(stream) + how + name, {}});
}

void CommandLog::event(uint32_t stream, const char* what) {
  lines_.push_back({prefix(stream) + "-- " + what, {}});
}

void CommandLog::dispatch(const MTL::ComputePipelineState* pso, const char* unit, MTL::Size grid,
                          MTL::Size threads) {
  add(gpu_.pipeline_name(pso) + " " + text(grid) + " " + unit + " by " + text(threads));
}

void CommandLog::dispatch_indirect(const MTL::ComputePipelineState* pso, MTL::Size threads) {
  add(gpu_.pipeline_name(pso) + " indirect by " + text(threads));
}

void CommandLog::add(std::string dispatch) {
  if (lines_.empty()) {
    return;
  }
  auto& of = lines_.back().dispatches;
  if (!of.empty() && of.back().first == dispatch) {
    ++of.back().second;
    return;
  }
  of.emplace_back(std::move(dispatch), 1);
}

std::string CommandLog::take() {
  std::string out;
  for (const auto& line : std::exchange(lines_, {})) {
    out += line.text + "\n";
    for (const auto& [dispatch, times] : line.dispatches) {
      out += "    " + dispatch + (times == 1 ? "" : ", " + std::to_string(times) + " times") + "\n";
    }
  }
  return out;
}

}  // namespace sydrix::backends::metal
