#pragma once

#include <Metal/Metal.hpp>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "backends/metal/metal_device.hpp"

namespace sydrix::backends::metal {

// What command streams encode, as text: which ops, what may overlap, and the kernels with their
// grids. Results do not depend on most of it, speed does, so tests compare it with stored copies:
// a change to what all models share shows what it does to each of them (test_command_log.cpp).
class CommandLog {
 public:
  explicit CommandLog(const MetalDevice& gpu) : gpu_(gpu) {}

  // Of the stream with this index, in the order in which they are encoded.
  void encoder(uint32_t stream, MTL::DispatchType type, bool timed);
  void op(uint32_t stream, const char* name, bool beside);
  void event(uint32_t stream, const char* what);
  // Of the op that began last. `unit`: what `grid` counts.
  void dispatch(const MTL::ComputePipelineState* pso, const char* unit, MTL::Size grid,
                MTL::Size threads);
  void dispatch_indirect(const MTL::ComputePipelineState* pso, MTL::Size threads);

  // A line per op or event since the last call.
  std::string take();

 private:
  void add(std::string dispatch);

  const MetalDevice& gpu_;
  struct Line {
    std::string text;
    std::vector<std::pair<std::string, uint32_t>> dispatches;  // and how often in a row
  };
  std::vector<Line> lines_;
  std::string encoder_;  // that began since the last op
};

}  // namespace sydrix::backends::metal
