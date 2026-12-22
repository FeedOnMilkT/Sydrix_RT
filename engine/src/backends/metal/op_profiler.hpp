#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "backends/metal/metal_device.hpp"
#include "core/status.hpp"

namespace sydrix::backends::metal {

// GPU time and bytes read per kernel (ADR-008 ①), for tools/bench/kernels only. While a profiler
// is attached every op gets its own compute encoder, because Apple GPUs up to M2 sample counters
// at encoder boundaries, not per dispatch. That adds a few microseconds per op, so absolute
// throughput always comes from an unprofiled run; the profile only splits it.
class OpProfiler {
 public:
  struct Total {
    std::string op;
    double seconds = 0.0;
    uint64_t bytes = 0;  // weights / KV the op has to read, 0 when not tracked
    uint64_t count = 0;
  };

  // kUnsupported when the device cannot sample timestamps at encoder boundaries.
  static Result<std::unique_ptr<OpProfiler>> create(MetalDevice& gpu);

  // Pass descriptor of the encoder for the next op; null once the sample buffer is full (the op
  // then runs untimed and dropped() counts it).
  MTL::ComputePassDescriptor* begin(const std::string& op, uint64_t bytes);
  // Adds every op begun since the last call to the totals. The GPU must have finished them.
  void resolve();

  [[nodiscard]] const std::vector<Total>& totals() const { return totals_; }
  [[nodiscard]] uint64_t dropped() const { return dropped_; }
  void reset();

 private:
  struct Pending {
    std::string op;
    uint64_t bytes = 0;
  };

  OpProfiler() = default;

  NS::SharedPtr<MTL::CounterSampleBuffer> samples_;
  std::vector<Pending> pending_;
  std::vector<Total> totals_;
  uint64_t dropped_ = 0;
};

}  // namespace sydrix::backends::metal
