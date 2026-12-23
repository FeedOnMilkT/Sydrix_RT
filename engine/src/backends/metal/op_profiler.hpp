#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "backends/metal/metal_device.hpp"
#include "core/status.hpp"
#include "core/trace.hpp"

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
    uint64_t flops = 0;  // of matrix products, 0 for other ops
    uint64_t count = 0;
  };

  // kUnsupported when the device cannot sample timestamps at encoder boundaries.
  static Result<std::unique_ptr<OpProfiler>> create(MetalDevice& gpu);

  // Pass descriptor of the encoder for the next op; null once there is no room for more samples
  // (the op then runs untimed and dropped() counts it). Streams that run at the same time can share
  // a profiler if one thread encodes them: their ops overlap, so the sum of the times is no
  // duration.
  MTL::ComputePassDescriptor* begin(const std::string& op, uint64_t bytes, uint64_t flops);
  // Also records every op, with its place in time; null to stop.
  void set_trace(core::Trace* trace) { trace_ = trace; }
  [[nodiscard]] core::Trace* trace() const { return trace_; }
  // Adds every op begun since the last call to the totals. The GPU must have finished them.
  void resolve();

  [[nodiscard]] const std::vector<Total>& totals() const { return totals_; }
  [[nodiscard]] uint64_t dropped() const { return dropped_; }
  void reset();

 private:
  struct Pending {
    std::string op;
    uint64_t bytes = 0;
    uint64_t flops = 0;
  };

  OpProfiler() = default;
  // An op that ran between these timestamps; `offset`: from the GPU's clock to the trace's.
  void add(const Pending& p, uint64_t start, uint64_t end, double offset);

  MetalDevice* gpu_ = nullptr;
  core::Trace* trace_ = nullptr;
  std::vector<NS::SharedPtr<MTL::CounterSampleBuffer>> samples_;  // one after another
  std::vector<Pending> pending_;
  std::vector<Total> totals_;
  uint64_t dropped_ = 0;
};

}  // namespace sydrix::backends::metal
