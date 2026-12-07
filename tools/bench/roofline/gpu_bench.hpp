// GPU side of the roofline microbenchmark (Metal via metal-cpp).
#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <string>

#include "bench_common.hpp"

namespace roofline {

class GpuBench {
 public:
  static std::unique_ptr<GpuBench> create(const std::string& metallib_path, std::string* error);
  ~GpuBench();
  GpuBench(const GpuBench&) = delete;
  GpuBench& operator=(const GpuBench&) = delete;

  std::string device_name() const;

  // Read / write / copy bandwidth over a `bytes`-sized shared buffer (bytes/s).
  void bandwidth(JsonWriter& out, size_t bytes);
  // FP32/FP16 FMA and simdgroup_matrix peaks (FLOP/s).
  void compute(JsonWriter& out);
  // Command-buffer round trips and MTLSharedEvent CPU<->GPU ping-pong latency (seconds).
  void sync(JsonWriter& out);

  // Contention mode: repeatedly streams `bytes` until `stop`; returns achieved bytes/s.
  void prepare_sustained_read(size_t bytes);
  double sustained_read(const std::atomic<bool>& stop);

 private:
  GpuBench();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace roofline
