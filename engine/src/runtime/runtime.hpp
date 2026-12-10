#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "backends/ane/ane_probe.hpp"
#include "backends/cpu/cpu_info.hpp"
#include "backends/metal/metal_device.hpp"
#include "core/status.hpp"

namespace sydrix::runtime {

enum class Profile : uint8_t { kDedicated = 0, kCompanion = 1 };

// Compute-unit bit flags; identical values to SDX_UNIT_* in the C ABI.
enum UnitMask : uint32_t { kUnitCpu = 1U << 0, kUnitGpu = 1U << 1, kUnitAne = 1U << 2 };

struct RuntimeConfig {
  Profile profile = Profile::kDedicated;
  uint32_t allowed_units = kUnitCpu | kUnitGpu | kUnitAne;
  std::string metallib_path;
};

// Runtime-wide counters behind sdx_runtime_stats (c-abi.md §4.5).
struct Stats {
  uint64_t prefill_tokens = 0;
  uint64_t decode_tokens = 0;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
  double gpu_seconds = 0.0;  // GPU time of finished command buffers
  double since = 0.0;        // monotonic seconds at the last reset
};

// Fine-grained resource controls (c-abi.md §4.5). Stored now; enforced from P4.
struct Pacing {
  uint32_t max_command_buffer_us = 0;
  uint32_t gpu_duty_cycle_pct = 100;
  uint64_t memory_budget_bytes = 0;
};

double monotonic_seconds();

struct DeviceInfo {
  std::string gpu_name;
  uint64_t unified_memory_bytes = 0;
  uint64_t gpu_recommended_working_set_bytes = 0;
  uint32_t cpu_performance_cores = 0;
  uint32_t cpu_efficiency_cores = 0;
  uint32_t ane_cores = 0;
  uint32_t available_units = 0;
};

// Top-level engine object. P0: owns the device probes; later also the StatePool, Planner and
// ResourceGovernor (development-plan.md §3, §5, §6).
class Runtime {
 public:
  static Result<std::unique_ptr<Runtime>> create(const RuntimeConfig& config);

  [[nodiscard]] const DeviceInfo& device_info() const { return info_; }
  [[nodiscard]] Profile profile() const { return config_.profile; }
  Status selftest();

  // nullptr when the GPU unit is disabled for this runtime.
  [[nodiscard]] backends::metal::MetalDevice* gpu() const { return gpu_.get(); }

  // Memory budget of the profile (development-plan.md §6.2): dedicated ~90% of the GPU
  // recommended working set, companion 7 GiB; Pacing::memory_budget_bytes overrides.
  [[nodiscard]] uint64_t memory_budget_bytes() const;

  // Bytes currently held by models and sessions of this runtime (weights + state).
  [[nodiscard]] uint64_t resident_bytes() const { return resident_bytes_; }
  void add_resident(uint64_t bytes) { resident_bytes_ += bytes; }
  void sub_resident(uint64_t bytes) { resident_bytes_ -= bytes; }

  [[nodiscard]] Stats& stats() { return stats_; }
  void reset_stats();

  void set_pacing(const Pacing& pacing) { pacing_ = pacing; }
  [[nodiscard]] const Pacing& pacing() const { return pacing_; }

 private:
  Runtime() = default;

  RuntimeConfig config_;
  DeviceInfo info_;
  std::unique_ptr<backends::metal::MetalDevice> gpu_;
  uint64_t resident_bytes_ = 0;
  Stats stats_;
  Pacing pacing_;
};

}  // namespace sydrix::runtime
