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

 private:
  Runtime() = default;

  RuntimeConfig config_;
  DeviceInfo info_;
  std::unique_ptr<backends::metal::MetalDevice> gpu_;
};

}  // namespace sydrix::runtime
