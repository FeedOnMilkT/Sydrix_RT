#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

#include "backends/ane/ane_probe.hpp"
#include "backends/cpu/cpu_info.hpp"
#include "backends/metal/chip_profile.hpp"
#include "backends/metal/metal_device.hpp"
#include "core/status.hpp"
#include "runtime/coordinator.hpp"
#include "runtime/memory.hpp"
#include "runtime/resource_policy.hpp"
#include "runtime/watchdog.hpp"

namespace sydrix::runtime {

// Compute-unit bit flags; identical values to SDX_UNIT_* in the C ABI.
enum UnitMask : uint32_t { kUnitCpu = 1U << 0, kUnitGpu = 1U << 1, kUnitAne = 1U << 2 };

struct RuntimeConfig {
  Profile profile = Profile::kDedicated;
  uint32_t allowed_units = kUnitCpu | kUnitGpu | kUnitAne;
  std::string metallib_path;
  // Seconds to wait for the machine-wide GPU heavy-task slot (0 = use $SYDRIX_MEMORY_WAIT or 0).
  uint32_t memory_wait_seconds = 0;
  // Kernel launch parameters; unset = the tuned values for this chip (find_chip_profile). Set by
  // the kernel benchmark and by tests.
  std::optional<backends::metal::ChipProfile> chip;
};

// Runtime-wide counters behind sdx_runtime_stats (c-abi.md §4.5).
struct Stats {
  uint64_t prefill_tokens = 0;
  uint64_t decode_tokens = 0;
  double prefill_seconds = 0.0;
  double decode_seconds = 0.0;
  double gpu_seconds = 0.0;         // GPU time of finished command buffers
  double max_cb_gpu_seconds = 0.0;  // peak single command buffer GPU time since last reset
  double cb_gap_seconds = 0.0;      // sum of inter-CB gaps when split
  uint64_t command_buffer_count = 0;
  double since = 0.0;  // monotonic seconds at the last reset
};

// Fine-grained resource controls (c-abi.md §4.5).
struct Pacing {
  uint32_t max_command_buffer_us = 0;  // 0 = the profile's default
  uint32_t gpu_duty_cycle_pct = 100;   // stored; enforced from P4
  uint64_t memory_budget_bytes = 0;    // 0 = the profile's default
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

// Pre-load memory estimate computed from only the .sdx header (ADR-007 ③).
struct MemoryEstimate {
  uint32_t max_context = 0;
  uint32_t fit_context = 0;
  uint32_t model_context_length = 0;
  uint64_t weight_bytes = 0;
  uint64_t state_bytes = 0;
  uint64_t state_bytes_per_token = 0;
  uint64_t activations_bytes = 0;
  uint64_t total_bytes = 0;
  AdmissionView admission;
  bool fits = false;
};

// Top-level engine object. P0: owns the device probes; later also the StatePool, Planner and
// ResourceGovernor (development-plan.md §3, §5, §6).
class Runtime {
 public:
  static Result<std::unique_ptr<Runtime>> create(const RuntimeConfig& config);

  [[nodiscard]] const DeviceInfo& device_info() const { return info_; }
  [[nodiscard]] Profile profile() const { return config_.profile; }
  [[nodiscard]] const backends::metal::ChipProfile& chip_profile() const { return chip_; }
  // What the resource profile allows on this machine.
  [[nodiscard]] const ResourcePolicy& policy() const { return policy_; }
  Status selftest();

  // nullptr when the GPU unit is disabled for this runtime.
  [[nodiscard]] backends::metal::MetalDevice* gpu() const { return gpu_.get(); }

  // The policy's memory budget unless Pacing overrides it.
  [[nodiscard]] uint64_t memory_budget_bytes() const {
    return pacing_.memory_budget_bytes != 0 ? pacing_.memory_budget_bytes
                                            : policy_.memory_budget_bytes;
  }

  // Machine-wide registry & GPU heavy-task slot coordinator (ADR-007 ⑥).
  [[nodiscard]] MachineCoordinator& coordinator() { return *coordinator_; }
  [[nodiscard]] const MachineCoordinator& coordinator() const { return *coordinator_; }
  [[nodiscard]] uint32_t memory_wait_seconds() const { return memory_wait_seconds_; }

  // Every byte held by models and sessions of this runtime is reserved here (ADR-007).
  [[nodiscard]] MemoryLedger& memory() { return ledger_; }
  [[nodiscard]] const MemoryLedger& memory() const { return ledger_; }

  // Memory pressure watchdog (ADR-007 ④). Lock-free level read for hot paths.
  [[nodiscard]] MemoryWatchdog& watchdog() { return *watchdog_; }
  [[nodiscard]] const MemoryWatchdog& watchdog() const { return *watchdog_; }
  [[nodiscard]] WatchdogLevel watchdog_level() const {
    return watchdog_ ? watchdog_->level() : WatchdogLevel::kL0Normal;
  }

  // Header-only memory estimate against the current profile budget and live system memory
  // (ADR-007 ③). Does not mmap weights or allocate GPU buffers.
  [[nodiscard]] Result<MemoryEstimate> estimate_memory(const std::filesystem::path& sdx_path,
                                                       uint32_t requested_max_context,
                                                       bool allow_clamp_context = false) const;

  [[nodiscard]] Stats& stats() { return stats_; }
  void reset_stats();

  void set_pacing(const Pacing& pacing) {
    pacing_ = pacing;
    ledger_.set_budget(memory_budget_bytes());
  }
  // The policy's command buffer duration limit unless Pacing overrides it (ADR-007 ⑤).
  [[nodiscard]] uint32_t max_command_buffer_us() const {
    return pacing_.max_command_buffer_us != 0 ? pacing_.max_command_buffer_us
                                              : policy_.max_command_buffer_us;
  }

 private:
  Runtime() = default;

  RuntimeConfig config_;
  ResourcePolicy policy_;
  backends::metal::ChipProfile chip_;
  uint32_t memory_wait_seconds_ = 0;
  DeviceInfo info_;
  std::unique_ptr<backends::metal::MetalDevice> gpu_;
  std::unique_ptr<MachineCoordinator> coordinator_;
  MemoryLedger ledger_{0};
  std::unique_ptr<MemoryWatchdog> watchdog_;  // destroyed before ledger_
  Stats stats_;
  Pacing pacing_;
};

}  // namespace sydrix::runtime
