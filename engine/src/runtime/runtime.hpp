#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

#include "backends/ane/ane_probe.hpp"
#include "backends/cpu/cpu_info.hpp"
#include "backends/metal/chip_profile.hpp"
#include "backends/metal/metal_device.hpp"
#include "core/status.hpp"
#include "resource/coordinator.hpp"
#include "resource/memory.hpp"
#include "resource/resource_policy.hpp"
#include "resource/watchdog.hpp"

namespace sydrix::runtime {

// Compute-unit bit flags; identical values to SDX_UNIT_* in the C ABI.
enum UnitMask : uint32_t { kUnitCpu = 1U << 0, kUnitGpu = 1U << 1, kUnitAne = 1U << 2 };

struct RuntimeConfig {
  resource::Profile profile = resource::Profile::kDedicated;
  uint32_t allowed_units = kUnitCpu | kUnitGpu | kUnitAne;
  std::string metallib_path;
  // Seconds to wait for the machine-wide GPU heavy-task slot (0 = use $SYDRIX_MEMORY_WAIT or 0).
  uint32_t memory_wait_seconds = 0;
  // Lowers the profile's ResourcePolicy::min_headroom_bytes for a model that needs nearly the whole
  // machine (0 = the profile's).
  uint32_t min_headroom_mib = 0;
  // The most that loading a model may squeeze out of idle programs when the system has too little
  // left (resource/squeeze.hpp); 0 = nothing.
  uint32_t squeeze_mib = 0;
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
  double gpu_seconds = 0.0;            // GPU time of finished command buffers, without the waits
  double gpu_wait_seconds = 0.0;       // GPU time spent waiting for the Neural Engine
  double ane_seconds = 0.0;            // time in Neural Engine graphs
  double pressure_wait_seconds = 0.0;  // prefill paused under memory pressure
  double max_cb_gpu_seconds = 0.0;     // peak single command buffer GPU time since last reset
  double cb_gap_seconds = 0.0;         // sum of inter-CB gaps when split
  uint64_t command_buffer_count = 0;
  double since = 0.0;  // monotonic seconds at the last reset
};

// Fine-grained resource controls (c-abi.md §4.5).
struct Pacing {
  uint32_t max_command_buffer_us = 0;  // 0 = the profile's default
  uint32_t gpu_duty_cycle_pct = 0;     // 0 = the profile's default, 100 = no limit
  uint64_t memory_budget_bytes = 0;    // 0 = the profile's default
};

// Id of this machine's chip ("apple-m2-pro-16gc"); names calibration directories and baselines.
std::string chip_id();

struct DeviceInfo {
  std::string gpu_name;
  uint64_t unified_memory_bytes = 0;
  uint64_t gpu_recommended_working_set_bytes = 0;
  uint32_t cpu_performance_cores = 0;
  uint32_t cpu_efficiency_cores = 0;
  uint32_t ane_cores = 0;
  uint32_t available_units = 0;
};

// Top-level engine object: owns the device probes, the machine coordinator, the memory ledger and
// the watchdog that guards it. The ledger tells the runtime when what it holds changes, and the
// runtime alone keeps the coordinator and the watchdog informed.
class Runtime {
 public:
  static Result<std::unique_ptr<Runtime>> create(const RuntimeConfig& config);

  [[nodiscard]] const DeviceInfo& device_info() const { return info_; }
  [[nodiscard]] resource::Profile profile() const { return config_.profile; }
  [[nodiscard]] const backends::metal::ChipProfile& chip_profile() const { return chip_; }
  // What the resource profile allows on this machine.
  [[nodiscard]] const resource::ResourcePolicy& policy() const { return policy_; }
  Status selftest();

  // nullptr when the GPU unit is disabled for this runtime.
  [[nodiscard]] backends::metal::MetalDevice* gpu() const { return gpu_.get(); }

  // The policy's memory budget unless Pacing overrides it.
  [[nodiscard]] uint64_t memory_budget_bytes() const {
    return pacing_.memory_budget_bytes != 0 ? pacing_.memory_budget_bytes
                                            : policy_.memory_budget_bytes;
  }

  // Machine-wide registry & GPU heavy-task slot coordinator (ADR-007 ⑥).
  [[nodiscard]] resource::MachineCoordinator& coordinator() { return *coordinator_; }
  [[nodiscard]] const resource::MachineCoordinator& coordinator() const { return *coordinator_; }
  [[nodiscard]] uint32_t memory_wait_seconds() const { return memory_wait_seconds_; }

  // Every byte held by models and sessions of this runtime is reserved here (ADR-007). Whoever
  // reserves does not tell the coordinator or the watchdog: the runtime does, on the ledger's
  // notice.
  [[nodiscard]] resource::MemoryLedger& memory() { return ledger_; }
  [[nodiscard]] const resource::MemoryLedger& memory() const { return ledger_; }

  // Memory pressure watchdog (ADR-007 ④). Lock-free level read for hot paths.
  [[nodiscard]] resource::MemoryWatchdog& watchdog() { return *watchdog_; }
  [[nodiscard]] const resource::MemoryWatchdog& watchdog() const { return *watchdog_; }
  [[nodiscard]] resource::WatchdogLevel watchdog_level() const {
    return watchdog_ ? watchdog_->level() : resource::WatchdogLevel::kL0Normal;
  }

  [[nodiscard]] Stats& stats() { return stats_; }
  void reset_stats();

  // Before loading a model that cannot run without `essential_bytes` and can use `more_bytes`: if
  // the system cannot give both and keep the profile's least headroom, has it compress what idle
  // programs hold, up to RuntimeConfig::squeeze_mib. Leaves them alone if the model would not fit
  // even so. Takes seconds. Returns whether it did anything.
  bool squeeze_for(uint64_t essential_bytes, uint64_t more_bytes);

  void set_pacing(const Pacing& pacing) {
    pacing_ = pacing;
    ledger_.set_budget(memory_budget_bytes());
  }
  // The policy's command buffer duration limit unless Pacing overrides it (ADR-007 ⑤).
  [[nodiscard]] uint32_t max_command_buffer_us() const {
    return pacing_.max_command_buffer_us != 0 ? pacing_.max_command_buffer_us
                                              : policy_.max_command_buffer_us;
  }
  // The largest share of the time that the GPU may work for this runtime.
  [[nodiscard]] uint32_t gpu_duty_cycle_pct() const {
    return pacing_.gpu_duty_cycle_pct != 0 ? pacing_.gpu_duty_cycle_pct
                                           : policy_.gpu_duty_cycle_pct;
  }

 private:
  Runtime() = default;

  // The ledger's listener: reports what it holds to the coordinator, moves the watchdog's line
  // when the headroom has changed, and has the watchdog start over when the ledger goes from
  // holding nothing to holding something.
  void report_memory();

  RuntimeConfig config_;
  resource::ResourcePolicy policy_;
  uint64_t usual_min_headroom_ = 0;  // the profile's, before a model lowers it
  backends::metal::ChipProfile chip_;
  uint32_t memory_wait_seconds_ = 0;
  DeviceInfo info_;
  std::unique_ptr<backends::metal::MetalDevice> gpu_;
  std::unique_ptr<resource::MachineCoordinator> coordinator_;
  // Serializes report_memory(); the ledger calls it from any thread that changes it, and the
  // last call has to leave the latest state. Never held by the ledger's callers, and the ledger
  // is never called with it held except to read.
  std::mutex report_mu_;
  uint64_t reported_headroom_ = 0;  // the headroom that the watchdog's line follows
  bool holding_ = false;            // the ledger held something at the last report
  resource::MemoryLedger ledger_{0};
  std::unique_ptr<resource::MemoryWatchdog> watchdog_;  // destroyed before ledger_
  Stats stats_;
  Pacing pacing_;
};

}  // namespace sydrix::runtime
