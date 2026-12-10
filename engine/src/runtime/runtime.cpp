#include "runtime/runtime.hpp"

#include <chrono>

namespace sydrix::runtime {

double monotonic_seconds() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

Result<std::unique_ptr<Runtime>> Runtime::create(const RuntimeConfig& config) {
  std::unique_ptr<Runtime> rt(new Runtime());
  rt->config_ = config;

  const auto cpu = backends::cpu::query_cpu_info();
  rt->info_.unified_memory_bytes = cpu.physical_memory_bytes;
  rt->info_.cpu_performance_cores = cpu.performance_cores;
  rt->info_.cpu_efficiency_cores = cpu.efficiency_cores;
  uint32_t present = kUnitCpu;

  if ((config.allowed_units & kUnitGpu) != 0U) {
    auto gpu = backends::metal::MetalDevice::create(config.metallib_path);
    if (!gpu.is_ok()) {
      return gpu.status();
    }
    rt->gpu_.reset(gpu.value());
    rt->info_.gpu_name = rt->gpu_->name();
    rt->info_.gpu_recommended_working_set_bytes = rt->gpu_->recommended_working_set_bytes();
    present |= kUnitGpu;
  }

  if ((config.allowed_units & kUnitAne) != 0U) {
    const auto ane = backends::ane::probe_neural_engine();
    if (ane.available) {
      rt->info_.ane_cores = ane.cores;
      present |= kUnitAne;
    }
  }

  rt->info_.available_units = present & config.allowed_units;
  rt->reset_stats();
  if (config.profile == Profile::kCompanion) {
    rt->pacing_.max_command_buffer_us = 4000;
  }
  return rt;
}

Status Runtime::selftest() {
  if (!gpu_) {
    return Status(Code::kUnsupported, "GPU unit disabled for this runtime");
  }
  return gpu_->selftest();
}

}  // namespace sydrix::runtime

namespace sydrix::runtime {

uint64_t Runtime::memory_budget_bytes() const {
  if (pacing_.memory_budget_bytes != 0) {
    return pacing_.memory_budget_bytes;
  }
  constexpr uint64_t kGiB = 1ULL << 30;
  if (config_.profile == Profile::kCompanion) {
    return 7 * kGiB;
  }
  const uint64_t base = info_.gpu_recommended_working_set_bytes != 0
                            ? info_.gpu_recommended_working_set_bytes
                            : info_.unified_memory_bytes / 4 * 3;
  return base / 10 * 9;
}

void Runtime::reset_stats() {
  stats_ = Stats{};
  stats_.since = monotonic_seconds();
}

}  // namespace sydrix::runtime
