#include "runtime/runtime.hpp"

#include <algorithm>
#include <chrono>

#include "format/sdx_file.hpp"
#include "runtime/execution_plan.hpp"
#include "runtime/state_pool.hpp"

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
  rt->pacing_.max_command_buffer_us = config.profile == Profile::kCompanion ? 4000U : 50000U;
  rt->ledger_.set_budget(rt->memory_budget_bytes());
  rt->memory_wait_seconds_ = MachineCoordinator::resolve_wait_seconds(config.memory_wait_seconds);
  rt->coordinator_ = std::make_unique<MachineCoordinator>();
  const bool companion = config.profile == Profile::kCompanion;
  const uint64_t headroom =
      SystemMemory::default_headroom_bytes(companion, rt->info_.unified_memory_bytes);
  rt->ledger_.set_system_policy(SystemMemory::probe, headroom);
  rt->ledger_.set_peer_reserved_probe(
      [coord = rt->coordinator_.get()]() { return coord->peer_uncommitted_bytes(); });
  WatchdogConfig wd_cfg;
  wd_cfg.headroom_bytes = headroom;
  wd_cfg.is_companion = companion;
  rt->watchdog_ = std::make_unique<MemoryWatchdog>(rt->ledger_, SystemMemory::probe, wd_cfg);
  rt->watchdog_->start();
  return rt;
}

Result<MemoryEstimate> Runtime::estimate_memory(const std::filesystem::path& sdx_path,
                                                uint32_t requested_max_context,
                                                bool allow_clamp_context) const {
  auto header = format::read_sdx_header(sdx_path);
  if (!header.is_ok()) {
    return header.status();
  }
  auto plan_res = build_execution_plan(header.value());
  if (!plan_res.is_ok()) {
    return plan_res.status();
  }
  const auto& plan = plan_res.value();
  if (requested_max_context > plan.arch.context_length) {
    return Status(Code::kInvalidArgument, "max_context " + std::to_string(requested_max_context) +
                                              " exceeds the model's context_length " +
                                              std::to_string(plan.arch.context_length));
  }

  MemoryEstimate est;
  est.model_context_length = plan.arch.context_length;
  est.weight_bytes = header.value().file.file_bytes - header.value().file.data_offset;
  est.state_bytes_per_token = plan.state_bytes_per_position;
  est.admission = ledger_.admission_view();

  StatePool::Shape shape;
  shape.max_rows = 512;
  shape.max_logit_rows = 1;
  const uint64_t after_weights =
      est.admission.available > est.weight_bytes ? est.admission.available - est.weight_bytes : 0;
  est.fit_context = StatePool::fit_context(plan, shape, after_weights);

  if (requested_max_context == 0) {
    est.max_context = est.fit_context;
    est.fits = est.fit_context > 0;
  } else if (allow_clamp_context) {
    est.max_context = std::min(requested_max_context, est.fit_context);
    est.fits = est.max_context > 0;
  } else {
    est.max_context = requested_max_context;
    est.fits = requested_max_context <= est.fit_context;
  }

  StatePool::Shape eff_shape = shape;
  if (est.max_context > 0) {
    eff_shape.max_rows = std::min(eff_shape.max_rows, est.max_context);
  }
  est.activations_bytes = StatePool::fixed_bytes(plan, eff_shape);
  est.state_bytes = StatePool::state_bytes(plan, est.max_context);
  est.total_bytes = est.weight_bytes + est.activations_bytes + est.state_bytes;
  return est;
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
