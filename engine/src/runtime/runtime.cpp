#include "runtime/runtime.hpp"

#include "backends/metal/chip_id.hpp"
#include "core/clock.hpp"
#include "core/log.hpp"

namespace sydrix::runtime {

namespace {

backends::metal::ChipProfile tuned_profile() {
  const std::string id = chip_id();
  const auto match = backends::metal::find_chip_profile(id);
  if (!match.exact) {
    log::info("GPU kernels are not tuned for " + id + "; using the parameters of " +
              std::string(match.tuned_on) + " (scripts/dev tune-gpu measures better ones)");
  }
  return match.profile;
}

}  // namespace

std::string chip_id() { return backends::metal::current_chip_id(); }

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
    rt->chip_ = config.chip ? *config.chip : tuned_profile();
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
  rt->policy_ = resource::resource_policy(config.profile, rt->info_.unified_memory_bytes,
                                          rt->info_.gpu_recommended_working_set_bytes);
  resource::lower_min_headroom(rt->policy_, config.min_headroom_mib);
  rt->reset_stats();
  rt->ledger_.set_budget(rt->memory_budget_bytes());
  rt->memory_wait_seconds_ =
      resource::MachineCoordinator::resolve_wait_seconds(config.memory_wait_seconds);
  rt->coordinator_ = std::make_unique<resource::MachineCoordinator>();
  rt->ledger_.set_system_policy(resource::SystemMemory::probe, rt->policy_.headroom_bytes,
                                rt->policy_.min_headroom_bytes);
  rt->ledger_.set_peer_reserved_probe(
      [coord = rt->coordinator_.get()]() { return coord->peer_uncommitted_bytes(); });
  resource::WatchdogConfig wd_cfg;
  wd_cfg.headroom_bytes = rt->policy_.headroom_bytes;
  rt->watchdog_ = std::make_unique<resource::MemoryWatchdog>(rt->ledger_,
                                                             resource::SystemMemory::probe, wd_cfg);
  rt->watchdog_->start();
  return rt;
}

void Runtime::make_room(uint64_t essential_bytes) {
  const uint64_t before = ledger_.headroom_bytes();
  const uint64_t headroom = ledger_.make_room(essential_bytes);
  const bool tight = headroom < policy_.headroom_bytes;
  // With exactly what the system can spare as its line, the watchdog would refuse all growth from
  // the first page that anyone else takes.
  watchdog_->set_headroom(tight ? policy_.min_headroom_bytes : headroom);
  if (tight && before == policy_.headroom_bytes) {
    log::warn("memory is tight: the model leaves " + resource::format_bytes(headroom) +
              " to other programs instead of " + resource::format_bytes(before));
  }
}

Status Runtime::selftest() {
  if (!gpu_) {
    return Status(Code::kUnsupported, "GPU unit disabled for this runtime");
  }
  return gpu_->selftest();
}

void Runtime::reset_stats() {
  stats_ = Stats{};
  stats_.since = core::monotonic_seconds();
}

}  // namespace sydrix::runtime
