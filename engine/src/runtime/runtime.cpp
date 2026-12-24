#include "runtime/runtime.hpp"

#include "backends/metal/chip_id.hpp"
#include "core/clock.hpp"
#include "core/log.hpp"
#include "resource/squeeze.hpp"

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
  rt->usual_min_headroom_ = rt->policy_.min_headroom_bytes;
  resource::lower_min_headroom(rt->policy_, config.min_headroom_mib);
  rt->reset_stats();
  rt->ledger_.set_budget(rt->memory_budget_bytes());
  rt->memory_wait_seconds_ =
      resource::MachineCoordinator::resolve_wait_seconds(config.memory_wait_seconds);
  rt->coordinator_ = std::make_unique<resource::MachineCoordinator>();
  rt->ledger_.set_system_policy(resource::SystemMemory::probe, rt->policy_.headroom_bytes,
                                rt->policy_.min_headroom_bytes, rt->usual_min_headroom_);
  rt->ledger_.set_peer_reserved_probe(
      [coord = rt->coordinator_.get()]() { return coord->peer_uncommitted_bytes(); });
  resource::WatchdogConfig wd_cfg;
  wd_cfg.headroom_bytes = rt->policy_.headroom_bytes;
  rt->watchdog_ = std::make_unique<resource::MemoryWatchdog>(rt->ledger_,
                                                             resource::SystemMemory::probe, wd_cfg);
  rt->watchdog_->start();
  rt->reported_headroom_ = rt->policy_.headroom_bytes;
  rt->ledger_.set_on_change([self = rt.get()] { self->report_memory(); });
  return rt;
}

void Runtime::report_memory() {
  std::lock_guard lock(report_mu_);
  // Read inside the lock: of two calls that race, the one that runs last sees the latest state.
  const uint64_t headroom = ledger_.headroom_bytes();
  const uint64_t total = ledger_.usage().total;
  coordinator_->update_usage(total, ledger_.self_uncommitted());
  if (headroom != reported_headroom_) {
    const uint64_t before = reported_headroom_;
    reported_headroom_ = headroom;
    const bool tight = headroom < policy_.headroom_bytes;
    // With exactly what the system can spare as its line, the watchdog would refuse all growth
    // from the first page that anyone else takes.
    watchdog_->set_headroom(tight ? policy_.min_headroom_bytes : headroom);
    if (tight && before == policy_.headroom_bytes) {
      log::warn("memory is tight: the model leaves " + resource::format_bytes(headroom) +
                " to other programs instead of " + resource::format_bytes(before));
    }
  }
  // Every time from nothing, not only the first: the grant that made this process hold something
  // has just seen the live state of the system, and a level from before is about others, or about
  // the squeezing and the queue for the GPU that came first. Once something is held, a grant under
  // a level or under pressure is refused, so no level that still stands is dropped here.
  if (total != 0 && !holding_) {
    watchdog_->start_over();
  }
  holding_ = total != 0;
}

bool Runtime::squeeze_for(uint64_t essential_bytes, uint64_t more_bytes) {
  // More than where the stress tests saw much swapping begin (ADR-007 ②).
  constexpr uint64_t kMargin = 512ULL << 20;
  const auto view = ledger_.admission_view();
  // Aims for the usual headroom even if the model may be admitted with less: other programs keep
  // running next to it. Beyond the budget no free memory helps.
  const uint64_t most = uint64_t{config_.squeeze_mib} << 20;
  const uint64_t needed = essential_bytes + view.peer_uncommitted + view.self_uncommitted;
  const uint64_t wanted = needed + more_bytes + usual_min_headroom_ + resource::kSqueezeStep;
  if (most == 0 || !view.system_checked || view.held_total != 0 ||
      essential_bytes > view.profile_remaining || view.system_reclaimable >= wanted ||
      view.system_reclaimable + most < needed + policy_.min_headroom_bytes) {
    return false;
  }
  log::warn("memory is short by " + resource::format_bytes(wanted - view.system_reclaimable) +
            ": having the system compress what idle programs hold, which takes some seconds");
  // It would take the pressure made here for a danger. squeeze() has its own reasons to stop.
  watchdog_->stop();
  const auto result = resource::squeeze(
      {.wanted_bytes = wanted, .most_bytes = most, .keep_bytes = usual_min_headroom_ + kMargin},
      resource::SqueezeHost::system());
  watchdog_->start();
  log::warn("reclaimable memory went from " + resource::format_bytes(result.before_bytes) + " to " +
            resource::format_bytes(result.after_bytes) + " (" +
            std::string(resource::squeeze_end_name(result.end)) + ")");
  return true;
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
