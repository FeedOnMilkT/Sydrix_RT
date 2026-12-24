#include "resource/watchdog.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <utility>

#include "core/clock.hpp"
#include "core/log.hpp"

namespace sydrix::resource {

namespace {

void copy_reason(char (&dst)[64], const char* src) {
  std::snprintf(dst, sizeof(dst), "%s", src != nullptr ? src : "");
}

}  // namespace

std::string_view watchdog_level_name(WatchdogLevel level) {
  switch (level) {
    case WatchdogLevel::kL0Normal:
      return "L0 (normal)";
    case WatchdogLevel::kL1Tighten:
      return "L1 (tighten)";
    case WatchdogLevel::kL2Throttle:
      return "L2 (throttle)";
    case WatchdogLevel::kL3Release:
      return "L3 (release)";
  }
  return "unknown";
}

double WatchdogEvaluator::swapout_rate(uint64_t swapouts, double now_s) {
  double rate = 0.0;
  const uint32_t stored = std::min(swap_count_, kSwapSamples);
  for (uint32_t back = 1; back <= stored; ++back) {
    const auto& s = swap_ring_[(swap_count_ - back) % kSwapSamples];
    const double age = now_s - s.time;
    if (age >= cfg_.swapout_window_seconds) {
      rate = swapouts > s.swapouts ? static_cast<double>(swapouts - s.swapouts) / age : 0.0;
      break;
    }
  }
  if (swap_count_ == 0 ||
      now_s - swap_ring_[(swap_count_ - 1) % kSwapSamples].time >= kSwapSampleSpacing) {
    swap_ring_[swap_count_ % kSwapSamples] = {now_s, swapouts};
    ++swap_count_;
  }
  return rate;
}

void WatchdogEvaluator::set_headroom(uint64_t headroom_bytes) {
  cfg_.headroom_bytes = headroom_bytes;
  if (state_.level == WatchdogLevel::kL1Tighten && state_.sampled == WatchdogLevel::kL1Tighten &&
      state_.pressure == PressureLevel::kNormal && state_.reclaimable_bytes >= headroom_bytes) {
    state_.level = WatchdogLevel::kL0Normal;
    state_.sampled = WatchdogLevel::kL0Normal;
    state_.reason[0] = '\0';
    below_since_ = -1.0;
  }
}

void WatchdogEvaluator::start_over() {
  state_ = {};
  initialized_ = false;
  swap_count_ = 0;
  below_since_ = -1.0;
}

bool WatchdogEvaluator::step(const SystemMemorySnapshot& snap, double now_s) {
  if (!snap.valid) {
    return false;
  }
  if (!initialized_) {
    initialized_ = true;
    initial_swap_used_ = snap.swap_used_bytes;
  }

  const double swapout_bps = swapout_rate(snap.swapouts_bytes, now_s);
  const bool sustained_swapout = swapout_bps > static_cast<double>(cfg_.swapout_rate_threshold_bps);

  const uint64_t swap_growth =
      snap.swap_used_bytes > initial_swap_used_ ? snap.swap_used_bytes - initial_swap_used_ : 0;

  // Evaluate raw target tier (ADR-007 ④).
  WatchdogLevel raw = WatchdogLevel::kL0Normal;
  char raw_reason[64] = {};

  if (snap.pressure == PressureLevel::kCritical) {
    raw = WatchdogLevel::kL3Release;
    copy_reason(raw_reason, "OS memory pressure critical");
  } else if (swap_growth > cfg_.swap_growth_l3_bytes) {
    raw = WatchdogLevel::kL3Release;
    std::snprintf(raw_reason, sizeof(raw_reason), "swap grew by %llu MiB",
                  static_cast<unsigned long long>(swap_growth >> 20));
  } else if (snap.reclaimable_bytes < cfg_.headroom_bytes / 2) {
    raw = WatchdogLevel::kL2Throttle;
    std::snprintf(raw_reason, sizeof(raw_reason), "reclaimable %llu MiB < half headroom %llu MiB",
                  static_cast<unsigned long long>(snap.reclaimable_bytes >> 20),
                  static_cast<unsigned long long>((cfg_.headroom_bytes / 2) >> 20));
  } else if (sustained_swapout) {
    raw = WatchdogLevel::kL2Throttle;
    std::snprintf(raw_reason, sizeof(raw_reason), "sustained swapout %.0f MiB/s",
                  swapout_bps / static_cast<double>(1ULL << 20));
  } else if (snap.pressure == PressureLevel::kWarn) {
    raw = WatchdogLevel::kL1Tighten;
    copy_reason(raw_reason, "OS memory pressure warn");
  } else if (snap.reclaimable_bytes < cfg_.headroom_bytes) {
    raw = WatchdogLevel::kL1Tighten;
    std::snprintf(raw_reason, sizeof(raw_reason), "reclaimable %llu MiB < headroom %llu MiB",
                  static_cast<unsigned long long>(snap.reclaimable_bytes >> 20),
                  static_cast<unsigned long long>(cfg_.headroom_bytes >> 20));
  }

  state_.sampled = raw;
  state_.pressure = snap.pressure;
  state_.reclaimable_bytes = snap.reclaimable_bytes;
  state_.swap_used_bytes = snap.swap_used_bytes;
  state_.swapout_bytes_per_sec = swapout_bps;

  const WatchdogLevel prev = state_.level;
  if (raw > prev) {
    // Immediate escalation.
    state_.level = raw;
    copy_reason(state_.reason, raw_reason);
    below_since_ = -1.0;
  } else if (raw == prev) {
    if (raw != WatchdogLevel::kL0Normal) {
      copy_reason(state_.reason, raw_reason);
    } else {
      state_.reason[0] = '\0';
    }
    below_since_ = -1.0;
  } else {
    // Hysteresis: step down one level after staying strictly below current level for 5 s.
    if (below_since_ < 0.0) {
      below_since_ = now_s;
    } else if ((now_s - below_since_) >= cfg_.hysteresis_seconds) {
      const auto next = static_cast<WatchdogLevel>(static_cast<uint8_t>(prev) - 1);
      state_.level = next;
      below_since_ = (raw < next) ? now_s : -1.0;
      if (next == WatchdogLevel::kL0Normal) {
        state_.reason[0] = '\0';
      } else if (raw_reason[0] != '\0') {
        copy_reason(state_.reason, raw_reason);
      } else {
        copy_reason(state_.reason, "cooling down");
      }
    }
  }
  return state_.level != prev;
}

MemoryWatchdog::MemoryWatchdog(MemoryLedger& ledger, MemoryLedger::ProbeFn probe,
                               const WatchdogConfig& config)
    : ledger_(ledger),
      probe_(probe ? std::make_shared<const MemoryLedger::ProbeFn>(std::move(probe)) : nullptr),
      evaluator_(config) {}

MemoryWatchdog::~MemoryWatchdog() { stop(); }

void MemoryWatchdog::start() {
  std::lock_guard lock(mu_);
  if (running_) {
    return;
  }
  // Take one baseline sample synchronously before spawning so initial_swap_used_ is live.
  if (probe_ && *probe_) {
    const auto snap = (*probe_)();
    const double now_s = core::monotonic_seconds();
    if (step_locked(snap, now_s)) {
      const auto& st = evaluator_.state();
      ledger_.set_growth_veto(st.level >= WatchdogLevel::kL1Tighten, st.reason);
    }
  }

  running_ = true;
  wake_now_ = false;

  // Listen to macOS kernel memory pressure notifications for immediate wakeup (< 1 ms).
  dispatch_queue_ = dispatch_queue_create("com.sydrix.memory_watchdog", DISPATCH_QUEUE_SERIAL);
  if (dispatch_queue_ != nullptr) {
    pressure_source_ = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
        DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL, dispatch_queue_);
    if (pressure_source_ != nullptr) {
      MemoryWatchdog* self = this;
      dispatch_source_set_event_handler_f(pressure_source_, [](void* ctx) {
        auto* wd = static_cast<MemoryWatchdog*>(ctx);
        {
          std::lock_guard l(wd->mu_);
          wd->wake_now_ = true;
        }
        wd->cv_.notify_one();
      });
      dispatch_set_context(pressure_source_, self);
      dispatch_resume(pressure_source_);
    }
  }

  thread_ = std::thread([this] { run_loop(); });
}

void MemoryWatchdog::stop() {
  dispatch_source_t src = nullptr;
  dispatch_queue_t q = nullptr;
  {
    std::lock_guard lock(mu_);
    if (!running_) {
      return;
    }
    running_ = false;
    src = pressure_source_;
    pressure_source_ = nullptr;
    q = dispatch_queue_;
    dispatch_queue_ = nullptr;
  }
  if (src != nullptr) {
    dispatch_source_cancel(src);
    // Synchronize with the serial queue so no event handler runs after stop() returns.
    if (q != nullptr) {
      dispatch_sync_f(q, nullptr, [](void*) {});
    }
    dispatch_release(src);
  }
  if (q != nullptr) {
    dispatch_release(q);
  }
  cv_.notify_all();
  if (thread_.joinable()) {
    thread_.join();
  }
}

void MemoryWatchdog::set_callback(CallbackFn cb) {
  std::lock_guard lock(mu_);
  callback_ = std::move(cb);
}

void MemoryWatchdog::set_probe(MemoryLedger::ProbeFn probe) {
  std::lock_guard lock(mu_);
  probe_ = probe ? std::make_shared<const MemoryLedger::ProbeFn>(std::move(probe)) : nullptr;
}

void MemoryWatchdog::set_headroom(uint64_t headroom_bytes) {
  std::lock_guard lock(mu_);
  evaluator_.set_headroom(headroom_bytes);
  publish_locked();
  const auto& st = evaluator_.state();
  ledger_.set_growth_veto(st.level >= WatchdogLevel::kL1Tighten, st.reason);
}

void MemoryWatchdog::start_over() {
  std::lock_guard lock(mu_);
  evaluator_.start_over();
  publish_locked();
  const auto& st = evaluator_.state();
  ledger_.set_growth_veto(st.level >= WatchdogLevel::kL1Tighten, st.reason);
}

WatchdogState MemoryWatchdog::state() const {
  std::lock_guard lock(mu_);
  return evaluator_.state();
}

void MemoryWatchdog::evaluate_now(const SystemMemorySnapshot& snap, double now_s) {
  handle_sample(snap, now_s);
}

bool MemoryWatchdog::step_locked(const SystemMemorySnapshot& snap, double now_s) {
  const bool changed = evaluator_.step(snap, now_s);
  publish_locked();
  return changed;
}

// Both levels, for lock-free readers.
void MemoryWatchdog::publish_locked() {
  const auto& st = evaluator_.state();
  sampled_level_.store(st.sampled, std::memory_order_release);
  level_.store(st.level, std::memory_order_release);
}

void MemoryWatchdog::handle_sample(const SystemMemorySnapshot& snap, double now_s) {
  bool changed = false;
  WatchdogState st;
  CallbackFn cb;
  {
    std::lock_guard lock(mu_);
    changed = step_locked(snap, now_s);
    if (changed) {
      st = evaluator_.state();
      cb = callback_;
      // Under the lock: a start_over() must not be followed by the veto of a level it dropped.
      ledger_.set_growth_veto(st.level >= WatchdogLevel::kL1Tighten, st.reason);
    }
  }
  if (!changed) {
    return;  // Steady state: zero heap allocations.
  }

  if (st.level == WatchdogLevel::kL3Release) {
    log::error("memory watchdog entered L3 (release): " + std::string(st.reason));
  } else if (st.level >= WatchdogLevel::kL1Tighten) {
    log::warn("memory watchdog entered " + std::string(watchdog_level_name(st.level)) + ": " +
              std::string(st.reason));
  } else {
    log::info("memory watchdog returned to L0 (normal)");
  }
  if (cb) {
    cb(st.level, st.pressure, st.reason);
  }
}

void MemoryWatchdog::run_loop() {
  const auto interval = std::chrono::milliseconds(evaluator_.config().poll_interval_ms);
  while (true) {
    std::shared_ptr<const MemoryLedger::ProbeFn> probe;
    {
      std::unique_lock lock(mu_);
      cv_.wait_for(lock, interval, [this] { return !running_ || wake_now_; });
      if (!running_) {
        return;
      }
      wake_now_ = false;
      probe = probe_;
    }
    if (probe && *probe) {
      handle_sample((*probe)(), core::monotonic_seconds());
    }
  }
}

}  // namespace sydrix::resource
