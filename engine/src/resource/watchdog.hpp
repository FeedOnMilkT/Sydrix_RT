#pragma once

#include <dispatch/dispatch.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>

#include "resource/memory.hpp"

namespace sydrix::resource {

// Watchdog degradation tiers (ADR-007 ④). Each tier includes all actions of lower tiers.
enum class WatchdogLevel : uint8_t {
  kL0Normal = 0,
  kL1Tighten = 1,   // refuse growth; a policy may pause between decode tokens
  kL2Throttle = 2,  // pause prefill chunks; slow decode; server returns 503 Retry-After
  kL3Release = 3,   // abort generation (memory_pressure), release StatePools, companion unloads
};

std::string_view watchdog_level_name(WatchdogLevel level);

struct WatchdogConfig {
  uint64_t headroom_bytes = 0;
  uint32_t poll_interval_ms = 250;
  double hysteresis_seconds = 5.0;
  // Swapout rate averaged over the last window. macOS swaps out in bursts, so single 250 ms
  // intervals are often empty even while the average is far above the threshold.
  uint64_t swapout_rate_threshold_bps = 64ULL << 20;  // 64 MiB/s
  double swapout_window_seconds = 1.0;
  uint64_t swap_growth_l3_bytes = 1ULL << 30;  // 1 GiB since runtime start
  uint32_t l2_prefill_wait_ms = 2000;          // max pause on L2 before returning kMemoryPressure
};

// Fixed-size state snapshot so steady-state polling performs zero heap allocations.
struct WatchdogState {
  WatchdogLevel level = WatchdogLevel::kL0Normal;
  WatchdogLevel sampled = WatchdogLevel::kL0Normal;  // what the last sample alone calls for
  PressureLevel pressure = PressureLevel::kNormal;
  uint64_t reclaimable_bytes = 0;
  uint64_t swap_used_bytes = 0;
  double swapout_bytes_per_sec = 0.0;
  char reason[64] = {};
};

// Pure state machine for L0-L3 transitions and 5 s step-down hysteresis (testable without threads
// or real memory pressure). Zero heap allocations.
class WatchdogEvaluator {
 public:
  explicit WatchdogEvaluator(const WatchdogConfig& config) : cfg_(config) {}

  // Leaves L1 at once if the old headroom was the only reason for it.
  void set_headroom(uint64_t headroom_bytes);
  [[nodiscard]] const WatchdogConfig& config() const { return cfg_; }

  // Forgets every sample: the next one alone decides the level, and swap growth counts from there.
  void start_over();
  // Advances state with one sample at monotonic timestamp `now_s`. Returns true if level changed.
  bool step(const SystemMemorySnapshot& snap, double now_s);
  [[nodiscard]] const WatchdogState& state() const { return state_; }

 private:
  // Swapout bytes per second since the newest stored sample that is at least one window old;
  // 0 until there is one.
  double swapout_rate(uint64_t swapouts, double now_s);

  WatchdogConfig cfg_;
  WatchdogState state_;
  bool initialized_ = false;
  uint64_t initial_swap_used_ = 0;
  // Recent swapout counters, at least kSwapSampleSpacing apart so that pressure-event wakeups
  // cannot push the window's start out of the ring.
  struct SwapSample {
    double time = 0.0;
    uint64_t swapouts = 0;
  };
  static constexpr uint32_t kSwapSamples = 16;
  static constexpr double kSwapSampleSpacing = 0.1;
  SwapSample swap_ring_[kSwapSamples];
  uint32_t swap_count_ = 0;  // samples ever stored; the newest is at (swap_count_ - 1) % size
  double below_since_ = -1.0;
};

// Background monitor (ADR-007 ④): samples every 250 ms and wakes immediately on macOS
// DISPATCH_SOURCE_TYPE_MEMORYPRESSURE events. Steady-state polling allocates zero heap memory so
// the engine's zero-allocation decode tests are never perturbed.
class MemoryWatchdog {
 public:
  using CallbackFn =
      std::function<void(WatchdogLevel level, PressureLevel pressure, const char* reason)>;

  MemoryWatchdog(MemoryLedger& ledger, MemoryLedger::ProbeFn probe, const WatchdogConfig& config);
  ~MemoryWatchdog();
  MemoryWatchdog(const MemoryWatchdog&) = delete;
  MemoryWatchdog& operator=(const MemoryWatchdog&) = delete;

  void start();
  void stop();

  void set_callback(CallbackFn cb);
  void set_probe(MemoryLedger::ProbeFn probe);
  // Moves the line below which reclaimable memory raises a level.
  void set_headroom(uint64_t headroom_bytes);
  // For when this process begins to hold memory after holding none: a level it kept from before is
  // about programs that came earlier, or about what it did itself to make room (squeezing idle
  // programs into swap), and would refuse the model's sessions for seconds. Drops the level,
  // counts swap growth from the next sample on, and lifts the ledger's veto.
  void start_over();

  // Lock-free hot-path read (zero allocations).
  [[nodiscard]] WatchdogLevel level() const { return level_.load(std::memory_order_acquire); }
  // The level the last sample alone calls for. level() stays up for a while after the pressure has
  // gone, so whoever waits for it to go asks this one.
  [[nodiscard]] WatchdogLevel sampled_level() const {
    return sampled_level_.load(std::memory_order_acquire);
  }
  [[nodiscard]] WatchdogState state() const;
  [[nodiscard]] const WatchdogConfig& config() const { return evaluator_.config(); }

  // Injects a synthetic sample directly (for unit tests); applies all side effects synchronously.
  void evaluate_now(const SystemMemorySnapshot& snap, double now_s);

 private:
  void run_loop();
  bool step_locked(const SystemMemorySnapshot& snap, double now_s);
  void publish_locked();
  void handle_sample(const SystemMemorySnapshot& snap, double now_s);

  MemoryLedger& ledger_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::shared_ptr<const MemoryLedger::ProbeFn> probe_;
  WatchdogEvaluator evaluator_;
  CallbackFn callback_;
  std::atomic<WatchdogLevel> level_{WatchdogLevel::kL0Normal};
  std::atomic<WatchdogLevel> sampled_level_{WatchdogLevel::kL0Normal};
  bool running_ = false;
  bool wake_now_ = false;
  std::thread thread_;
  dispatch_queue_t dispatch_queue_ = nullptr;
  dispatch_source_t pressure_source_ = nullptr;
};

}  // namespace sydrix::resource
