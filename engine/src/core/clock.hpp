#pragma once

#include <time.h>

#include <chrono>

namespace sydrix::core {

// Seconds of the monotonic clock; only differences are meaningful.
inline double monotonic_seconds() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

// What to add to a time of the clock Metal stamps command buffers with (it stops while the machine
// sleeps) to get monotonic_seconds().
inline double uptime_to_monotonic() {
  const double before = monotonic_seconds();
  const double uptime = static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) * 1e-9;
  return (before + monotonic_seconds()) / 2 - uptime;
}

}  // namespace sydrix::core
