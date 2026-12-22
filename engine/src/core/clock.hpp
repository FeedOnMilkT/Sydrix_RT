#pragma once

#include <chrono>

namespace sydrix::core {

// Seconds of the monotonic clock; only differences are meaningful.
inline double monotonic_seconds() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

}  // namespace sydrix::core
