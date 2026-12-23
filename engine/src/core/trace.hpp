#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace sydrix::core {

enum class TraceUnit : uint8_t { kCpu = 0, kGpu = 1, kAne = 2 };

// One stretch of work on one compute unit. Times are core::monotonic_seconds() for every unit.
struct TraceEvent {
  TraceUnit unit = TraceUnit::kCpu;
  std::string name;
  double start = 0.0;
  double end = 0.0;
  uint64_t bytes = 0;         // weights / KV the work has to read, 0 when not tracked
  uint64_t flops = 0;         // 0 when not tracked
  uint64_t padded_flops = 0;  // of a graph with a fixed shape: what it computes for `flops`
};

// Who did what when, for the evaluation tools (ADR-011 ③). Nothing records unless a tool attaches
// one; room for `capacity` events is taken up front, so recording does not disturb what it times.
class Trace {
 public:
  explicit Trace(size_t capacity) { events_.reserve(capacity); }

  void add(TraceEvent event) {
    if (events_.size() < events_.capacity()) {
      events_.push_back(std::move(event));
    } else {
      ++dropped_;
    }
  }
  [[nodiscard]] const std::vector<TraceEvent>& events() const { return events_; }
  [[nodiscard]] uint64_t dropped() const { return dropped_; }
  void clear() {
    events_.clear();
    dropped_ = 0;
  }

 private:
  std::vector<TraceEvent> events_;
  uint64_t dropped_ = 0;
};

}  // namespace sydrix::core
