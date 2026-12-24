#include "resource/squeeze.hpp"

#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "core/clock.hpp"

namespace sydrix::resource {

namespace {

// Between steps: time for the system to compress, and no more questions than it answers. Asked more
// than some ten times a second, host_statistics64() repeats an old answer for up to a second, and
// what was taken meanwhile looks as if it had been won.
constexpr double kStepPause = 0.25;
constexpr double kOldestAnswer = 1.0;   // others in this process ask too, just before
constexpr double kMostSeconds = 30.0;   // for all of it
constexpr double kStallSeconds = 3.0;   // without winning a step while no more can be taken
constexpr double kSettleSeconds = 2.0;  // until memory given back shows up as free

// Anonymous memory that cannot be compressed itself. macOS compresses page by page, so repeating
// one random block is enough.
class Ballast {
 public:
  Ballast() : block_(kBlock) { arc4random_buf(block_.data(), block_.size()); }
  ~Ballast() { release(); }
  Ballast(const Ballast&) = delete;
  Ballast& operator=(const Ballast&) = delete;

  bool hold(uint64_t bytes) {
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) {
      return false;
    }
    parts_.push_back({p, bytes});
    for (uint64_t at = 0; at < bytes; at += kBlock) {
      std::memcpy(static_cast<uint8_t*>(p) + at, block_.data(), std::min(kBlock, bytes - at));
    }
    return true;
  }

  void release() {
    for (const auto& part : parts_) {
      munmap(part.at, part.bytes);
    }
    parts_.clear();
  }

 private:
  static constexpr uint64_t kBlock = 1ULL << 20;
  struct Part {
    void* at;
    uint64_t bytes;
  };
  std::vector<uint8_t> block_;
  std::vector<Part> parts_;
};

struct Pressed {
  SqueezeEnd end = SqueezeEnd::kTime;
  uint64_t reach = 0;  // reclaimable memory once everything held is given back
};

// Takes memory until one of the reasons to stop holds. The caller releases it.
Pressed press(const SqueezePlan& plan, const SqueezeHost& host, const SystemMemorySnapshot& start) {
  const uint64_t goal = std::min(plan.wanted_bytes, start.reclaimable_bytes + plan.most_bytes);
  const double started = host.now();
  uint64_t held = 0;
  uint64_t best = 0;
  double progress = started;
  bool checked = false;  // the last answer is certainly a new one
  for (;;) {
    const SystemMemorySnapshot snap = host.probe();
    const uint64_t reach = snap.reclaimable_bytes + held;
    if (!snap.valid || snap.pressure == PressureLevel::kCritical) {
      return {SqueezeEnd::kCritical, reach};
    }
    if (snap.swapouts_bytes > start.swapouts_bytes + kSqueezeMostSwapped) {
      return {SqueezeEnd::kSwap, reach};
    }
    if (reach >= goal && checked) {
      return {SqueezeEnd::kReached, reach};
    }
    const double now = host.now();
    if (now - started > kMostSeconds) {
      return {SqueezeEnd::kTime, reach};
    }
    if (reach >= goal) {  // holding still wins nothing more, so this only finds out
      host.pause(kOldestAnswer);
      checked = true;
      continue;
    }
    checked = false;
    if (reach >= best + kSqueezeStep) {
      best = reach;
      progress = now;
    }
    if (snap.reclaimable_bytes >= plan.keep_bytes + kSqueezeStep) {
      if (!host.hold(kSqueezeStep)) {
        return {SqueezeEnd::kStalled, reach};
      }
      held += kSqueezeStep;
      progress = now;
    } else if (now - progress > kStallSeconds) {
      return {SqueezeEnd::kStalled, reach};
    }
    host.pause(kStepPause);
  }
}

}  // namespace

std::string_view squeeze_end_name(SqueezeEnd end) {
  switch (end) {
    case SqueezeEnd::kNotNeeded:
      return "there was enough";
    case SqueezeEnd::kReached:
      return "that is as much as was asked for";
    case SqueezeEnd::kCritical:
      return "stopped, the system reports critical memory pressure";
    case SqueezeEnd::kSwap:
      return "stopped, the system began to swap";
    case SqueezeEnd::kStalled:
      return "stopped, there is nothing more to compress";
    case SqueezeEnd::kTime:
      return "stopped, it took too long";
  }
  return "";
}

SqueezeHost SqueezeHost::system() {
  const auto ballast = std::make_shared<Ballast>();
  return {
      .probe = SystemMemory::probe,
      .hold = [ballast](uint64_t bytes) { return ballast->hold(bytes); },
      .release = [ballast] { ballast->release(); },
      .pause = [](double s) { std::this_thread::sleep_for(std::chrono::duration<double>(s)); },
      .now = core::monotonic_seconds,
  };
}

SqueezeResult squeeze(const SqueezePlan& plan, const SqueezeHost& host) {
  SqueezeResult result;
  const SystemMemorySnapshot start = host.probe();
  result.before_bytes = result.after_bytes = start.reclaimable_bytes;
  if (!start.valid || start.reclaimable_bytes >= plan.wanted_bytes || plan.most_bytes == 0) {
    return result;
  }
  const Pressed pressed = press(plan, host, start);
  result.end = pressed.end;
  host.release();
  const double released = host.now();
  do {
    host.pause(kStepPause);
    result.after_bytes = host.probe().reclaimable_bytes;
  } while (result.after_bytes + kSqueezeStep < pressed.reach &&
           host.now() - released < kSettleSeconds);
  return result;
}

}  // namespace sydrix::resource
