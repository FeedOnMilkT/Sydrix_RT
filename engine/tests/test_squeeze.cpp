// Squeezing idle programs before a large model is loaded (ADR-007 ②), on a simulated machine.
#include <algorithm>
#include <cstdint>
#include <utility>

#include "resource/squeeze.hpp"
#include "support/engine_fixture.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::resource::kSqueezeStep;
using sydrix::resource::PressureLevel;
using sydrix::resource::squeeze;
using sydrix::resource::SqueezeEnd;
using sydrix::resource::SqueezeHost;
using sydrix::resource::SystemMemorySnapshot;
using sydrix::test::kGiB;
using sydrix::test::kMiB;

// Below `compress_below` reclaimable bytes it compresses idle memory, and below `swap_below` it
// writes to disk, both at a steady rate and only while more is taken. As macOS does, it answers
// only so many questions a second; the others get the last answer again.
struct Machine {
  uint64_t free = 6 * kGiB;
  uint64_t idle = 5 * kGiB;  // what compressing idle programs would free
  uint64_t compress_below = 3 * kGiB + 512 * kMiB;
  uint64_t swap_below = 0;
  uint64_t warn_below = 0;
  uint64_t critical_below = 0;
  uint64_t held = 0;
  uint64_t swapped = 0;
  bool taking = false;  // since the last pause
  uint64_t least_free = UINT64_MAX;
  uint64_t most_held = 0;
  int releases = 0;
  double time = 0.0;
  double second = 0.0;  // when the current one began
  int asked = 0;        // in it
  SystemMemorySnapshot answer;

  SystemMemorySnapshot look() {
    if (time - second >= 1.0) {
      second = time;
      asked = 0;
    }
    if (++asked <= 8) {
      answer = truth();
    }
    return answer;
  }
  [[nodiscard]] SystemMemorySnapshot truth() const {
    SystemMemorySnapshot s;
    s.valid = true;
    s.reclaimable_bytes = free;
    s.swapouts_bytes = swapped;
    s.pressure = free < critical_below ? PressureLevel::kCritical
                 : free < warn_below   ? PressureLevel::kWarn
                                       : PressureLevel::kNormal;
    return s;
  }
  void run(double seconds) {
    time += seconds;
    if (!std::exchange(taking, false)) {
      return;
    }
    if (free < compress_below) {
      const uint64_t won = std::min(idle, static_cast<uint64_t>(seconds * 800) * kMiB);
      idle -= won;
      free += won;
    }
    if (free < swap_below) {
      swapped += static_cast<uint64_t>(seconds * 400) * kMiB;
    }
  }
  SqueezeHost host() {
    return {
        .probe = [this] { return look(); },
        .hold =
            [this](uint64_t bytes) {
              free -= bytes;
              held += bytes;
              taking = true;
              least_free = std::min(least_free, free);
              most_held = std::max(most_held, held);
              return true;
            },
        .release =
            [this] {
              free += held;
              held = 0;
              ++releases;
            },
        .pause = [this](double s) { run(s); },
        .now = [this] { return time; },
    };
  }
};

constexpr uint64_t kKeep = kGiB + 512 * kMiB;

}  // namespace

TEST_CASE("squeeze: leaves other programs alone when there is enough, or when it may not") {
  Machine m;
  auto r = squeeze({.wanted_bytes = 6 * kGiB, .most_bytes = kGiB, .keep_bytes = kKeep}, m.host());
  CHECK(r.end == SqueezeEnd::kNotNeeded);
  r = squeeze({.wanted_bytes = 9 * kGiB, .most_bytes = 0, .keep_bytes = kKeep}, m.host());
  CHECK(r.end == SqueezeEnd::kNotNeeded);
  CHECK(m.most_held == 0);
}

TEST_CASE("squeeze: wins what is wanted, no more, and gives everything back") {
  Machine m;
  const auto r =
      squeeze({.wanted_bytes = 8 * kGiB, .most_bytes = 3 * kGiB, .keep_bytes = kKeep}, m.host());
  CHECK(r.end == SqueezeEnd::kReached);
  CHECK(r.before_bytes == 6 * kGiB);
  CHECK(r.after_bytes >= 8 * kGiB);
  CHECK(r.after_bytes < 8 * kGiB + 2 * kSqueezeStep);
  CHECK(m.held == 0);
  CHECK(m.releases == 1);
  CHECK(m.least_free >= kKeep);
}

TEST_CASE("squeeze: a little is really won too, not only counted from old answers") {
  Machine m;
  m.answer = m.truth();
  m.asked = 8;  // by others, a moment ago
  const auto r =
      squeeze({.wanted_bytes = 6 * kGiB + 700 * kMiB, .most_bytes = 2 * kGiB, .keep_bytes = kKeep},
              m.host());
  CHECK(r.end == SqueezeEnd::kReached);
  CHECK(r.after_bytes >= 6 * kGiB + 700 * kMiB);
  CHECK(m.least_free >= kKeep);
}

TEST_CASE("squeeze: a warning alone does not stop it") {
  Machine m;
  m.warn_below = 3 * kGiB + 512 * kMiB;
  const auto r =
      squeeze({.wanted_bytes = 8 * kGiB, .most_bytes = 3 * kGiB, .keep_bytes = kKeep}, m.host());
  CHECK(r.end == SqueezeEnd::kReached);
  CHECK(r.after_bytes >= 8 * kGiB);
}

TEST_CASE("squeeze: never wins more than it may") {
  Machine m;
  const auto r =
      squeeze({.wanted_bytes = 10 * kGiB, .most_bytes = kGiB, .keep_bytes = kKeep}, m.host());
  CHECK(r.end == SqueezeEnd::kReached);
  CHECK(r.after_bytes < 7 * kGiB + 2 * kSqueezeStep);
}

TEST_CASE("squeeze: stops and gives back on critical pressure, on swap and when nothing is left") {
  Machine pressed;
  pressed.critical_below = 3 * kGiB;
  auto r = squeeze({.wanted_bytes = 10 * kGiB, .most_bytes = 4 * kGiB, .keep_bytes = kKeep},
                   pressed.host());
  CHECK(r.end == SqueezeEnd::kCritical);
  CHECK(pressed.held == 0);

  Machine swaps;
  swaps.swap_below = 3 * kGiB;
  r = squeeze({.wanted_bytes = 10 * kGiB, .most_bytes = 4 * kGiB, .keep_bytes = kKeep},
              swaps.host());
  CHECK(r.end == SqueezeEnd::kSwap);
  CHECK(swaps.swapped <= sydrix::resource::kSqueezeMostSwapped + 100 * kMiB);
  CHECK(swaps.held == 0);

  Machine busy;  // nothing idle
  busy.idle = 0;
  r = squeeze({.wanted_bytes = 10 * kGiB, .most_bytes = 4 * kGiB, .keep_bytes = kKeep},
              busy.host());
  CHECK(r.end == SqueezeEnd::kStalled);
  CHECK(r.after_bytes == r.before_bytes);
  CHECK(busy.time < 15.0);
  CHECK(busy.held == 0);
}
