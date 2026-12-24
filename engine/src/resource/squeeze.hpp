#pragma once

#include <cstdint>
#include <functional>
#include <string_view>

#include "resource/memory.hpp"

namespace sydrix::resource {

// Makes room before a large model is loaded (ADR-007 ②). Programs that sit idle keep gigabytes that
// macOS could compress but does not until memory runs short, and admission cannot count them. So
// this takes memory step by step, which makes the system compress what has not been used for
// longest, and gives all of it back. The system compresses only while more is taken: holding still
// wins nothing. It reports a warning after the first GiB or so, long before anything gets slow, so
// that is no reason to stop; writing much to disk is, and so is critical pressure. It ends no
// program and does not lower the headroom: admission decides afterwards, on what is really free
// then.
struct SqueezePlan {
  uint64_t wanted_bytes = 0;  // reclaimable memory to reach (reclaimable_pages())
  uint64_t most_bytes = 0;    // win no more than this from other programs
  uint64_t keep_bytes = 0;    // reclaimable memory that stays free all the time
};

enum class SqueezeEnd : uint8_t {
  kNotNeeded,  // there was enough
  kReached,    // won what was wanted, or most_bytes
  kCritical,   // the system reports critical memory pressure
  kSwap,       // it wrote more than a little to disk
  kStalled,    // there is nothing more to compress
  kTime,
};

// For log messages.
std::string_view squeeze_end_name(SqueezeEnd end);

struct SqueezeResult {
  uint64_t before_bytes = 0;  // reclaimable
  uint64_t after_bytes = 0;
  SqueezeEnd end = SqueezeEnd::kNotNeeded;
};

// What squeeze() does to the machine, replaceable for tests.
struct SqueezeHost {
  std::function<SystemMemorySnapshot()> probe;
  std::function<bool(uint64_t bytes)> hold;  // takes that much more; false: there is none
  std::function<void()> release;             // gives back everything held
  std::function<void(double seconds)> pause;
  std::function<double()> now;

  static SqueezeHost system();
};

inline constexpr uint64_t kSqueezeStep = 256ULL << 20;
// As the stress tests' balloon (tools/bench/stress/balloon.py), and half of what makes the watchdog
// release a model.
inline constexpr uint64_t kSqueezeMostSwapped = 512ULL << 20;

SqueezeResult squeeze(const SqueezePlan& plan, const SqueezeHost& host);

}  // namespace sydrix::resource
