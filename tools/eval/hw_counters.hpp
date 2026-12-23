// Hardware counters of the SoC from libIOReport, for the evaluation tools only (ADR-013): DRAM
// bytes per unit, GPU energy, GPU clock and Neural Engine power. The library is private API that is
// loaded at run time without root; every number is optional and a missing one is named, so the
// evaluation also runs on a chip or macOS where a channel is gone.
#pragma once

#include <CoreFoundation/CoreFoundation.h>

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace sydrix::eval {

// What was read at one moment. Taking one costs about 1 ms: never inside an interval that is timed.
class HwSample {
 public:
  HwSample() = default;
  HwSample(CFDictionaryRef data, double time) : data_(data), time_(time) {}
  HwSample(const HwSample&) = delete;
  HwSample& operator=(const HwSample&) = delete;
  HwSample(HwSample&& o) noexcept : data_(o.data_), time_(o.time_) { o.data_ = nullptr; }
  HwSample& operator=(HwSample&& o) noexcept;
  ~HwSample();

  [[nodiscard]] CFDictionaryRef data() const { return data_; }
  [[nodiscard]] double time() const { return time_; }

 private:
  CFDictionaryRef data_ = nullptr;
  double time_ = 0.0;
};

// What happened between two samples. Keys that could not be read are absent.
//   seconds
//   dram_read_bytes.{gpu,ane,cpu,other,total}, dram_write_bytes.{...}   bytes at the DRAM
//   controller gpu_energy_j gpu_active                 share of the time the GPU was powered (not
//   in its OFF state) gpu_mean_mhz               clock averaged over the powered time, with the
//   DVFS table gpu_top_state              share of the powered time at the highest clock
//   ane_powered                share of the time the Neural Engine was powered
using HwValues = std::map<std::string, double>;

class HwCounters {
 public:
  // Null when libIOReport cannot be loaded or refuses the subscription; `why` then says so.
  static std::unique_ptr<HwCounters> open(std::string* why);
  ~HwCounters();
  HwCounters(const HwCounters&) = delete;
  HwCounters& operator=(const HwCounters&) = delete;

  [[nodiscard]] HwSample snapshot() const;
  [[nodiscard]] HwValues delta(const HwSample& from, const HwSample& to) const;
  // Quantities this machine does not provide, each with the reason.
  [[nodiscard]] const std::vector<std::string>& missing() const { return missing_; }

 private:
  HwCounters() = default;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::vector<std::string> missing_;
};

}  // namespace sydrix::eval
