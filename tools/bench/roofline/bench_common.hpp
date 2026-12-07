// Shared helpers for the roofline microbenchmark: timing statistics and a tiny JSON writer.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace roofline {

inline double now_seconds() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

struct Timing {
  double best = 0;    // fastest run, seconds
  double median = 0;  // median run, seconds
};

// Calls fn() `warmup` times untimed, then `reps` times; fn returns the elapsed seconds of one run.
template <typename Fn>
Timing time_runs(int warmup, int reps, Fn&& fn) {
  for (int i = 0; i < warmup; ++i) {
    fn();
  }
  std::vector<double> samples;
  samples.reserve(static_cast<size_t>(reps));
  for (int i = 0; i < reps; ++i) {
    samples.push_back(fn());
  }
  std::sort(samples.begin(), samples.end());
  return {samples.front(), samples[samples.size() / 2]};
}

// Minimal streaming JSON object writer (enough for flat-ish benchmark results).
class JsonWriter {
 public:
  JsonWriter() { out_ += "{"; }

  void begin(const char* key) {
    key_prefix(key);
    out_ += "{";
    first_ = true;
  }
  void end() {
    out_ += "}";
    first_ = false;
  }
  void number(const char* key, double value) {
    key_prefix(key);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6g", value);
    out_ += buf;
  }
  void integer(const char* key, uint64_t value) {
    key_prefix(key);
    out_ += std::to_string(value);
  }
  void string(const char* key, const std::string& value) {
    key_prefix(key);
    out_ += '"';
    for (char ch : value) {
      if (ch == '"' || ch == '\\') {
        out_ += '\\';
      }
      out_ += ch;
    }
    out_ += '"';
  }
  // Rate (per second) together with the timing it came from.
  void rate(const char* key, double work, const Timing& t) {
    begin(key);
    number("best", work / t.best);
    number("median", work / t.median);
    number("seconds_best", t.best);
    end();
  }
  std::string finish() {
    out_ += "}";
    return out_;
  }

 private:
  void key_prefix(const char* key) {
    if (!first_) {
      out_ += ",";
    }
    first_ = false;
    out_ += '"';
    out_ += key;
    out_ += "\":";
  }

  std::string out_;
  bool first_ = true;
};

}  // namespace roofline
