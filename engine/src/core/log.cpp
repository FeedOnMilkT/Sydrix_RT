#include "core/log.hpp"

#include <cstdio>
#include <mutex>
#include <string>

namespace sydrix::log {

namespace {

struct State {
  std::mutex mutex;
  Sink sink = nullptr;
  void* user = nullptr;
  Level min_level = Level::kWarn;
};

State& state() {
  static State s;
  return s;
}

const char* label(Level level) {
  switch (level) {
    case Level::kDebug:
      return "debug";
    case Level::kInfo:
      return "info";
    case Level::kWarn:
      return "warn";
    case Level::kError:
      return "error";
  }
  return "?";
}

}  // namespace

void set_sink(Sink sink, void* user, Level min_level) {
  auto& s = state();
  const std::lock_guard<std::mutex> lock(s.mutex);
  s.sink = sink;
  s.user = user;
  s.min_level = sink == nullptr ? Level::kWarn : min_level;
}

void write(Level level, std::string_view message) {
  auto& s = state();
  const std::lock_guard<std::mutex> lock(s.mutex);
  if (static_cast<int>(level) < static_cast<int>(s.min_level)) {
    return;
  }
  const std::string text(message);
  if (s.sink != nullptr) {
    s.sink(level, text.c_str(), s.user);
  } else {
    std::fprintf(stderr, "[sydrix %s] %s\n", label(level), text.c_str());
  }
}

}  // namespace sydrix::log
