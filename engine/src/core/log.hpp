#pragma once

#include <string_view>

namespace sydrix::log {

// Same values as sdx_log_level in the C ABI.
enum class Level : int { kDebug = 0, kInfo = 1, kWarn = 2, kError = 3 };

using Sink = void (*)(Level level, const char* message, void* user);

// Process-wide sink; nullptr restores the default (stderr, WARN and above). Thread-safe.
void set_sink(Sink sink, void* user, Level min_level);

void write(Level level, std::string_view message);

inline void debug(std::string_view m) { write(Level::kDebug, m); }
inline void info(std::string_view m) { write(Level::kInfo, m); }
inline void warn(std::string_view m) { write(Level::kWarn, m); }
inline void error(std::string_view m) { write(Level::kError, m); }

}  // namespace sydrix::log
