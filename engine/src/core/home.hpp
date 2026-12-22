#pragma once

#include <cstdlib>
#include <filesystem>

namespace sydrix::core {

// Where Sydrix keeps models, calibration data and run files: $SYDRIX_HOME, else ~/.sydrix. Empty
// when neither variable is set (an empty SYDRIX_HOME counts as unset).
inline std::filesystem::path sydrix_home() {
  if (const char* home = std::getenv("SYDRIX_HOME"); home != nullptr && home[0] != '\0') {
    return home;
  }
  if (const char* user_home = std::getenv("HOME"); user_home != nullptr && user_home[0] != '\0') {
    return std::filesystem::path(user_home) / ".sydrix";
  }
  return {};
}

}  // namespace sydrix::core
