#pragma once

#include <cstdint>

namespace sydrix::backends::ane {

struct AneInfo {
  bool available = false;
  uint32_t cores = 0;
};

// Asks Core ML (the only public route to the Neural Engine) which compute devices exist.
AneInfo probe_neural_engine();

}  // namespace sydrix::backends::ane
