#pragma once

#include <cstdint>

namespace sydrix::backends::ane {

struct AneInfo {
  bool available = false;
  uint32_t cores = 0;
};

// Asks Core ML which compute devices exist. It is the only public route to the Neural Engine before
// macOS 27, which adds Core AI (ADR-010).
AneInfo probe_neural_engine();

}  // namespace sydrix::backends::ane
