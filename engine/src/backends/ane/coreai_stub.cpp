// Stands in for coreai_bridge.swift in a build whose SDK has no Core AI (before macOS 27): the
// backend then reports itself unavailable and the engine uses Core ML.
#include <cstdio>

#include "backends/ane/coreai_bridge.h"

extern "C" {

int32_t sydrix_coreai_available(void) { return 0; }

int32_t sydrix_coreai_architecture(char* /*out*/, uint32_t /*length*/) { return 1; }

sydrix_coreai* sydrix_coreai_open(const char* const* /*graphs*/, uint32_t /*n_graphs*/,
                                  uint32_t /*channels*/, uint32_t /*tokens*/, uint32_t /*stride*/,
                                  uint32_t /*slots*/, void* const* /*inputs*/,
                                  void* const* /*outputs*/, uint64_t /*bytes*/, char* error,
                                  uint32_t error_len) {
  if (error != nullptr && error_len > 0) {
    std::snprintf(error, error_len, "Core AI is not in this build (its SDK needs macOS 27)");
  }
  return nullptr;
}

int32_t sydrix_coreai_run(sydrix_coreai* /*handle*/, uint32_t /*index*/, uint32_t /*slot*/,
                          char* /*error*/, uint32_t /*error_len*/) {
  return 1;
}

void sydrix_coreai_close(sydrix_coreai* /*handle*/) {}

}  // extern "C"
