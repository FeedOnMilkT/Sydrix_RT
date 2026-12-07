// Objective-C++ is allowed only under engine/src/backends/ane/ (development-conventions.md §5.1).
#include "backends/ane/ane_probe.hpp"

#import <CoreML/CoreML.h>

namespace sydrix::backends::ane {

AneInfo probe_neural_engine() {
  AneInfo info;
  @autoreleasepool {
    if (@available(macOS 14.0, *)) {
      for (id<MLComputeDeviceProtocol> device in MLAllComputeDevices()) {
        if ([device isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
          info.available = true;
          info.cores = static_cast<uint32_t>(
              [static_cast<MLNeuralEngineComputeDevice*>(device) totalCoreCount]);
        }
      }
    }
  }
  return info;
}

}  // namespace sydrix::backends::ane
