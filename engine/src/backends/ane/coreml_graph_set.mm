#include "backends/ane/coreml_graph_set.hpp"

#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#include <unistd.h>

#include <string>
#include <utility>

#include "backends/ane/ane_probe.hpp"

namespace sydrix::backends::ane {

namespace {

Status failed(Code code, const std::string& what, NSError* error) {
  const char* detail = error != nil ? error.localizedDescription.UTF8String : nullptr;
  return {code, "Core ML: " + what + (detail != nullptr ? ": " + std::string(detail) : "")};
}

// An IOSurface-backed f16 image: `channels` rows of `tokens` pixels, locked for its whole life so
// that its address stays valid for the CPU and the Metal buffer around it.
class PixelSurface {
 public:
  PixelSurface() = default;
  PixelSurface(const PixelSurface&) = delete;
  PixelSurface& operator=(const PixelSurface&) = delete;
  ~PixelSurface() {
    if (buffer_ != nullptr) {
      CVPixelBufferUnlockBaseAddress(buffer_, 0);
      CVPixelBufferRelease(buffer_);
    }
  }

  Status create(uint32_t channels, uint32_t tokens) {
    NSDictionary* attributes = @{
      (id)kCVPixelBufferIOSurfacePropertiesKey : @{},
      (id)kCVPixelBufferMetalCompatibilityKey : @YES
    };
    if (CVPixelBufferCreate(nullptr, tokens, channels, kCVPixelFormatType_OneComponent16Half,
                            (__bridge CFDictionaryRef)attributes, &buffer_) != kCVReturnSuccess) {
      buffer_ = nullptr;
      return {Code::kOutOfMemory, "Core ML: cannot allocate an IOSurface"};
    }
    CVPixelBufferLockBaseAddress(buffer_, 0);
    const auto page = static_cast<uint64_t>(getpagesize());
    const uint64_t row = CVPixelBufferGetBytesPerRow(buffer_);
    view_ = {CVPixelBufferGetBaseAddress(buffer_), (row * channels + page - 1) / page * page,
             static_cast<uint32_t>(row / sizeof(uint16_t))};
    if (reinterpret_cast<uintptr_t>(view_.data) % page != 0 ||
        IOSurfaceGetAllocSize(CVPixelBufferGetIOSurface(buffer_)) < view_.bytes) {
      return {Code::kDevice, "Core ML: the IOSurface does not cover whole pages"};
    }
    array_ = [[MLMultiArray alloc] initWithPixelBuffer:buffer_
                                                 shape:@[ @1, @(channels), @1, @(tokens) ]];
    return Status::ok();
  }

  [[nodiscard]] Surface view() const { return view_; }
  [[nodiscard]] MLMultiArray* array() const { return array_; }

 private:
  CVPixelBufferRef buffer_ = nullptr;
  Surface view_;
  MLMultiArray* array_ = nil;
};

// Core ML moves operations the Neural Engine cannot run to the CPU without saying so (4-bit
// weights with a scale per block, for one). True only when every operation stays on it.
bool runs_on_neural_engine(NSURL* url, MLModelConfiguration* config) {
  if (@available(macOS 14.4, *)) {
    __block bool on_ane = false;
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    [MLComputePlan
        loadContentsOfURL:url
            configuration:config
        completionHandler:^(MLComputePlan* plan, NSError*) {
          uint32_t placed = 0;
          bool all = plan != nil;
          MLModelStructureProgramFunction* main = plan.modelStructure.program.functions[@"main"];
          for (MLModelStructureProgramOperation* op in main.block.operations) {
            MLComputePlanDeviceUsage* usage = [plan computeDeviceUsageForMLProgramOperation:op];
            if (usage == nil) {
              continue;  // constants
            }
            ++placed;
            all = all &&
                  [usage.preferredComputeDevice isKindOfClass:[MLNeuralEngineComputeDevice class]];
          }
          on_ane = all && placed != 0;
          dispatch_semaphore_signal(done);
        }];
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    return on_ane;
  }
  return true;  // no way to ask before macOS 14.4
}

class CoreMlGraphSet final : public GraphSet {
 public:
  Status load(const GraphSetSpec& spec) {
    for (auto& slot : slots_) {
      for (PixelSurface* surface : {&slot.input, &slot.output}) {
        if (auto st = surface->create(spec.channels, spec.tokens); !st.is_ok()) {
          return st;
        }
      }
    }
    MLModelConfiguration* config = [[MLModelConfiguration alloc] init];
    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    models_ = [NSMutableArray arrayWithCapacity:spec.graphs.size()];
    for (const auto& path : spec.graphs) {
      NSURL* url = [NSURL fileURLWithPath:@(path.c_str()) isDirectory:YES];
      // The graphs differ only in their weights: the first one speaks for all.
      if (models_.count == 0 && !runs_on_neural_engine(url, config)) {
        return {Code::kUnsupported,
                "Core ML would not run " + path.string() + " on the Neural Engine"};
      }
      NSError* error = nil;
      MLModel* model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
      if (model == nil) {
        return failed(Code::kDevice, "cannot load " + path.string(), error);
      }
      [models_ addObject:model];
    }
    MLModelDescription* description = models_.firstObject.modelDescription;
    NSString* in = description.inputDescriptionsByName.allKeys.firstObject;
    output_name_ = description.outputDescriptionsByName.allKeys.firstObject;
    if (in == nil || output_name_ == nil) {
      return {Code::kFormat, "Core ML: a graph needs one input and one output"};
    }
    for (auto& slot : slots_) {
      NSError* error = nil;
      slot.features = [[MLDictionaryFeatureProvider alloc]
          initWithDictionary:@{in : slot.input.array()}
                       error:&error];
      if (slot.features == nil) {
        return failed(Code::kDevice, "input", error);
      }
      slot.options = [[MLPredictionOptions alloc] init];
      slot.options.outputBackings = @{output_name_ : slot.output.array()};
    }
    return Status::ok();
  }

  [[nodiscard]] Surface input(uint32_t slot) const override { return slots_[slot].input.view(); }
  [[nodiscard]] Surface output(uint32_t slot) const override { return slots_[slot].output.view(); }

  Status run(uint32_t index, uint32_t slot) override {
    @autoreleasepool {
      const Slot& s = slots_[slot];
      NSError* error = nil;
      id<MLFeatureProvider> result = [models_[index] predictionFromFeatures:s.features
                                                                    options:s.options
                                                                      error:&error];
      if (result == nil) {
        return failed(Code::kDevice, "prediction failed", error);
      }
      // Core ML may ignore the backing and return its own array; output() would then be stale.
      if ([result featureValueForName:output_name_].multiArrayValue != s.output.array()) {
        return {Code::kDevice, "Core ML: the output surface was not used"};
      }
      return Status::ok();
    }
  }

 private:
  struct Slot {
    PixelSurface input, output;
    id<MLFeatureProvider> features = nil;
    MLPredictionOptions* options = nil;
  };
  Slot slots_[kSlots];
  NSMutableArray<MLModel*>* models_ = nil;
  NSString* output_name_ = nil;
};

}  // namespace

bool coreml_available() { return probe_neural_engine().available; }

Result<std::unique_ptr<GraphSet>> load_coreml(const GraphSetSpec& spec) {
  @autoreleasepool {
    auto set = std::make_unique<CoreMlGraphSet>();
    if (auto st = set->load(spec); !st.is_ok()) {
      return st;
    }
    return std::unique_ptr<GraphSet>(std::move(set));
  }
}

}  // namespace sydrix::backends::ane
