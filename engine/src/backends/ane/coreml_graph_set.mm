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

// An IOSurface-backed image: a row of the port's matrices per row of pixels, locked for its whole
// life so that its address stays valid for the CPU and the Metal buffer around it.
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
    return create({"", Element::kF16, 1, channels, tokens}, @[ @1, @(channels), @1, @(tokens) ]);
  }
  Status create(const Port& p) { return create(p, @[ @1, @(p.matrices), @(p.rows), @(p.cols) ]); }
  Status create(const Port& p, NSArray<NSNumber*>* shape) {
    const uint64_t element = p.element == Element::kInt8 ? 1 : sizeof(uint16_t);
    const OSType format = p.element == Element::kInt8 ? kCVPixelFormatType_OneComponent8
                                                      : kCVPixelFormatType_OneComponent16Half;
    const uint64_t rows = uint64_t{p.matrices} * p.rows;
    // Made here and not by CoreVideo, which would not round the size up to whole pages.
    const auto page = static_cast<uint64_t>(getpagesize());
    const uint64_t row = IOSurfaceAlignProperty(kIOSurfaceBytesPerRow, uint64_t{p.cols} * element);
    const uint64_t bytes = (row * rows + page - 1) / page * page;
    NSDictionary* properties = @{
      (id)kIOSurfaceWidth : @(p.cols),
      (id)kIOSurfaceHeight : @(rows),
      (id)kIOSurfaceBytesPerElement : @(element),
      (id)kIOSurfaceBytesPerRow : @(row),
      (id)kIOSurfaceAllocSize : @(bytes),
      (id)kIOSurfacePixelFormat : @(format)
    };
    IOSurfaceRef surface = IOSurfaceCreate((__bridge CFDictionaryRef)properties);
    if (surface == nullptr) {
      return {Code::kOutOfMemory, "Core ML: cannot allocate an IOSurface"};
    }
    const auto made = CVPixelBufferCreateWithIOSurface(nullptr, surface, nullptr, &buffer_);
    CFRelease(surface);  // the pixel buffer holds it
    if (made != kCVReturnSuccess) {
      buffer_ = nullptr;
      return {Code::kDevice, "Core ML: cannot make a pixel buffer of an IOSurface"};
    }
    CVPixelBufferLockBaseAddress(buffer_, 0);
    view_ = {CVPixelBufferGetBaseAddress(buffer_), bytes,
             static_cast<uint32_t>(CVPixelBufferGetBytesPerRow(buffer_) / element)};
    if (reinterpret_cast<uintptr_t>(view_.data) % page != 0 || view_.stride * element != row) {
      return {Code::kDevice, "Core ML: the IOSurface has another layout than asked for"};
    }
    array_ = [[MLMultiArray alloc] initWithPixelBuffer:buffer_ shape:shape];
    return Status::ok();
  }

  [[nodiscard]] Surface view() const { return view_; }
  [[nodiscard]] MLMultiArray* array() const { return array_; }

 private:
  CVPixelBufferRef buffer_ = nullptr;
  Surface view_;
  MLMultiArray* array_ = nil;
};

// Where Core ML would run a graph.
struct Placement {
  bool known = false;
  std::string elsewhere;  // the operations that do not stay on the Neural Engine
  std::string error;      // why it is not known
};

Placement placement(NSURL* url, MLModelConfiguration* config) {
  __block Placement found;
  if (@available(macOS 14.4, *)) {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    [MLComputePlan loadContentsOfURL:url
                       configuration:config
                   completionHandler:^(MLComputePlan* plan, NSError* error) {
                     MLModelStructureProgramFunction* main =
                         plan.modelStructure.program.functions[@"main"];
                     for (MLModelStructureProgramOperation* op in main.block.operations) {
                       id<MLComputeDeviceProtocol> device =
                           [plan computeDeviceUsageForMLProgramOperation:op].preferredComputeDevice;
                       if (device == nil) {
                         continue;  // constants
                       }
                       found.known = true;
                       if (![device isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                         found.elsewhere += (found.elsewhere.empty() ? "" : ", ") +
                                            std::string(op.operatorName.UTF8String) + " on " +
                                            NSStringFromClass([device class]).UTF8String;
                       }
                     }
                     found.error = error != nil ? error.localizedDescription.UTF8String
                                                : "the compute plan names no device";
                     dispatch_semaphore_signal(done);
                   }];
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
  } else {
    found.known = true;  // no way to ask before macOS 14.4
  }
  return found;
}

// Core ML moves operations the Neural Engine cannot run to the CPU without saying so (4-bit weights
// with a scale per block, for one). The graphs differ only in their weights, so one speaks for all,
// but not always the first: once a program has used the graphs of two models, Core ML no longer has
// a plan for one of them, though it still loads and runs it (macOS 27.3.1).
Status check_placement(const std::vector<std::filesystem::path>& graphs,
                       MLModelConfiguration* config) {
  Placement last;
  for (const auto& path : graphs) {
    last = placement([NSURL fileURLWithPath:@(path.c_str()) isDirectory:YES], config);
    if (!last.known) {
      continue;
    }
    return last.elsewhere.empty()
               ? Status::ok()
               : Status{Code::kUnsupported, "Core ML would not run " + path.string() +
                                                " on the Neural Engine: " + last.elsewhere};
  }
  return {
      Code::kUnsupported,
      "Core ML does not say whether it would run the graphs on the Neural Engine: " + last.error};
}

class CoreMlGraphSet final : public GraphSet {
 public:
  Status load(const GraphSetSpec& spec) {
    for (auto& slot : slots_) {
      if (auto st = slot.input.create(spec.channels, spec.tokens); !st.is_ok()) {
        return st;
      }
      if (auto st = slot.output.create(spec.out_channels, spec.tokens); !st.is_ok()) {
        return st;
      }
    }
    MLModelConfiguration* config = [[MLModelConfiguration alloc] init];
    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    if (auto st = check_placement(spec.graphs, config); !st.is_ok()) {
      return st;
    }
    models_ = [NSMutableArray arrayWithCapacity:spec.graphs.size()];
    for (const auto& path : spec.graphs) {
      NSURL* url = [NSURL fileURLWithPath:@(path.c_str()) isDirectory:YES];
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
      slot.features =
          [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{in : slot.input.array()}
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

class CoreMlProductGraph final : public ProductGraph {
 public:
  Status load(const ProductGraphSpec& spec) {
    MLModelConfiguration* config = [[MLModelConfiguration alloc] init];
    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    if (auto st = check_placement({spec.path}, config); !st.is_ok()) {
      return st;
    }
    NSError* error = nil;
    model_ = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:@(spec.path.c_str())
                                                        isDirectory:YES]
                               configuration:config
                                       error:&error];
    if (model_ == nil) {
      return failed(Code::kDevice, "cannot load " + spec.path.string(), error);
    }
    output_name_ = @(spec.output.name.c_str());
    for (uint32_t i = 0; i < spec.instances; ++i) {
      auto& in = instances_.emplace_back(std::make_unique<Instance>());
      NSMutableDictionary* inputs = [NSMutableDictionary dictionary];
      for (const auto& port : spec.inputs) {
        const size_t p = in->inputs.size();
        if (port.shared && i != 0) {
          in->inputs.push_back(instances_[0]->inputs[p]);
        } else if (port.weights && spec.like != nullptr) {
          const auto& like = static_cast<const CoreMlProductGraph&>(*spec.like);
          in->inputs.push_back(like.instances_[i]->inputs[p]);
        } else if (auto st =
                       in->inputs.emplace_back(std::make_shared<PixelSurface>())->create(port);
                   !st.is_ok()) {
          return st;
        }
        inputs[@(port.name.c_str())] = in->inputs.back()->array();
      }
      if (auto st = in->output.create(spec.output); !st.is_ok()) {
        return st;
      }
      in->features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:inputs error:&error];
      if (in->features == nil) {
        return failed(Code::kDevice, "inputs", error);
      }
      in->options = [[MLPredictionOptions alloc] init];
      in->options.outputBackings = @{output_name_ : in->output.array()};
    }
    return Status::ok();
  }

  [[nodiscard]] Surface input(uint32_t instance, uint32_t port) const override {
    return instances_[instance]->inputs[port]->view();
  }
  [[nodiscard]] Surface output(uint32_t instance) const override {
    return instances_[instance]->output.view();
  }

  Status run(uint32_t instance) override {
    @autoreleasepool {
      const Instance& in = *instances_[instance];
      NSError* error = nil;
      id<MLFeatureProvider> result = [model_ predictionFromFeatures:in.features
                                                            options:in.options
                                                              error:&error];
      if (result == nil) {
        return failed(Code::kDevice, "prediction failed", error);
      }
      if ([result featureValueForName:output_name_].multiArrayValue != in.output.array()) {
        return {Code::kDevice, "Core ML: the output surface was not used"};
      }
      return Status::ok();
    }
  }

 private:
  struct Instance {
    std::vector<std::shared_ptr<PixelSurface>> inputs;
    PixelSurface output;
    id<MLFeatureProvider> features = nil;
    MLPredictionOptions* options = nil;
  };
  std::vector<std::unique_ptr<Instance>> instances_;
  MLModel* model_ = nil;
  NSString* output_name_ = nil;
};

}  // namespace

Result<std::unique_ptr<ProductGraph>> load_coreml_product(const ProductGraphSpec& spec) {
  @autoreleasepool {
    auto graph = std::make_unique<CoreMlProductGraph>();
    if (auto st = graph->load(spec); !st.is_ok()) {
      return st;
    }
    return std::unique_ptr<ProductGraph>(std::move(graph));
  }
}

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
