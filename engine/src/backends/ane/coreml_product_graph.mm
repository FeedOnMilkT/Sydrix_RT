#include "backends/ane/coreml_product_graph.hpp"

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

  Status create(const Port& p) {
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
    array_ =
        [[MLMultiArray alloc] initWithPixelBuffer:buffer_
                                            shape:@[ @1, @(p.matrices), @(p.rows), @(p.cols) ]];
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
// with a scale per block, for one).
Status check_placement(const std::filesystem::path& path, MLModelConfiguration* config) {
  const Placement found =
      placement([NSURL fileURLWithPath:@(path.c_str()) isDirectory:YES], config);
  if (!found.known) {
    return {Code::kUnsupported, "Core ML does not say whether it would run " + path.string() +
                                    " on the Neural Engine: " + found.error};
  }
  return found.elsewhere.empty()
             ? Status::ok()
             : Status{Code::kUnsupported, "Core ML would not run " + path.string() +
                                              " on the Neural Engine: " + found.elsewhere};
}

class CoreMlProductGraph final : public ProductGraph {
 public:
  Status load(const ProductGraphSpec& spec) {
    MLModelConfiguration* config = [[MLModelConfiguration alloc] init];
    config.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    if (auto st = check_placement(spec.path, config); !st.is_ok()) {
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
      // Core ML may ignore the backing and return its own array; output() would then be stale.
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

}  // namespace sydrix::backends::ane
