#include "backends/metal/metal_device.hpp"

#include <cmath>
#include <filesystem>
#include <vector>

#include "common/sdx_shared.h"

namespace sydrix::backends::metal {

namespace {

std::string describe(const NS::Error* error) {
  if (error == nullptr || error->localizedDescription() == nullptr) {
    return "unknown Metal error";
  }
  return error->localizedDescription()->utf8String();
}

}  // namespace

Result<MetalDevice*> MetalDevice::create(const std::string& metallib_path) {
  AutoreleaseScope pool;
  auto* self = new MetalDevice();
  self->device_ = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
  if (!self->device_) {
    delete self;
    return Status(Code::kDevice, "no Metal device available");
  }
  self->queue_ = NS::TransferPtr(self->device_->newCommandQueue());
  if (!self->queue_) {
    delete self;
    return Status(Code::kDevice, "cannot create Metal command queue");
  }

  // A missing metallib is not fatal at this stage: the runtime still reports device info.
  if (!metallib_path.empty() && std::filesystem::exists(metallib_path)) {
    NS::Error* error = nullptr;
    auto* path = NS::String::string(metallib_path.c_str(), NS::UTF8StringEncoding);
    self->library_ = NS::TransferPtr(self->device_->newLibrary(path, &error));
    if (!self->library_) {
      self->library_error_ = describe(error);
    }
  } else {
    self->library_error_ = "metallib not found: " + metallib_path;
  }
  return self;
}

std::string MetalDevice::name() const {
  return device_->name() != nullptr ? device_->name()->utf8String() : "unknown";
}

uint64_t MetalDevice::recommended_working_set_bytes() const {
  return device_->recommendedMaxWorkingSetSize();
}

Result<MTL::ComputePipelineState*> MetalDevice::pipeline(const std::string& name,
                                                         std::span<const Constant> constants) {
  std::string key = name;
  for (const auto& c : constants) {
    key += ":" + std::to_string(c.index) + "=" + std::to_string(c.value);
  }
  if (const auto it = pipelines_.find(key); it != pipelines_.end()) {
    return it->second.get();
  }
  if (!library_) {
    return Status(Code::kUnsupported, "GPU kernels unavailable: " + library_error_);
  }
  AutoreleaseScope pool;
  NS::Error* error = nullptr;
  auto* ns_name = NS::String::string(name.c_str(), NS::UTF8StringEncoding);
  NS::SharedPtr<MTL::Function> fn;
  if (constants.empty()) {
    fn = NS::TransferPtr(library_->newFunction(ns_name));
  } else {
    auto values = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
    for (const auto& c : constants) {
      values->setConstantValue(&c.value, MTL::DataTypeUInt, c.index);
    }
    fn = NS::TransferPtr(library_->newFunction(ns_name, values.get(), &error));
  }
  if (!fn) {
    return Status(Code::kInternal, "kernel " + name + " missing from metallib");
  }
  auto pso = NS::TransferPtr(device_->newComputePipelineState(fn.get(), &error));
  if (!pso) {
    return Status(Code::kDevice, "pipeline " + name + ": " + describe(error));
  }
  auto* raw = pso.get();
  pipelines_.emplace(std::move(key), std::move(pso));
  return raw;
}

Result<NS::SharedPtr<MTL::Buffer>> MetalDevice::new_buffer(uint64_t bytes) {
  auto buf =
      NS::TransferPtr(device_->newBuffer(bytes == 0 ? 16 : bytes, MTL::ResourceStorageModeShared));
  if (!buf) {
    return Status(Code::kOutOfMemory,
                  "cannot allocate a GPU buffer of " + std::to_string(bytes) + " bytes");
  }
  return buf;
}

Result<NS::SharedPtr<MTL::Buffer>> MetalDevice::wrap_host_memory(const void* data, uint64_t bytes) {
  if (bytes > device_->maxBufferLength()) {
    return Status(Code::kUnsupported,
                  "weights (" + std::to_string(bytes) + " bytes) exceed the largest Metal buffer");
  }
  auto buf = NS::TransferPtr(
      device_->newBuffer(const_cast<void*>(data), bytes, MTL::ResourceStorageModeShared, nullptr));
  if (!buf) {
    return Status(Code::kDevice, "cannot wrap mapped weights in a Metal buffer");
  }
  return buf;
}

Status MetalDevice::selftest() {
  if (!library_) {
    return Status(Code::kUnsupported, "GPU selftest unavailable: " + library_error_);
  }
  AutoreleaseScope pool;
  NS::Error* error = nullptr;
  auto fn = NS::TransferPtr(
      library_->newFunction(NS::String::string("k_add_f32", NS::UTF8StringEncoding)));
  if (!fn) {
    return Status(Code::kInternal, "k_add_f32 missing from metallib");
  }
  auto pso = NS::TransferPtr(device_->newComputePipelineState(fn.get(), &error));
  if (!pso) {
    return Status(Code::kDevice, "pipeline creation failed: " + describe(error));
  }

  constexpr uint32_t kN = 4096;
  std::vector<float> a(kN);
  std::vector<float> b(kN);
  for (uint32_t i = 0; i < kN; ++i) {
    a[i] = static_cast<float>(i);
    b[i] = 0.5F * static_cast<float>(i);
  }
  const auto bytes = kN * sizeof(float);
  auto buf_a = NS::TransferPtr(device_->newBuffer(a.data(), bytes, MTL::ResourceStorageModeShared));
  auto buf_b = NS::TransferPtr(device_->newBuffer(b.data(), bytes, MTL::ResourceStorageModeShared));
  auto buf_out = NS::TransferPtr(device_->newBuffer(bytes, MTL::ResourceStorageModeShared));
  SdxAddParams params{kN};

  auto* cmd = queue_->commandBuffer();
  auto* enc = cmd->computeCommandEncoder();
  enc->setComputePipelineState(pso.get());
  enc->setBuffer(buf_a.get(), 0, 0);
  enc->setBuffer(buf_b.get(), 0, 1);
  enc->setBuffer(buf_out.get(), 0, 2);
  enc->setBytes(&params, sizeof(params), 3);
  const auto width = pso->threadExecutionWidth();
  enc->dispatchThreads(MTL::Size(kN, 1, 1), MTL::Size(width, 1, 1));
  enc->endEncoding();
  cmd->commit();
  cmd->waitUntilCompleted();
  if (cmd->status() != MTL::CommandBufferStatusCompleted) {
    return Status(Code::kDevice, "selftest command buffer failed");
  }

  const auto* out = static_cast<const float*>(buf_out->contents());
  for (uint32_t i = 0; i < kN; ++i) {
    if (std::fabs(out[i] - (a[i] + b[i])) > 1e-6F) {
      return Status(Code::kInternal, "selftest mismatch at index " + std::to_string(i));
    }
  }
  return Status::ok();
}

}  // namespace sydrix::backends::metal
