#pragma once

#include <cstdint>
#include <string>

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include "core/status.hpp"

namespace sydrix::backends::metal {

// Owns the GPU device, its command queue and (optionally) the engine's metallib.
class MetalDevice {
 public:
  static Result<MetalDevice*> create(const std::string& metallib_path);
  ~MetalDevice() = default;
  MetalDevice(const MetalDevice&) = delete;
  MetalDevice& operator=(const MetalDevice&) = delete;

  [[nodiscard]] std::string name() const;
  [[nodiscard]] uint64_t recommended_working_set_bytes() const;
  [[nodiscard]] bool has_library() const { return library_.get() != nullptr; }

  // Runs k_add_f32 from engine/shaders/common/k_selftest.metal and verifies the output.
  Status selftest();

 private:
  MetalDevice() = default;

  NS::SharedPtr<MTL::Device> device_;
  NS::SharedPtr<MTL::CommandQueue> queue_;
  NS::SharedPtr<MTL::Library> library_;
  std::string library_error_;
};

}  // namespace sydrix::backends::metal
