#pragma once

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>

#include "core/status.hpp"

namespace sydrix::backends::metal {

class CommandLog;

// RAII autorelease pool for metal-cpp calls that return autoreleased objects.
class AutoreleaseScope {
 public:
  AutoreleaseScope() : pool_(NS::AutoreleasePool::alloc()->init()) {}
  ~AutoreleaseScope() { pool_->release(); }
  AutoreleaseScope(const AutoreleaseScope&) = delete;
  AutoreleaseScope& operator=(const AutoreleaseScope&) = delete;

 private:
  NS::AutoreleasePool* pool_;
};

// Command buffers of the queue that may be unfinished at a time; opening one more blocks. A pass
// split with the Neural Engine is encoded completely before the same thread lets the GPU go on, so
// it must fit as a whole, next to a pass that is still running. Metal's default is 64.
inline constexpr uint32_t kMaxOpenCbs = 1024;

// Owns the GPU device, its command queue and (optionally) the engine's metallib.
class MetalDevice {
 public:
  static Result<MetalDevice*> create(const std::string& metallib_path);
  ~MetalDevice() = default;
  MetalDevice(const MetalDevice&) = delete;
  MetalDevice& operator=(const MetalDevice&) = delete;

  [[nodiscard]] std::string name() const;
  [[nodiscard]] uint64_t recommended_working_set_bytes() const;
  // Whether the engine's kernels can run here. kUnsupported without the metallib, and on a GPU
  // without simdgroup matrices: before the M1, and the "Apple Paravirtual device" of virtual
  // machines.
  [[nodiscard]] Status runs_kernels() const;

  [[nodiscard]] MTL::Device* device() const { return device_.get(); }
  [[nodiscard]] MTL::CommandQueue* queue() const { return queue_.get(); }
  [[nodiscard]] uint64_t max_buffer_bytes() const { return device_->maxBufferLength(); }
  // Bytes of every Metal allocation of this process on the device (buffers, pipelines, heaps),
  // what the MemoryLedger is checked against in tests.
  [[nodiscard]] uint64_t current_allocated_bytes() const { return device_->currentAllocatedSize(); }

  // Compute pipeline for kernel `name` from the engine metallib, created once and cached.
  // The returned pointer stays valid for the lifetime of this device.
  Result<MTL::ComputePipelineState*> pipeline(const std::string& name) {
    return pipeline(name, {});
  }
  // Same with uint function constants (SDX_FC_*); every combination is its own pipeline.
  struct Constant {
    uint32_t index = 0;
    uint32_t value = 0;
  };
  Result<MTL::ComputePipelineState*> pipeline(const std::string& name,
                                              std::span<const Constant> constants);
  // Its name with the constants it was made with, as "k_gemv_q4_0:3=64"; "?" if it is not from
  // here. Slow: for logs and tests.
  [[nodiscard]] std::string pipeline_name(const MTL::ComputePipelineState* pso) const;
  [[nodiscard]] size_t pipelines() const { return pipelines_.size(); }

  // Forward passes write what they encode into it; null (the default): nowhere.
  void set_command_log(CommandLog* log) { command_log_ = log; }
  [[nodiscard]] CommandLog* command_log() const { return command_log_; }

  // Shared-storage buffer (CPU and GPU see the same memory). kOutOfMemory on failure.
  Result<NS::SharedPtr<MTL::Buffer>> new_buffer(uint64_t bytes);

  // Wraps page-aligned host memory (e.g. an mmap) without copying; the memory must outlive the
  // buffer and must not be freed by Metal.
  Result<NS::SharedPtr<MTL::Buffer>> wrap_host_memory(const void* data, uint64_t bytes);

  // Room for `count` GPU timestamps taken at encoder boundaries. kUnsupported when the device
  // cannot do that (Apple GPUs can).
  Result<NS::SharedPtr<MTL::CounterSampleBuffer>> new_timestamp_buffer(uint32_t count);

  // Runs k_add_f32 from engine/shaders/common/k_selftest.metal and verifies the output.
  Status selftest();

 private:
  MetalDevice() = default;

  NS::SharedPtr<MTL::Device> device_;
  NS::SharedPtr<MTL::CommandQueue> queue_;
  NS::SharedPtr<MTL::Library> library_;
  std::string library_error_;
  std::unordered_map<std::string, NS::SharedPtr<MTL::ComputePipelineState>> pipelines_;
  CommandLog* command_log_ = nullptr;
};

}  // namespace sydrix::backends::metal
