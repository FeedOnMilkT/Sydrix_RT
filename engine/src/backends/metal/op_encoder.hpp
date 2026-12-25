#pragma once

#include <Metal/Metal.hpp>
#include <cstdint>

#include "backends/metal/command_log.hpp"

namespace sydrix::backends::metal {

// What an op may do with the encoder it gets from CommandStream::begin(), under Metal's names. The
// encoder itself, its barriers and its end belong to the stream.
class OpEncoder {
 public:
  explicit OpEncoder(CommandLog* log) : log_(log) {}
  void start(MTL::ComputeCommandEncoder* enc) { enc_ = enc; }

  void setBuffer(const MTL::Buffer* buffer, NS::UInteger offset, NS::UInteger index) {
    enc_->setBuffer(buffer, offset, index);
  }
  void setBytes(const void* bytes, NS::UInteger length, NS::UInteger index) {
    enc_->setBytes(bytes, length, index);
  }
  void setThreadgroupMemoryLength(NS::UInteger length, NS::UInteger index) {
    enc_->setThreadgroupMemoryLength(length, index);
  }
  void setComputePipelineState(const MTL::ComputePipelineState* pso) {
    enc_->setComputePipelineState(pso);
    pso_ = pso;
  }
  void dispatchThreadgroups(MTL::Size groups, MTL::Size threads) {
    enc_->dispatchThreadgroups(groups, threads);
    if (log_ != nullptr) {
      log_->dispatch(pso_, "groups", groups, threads);
    }
  }
  void dispatchThreadgroups(const MTL::Buffer* groups, NS::UInteger offset, MTL::Size threads) {
    enc_->dispatchThreadgroups(groups, offset, threads);
    if (log_ != nullptr) {
      log_->dispatch_indirect(pso_, threads);
    }
  }
  void dispatchThreads(MTL::Size grid, MTL::Size threads) {
    enc_->dispatchThreads(grid, threads);
    if (log_ != nullptr) {
      log_->dispatch(pso_, "threads", grid, threads);
    }
  }
  // For tests.
  [[nodiscard]] MTL::ComputeCommandEncoder* raw() const { return enc_; }

 private:
  CommandLog* log_;
  MTL::ComputeCommandEncoder* enc_ = nullptr;
  const MTL::ComputePipelineState* pso_ = nullptr;
};

}  // namespace sydrix::backends::metal
