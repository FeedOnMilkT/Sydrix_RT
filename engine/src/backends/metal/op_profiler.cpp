#include "backends/metal/op_profiler.hpp"

#include <algorithm>
#include <utility>

#include "core/clock.hpp"

namespace sydrix::backends::metal {

namespace {

// Metal caps a counter sample buffer at 32 KiB = 4096 timestamps, two per op.
constexpr uint32_t kMaxOps = 2048;

// What to add to a GPU timestamp (in seconds) to get core::monotonic_seconds().
double gpu_to_monotonic(MTL::Device* device) {
  MTL::Timestamp cpu = 0;
  MTL::Timestamp gpu = 0;
  const double before = core::monotonic_seconds();
  device->sampleTimestamps(&cpu, &gpu);
  return (before + core::monotonic_seconds()) / 2 - static_cast<double>(gpu) * 1e-9;
}

}  // namespace

Result<std::unique_ptr<OpProfiler>> OpProfiler::create(MetalDevice& gpu) {
  auto samples = gpu.new_timestamp_buffer(2 * kMaxOps);
  if (!samples.is_ok()) {
    return samples.status();
  }
  std::unique_ptr<OpProfiler> self(new OpProfiler());
  self->device_ = gpu.device();
  self->samples_ = std::move(samples.value());
  return self;
}

MTL::ComputePassDescriptor* OpProfiler::begin(const std::string& op, uint64_t bytes,
                                              uint64_t flops) {
  if (pending_.size() >= kMaxOps) {
    ++dropped_;
    return nullptr;
  }
  const NS::UInteger first = 2 * pending_.size();
  pending_.push_back({op, bytes, flops});
  auto* pass = MTL::ComputePassDescriptor::computePassDescriptor();
  auto* attachment = pass->sampleBufferAttachments()->object(0);
  attachment->setSampleBuffer(samples_.get());
  attachment->setStartOfEncoderSampleIndex(first);
  attachment->setEndOfEncoderSampleIndex(first + 1);
  return pass;
}

void OpProfiler::resolve() {
  if (pending_.empty()) {
    return;
  }
  auto* data = samples_->resolveCounterRange(NS::Range(0, 2 * pending_.size()));
  if (data == nullptr) {
    dropped_ += pending_.size();
    pending_.clear();
    return;
  }
  const auto* t = static_cast<const MTL::CounterResultTimestamp*>(data->bytes());
  const double offset = trace_ != nullptr ? gpu_to_monotonic(device_) : 0.0;
  for (size_t i = 0; i < pending_.size(); ++i) {
    const uint64_t start = t[2 * i].timestamp;
    const uint64_t end = t[2 * i + 1].timestamp;
    if (start == MTL::CounterErrorValue || end == MTL::CounterErrorValue || end < start) {
      ++dropped_;
      continue;
    }
    const auto& p = pending_[i];
    auto it = std::find_if(totals_.begin(), totals_.end(),
                           [&](const Total& total) { return total.op == p.op; });
    if (it == totals_.end()) {
      it = totals_.insert(totals_.end(), Total{.op = p.op});
    }
    it->seconds += static_cast<double>(end - start) * 1e-9;  // ns on Apple GPUs
    it->bytes += p.bytes;
    it->flops += p.flops;
    it->count += 1;
    if (trace_ != nullptr) {
      trace_->add({core::TraceUnit::kGpu, p.op, static_cast<double>(start) * 1e-9 + offset,
                   static_cast<double>(end) * 1e-9 + offset, p.bytes, p.flops});
    }
  }
  pending_.clear();
}

void OpProfiler::reset() {
  totals_.clear();
  pending_.clear();
  dropped_ = 0;
}

}  // namespace sydrix::backends::metal
