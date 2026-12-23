#include "backends/metal/op_profiler.hpp"

#include <algorithm>
#include <span>
#include <utility>

#include "core/clock.hpp"

namespace sydrix::backends::metal {

namespace {

// Metal caps a counter sample buffer at 32 KiB = 4096 timestamps, two per op.
constexpr uint32_t kBufferOps = 2048;
// A pass of two chunks through 28 layers of a mixture of experts has more ops than one buffer
// holds.
constexpr uint32_t kBuffers = 4;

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
  auto samples = gpu.new_timestamp_buffer(2 * kBufferOps);
  if (!samples.is_ok()) {
    return samples.status();
  }
  std::unique_ptr<OpProfiler> self(new OpProfiler());
  self->gpu_ = &gpu;
  self->samples_.push_back(std::move(samples.value()));
  return self;
}

MTL::ComputePassDescriptor* OpProfiler::begin(const std::string& op, uint64_t bytes,
                                              uint64_t flops) {
  const size_t buffer = pending_.size() / kBufferOps;
  if (buffer == samples_.size() && buffer < kBuffers) {
    if (auto more = gpu_->new_timestamp_buffer(2 * kBufferOps); more.is_ok()) {
      samples_.push_back(std::move(more.value()));
    }
  }
  if (buffer >= samples_.size()) {
    ++dropped_;
    return nullptr;
  }
  const NS::UInteger first = 2 * (pending_.size() % kBufferOps);
  pending_.push_back({op, bytes, flops});
  auto* pass = MTL::ComputePassDescriptor::computePassDescriptor();
  auto* attachment = pass->sampleBufferAttachments()->object(0);
  attachment->setSampleBuffer(samples_[buffer].get());
  attachment->setStartOfEncoderSampleIndex(first);
  attachment->setEndOfEncoderSampleIndex(first + 1);
  return pass;
}

void OpProfiler::resolve() {
  const double offset = trace_ != nullptr ? gpu_to_monotonic(gpu_->device()) : 0.0;
  for (size_t from = 0; from < pending_.size(); from += kBufferOps) {
    const auto ops =
        std::span(pending_).subspan(from, std::min<size_t>(kBufferOps, pending_.size() - from));
    auto* data = samples_[from / kBufferOps]->resolveCounterRange(NS::Range(0, 2 * ops.size()));
    if (data == nullptr) {
      dropped_ += ops.size();
      continue;
    }
    const auto* t = static_cast<const MTL::CounterResultTimestamp*>(data->bytes());
    for (size_t i = 0; i < ops.size(); ++i) {
      add(ops[i], t[2 * i].timestamp, t[2 * i + 1].timestamp, offset);
    }
  }
  pending_.clear();
}

void OpProfiler::add(const Pending& p, uint64_t start, uint64_t end, double offset) {
  if (start == MTL::CounterErrorValue || end == MTL::CounterErrorValue || end < start) {
    ++dropped_;
    return;
  }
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

void OpProfiler::reset() {
  totals_.clear();
  pending_.clear();
  dropped_ = 0;
}

}  // namespace sydrix::backends::metal
