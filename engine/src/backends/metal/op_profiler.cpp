#include "backends/metal/op_profiler.hpp"

#include <algorithm>

namespace sydrix::backends::metal {

namespace {

// Metal caps a counter sample buffer at 32 KiB = 4096 timestamps, two per op.
constexpr uint32_t kMaxOps = 2048;

}  // namespace

Result<std::unique_ptr<OpProfiler>> OpProfiler::create(MetalDevice& gpu) {
  AutoreleaseScope pool;
  auto* device = gpu.device();
  if (!device->supportsCounterSampling(MTL::CounterSamplingPointAtStageBoundary)) {
    return Status(Code::kUnsupported, "GPU cannot sample timestamps at encoder boundaries");
  }
  MTL::CounterSet* timestamps = nullptr;
  auto* sets = device->counterSets();
  for (NS::UInteger i = 0; sets != nullptr && i < sets->count(); ++i) {
    auto* set = sets->object<MTL::CounterSet>(i);
    if (set->name()->isEqualToString(MTL::CommonCounterSetTimestamp)) {
      timestamps = set;
    }
  }
  if (timestamps == nullptr) {
    return Status(Code::kUnsupported, "GPU has no timestamp counter set");
  }
  auto desc = NS::TransferPtr(MTL::CounterSampleBufferDescriptor::alloc()->init());
  desc->setCounterSet(timestamps);
  desc->setStorageMode(MTL::StorageModeShared);
  desc->setSampleCount(2 * static_cast<NS::UInteger>(kMaxOps));
  NS::Error* error = nullptr;
  std::unique_ptr<OpProfiler> self(new OpProfiler());
  self->samples_ = NS::TransferPtr(device->newCounterSampleBuffer(desc.get(), &error));
  if (!self->samples_) {
    return Status(Code::kDevice, "cannot create a counter sample buffer");
  }
  return self;
}

MTL::ComputePassDescriptor* OpProfiler::begin(const std::string& op, uint64_t bytes) {
  if (pending_.size() >= kMaxOps) {
    ++dropped_;
    return nullptr;
  }
  const NS::UInteger first = 2 * pending_.size();
  pending_.push_back({op, bytes});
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
    it->count += 1;
  }
  pending_.clear();
}

void OpProfiler::reset() {
  totals_.clear();
  pending_.clear();
  dropped_ = 0;
}

}  // namespace sydrix::backends::metal
