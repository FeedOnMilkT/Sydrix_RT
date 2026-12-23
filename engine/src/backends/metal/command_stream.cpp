#include "backends/metal/command_stream.hpp"

#include <cstring>
#include <span>
#include <string>
#include <utility>

#include "core/clock.hpp"

namespace sydrix::backends::metal {

namespace {

// Checks the command buffers (all waited for, in commit order) and adds their GPU timing.
Status reap(std::span<MTL::CommandBuffer* const> cbs, GpuTiming& timing,
            core::Trace* trace = nullptr) {
  Status err_status = Status::ok();
  double prev_end = 0.0;
  const double offset = trace != nullptr ? core::uptime_to_monotonic() : 0.0;
  for (size_t i = 0; i < cbs.size(); ++i) {
    auto* cb = cbs[i];
    ++timing.cb_count;
    if (cb->status() != MTL::CommandBufferStatusCompleted) {
      std::string detail = "forward command buffer failed";
      if (auto* err = cb->error(); err != nullptr) {
        if (err->code() == MTL::CommandBufferErrorTimeout) {
          timing.impacting_interactivity = true;
        }
        if (auto* desc = err->localizedDescription(); desc != nullptr && desc->utf8String()) {
          const char* text = desc->utf8String();
          if (std::strstr(text, "Impacting Interactivity") != nullptr ||
              std::strstr(text, "ImpactingInteractivity") != nullptr) {
            timing.impacting_interactivity = true;
          }
          detail += ": ";
          detail += text;
        }
      }
      if (err_status.is_ok()) {
        err_status = Status(Code::kDevice, std::move(detail));
      }
      continue;
    }
    const double start = cb->GPUStartTime();
    const double end = cb->GPUEndTime();
    const double dur = end >= start ? (end - start) : 0.0;
    timing.gpu_seconds += dur;
    timing.max_cb_gpu_seconds = std::max(timing.max_cb_gpu_seconds, dur);
    if (i > 0 && prev_end > 0.0 && start > prev_end) {
      timing.cb_gap_seconds += (start - prev_end);
    }
    prev_end = end;
    if (trace != nullptr) {
      trace->add({core::TraceUnit::kGpu, "command_buffer", start + offset, end + offset});
    }
  }
  return err_status;
}

}  // namespace

CommandStream::~CommandStream() {
  if (enc_ != nullptr) {  // abandoned by an error path: end it so Metal can release it
    enc_->endEncoding();
  }
}

MTL::ComputeCommandEncoder* CommandStream::begin(const char* op, uint64_t bytes, uint64_t flops) {
  if (cmd_ == nullptr) {
    cmd_ = queue_->commandBuffer();
  }
  if (profiler_ == nullptr) {
    if (enc_ == nullptr && samples_ != nullptr) {
      auto* pass = MTL::ComputePassDescriptor::computePassDescriptor();
      auto* attachment = pass->sampleBufferAttachments()->object(0);
      // Past the end of the buffer an encoder goes untimed and counts as waiting.
      if (2 * (encoders_ + 1) <= samples_->sampleCount()) {
        attachment->setSampleBuffer(samples_);
        attachment->setStartOfEncoderSampleIndex(2 * encoders_);
        attachment->setEndOfEncoderSampleIndex(2 * encoders_ + 1);
        ++encoders_;
      }
      enc_ = cmd_->computeCommandEncoder(pass);
    } else if (enc_ == nullptr) {
      enc_ = cmd_->computeCommandEncoder();
    }
    return enc_;
  }
  if (enc_ != nullptr) {
    enc_->endEncoding();
  }
  auto* pass = profiler_->begin(op, bytes, flops);
  enc_ = pass != nullptr ? cmd_->computeCommandEncoder(pass) : cmd_->computeCommandEncoder();
  return enc_;
}

void CommandStream::end_encoder() {
  if (enc_ != nullptr) {
    enc_->endEncoding();
    enc_ = nullptr;
  }
  if (cmd_ == nullptr) {
    cmd_ = queue_->commandBuffer();
  }
}

void CommandStream::signal(const MTL::Event* event, uint64_t value) {
  end_encoder();
  cmd_->encodeSignalEvent(event, value);
  // The last slot stays free, as in split_point(); past that the pass is only slower.
  if (committed_count_ + 1 < kMaxPassCbs) {
    commit_current();
  }
}

void CommandStream::wait_for(const MTL::Event* event, uint64_t value) {
  end_encoder();
  cmd_->encodeWait(event, value);
}

void CommandStream::commit_current() {
  if (cmd_ == nullptr) {
    return;
  }
  end_encoder();
  cmd_->commit();
  committed_[committed_count_++] = cmd_;
  cmd_ = nullptr;
  layers_in_cb_ = 0;
}

void CommandStream::split_point() {
  // The last slot stays free for the command buffer that sync() or submit() ends.
  if (layers_per_cb_ == 0 || cmd_ == nullptr || committed_count_ + 1 >= kMaxPassCbs) {
    return;
  }
  if (++layers_in_cb_ >= layers_per_cb_) {
    commit_current();
  }
}

Status CommandStream::sync() {
  commit_current();
  if (committed_count_ == 0) {
    return Status::ok();
  }
  // The command buffers of a queue execute in FIFO order: waiting for the last one is enough.
  committed_[committed_count_ - 1]->waitUntilCompleted();
  Status status = reap({committed_, committed_count_}, timing_);
  committed_count_ = 0;
  if (profiler_ != nullptr) {
    profiler_->resolve();
  } else if (samples_ != nullptr && status.is_ok()) {
    timing_.event_wait_seconds = std::max(0.0, timing_.gpu_seconds - encoder_seconds());
  }
  return status;
}

double CommandStream::encoder_seconds() const {
  const auto* data = samples_->resolveCounterRange(NS::Range(0, 2ULL * encoders_));
  if (data == nullptr) {
    return timing_.gpu_seconds;  // unknown: no waiting is claimed
  }
  const auto* t =
      static_cast<const MTL::CounterResultTimestamp*>(const_cast<NS::Data*>(data)->bytes());
  double total = 0.0;
  for (uint32_t i = 0; i < encoders_; ++i) {
    const uint64_t from = t[2 * i].timestamp;
    const uint64_t to = t[2 * i + 1].timestamp;
    if (from != MTL::CounterErrorValue && to != MTL::CounterErrorValue && to > from) {
      total += static_cast<double>(to - from) * 1e-9;
    }
  }
  return total;
}

void CommandStream::submit(PendingCbs& out) {
  commit_current();
  for (uint32_t i = 0; i < committed_count_; ++i) {
    out.owned[i] = NS::RetainPtr(committed_[i]);  // the caller's autorelease pool will drain
    out.raw[i] = committed_[i];
  }
  out.count = committed_count_;
  committed_count_ = 0;
}

Status CommandStream::wait(PendingCbs& pending, GpuTiming& timing, core::Trace* trace) {
  if (pending.count == 0) {
    return Status::ok();
  }
  pending.raw[pending.count - 1]->waitUntilCompleted();
  Status status = reap({pending.raw, pending.count}, timing, trace);
  for (uint32_t i = 0; i < pending.count; ++i) {
    pending.owned[i].reset();
    pending.raw[i] = nullptr;
  }
  pending.count = 0;
  return status;
}

}  // namespace sydrix::backends::metal
