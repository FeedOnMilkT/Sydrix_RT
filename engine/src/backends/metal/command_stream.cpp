#include "backends/metal/command_stream.hpp"

#include <cstring>
#include <span>
#include <string>
#include <utility>

namespace sydrix::backends::metal {

namespace {

// Checks the command buffers (all waited for, in commit order) and adds their GPU timing.
Status reap(std::span<MTL::CommandBuffer* const> cbs, GpuTiming& timing) {
  Status err_status = Status::ok();
  double prev_end = 0.0;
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
  }
  return err_status;
}

}  // namespace

CommandStream::~CommandStream() {
  if (enc_ != nullptr) {  // abandoned by an error path: end it so Metal can release it
    enc_->endEncoding();
  }
}

MTL::ComputeCommandEncoder* CommandStream::begin(const char* op, uint64_t bytes) {
  if (cmd_ == nullptr) {
    cmd_ = queue_->commandBuffer();
  }
  if (profiler_ == nullptr) {
    if (enc_ == nullptr) {
      enc_ = cmd_->computeCommandEncoder();
    }
    return enc_;
  }
  if (enc_ != nullptr) {
    enc_->endEncoding();
  }
  auto* pass = profiler_->begin(op, bytes);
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
  }
  return status;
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

Status CommandStream::wait(PendingCbs& pending, GpuTiming& timing) {
  if (pending.count == 0) {
    return Status::ok();
  }
  pending.raw[pending.count - 1]->waitUntilCompleted();
  Status status = reap({pending.raw, pending.count}, timing);
  for (uint32_t i = 0; i < pending.count; ++i) {
    pending.owned[i].reset();
    pending.raw[i] = nullptr;
  }
  pending.count = 0;
  return status;
}

}  // namespace sydrix::backends::metal
