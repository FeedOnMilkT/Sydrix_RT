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

Interleaver::~Interleaver() {
  close(0);
  close(1);
}

Interleaver::Turn Interleaver::new_turn() {
  Turn t{.used = 0, .place = ++places_};
  for (auto& cb : t.cbs) {
    cb = queue_->commandBuffer();
    cb->enqueue();
  }
  return t;
}

void Interleaver::start_turn(uint32_t stream) {
  if (taken_[stream] != count_[stream]) {
    current_[stream] = reserved_[stream][taken_[stream]++];
    return;
  }
  while (true) {
    const uint32_t turn = turn_;
    turn_ = places_ + 1 < lead_ ? 0 : 1 - turn;
    if (turn == stream) {
      current_[stream] = new_turn();
      return;
    }
    if (!closed_[turn] && count_[turn] != kMaxPassCbs) {
      reserved_[turn][count_[turn]++] = new_turn();
    }
  }
}

MTL::CommandBuffer* Interleaver::next(uint32_t stream) {
  if (current_[stream].used == kTurnCbs) {
    start_turn(stream);
  }
  return current_[stream].cbs[current_[stream].used++];
}

void Interleaver::end_turn(uint32_t stream) {
  for (Turn& t = current_[stream]; t.used != kTurnCbs; ++t.used) {
    t.cbs[t.used]->commit();  // empty
  }
}

void Interleaver::skip_to(uint32_t stream, uint32_t place) {
  while (taken_[stream] != count_[stream] && reserved_[stream][taken_[stream]].place < place) {
    start_turn(stream);
    end_turn(stream);
  }
}

void Interleaver::close(uint32_t stream) {
  closed_[stream] = true;
  end_turn(stream);
  while (taken_[stream] != count_[stream]) {
    start_turn(stream);
    end_turn(stream);
  }
}

CommandStream::CommandStream(MTL::CommandQueue* queue, const StreamOptions& options)
    : queue_(queue),
      o_(options),
      overlaps_(options.encoding == Encoding::kApart ||
                (options.encoding == Encoding::kJoined && options.side_by_side)),
      apart_(options.encoding == Encoding::kShared ||
             (options.encoding == Encoding::kApart && options.samples != nullptr)),
      waits_(options.encoding != Encoding::kApart && options.samples != nullptr),
      op_(options.log) {}

CommandStream::~CommandStream() {
  if (enc_ != nullptr) {  // abandoned by an error path: end it so Metal can release it
    enc_->endEncoding();
  }
}

void CommandStream::new_encoder(MTL::ComputePassDescriptor* pass) {
  const auto type = overlaps_ ? MTL::DispatchTypeConcurrent : MTL::DispatchTypeSerial;
  if (pass != nullptr) {
    pass->setDispatchType(type);
    enc_ = cmd_->computeCommandEncoder(pass);
  } else {
    enc_ = cmd_->computeCommandEncoder(type);
  }
  if (o_.log != nullptr) {
    o_.log->encoder(o_.index, type, pass != nullptr);
  }
}

OpEncoder* CommandStream::begin(const char* op, uint64_t bytes, uint64_t flops, bool beside) {
  if (cmd_ == nullptr) {
    cmd_ = open();
  }
  if (enc_ != nullptr && (o_.profiler != nullptr || (apart_ && !beside))) {
    enc_->endEncoding();
    enc_ = nullptr;
  }
  const bool joins = enc_ != nullptr;
  if (!joins) {
    new_encoder(o_.profiler != nullptr ? o_.profiler->begin(op, bytes, flops) : timed());
  } else if (!beside && overlaps_) {
    enc_->memoryBarrier(MTL::BarrierScopeBuffers);
  }
  if (o_.log != nullptr) {
    o_.log->op(o_.index, op, joins && beside);
  }
  op_.start(enc_);
  return &op_;
}

MTL::ComputePassDescriptor* CommandStream::timed() {
  if (o_.samples == nullptr) {
    return nullptr;
  }
  auto* pass = MTL::ComputePassDescriptor::computePassDescriptor();
  auto* attachment = pass->sampleBufferAttachments()->object(0);
  // Past the end of the buffer an encoder goes untimed and counts as waiting.
  const auto room = static_cast<uint32_t>(o_.samples->sampleCount() / 2);
  if (!waits_ && encoders_ == room) {
    encoders_ = 0;
  }
  if (encoders_ < room) {
    attachment->setSampleBuffer(o_.samples);
    attachment->setStartOfEncoderSampleIndex(2 * encoders_);
    attachment->setEndOfEncoderSampleIndex(2 * encoders_ + 1);
    ++encoders_;
  }
  return pass;
}

MTL::CommandBuffer* CommandStream::open() {
  return o_.order != nullptr ? o_.order->next(o_.index) : queue_->commandBuffer();
}

void CommandStream::end_encoder() {
  if (enc_ != nullptr) {
    enc_->endEncoding();
    enc_ = nullptr;
  }
  if (cmd_ == nullptr) {
    cmd_ = open();
  }
}

void CommandStream::yield() {
  if (o_.order != nullptr) {
    commit_current();
    o_.order->end_turn(o_.index);
    note("end of turn");
  }
}

void CommandStream::start_after(uint32_t place) {
  if (o_.order != nullptr && o_.order->place(o_.index) < place) {
    yield();
    o_.order->skip_to(o_.index, place);
  }
}

void CommandStream::signal(const MTL::Event* event, uint64_t value) {
  end_encoder();
  cmd_->encodeSignalEvent(event, value);
  note("signal");
  // The last slot stays free, as in split_point(); past that the pass is only slower.
  if (committed_count_ + 1 < kMaxPassCbs) {
    commit_current();
  }
}

void CommandStream::wait_for(const MTL::Event* event, uint64_t value) {
  end_encoder();
  cmd_->encodeWait(event, value);
  note("wait");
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
  note("commit");
}

void CommandStream::split_point() {
  // The last slot stays free for the command buffer that sync() or submit() ends.
  if (o_.layers_per_cb == 0 || cmd_ == nullptr || committed_count_ + 1 >= kMaxPassCbs) {
    return;
  }
  if (++layers_in_cb_ >= o_.layers_per_cb) {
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
  if (o_.profiler != nullptr) {
    if (o_.order == nullptr) {  // else the other stream's ops may still be running
      o_.profiler->resolve();
    }
  } else if (waits_ && status.is_ok()) {
    timing_.event_wait_seconds = std::max(0.0, timing_.gpu_seconds - encoder_seconds());
  }
  return status;
}

void CommandStream::busy_intervals(std::vector<std::pair<uint64_t, uint64_t>>& out) const {
  const auto* data = o_.samples != nullptr && encoders_ != 0
                         ? o_.samples->resolveCounterRange(NS::Range(0, 2ULL * encoders_))
                         : nullptr;
  if (data == nullptr) {
    return;
  }
  const auto* t =
      static_cast<const MTL::CounterResultTimestamp*>(const_cast<NS::Data*>(data)->bytes());
  for (uint32_t i = 0; i < encoders_; ++i) {
    const uint64_t from = t[2 * i].timestamp;
    const uint64_t to = t[2 * i + 1].timestamp;
    if (from != MTL::CounterErrorValue && to != MTL::CounterErrorValue && to > from) {
      out.emplace_back(from, to);
    }
  }
}

double CommandStream::encoder_seconds() const {
  const auto* data = o_.samples->resolveCounterRange(NS::Range(0, 2ULL * encoders_));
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
