#pragma once

#include <algorithm>
#include <cstdint>

#include "backends/metal/metal_device.hpp"
#include "backends/metal/op_profiler.hpp"
#include "core/status.hpp"
#include "core/trace.hpp"

namespace sydrix::backends::metal {

// GPU timing and watchdog observations of finished command buffers (ADR-007 ⑤).
struct GpuTiming {
  double gpu_seconds = 0.0;         // from start to end of every command buffer
  double event_wait_seconds = 0.0;  // part of it spent waiting for the Neural Engine
  double max_cb_gpu_seconds = 0.0;
  double cb_gap_seconds = 0.0;  // idle time between consecutive command buffers of one pass
  uint32_t cb_count = 0;
  bool impacting_interactivity = false;

  void add(const GpuTiming& o) {
    gpu_seconds += o.gpu_seconds;
    event_wait_seconds += o.event_wait_seconds;
    max_cb_gpu_seconds = std::max(max_cb_gpu_seconds, o.max_cb_gpu_seconds);
    cb_gap_seconds += o.cb_gap_seconds;
    cb_count += o.cb_count;
    impacting_interactivity = impacting_interactivity || o.impacting_interactivity;
  }
};

// Most command buffers one pass is split into; the last one takes whatever is left.
inline constexpr uint32_t kMaxPassCbs = 256;
static_assert(kMaxPassCbs * 2 <= kMaxOpenCbs);

// Command buffers of one pass that were committed without waiting (CommandStream::submit()).
// Fixed size, so a pipeline of them never allocates; reset by CommandStream::wait().
struct PendingCbs {
  NS::SharedPtr<MTL::CommandBuffer> owned[kMaxPassCbs];
  MTL::CommandBuffer* raw[kMaxPassCbs] = {};  // owned[i].get()
  uint32_t count = 0;
};

// The command buffers of one forward pass: opens them lazily, splits the pass at layer boundaries
// and ends it by waiting (sync) or not (submit). Lives on the stack for one pass, inside an
// AutoreleaseScope, because Metal hands out autoreleased command buffers.
class CommandStream {
 public:
  // `layers_per_cb`: commit a command buffer after every N split_point() calls (0 = never).
  explicit CommandStream(MTL::CommandQueue* queue, uint32_t layers_per_cb = 0,
                         OpProfiler* profiler = nullptr)
      : queue_(queue), layers_per_cb_(layers_per_cb), profiler_(profiler) {}
  ~CommandStream();
  CommandStream(const CommandStream&) = delete;
  CommandStream& operator=(const CommandStream&) = delete;

  // Encoder for the next op, valid until the next call on this object. `bytes`: weights / state
  // the op reads, `flops`: of a matrix product; both for the profiler.
  MTL::ComputeCommandEncoder* begin(const char* op, uint64_t bytes = 0, uint64_t flops = 0);

  // Layer-boundary split hook (ADR-007 ⑤): commits the current command buffer without waiting
  // once `layers_per_cb` layers have been encoded, so the GPU can interleave WindowServer work.
  void split_point();

  // Hand-overs to the CPU inside a pass, which must commit() before it serves them. signal() sets
  // `event` to `value` once the commands encoded before it have finished; commands encoded after
  // wait_for() start once `event` has reached `value`. signal() also ends the command buffer: the
  // CPU sees a signal from the middle of one only when the work after it is done too.
  void signal(const MTL::Event* event, uint64_t value);
  void wait_for(const MTL::Event* event, uint64_t value);
  // Has sync() fill GpuTiming::event_wait_seconds: the time of the command buffers in which no
  // encoder ran. Every encoder writes its start and end to `samples`, two per encoder; call it
  // before the first one. A profiler, which times every op, wins over it.
  void time_waits(MTL::CounterSampleBuffer* samples) { samples_ = samples; }
  // Commits what is encoded without waiting; sync() still waits for it.
  void commit() { commit_current(); }

  // Ends the current command buffer and waits for every committed one (no-op when nothing is
  // encoded). Needed before the CPU reads results.
  Status sync();
  // Like sync() without the wait: commits what is encoded and hands every command buffer of this
  // pass to `out` (replacing its contents). Pair with wait() once the results are needed.
  void submit(PendingCbs& out);
  // Waits for the command buffers of one submit() and adds their timing to `timing`; empties
  // `pending`. Needs an AutoreleaseScope for the error path. `trace` gets one event per command
  // buffer.
  static Status wait(PendingCbs& pending, GpuTiming& timing, core::Trace* trace = nullptr);

  // Every command buffer synced so far.
  [[nodiscard]] const GpuTiming& timing() const { return timing_; }

 private:
  void end_encoder();
  void commit_current();
  [[nodiscard]] double encoder_seconds() const;

  MTL::CommandQueue* queue_;
  uint32_t layers_per_cb_;
  OpProfiler* profiler_;
  uint32_t layers_in_cb_ = 0;
  MTL::CommandBuffer* cmd_ = nullptr;  // autoreleased; the caller holds an AutoreleaseScope
  MTL::ComputeCommandEncoder* enc_ = nullptr;
  MTL::CommandBuffer* committed_[kMaxPassCbs] = {};
  uint32_t committed_count_ = 0;
  GpuTiming timing_;
  MTL::CounterSampleBuffer* samples_ = nullptr;
  uint32_t encoders_ = 0;  // timed in samples_
};

}  // namespace sydrix::backends::metal
