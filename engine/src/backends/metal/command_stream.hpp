#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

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
inline constexpr uint32_t kMaxPassCbs = 512;
static_assert(kMaxPassCbs * 2 <= kMaxOpenCbs);

// Command buffers of one pass that were committed without waiting (CommandStream::submit()).
// Fixed size, so a pipeline of them never allocates; reset by CommandStream::wait().
struct PendingCbs {
  NS::SharedPtr<MTL::CommandBuffer> owned[kMaxPassCbs];
  MTL::CommandBuffer* raw[kMaxPassCbs] = {};  // owned[i].get()
  uint32_t count = 0;
};

// The order of the command buffers of two streams on one queue: they take turns. The GPU runs what
// is ready of one queue for as long as there is anything, so with a queue for each stream short
// work that the Neural Engine is waiting for would come last.
class Interleaver {
 public:
  // The second stream's turns begin after `lead` of the first one's.
  Interleaver(MTL::CommandQueue* queue, uint32_t lead) : queue_(queue), lead_(lead) {}
  ~Interleaver();
  Interleaver(const Interleaver&) = delete;
  Interleaver& operator=(const Interleaver&) = delete;

  // The next command buffer of a stream (0 or 1), at its place in the queue: of its turn, or of its
  // next one if that is over or has no more.
  MTL::CommandBuffer* next(uint32_t stream);
  void end_turn(uint32_t stream);
  // The place in the queue of the stream's current turn. A stream whose next commands have to come
  // after such a place in the other one has to end turns that are not.
  [[nodiscard]] uint32_t place(uint32_t stream) const { return current_[stream].place; }
  void skip_to(uint32_t stream, uint32_t place);
  // The stream needs no more command buffers.
  void close(uint32_t stream);

 private:
  static constexpr uint32_t kTurnCbs = 2;  // room for a signal() in a turn
  struct Turn {
    MTL::CommandBuffer* cbs[kTurnCbs] = {};
    uint32_t used = kTurnCbs;
    uint32_t place = 0;
  };
  Turn new_turn();
  void start_turn(uint32_t stream);

  MTL::CommandQueue* queue_;
  const uint32_t lead_;
  Turn current_[2];
  Turn reserved_[2][kMaxPassCbs];  // enqueued while the other stream was encoding
  uint32_t taken_[2] = {};
  uint32_t count_[2] = {};
  bool closed_[2] = {};
  uint32_t turn_ = 0;
  uint32_t places_ = 0;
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
  // Stream number `index` of two. Every op gets an encoder of its own, as after keep_apart(); call
  // that or time_waits() too.
  CommandStream(MTL::CommandQueue* queue, Interleaver* order, uint32_t index, OpProfiler* profiler)
      : queue_(queue),
        layers_per_cb_(0),
        profiler_(profiler),
        order_(order),
        index_(index),
        encoder_per_op_(true) {}
  ~CommandStream();
  CommandStream(const CommandStream&) = delete;
  CommandStream& operator=(const CommandStream&) = delete;

  // Encoder for the next op, valid until the next call on this object. `bytes`: weights / state
  // the op reads, `flops`: of a matrix product; both for the profiler. The op starts when those
  // before it have finished, unless it runs `beside` the last one because neither reads what the
  // other writes. The dispatches of one op run in any order, and at the same time.
  MTL::ComputeCommandEncoder* begin(const char* op, uint64_t bytes = 0, uint64_t flops = 0,
                                    bool beside = false);

  // Layer-boundary split hook (ADR-007 ⑤): commits the current command buffer without waiting
  // once `layers_per_cb` layers have been encoded, so the GPU can interleave WindowServer work.
  void split_point();

  // Of two streams: ends the turn. The other one's next commands go before what follows.
  void yield();
  // Of two streams: the place of the current turn in their common order, and a condition for what
  // follows: to come after the other one's turn at `place`.
  [[nodiscard]] uint32_t place() const { return order_ != nullptr ? order_->place(index_) : 0; }
  void start_after(uint32_t place);

  // Hand-overs to the CPU inside a pass, which must commit() before it serves them. signal() sets
  // `event` to `value` once the commands encoded before it have finished; commands encoded after
  // wait_for() start once `event` has reached `value`. signal() also ends the command buffer: the
  // CPU sees a signal from the middle of one only when the work after it is done too.
  void signal(const MTL::Event* event, uint64_t value);
  void wait_for(const MTL::Event* event, uint64_t value);
  // Has sync() fill GpuTiming::event_wait_seconds: the time of the command buffers in which no
  // encoder ran. Every encoder writes its start and end to `samples`, two per encoder; call it
  // before the first one. A profiler, which times every op, wins over it.
  void time_waits(MTL::CounterSampleBuffer* samples) {
    samples_ = samples;
    waits_ = samples != nullptr;
  }
  // Stops the driver from running the ops of a command buffer as one, for which it locks memory
  // that no account of the process shows: for Mellum2.1-12B 150 MiB, and 900 MiB with two streams
  // (macOS 27.3, ADR-016). Every op gets an encoder of its own, and is timed, because the driver
  // joins encoders that are not; the times are of no use, `samples` is written over and over. For
  // passes of many tokens: it costs a few microseconds per op, 6% of a step of one token. Call it
  // before the first op.
  void keep_apart(MTL::CounterSampleBuffer* samples) {
    samples_ = samples;
    encoder_per_op_ = samples != nullptr;
  }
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

  // Appends when each encoder ran (GPU clock, ns), after sync(), if time_waits() was called.
  void busy_intervals(std::vector<std::pair<uint64_t, uint64_t>>& out) const;
  // Every command buffer synced so far.
  [[nodiscard]] const GpuTiming& timing() const { return timing_; }

 private:
  MTL::CommandBuffer* open();
  void end_encoder();
  MTL::ComputeCommandEncoder* new_encoder(MTL::ComputePassDescriptor* pass);
  void commit_current();
  [[nodiscard]] double encoder_seconds() const;

  MTL::CommandQueue* queue_;
  uint32_t layers_per_cb_;
  OpProfiler* profiler_;
  Interleaver* order_ = nullptr;
  uint32_t index_ = 0;
  bool encoder_per_op_ = false;
  uint32_t layers_in_cb_ = 0;
  MTL::CommandBuffer* cmd_ = nullptr;  // autoreleased; the caller holds an AutoreleaseScope
  MTL::ComputeCommandEncoder* enc_ = nullptr;
  MTL::CommandBuffer* committed_[kMaxPassCbs] = {};
  uint32_t committed_count_ = 0;
  GpuTiming timing_;
  MTL::CounterSampleBuffer* samples_ = nullptr;
  bool waits_ = false;     // samples_ also count for GpuTiming::event_wait_seconds
  uint32_t encoders_ = 0;  // timed in samples_
};

}  // namespace sydrix::backends::metal
