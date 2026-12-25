#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include "backends/metal/command_log.hpp"
#include "backends/metal/metal_device.hpp"
#include "backends/metal/op_encoder.hpp"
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

// How the ops of a pass become encoders. What the pass is decides it, never what an op would like:
// it is chosen where the pass is started (GpuForward) and holds for all of its ops. The one thing
// about it that models differ in, StreamOptions::side_by_side, is in the schedule of each, so what
// one model needs cannot change how another one runs (ADR-024).
enum class Encoding : uint8_t {
  // The ops of a command buffer share an encoder. For passes of a few tokens: an encoder per op
  // costs a few microseconds, 6% of a step of one token.
  kJoined,
  // Every op has an encoder of its own. Otherwise the driver runs a command buffer as one, for
  // which
  // it locks memory that no account of the process shows: for Mellum2.1-12B 150 MiB, and 900 MiB
  // with two streams (macOS 27.3, ADR-016). It also joins encoders that are not timed.
  kApart,
  // As kApart, and the dispatches of an op run one after the other. For passes that the Neural
  // Engine has a part in: it waits for short work of the GPU (unpacked weights), which only gets in
  // when a large op leaves a gap. Without gaps Mellum2.1-12B took 5% longer for a conversation.
  kShared,
};

struct StreamOptions {
  Encoding encoding = Encoding::kJoined;
  // For kJoined: ops that may run `beside` each other do, which takes a barrier before all others.
  // Otherwise the GPU does one after the other by itself, which costs less than the barriers.
  bool side_by_side = false;
  uint32_t layers_per_cb =
      0;  // commit a command buffer after every N split_point() calls, 0: never
  // Every encoder writes its start and end here, two samples each; null if the GPU cannot time
  // encoders, and kApart is then kJoined. With kApart the times are of no use and written over and
  // over. Otherwise sync() fills GpuTiming::event_wait_seconds from them: the time of the command
  // buffers in which no encoder ran. A profiler, which times every op, wins over it.
  MTL::CounterSampleBuffer* samples = nullptr;
  OpProfiler* profiler = nullptr;
  // Stream number `index` of two that take turns.
  Interleaver* order = nullptr;
  uint32_t index = 0;
  CommandLog* log = nullptr;  // is told everything that is encoded
};

// The command buffers of one forward pass: opens them lazily, splits the pass at layer boundaries
// and ends it by waiting (sync) or not (submit). Lives on the stack for one pass, inside an
// AutoreleaseScope, because Metal hands out autoreleased command buffers.
class CommandStream {
 public:
  explicit CommandStream(MTL::CommandQueue* queue, const StreamOptions& options = {});
  ~CommandStream();
  CommandStream(const CommandStream&) = delete;
  CommandStream& operator=(const CommandStream&) = delete;

  // Encoder for the next op, valid until the next call on this object. `bytes`: weights / state
  // the op reads, `flops`: of a matrix product; both for the profiler. The op starts when those
  // before it have finished, unless it may run `beside` the last one because neither reads what the
  // other writes. The dispatches of one op must not depend on each other: whether they overlap is
  // up to the Encoding.
  OpEncoder* begin(const char* op, uint64_t bytes = 0, uint64_t flops = 0, bool beside = false);

  // Layer-boundary split hook (ADR-007 ⑤): commits the current command buffer without waiting
  // once StreamOptions::layers_per_cb layers have been encoded, so the GPU can interleave
  // WindowServer work.
  void split_point();

  // Of two streams: ends the turn. The other one's next commands go before what follows.
  void yield();
  // Of two streams: the place of the current turn in their common order, and a condition for what
  // follows: to come after the other one's turn at `place`.
  [[nodiscard]] uint32_t place() const {
    return o_.order != nullptr ? o_.order->place(o_.index) : 0;
  }
  void start_after(uint32_t place);

  // Hand-overs to the CPU inside a pass, which must commit() before it serves them. signal() sets
  // `event` to `value` once the commands encoded before it have finished; commands encoded after
  // wait_for() start once `event` has reached `value`. signal() also ends the command buffer: the
  // CPU sees a signal from the middle of one only when the work after it is done too.
  void signal(const MTL::Event* event, uint64_t value);
  void wait_for(const MTL::Event* event, uint64_t value);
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

  // Appends when each encoder ran (GPU clock, ns), after sync(), if they were timed.
  void busy_intervals(std::vector<std::pair<uint64_t, uint64_t>>& out) const;
  // Every command buffer synced so far.
  [[nodiscard]] const GpuTiming& timing() const { return timing_; }

 private:
  MTL::CommandBuffer* open();
  void end_encoder();
  void new_encoder(MTL::ComputePassDescriptor* pass);
  // The pass descriptor of an encoder that is timed in samples_, or null.
  MTL::ComputePassDescriptor* timed();
  void commit_current();
  void note(const char* event) const {
    if (o_.log != nullptr) {
      o_.log->event(o_.index, event);
    }
  }
  [[nodiscard]] double encoder_seconds() const;

  MTL::CommandQueue* queue_;
  const StreamOptions o_;
  const bool overlaps_;  // dispatches of an encoder, unless there is a barrier between them
  const bool apart_;     // an encoder for each op
  const bool waits_;     // the samples count for GpuTiming::event_wait_seconds
  uint32_t layers_in_cb_ = 0;
  MTL::CommandBuffer* cmd_ = nullptr;  // autoreleased; the caller holds an AutoreleaseScope
  MTL::ComputeCommandEncoder* enc_ = nullptr;
  OpEncoder op_;  // writes to enc_
  MTL::CommandBuffer* committed_[kMaxPassCbs] = {};
  uint32_t committed_count_ = 0;
  GpuTiming timing_;
  uint32_t encoders_ = 0;  // timed in the samples
};

}  // namespace sydrix::backends::metal
