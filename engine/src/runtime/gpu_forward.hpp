#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "backends/metal/command_stream.hpp"
#include "backends/metal/kernels.hpp"
#include "backends/metal/metal_device.hpp"
#include "backends/metal/ops.hpp"
#include "backends/metal/weight_views.hpp"
#include "core/status.hpp"
#include "runtime/ane_products.hpp"
#include "runtime/execution_plan.hpp"
#include "runtime/state_layout.hpp"

namespace sydrix::runtime {

// Debug/test hook: receives intermediate activations (f32, row-major) after the GPU has finished
// them. Names follow the golden dumps: "embd", "layers.{i}.attn_out", "layers.{i}.ffn_out",
// "layers.{i}.out", "output_norm"; a layer without a mixer or without an FFN has no "attn_out" or
// "ffn_out". Every tap point ends the command buffer and waits for it.
class ForwardTap {
 public:
  virtual ~ForwardTap() = default;
  virtual void on_tensor(std::string_view name, const float* data, uint32_t rows,
                         uint32_t width) = 0;
  // After the "ffn_out" of a mixture: the experts that every token went to, [rows, per_token] ids
  // below `experts`.
  virtual void on_routes(std::span<const uint32_t> /*chosen*/, uint32_t /*per_token*/,
                         uint32_t /*experts*/) {}
};

// Token slots of a pipelined generate(): step i samples into slot i % kGenSlots and its forward
// embeds from there, so the two steps in flight never share a slot. A slot is kGenSlotWords int32
// wide: word 0 is the token (room for the several tokens a speculative step may accept).
inline constexpr uint32_t kGenSlots = 2;
inline constexpr uint32_t kGenSlotWords = 4;

// The state of a layer's Blocks: the buffer, and where in it each of them keeps what.
struct LayerState {
  MTL::Buffer* buffer = nullptr;  // null when neither keeps any
  LayerStateLayout layout;
};

// Where a pass finds the recurrent state of the tokens before it, and where it leaves its own. A
// slot holds that of all layers after some number of tokens; as long as nothing writes to it, a
// session can go back there. At position 0 `in` is not read.
struct CarrySlots {
  uint32_t in = 0;
  uint32_t out = 0;
};

// What a session has for ExecutionPlan::draft_head, and nothing (all null) without one or without
// drafts.
struct DraftHeadState {
  MTL::Buffer* tokens = nullptr;  // int32 [draft_rows]: those after the rows it is run for
  MTL::Buffer* hidden = nullptr;  // f32 [draft_rows, hidden]: what it is told of the tokens before
  MTL::Buffer* in = nullptr;      // matmul input [draft_rows, 2 * hidden]
  MTL::Buffer* x = nullptr;       // residual [draft_rows, hidden]
  MTL::Buffer* logits = nullptr;  // f32 [DraftHead::vocab]
  LayerState layer;
};

// Per-session GPU buffers, all allocated once by StatePool. What outlives the work on one chunk in
// a layer holds the rows of a whole pass (pass_rows = kPassChunks * max_rows), the other
// activations those of one chunk; logits hold max_logit_rows rows of vocab_size.
struct GpuState {
  MTL::Buffer* tokens = nullptr;  // int32 [pass_rows]
  MTL::Buffer* x = nullptr;       // residual [pass_rows, hidden]
  MTL::Buffer* xn = nullptr;      // normed [max_rows, hidden]
  // Output of the Block that ran last, which the next norm adds to x. It holds the rows of the
  // whole pass because the chunks of a pass take turns: what one of them has not added yet must
  // survive the turn of the other.
  MTL::Buffer* block_out = nullptr;  // [pass_rows, hidden]
  MTL::Buffer* scratch = nullptr;    // Block scratch, what the plan asks for
  MTL::Buffer* logits = nullptr;     // [max_logit_rows, vocab]
  // [max(kGenSlots, draft_rows), vocab]: take turns with logits row 0
  MTL::Buffer* logits_alt = nullptr;
  MTL::Buffer* gen_tokens = nullptr;      // int32 [kGenSlots * kGenSlotWords]: sampled tokens
  MTL::Buffer* sample_scratch = nullptr;  // SdxCand [SDX_SAMPLE_GROUPS * SDX_SAMPLE_MAX_K]
  MTL::Buffer* rope_inv_freq = nullptr;   // f32, runtime::rope_inv_freq()
  // With draft_rows > 1 only:
  MTL::Buffer* kept = nullptr;         // [draft_rows] of every Block that keeps rows (LayerPlan)
  MTL::Buffer* draft_index = nullptr;  // of DraftIndex; the GPU does not use it
  DraftHeadState draft_head;
  std::span<const LayerState> layer_state;  // per layer
  uint32_t max_ctx = 0;   // positions a pass may reach, at least the context of the session
  uint32_t max_rows = 0;  // of one chunk
  uint32_t max_logit_rows = 0;
  uint32_t draft_rows = 1;  // of a pass with drafts
};

enum class Logits : uint8_t { kNone, kLast, kAll };

// Asks whether somebody still wants what is being computed; the default is always wanted. After a
// no it stays with that.
class GoOn {
 public:
  GoOn() = default;
  GoOn(bool (*fn)(void* user), void* user) : fn_(fn), user_(user) {}

  [[nodiscard]] bool ask() {
    said_no_ = said_no_ || (fn_ != nullptr && !fn_(user_));
    return !said_no_;
  }
  [[nodiscard]] bool said_no() const { return said_no_; }

 private:
  bool (*fn_)(void*) = nullptr;
  void* user_ = nullptr;
  bool said_no_ = false;
};

// How one GpuForward::run() call executes; only `products` changes the results.
struct RunOptions {
  Logits logits = Logits::kLast;
  CarrySlots carry;
  ForwardTap* tap = nullptr;   // disables command buffer splitting
  uint32_t layers_per_cb = 0;  // commit every N layers (0 = one command buffer)
  backends::metal::OpProfiler* profiler = nullptr;
  // Has the Neural Engine compute matrix products, for chunks that run at the same time (ADR-015).
  // The results differ slightly (f16).
  AneProducts* products = nullptr;
  uint32_t product_set = 0;  // which of its sets of graphs
  // With products: rows per chunk, 0 = all in one. While the Neural Engine works for one chunk, the
  // GPU goes on with the other. A tap needs a single chunk.
  uint32_t chunk_rows = 0;
  // With products, a pass takes seconds and is encoded while it runs: asked before every layer, and
  // a no ends the pass with an error. A pass of the GPU alone is all encoded before it starts.
  GoOn* go_on = nullptr;
};

// One step of generate(): draw a token from `logits_in` on the GPU, then run that token.
struct SampledStep {
  backends::metal::BufView logits_in;   // the row the token is drawn from
  backends::metal::BufView token_slot;  // the draw is written here (word 0) and embedded from here
  backends::metal::BufView logits_out;  // receives the logits of the drawn token (row 0)
  SdxSampleParams sample;
  CarrySlots carry;
};

// One pass of generate() with drafts (ADR-025). Its parts, each of which can be missing: bring the
// recurrent state back to where the pass before was right; run tokens; draw one from each row of
// logits. The other way around than SampledStep, so that the CPU knows the next token as soon as
// this one has been run, and what to guess after it.
struct DraftPass {
  // The pass at `pos0` that `carry` was for has left its rows in GpuState::kept, and only the first
  // `rows` count: carry.out becomes the state after them. 0 rows: it stays as it is.
  struct Rewind {
    CarrySlots carry;
    uint32_t pos0 = 0;
    uint32_t rows = 0;
  };
  Rewind rewind;
  // Before the pass runs its tokens, the draft head guesses all but the first of them and writes
  // them there. It takes one step for the first `rows` rows of the pass before, whose residuals are
  // still in GpuState::x, with the tokens after each of them in DraftHeadState::tokens; then one
  // for every further guess, from what it made of the one before. `pos0`: tokens that it has run
  // for.
  struct Head {
    uint32_t rows = 0;  // 0: it guesses nothing
    uint32_t pos0 = 0;
  };
  Head head;
  backends::metal::BufView tokens;  // int32 [rows]
  uint32_t rows = 0;                // GpuState::draft_rows at most
  uint32_t pos0 = 0;
  CarrySlots carry;
  backends::metal::BufView logits;         // f32 [rows, vocab]; what is drawn from without rows
  backends::metal::BufView drawn;          // int32 [draws.size()]
  std::span<const SdxSampleParams> draws;  // for the first rows of `logits`
};

// Runs the ExecutionPlan on the GPU: embedding, then per layer its mixer and its FFN, whichever it
// has, each as { x += what the Block before left; norm; Block }, then the output head. Model
// structure lives in the Blocks, kernels and launch geometry in MetalOps. Immutable after
// creation, so sessions share it.
class GpuForward {
 public:
  static Result<std::unique_ptr<GpuForward>> create(backends::metal::MetalDevice& gpu,
                                                    const ExecutionPlan& plan,
                                                    backends::metal::WeightSource weights,
                                                    const format::Schedule& schedule);

  // Runs `rows` tokens (already written to state.tokens) at positions pos0 ... and writes the
  // wanted logits to state.logits: of the last token to row 0, or of every token (rows must then
  // be <= max_logit_rows). Blocks until the GPU is done; adds the pass to `timing`.
  Status run(const GpuState& state, uint32_t rows, uint32_t pos0, const RunOptions& options,
             backends::metal::GpuTiming& timing) const;

  // One single-token step with GPU sampling in front, committed without waiting: `out` takes the
  // command buffers. The step reads its token from the GPU, so it may be submitted while the step
  // that produced `step.logits_in` is still running (command buffers of a queue run in order).
  // layers_per_cb as in RunOptions. Pair with CommandStream::wait() in an AutoreleaseScope.
  Status submit_sampled(const GpuState& state, const SampledStep& step, uint32_t pos0,
                        uint32_t layers_per_cb, backends::metal::PendingCbs& out) const;

  // The same for a pass with drafts. It may be submitted while the one before it is still running
  // if that one draws the token that it runs.
  Status submit(const GpuState& state, const DraftPass& pass, uint32_t layers_per_cb,
                backends::metal::PendingCbs& out) const;

  // What it runs with: the given schedule, completed by the defaults.
  [[nodiscard]] const format::Schedule& schedule() const { return schedule_; }
  // How long passes of one chunk take; empty if calibration has not measured it.
  [[nodiscard]] std::span<const format::PassTime> prefill_times() const { return prefill_times_; }
  // What calibration can try for this model (format::ScheduleReader::trials()).
  [[nodiscard]] const nlohmann::json& trials() const { return trials_; }

 private:
  GpuForward(backends::metal::MetalDevice& gpu, const ExecutionPlan& plan,
             backends::metal::WeightSource weights, const backends::metal::Kernels& kernels)
      : gpu_(gpu), plan_(plan), weights_(weights), kernels_(kernels) {}

  // run() with RunOptions::products: every chunk on a queue of its own.
  Status run_lanes(const GpuState& s, uint32_t rows, uint32_t pos0, const RunOptions& options,
                   backends::metal::GpuTiming& timing) const;
  class Lane;  // the encoding of one chunk of a pass
  // What all chunks of a pass have in common.
  struct PassIo {
    uint32_t pos0 = 0;
    CarrySlots carry;
    backends::metal::BufView tokens;  // int32 [rows]
    backends::metal::BufView logits;  // the wanted rows
    bool keeps = false;               // what replay() needs, in GpuState::kept
  };

  // Encodes DraftPass::head.
  void encode_guesses(backends::metal::CommandStream& stream, backends::metal::MetalOps& ops,
                      const GpuState& s, const DraftPass& pass) const;
  // Encodes a whole pass as one chunk. The caller ends the stream; only a tap syncs it in between.
  Status encode(backends::metal::CommandStream& stream, backends::metal::MetalOps& ops,
                const GpuState& s, uint32_t rows, const PassIo& pass,
                const RunOptions& options) const;

  backends::metal::MetalDevice& gpu_;
  const ExecutionPlan& plan_;
  backends::metal::WeightSource weights_;
  backends::metal::Kernels kernels_;
  uint32_t side_by_side_ = 0;  // StreamOptions::side_by_side
  std::vector<format::PassTime> prefill_times_;
  format::Schedule schedule_;
  nlohmann::json trials_;
  // For passes that are encoded apart; null when the GPU cannot time encoders. Nobody reads it, so
  // sessions can share it.
  NS::SharedPtr<MTL::CounterSampleBuffer> encoder_samples_;
};

}  // namespace sydrix::runtime
