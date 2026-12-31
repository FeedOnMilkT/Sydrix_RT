#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>

#include "core/status.hpp"
#include "core/trace.hpp"
#include "runtime/carry_book.hpp"
#include "runtime/drafts.hpp"
#include "runtime/gpu_forward.hpp"
#include "runtime/gpu_pacer.hpp"
#include "runtime/model.hpp"
#include "runtime/state_pool.hpp"
#include "sampling/sampler.hpp"

namespace sydrix::runtime {

enum class KvDtype : uint8_t { kDefault = 0, kF16 = 1, kQ8 = 2 };

struct SessionOptions {
  uint32_t max_context = 0;  // 0 = min(context_length, what the memory budget allows)
  KvDtype kv_dtype = KvDtype::kDefault;
  bool allow_clamp_context = false;  // clamp max_context to fit with a warning (ADR-007 ③)
  uint32_t max_chunk = 0;       // tokens per prefill chunk, 0 = what suits the model (internal)
  uint32_t max_logit_rows = 1;  // >1 only for teacher-forced evaluation (internal)
  uint32_t rewind = StatePool::kRewind;  // see StatePool::Shape (internal)
  // generate() guesses the next tokens and checks them several at a time (ADR-025), if the model
  // can. What comes out is the same but for rounding.
  bool drafts = false;
  // The Neural Engine's small errors never touch so many first tokens of a context. All later ones
  // attend to them more than to any others, and the prefix cache hands them on to every other
  // conversation, which begin alike: with a chat template's first 3 tokens from a shared pass,
  // Mellum answered later questions wrong that it knows on the GPU alone. Unset: as many as the
  // model's calibration says (internal).
  std::optional<uint32_t> exact_first_tokens;

  // The StatePool these options ask for, before it is fitted to memory.
  [[nodiscard]] StatePool::Shape pool_shape(const ExecutionPlan& plan) const {
    const uint32_t rows = max_chunk != 0 ? max_chunk : plan.prefill_rows;
    StatePool::Shape shape{max_context, std::max(rows, max_logit_rows), max_logit_rows, rewind};
    shape.draft_rows = drafts ? plan.draft_rows : 1;
    return shape;
  }
};

// Why Session::generate() returned. Values match sdx_finish_reason in the C ABI.
enum class FinishReason : uint8_t {
  kMaxTokens = 0,       // max_tokens tokens were accepted
  kStopToken = 1,       // the last accepted token is in the stop set
  kContextFull = 2,     // the next token would exceed max_context
  kCallbackStop = 3,    // the callback asked to stop
  kMemoryPressure = 4,  // the watchdog reached L3 (or the state was already released)
  kRefused = 5,         // the callback refused the token that was drawn last
};

struct GenerateOptions {
  sampling::SamplingParams sampling;
  uint32_t max_tokens = std::numeric_limits<uint32_t>::max();
  std::span<const int32_t> stop_tokens;  // generation ends after one of these is accepted
  // Which tokens may come first, as in Session::decode(); empty: any.
  std::span<const uint32_t> first_mask;
};

struct GenerateResult {
  uint32_t n_tokens = 0;  // tokens accepted: appended to the history, stop token included
  FinishReason reason = FinishReason::kMaxTokens;
  // Diagnostics: steps the GPU ran past the end and the engine threw away (0 or 1 with two steps
  // in flight; always 0 on the CPU sampler path).
  uint32_t discarded_steps = 0;
};

// What came of the drafts of a session.
struct DraftStats {
  uint64_t passes = 0;  // forward passes of generate() with drafts turned on
  uint64_t tried = 0;   // tokens that were guessed
  uint64_t right = 0;
  uint64_t head_tried = 0;  // by the draft head; the others are from the context
  uint64_t head_right = 0;
};

// What a callback says about a token.
enum class Verdict : uint8_t {
  kGoOn = 0,
  kStop = 1,    // accepted, and the last one
  kRefuse = 2,  // not accepted: as if it had never been drawn. Ends generation too
};

// Non-owning reference to a callable `Verdict(int32_t token)`, or `bool(int32_t token)` with
// true = go on and false = stop, so that handing one to generate() never allocates. The callable
// must outlive the call and must not use the session.
class TokenCallback {
 public:
  TokenCallback() = default;
  TokenCallback(Verdict (*fn)(void* user, int32_t token), void* user) : fn_(fn), user_(user) {}
  template <typename F>
    requires(!std::is_same_v<std::remove_cvref_t<F>, TokenCallback> &&
             (std::is_invocable_r_v<bool, std::remove_reference_t<F>&, int32_t> ||
              std::is_invocable_r_v<Verdict, std::remove_reference_t<F>&, int32_t>))
  TokenCallback(F&& f)  // NOLINT(google-explicit-constructor)
      : fn_([](void* user, int32_t token) {
          const auto says = (*static_cast<std::remove_reference_t<F>*>(user))(token);
          if constexpr (std::is_same_v<std::remove_cv_t<decltype(says)>, Verdict>) {
            return says;
          } else {
            return says ? Verdict::kGoOn : Verdict::kStop;
          }
        }),
        user_(const_cast<void*>(static_cast<const void*>(std::addressof(f)))) {}

  [[nodiscard]] Verdict operator()(int32_t token) const {
    return fn_ == nullptr ? Verdict::kGoOn : fn_(user_, token);
  }

 private:
  Verdict (*fn_)(void*, int32_t) = nullptr;
  void* user_ = nullptr;
};

// One conversation's state: token history, KV cache and pending logits (c-abi.md §4.3).
// Not thread-safe; one thread at a time.
class Session {
 public:
  using LogitsFn = std::function<void(size_t first_token, uint32_t rows, const float* logits)>;

  static Result<std::unique_ptr<Session>> create(Model& model, const SessionOptions& options);
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  // kContextFull leaves the session unchanged; kInvalidArgument for out-of-vocab ids. Once `go_on`
  // says no, the tokens of the passes that are done are in the session and the others are not; as
  // after truncate(), the next draw computes the logits of the last one.
  Status prefill(std::span<const int32_t> tokens, GoOn go_on = {});

  // Teacher-forced evaluation: like prefill, but computes logits for every token and hands them
  // to `fn` chunk by chunk (needs max_logit_rows > 1 for efficiency).
  Status prefill_all_logits(std::span<const int32_t> tokens, const LogitsFn& fn);

  // Samples one token from the pending logits, appends it and runs its forward pass.
  Result<int32_t> decode(const sampling::SamplingParams& params, std::span<const uint32_t> mask);

  // Generates up to options.max_tokens tokens: each is drawn from the pending logits, handed to
  // `on_token`, and appended to the history. Ends at a stop token, a full context, a stop request
  // from the callback, memory pressure (L3: the state is released) or max_tokens; `result` says
  // how many tokens were accepted and why it ended, also when the status is an error.
  //
  // It also ends when the callback refuses a token (ADR-022). That one is not accepted, and the
  // next is drawn from the same logits as it was: the caller goes on with a `first_mask`. This
  // repeats no work in the pipeline, but for the first refusal in a session with recurrent state.
  //
  // Afterwards history, KV cache and pending logits are exactly what n_tokens decode() calls
  // would have left. Greedy and temperature + top_k <= 64 sampling run on the GPU, two steps in
  // flight: step t + 1 is encoded and committed before step t has finished, reading the token
  // step t drew on the GPU. A step that was already running when generation ended is discarded.
  // Anything else (top_k outside [1, 64] with temperature > 0, a repetition penalty, a tap or
  // profiler attached) runs one synchronous step at a time through the CPU sampler.
  //
  // With SessionOptions::drafts the GPU path guesses tokens where the text repeats itself, runs
  // them together with the next one, and keeps those that it would have drawn anyway (ADR-025).
  Status generate(const GenerateOptions& options, TokenCallback on_token, GenerateResult& result);

  // Goes back to the first `keep_tokens` tokens and returns how many it kept. That is none if a
  // layer that reads a window of the context has overwritten what the next token would read
  // (ADR-016); it never is within StatePool::kRewind tokens of the most the session held. A
  // recurrent state goes back to the nearest place before where it was kept (ADR-018), such as the
  // end of the last prompt. In both cases the caller passes the tokens in between to prefill().
  Result<size_t> truncate(size_t keep_tokens);
  // What truncate() would keep.
  [[nodiscard]] size_t kept(size_t keep_tokens) const;
  // The state of tokens as bytes, so that it can outlive the session (ADR-009). A policy-free copy:
  // when, where and how much is the caller's business.
  struct StateInfo {
    uint64_t bytes_per_token = 0;
    uint64_t layout_id = 0;  // changes whenever the exported bytes mean something else
    // The next token needs the state of this many tokens before it whole; 0: always is.
    uint32_t window = 0;
    // Recurrent state, which is not made of tokens (ADR-018): to go on after n tokens takes that of
    // export_carry(n) as well. 0: the model has none.
    uint64_t carry_bytes = 0;
  };
  [[nodiscard]] StateInfo state_info() const;
  // Copies the state of tokens [first, first + n) to `dst` (n * bytes_per_token bytes). False: some
  // of it has been overwritten in layers that read a window of the context, and is zero in `dst`.
  // Tokens more than such a window later can do without.
  Result<bool> export_state(size_t first, size_t n, std::span<std::byte> dst) const;
  // Appends `tokens`, whose state export_state() wrote for exactly this many tokens at this
  // position, and what it returned. No forward pass runs, so no logits are pending afterwards, as
  // after truncate(). While what the next token reads is not whole, the session can only import
  // more or be truncated.
  Status import_state(std::span<const int32_t> tokens, std::span<const std::byte> src,
                      bool whole = true);
  // Copies bytes [offset, offset + dst.size()) of the recurrent state after the first `n` tokens,
  // which the session must still have: kept(n) == n.
  Status export_carry(size_t n, uint64_t offset, std::span<std::byte> dst) const;
  // The same bytes of the state after the tokens that the session holds, from the first piece to
  // the last. Until the last is there, the session can only be truncated or import more; whatever
  // else it imports in between starts this over.
  Status import_carry(uint64_t offset, std::span<const std::byte> src);
  // Immediately frees StatePool buffers back to Metal and MemoryLedger (ADR-007 ④ L3), and has the
  // Neural Engine give back what it holds: the next session takes it up again.
  void release_state();
  [[nodiscard]] bool state_released() const { return pool_ == nullptr; }

  [[nodiscard]] size_t n_tokens() const { return history_.size(); }
  [[nodiscard]] uint32_t max_context() const { return max_ctx_; }
  [[nodiscard]] std::span<const int32_t> tokens() const { return history_; }

  // Logits of the last token; empty when none are pending (fresh or truncated session).
  [[nodiscard]] std::span<const float> pending_logits() const;

  [[nodiscard]] const StatePool& state_pool() const { return *pool_; }
  [[nodiscard]] uint32_t adaptive_prefill_chunk() const { return pacer_.prefill_chunk(); }
  [[nodiscard]] const DraftStats& draft_stats() const { return draft_stats_; }
  // For tests: guesses instead of the index and is always followed. Writes the next tokens that it
  // expects after `history` to `out` and returns how many.
  using DraftSource =
      std::function<uint32_t(std::span<const int32_t> history, std::span<int32_t> out)>;
  void set_draft_source(DraftSource source) { draft_source_ = std::move(source); }
  void set_tap(ForwardTap* tap) { tap_ = tap; }
  void set_profiler(backends::metal::OpProfiler* profiler) { profiler_ = profiler; }
  // The pipeline of generate(): one event per command buffer, per encoded step and per callback.
  // Unlike a profiler it leaves the pipeline as it is.
  void set_pipeline_trace(core::Trace* trace) { pipeline_trace_ = trace; }

 private:
  Session(Model& model, std::unique_ptr<StatePool> pool, const StatePool::Shape& shape,
          const SessionOptions& options);

  // Calls fn(array) for every array of the state, in export order.
  struct StateArray {
    std::byte* data = nullptr;  // [capacity, run_bytes], position p at p % capacity
    uint64_t run_bytes = 0;
    uint32_t capacity = 0;
    bool windowed = false;
  };
  template <typename Fn>
  void for_each_state_array(Fn&& fn) const;
  // Calls fn(state, done, count) for every contiguous piece of bytes [offset, offset + n) of the
  // recurrent state in `slot`; `done` of them came before.
  template <typename Fn>
  void for_each_carry_piece(uint32_t slot, uint64_t offset, uint64_t n, Fn&& fn) const;
  // The first position from which on the state of a windowed Block with `capacity` is there.
  [[nodiscard]] size_t held_from(uint32_t capacity) const;
  // Whether every layer still has what a token after the first `n` reads.
  [[nodiscard]] bool holds(size_t n) const;
  Status check_tokens(std::span<const int32_t> tokens) const;
  // kMemoryPressure once the state has been released, kInvalidArgument after importing only parts.
  [[nodiscard]] Status check_state() const;
  // kMemoryPressure with `what` and the watchdog's reason.
  [[nodiscard]] Status pressure_error(const char* what) const;
  Status wait_out_pressure();
  [[nodiscard]] uint32_t layers_per_cb(const GpuPacer::Pass& pass) const;
  // Adds a pass to the statistics and, if it ran to its end, lets the pacer learn from it.
  void record_timing(const GpuPacer::Pass& pass, const backends::metal::GpuTiming& timing,
                     bool whole = true);
  // The next pass of a prefill with `remaining` tokens left, and what shares it.
  struct Step {
    size_t tokens = 0;
    std::shared_ptr<AneProducts> products;
    uint32_t product_set = 0;
  };
  // The pass that the products plan; .products is null if the GPU is to go on alone. Asked once per
  // pass: the answer depends on the time.
  [[nodiscard]] Step product_pass(size_t remaining) const;
  [[nodiscard]] Step next_pass(size_t remaining) const;
  // One pass over all `tokens`, shared as `step` says.
  // An error after `go_on` has said no is the pass that was given up; the session is as before it.
  Status forward(std::span<const int32_t> tokens, Logits logits, const Step& step,
                 GoOn* go_on = nullptr);
  // The passes of prefill().
  Status run_prompt(std::span<const int32_t> tokens, GoOn go_on = {});
  Status ensure_logits();
  // Applied between two steps (ADR-007 ④): pauses at L1 and L2 as long as the resource policy
  // says; true at L3, when the caller must release the state.
  bool watchdog_wants_release();
  // Draws the next token on the CPU, if there may be one more. Does not append it.
  Result<int32_t> draw(const sampling::SamplingParams& params, std::span<const uint32_t> mask);
  // The row the next token is drawn from.
  [[nodiscard]] float* logits_row() const;
  [[nodiscard]] backends::metal::BufView logits_view() const;
  // Shows the callback the next token and decides whether generation ends with it; sets
  // result.reason when it does. The caller appends the token unless it was refused.
  bool accept_token(int32_t token, const GenerateOptions& options, const TokenCallback& on_token,
                    GenerateResult& result);
  // Up to `steps` tokens, one after another. `ended`: generation is over, not just the steps.
  Status generate_stepwise(const GenerateOptions& options, uint32_t steps,
                           const TokenCallback& on_token, GenerateResult& result, bool& ended);
  Status generate_pipelined(const GenerateOptions& options, const TokenCallback& on_token,
                            GenerateResult& result);
  // The parameters of a draw on the GPU, all but its random number, which depends on the position.
  [[nodiscard]] SdxSampleParams gpu_draw(const sampling::SamplingParams& sp) const;
  static void set_position(SdxSampleParams& sample, uint64_t seed, size_t position);
  [[nodiscard]] bool takes_drafts() const { return pool_->gpu_state().draft_rows > 1; }
  // The tokens to run after history_, `most` at most; none if a guess would not pay. `head`: the
  // draft head could guess them.
  Draft guess(uint32_t most, bool head);
  // Has the draft head guess behind the last `rows` tokens that were run.
  DraftPass::Head head_after(uint32_t rows);
  Status generate_drafted(const GenerateOptions& options, const TokenCallback& on_token,
                          GenerateResult& result);

  Model& model_;
  std::unique_ptr<StatePool> pool_;
  sampling::Sampler sampler_;
  std::vector<int32_t> history_;  // capacity max_ctx_, reserved up front
  CarryBook carry_;               // holds the state after history_ unless check_state() fails
  uint32_t max_ctx_ = 0;
  const std::optional<uint32_t> exact_first_tokens_;
  size_t written_ = 0;     // one past the last position that a pass or an import wrote
  size_t whole_from_ = 0;  // windowed state before it was not whole when it was imported
  // The recurrent state after history_ that import_carry() has begun: the next piece starts at
  // `done`, and is the first one if that is 0.
  struct IncomingCarry {
    uint32_t slot = 0;
    uint64_t done = 0;
  };
  IncomingCarry incoming_;
  GpuPacer pacer_;
  DutyCycle duty_;
  bool logits_valid_ = false;
  // Where the pending logits are: in GpuState::logits, or after generate() maybe in logits_alt.
  struct LogitsAt {
    bool alt = false;
    uint32_t row = 0;
  };
  LogitsAt logits_at_;
  std::array<backends::metal::PendingCbs, kGenSlots> pending_;  // generate()
  DraftIndex draft_index_;
  DraftPolicy draft_policy_;
  uint32_t head_pos_ = 0;                    // tokens that the draft head has run for
  DraftPolicy::PassSeconds head_seconds_{};  // passes with its guesses, by their tokens
  DraftStats draft_stats_;
  DraftSource draft_source_;
  ForwardTap* tap_ = nullptr;
  backends::metal::OpProfiler* profiler_ = nullptr;
  core::Trace* pipeline_trace_ = nullptr;
};

}  // namespace sydrix::runtime
