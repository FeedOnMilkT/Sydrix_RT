#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "backends/metal/gpu_forward.hpp"
#include "core/status.hpp"
#include "runtime/model.hpp"
#include "runtime/state_pool.hpp"
#include "sampling/sampler.hpp"

namespace sydrix::runtime {

enum class KvDtype : uint8_t { kDefault = 0, kF16 = 1, kQ8 = 2 };

struct SessionOptions {
  uint32_t max_context = 0;  // 0 = min(context_length, what the memory budget allows)
  KvDtype kv_dtype = KvDtype::kDefault;
  bool allow_clamp_context = false;  // clamp max_context to fit with a warning (ADR-007 ③)
  uint32_t max_chunk = 512;          // tokens per prefill forward (internal)
  uint32_t max_logit_rows = 1;       // >1 only for teacher-forced evaluation (internal)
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

  // kContextFull leaves the session unchanged; kInvalidArgument for out-of-vocab ids.
  Status prefill(std::span<const int32_t> tokens);

  // Teacher-forced evaluation: like prefill, but computes logits for every token and hands them
  // to `fn` chunk by chunk (needs max_logit_rows > 1 for efficiency).
  Status prefill_all_logits(std::span<const int32_t> tokens, const LogitsFn& fn);

  // Samples one token from the pending logits, appends it and runs its forward pass.
  Result<int32_t> decode(const sampling::SamplingParams& params, std::span<const uint32_t> mask);

  Status truncate(size_t keep_tokens);
  // Immediately frees StatePool buffers back to Metal and MemoryLedger (ADR-007 ④ L3).
  void release_state();
  [[nodiscard]] bool state_released() const { return pool_ == nullptr; }

  [[nodiscard]] size_t n_tokens() const { return history_.size(); }
  [[nodiscard]] uint32_t max_context() const { return max_ctx_; }
  [[nodiscard]] std::span<const int32_t> tokens() const { return history_; }

  // Logits of the last token; empty when none are pending (fresh or truncated session).
  [[nodiscard]] std::span<const float> pending_logits() const;

  [[nodiscard]] const StatePool& state_pool() const { return *pool_; }
  [[nodiscard]] uint32_t adaptive_prefill_chunk() const { return prefill_chunk_; }
  void set_tap(backends::metal::ForwardTap* tap) { tap_ = tap; }
  void set_profiler(backends::metal::OpProfiler* profiler) { profiler_ = profiler; }

 private:
  Session(Model& model, uint32_t vocab) : model_(model), sampler_(vocab) {}

  Status check_tokens(std::span<const int32_t> tokens) const;
  [[nodiscard]] uint32_t choose_layers_per_cb(uint32_t rows) const;
  void update_gpu_pacing(uint32_t rows, const backends::metal::ForwardMetrics& metrics);
  // One forward chunk (rows <= max_rows; <= max_logit_rows when all_logits).
  Status forward(std::span<const int32_t> tokens, bool all_logits);
  Status ensure_logits();

  Model& model_;
  std::unique_ptr<StatePool> pool_;
  sampling::Sampler sampler_;
  std::vector<int32_t> history_;  // capacity max_ctx_, reserved up front
  uint32_t max_ctx_ = 0;
  uint32_t prefill_chunk_ = 64;  // conservative first chunk (ADR-007 ⑤), adapts from GPU timing
  double prefill_layer_tok_s_ = 0.0;
  double decode_layer_s_ = 0.0;
  bool logits_valid_ = false;
  uint32_t logits_row_ = 0;
  backends::metal::ForwardTap* tap_ = nullptr;
  backends::metal::OpProfiler* profiler_ = nullptr;
};

}  // namespace sydrix::runtime
