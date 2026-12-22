#include "runtime/session.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <thread>

#include "core/log.hpp"

namespace sydrix::runtime {

Result<std::unique_ptr<Session>> Session::create(Model& model, const SessionOptions& options) {
  const auto& plan = model.plan();
  auto& rt = model.runtime();
  if (options.kv_dtype == KvDtype::kQ8) {
    return Status(Code::kUnsupported, "q8 KV cache is not implemented yet (use f16)");
  }
  if (options.max_chunk == 0 || options.max_logit_rows == 0) {
    return Status(Code::kInvalidArgument, "max_chunk and max_logit_rows must be positive");
  }
  if (options.max_context > plan.arch.context_length) {
    return Status(Code::kInvalidArgument, "max_context " + std::to_string(options.max_context) +
                                              " exceeds the model's context_length " +
                                              std::to_string(plan.arch.context_length));
  }

  StatePool::Shape shape;
  shape.max_rows = std::max(options.max_chunk, options.max_logit_rows);
  shape.max_logit_rows = options.max_logit_rows;
  auto& ledger = rt.memory();
  const uint32_t fit = StatePool::fit_context(plan, shape, ledger.available());
  if (options.max_context == 0) {  // as long as fits (ADR-007 ③)
    if (fit == 0) {
      return Status(Code::kOutOfMemory, "no memory left for a session (" + ledger.describe() + ")");
    }
    shape.max_ctx = fit;
  } else if (options.max_context > fit) {
    if (options.allow_clamp_context && fit > 0) {
      log::warn("clamping max_context from " + std::to_string(options.max_context) + " to " +
                std::to_string(fit) + " to fit memory (" + ledger.describe() + ")");
      shape.max_ctx = fit;
    } else {
      return Status(Code::kOutOfMemory,
                    "max_context " + std::to_string(options.max_context) + " needs state " +
                        format_bytes(StatePool::state_bytes(plan, options.max_context)) + " (" +
                        format_bytes(plan.state_bytes_per_position) + " per position) + " +
                        format_bytes(StatePool::fixed_bytes(plan, shape)) +
                        " activations, but only " + format_bytes(ledger.available()) +
                        " is available (" + ledger.describe() + "); at most " +
                        std::to_string(fit) + " positions fit");
    }
  } else {
    shape.max_ctx = options.max_context;
  }
  shape.max_rows = std::min(shape.max_rows, shape.max_ctx);
  shape.max_logit_rows = std::min(shape.max_logit_rows, shape.max_rows);

  const auto inv_freq = rope_inv_freq(plan);
  auto pool = StatePool::create(*rt.gpu(), ledger, plan, shape, inv_freq);
  if (!pool.is_ok()) {
    return pool.status();
  }
  std::unique_ptr<Session> s(new Session(model, plan.arch.vocab_size));
  s->pool_ = std::move(pool.value());
  s->max_ctx_ = shape.max_ctx;
  s->prefill_chunk_ = std::min<uint32_t>(64U, shape.max_rows);
  s->history_.reserve(shape.max_ctx);
  model.attach_session();
  rt.coordinator().update_usage(ledger.usage().total, 0);
  return s;
}

Session::~Session() {
  pool_.reset();
  model_.detach_session();
  auto& rt = model_.runtime();
  rt.coordinator().update_usage(rt.memory().usage().total, 0);
}

Status Session::check_tokens(std::span<const int32_t> tokens) const {
  const auto vocab = model_.plan().arch.vocab_size;
  for (const int32_t t : tokens) {
    if (t < 0 || static_cast<uint32_t>(t) >= vocab) {
      return {Code::kInvalidArgument,
              "token id " + std::to_string(t) + " is outside [0, " + std::to_string(vocab) + ")"};
    }
  }
  if (history_.size() + tokens.size() > max_ctx_) {
    return {Code::kContextFull, "context full: " + std::to_string(history_.size()) + " + " +
                                    std::to_string(tokens.size()) + " tokens > max_context " +
                                    std::to_string(max_ctx_)};
  }
  return Status::ok();
}

uint32_t Session::choose_layers_per_cb(uint32_t rows) const {
  const uint32_t n_layers =
      std::max<uint32_t>(1U, static_cast<uint32_t>(model_.plan().layers.size()));
  const double budget_s = static_cast<double>(model_.runtime().max_command_buffer_us()) * 1e-6;
  if (budget_s <= 0.0) {
    return 0;
  }
  const double target_s = 0.8 * budget_s;
  if (rows == 1) {
    if (decode_layer_s_ > 0.0) {
      const auto layers = static_cast<uint32_t>(target_s / decode_layer_s_);
      return layers >= n_layers ? 0U : std::max<uint32_t>(1U, layers);
    }
    if (budget_s <= 0.01 && n_layers >= 8) {
      return 2U;
    }
    return 0U;
  }
  if (prefill_layer_tok_s_ > 0.0) {
    const double est_layer_s = prefill_layer_tok_s_ * static_cast<double>(rows);
    const auto layers = static_cast<uint32_t>(target_s / est_layer_s);
    return layers >= n_layers ? 0U : std::max<uint32_t>(1U, layers);
  }
  // First uncalibrated prefill chunk: 1 layer per CB so even a 4B+ model stays under the CB
  // duration limit before timing calibrates `prefill_layer_tok_s_` on chunk 2+.
  return n_layers >= 4 ? 1U : 0U;
}

void Session::update_gpu_pacing(uint32_t rows, const backends::metal::ForwardMetrics& metrics) {
  auto& rt = model_.runtime();
  auto& stats = rt.stats();
  stats.gpu_seconds += metrics.gpu_seconds;
  stats.max_cb_gpu_seconds = std::max(stats.max_cb_gpu_seconds, metrics.max_cb_gpu_seconds);
  stats.cb_gap_seconds += metrics.cb_gap_seconds;
  stats.command_buffer_count += metrics.cb_count;

  const uint32_t n_layers =
      std::max<uint32_t>(1U, static_cast<uint32_t>(model_.plan().layers.size()));
  const double budget_s = static_cast<double>(rt.max_command_buffer_us()) * 1e-6;

  if (metrics.gpu_seconds > 0.0) {
    if (rows == 1) {
      const double sample = metrics.gpu_seconds / static_cast<double>(n_layers);
      decode_layer_s_ = decode_layer_s_ == 0.0 ? sample : (0.7 * decode_layer_s_ + 0.3 * sample);
    } else {
      const double sample =
          metrics.gpu_seconds / (static_cast<double>(n_layers) * static_cast<double>(rows));
      prefill_layer_tok_s_ =
          prefill_layer_tok_s_ == 0.0 ? sample : (0.7 * prefill_layer_tok_s_ + 0.3 * sample);
      if (budget_s > 0.0 && prefill_layer_tok_s_ > 0.0) {
        const uint32_t max_rows = pool_->gpu_state().max_rows;
        const auto safe_rows =
            static_cast<uint32_t>(std::max(1.0, (0.8 * budget_s) / prefill_layer_tok_s_));
        const uint32_t capped = std::min(max_rows, std::min(safe_rows, prefill_chunk_ * 2U));
        prefill_chunk_ = std::max<uint32_t>(1U, capped);
      }
    }
  }

  // GPU watchdog (ADR-007 ⑤): >10x budget or ImpactingInteractivity -> halve chunk and warn.
  const bool over_10x = budget_s > 0.0 && metrics.max_cb_gpu_seconds > 10.0 * budget_s;
  if (metrics.impacting_interactivity || over_10x) {
    prefill_chunk_ = std::max<uint32_t>(1U, prefill_chunk_ / 2U);
    log::warn("GPU watchdog: command buffer took " +
              std::to_string(static_cast<uint64_t>(metrics.max_cb_gpu_seconds * 1e3)) +
              " ms (limit " + std::to_string(rt.max_command_buffer_us() / 1000) + " ms" +
              (metrics.impacting_interactivity ? ", ImpactingInteractivity" : "") +
              "); halving prefill chunk to " + std::to_string(prefill_chunk_));
  }
}

Status Session::forward(std::span<const int32_t> tokens, bool all_logits) {
  const auto& st = pool_->gpu_state();
  const auto rows = static_cast<uint32_t>(tokens.size());
  std::memcpy(st.tokens->contents(), tokens.data(), tokens.size_bytes());
  logits_valid_ = false;
  const auto pos0 = static_cast<uint32_t>(history_.size());
  const uint32_t layers_per_cb = choose_layers_per_cb(rows);
  backends::metal::ForwardMetrics metrics;
  const Status s = model_.forward().run(st, rows, pos0,
                                        {.all_logits = all_logits,
                                         .tap = tap_,
                                         .layers_per_cb = layers_per_cb,
                                         .profiler = profiler_},
                                        &metrics);
  update_gpu_pacing(rows, metrics);
  if (!s.is_ok()) {
    return s;
  }
  history_.insert(history_.end(), tokens.begin(), tokens.end());
  logits_valid_ = true;
  logits_in_alt_ = false;
  logits_row_ = all_logits ? rows - 1 : 0;
  return Status::ok();
}

Status Session::prefill(std::span<const int32_t> tokens) {
  if (!pool_) {
    return Status(Code::kMemoryPressure, "session state was released under memory pressure");
  }
  if (auto s = check_tokens(tokens); !s.is_ok()) {
    return s;
  }
  auto& rt = model_.runtime();
  const double t0 = monotonic_seconds();
  for (size_t i = 0; i < tokens.size();) {
    const auto wd = rt.watchdog_level();
    if (wd == WatchdogLevel::kL3Release) {
      release_state();
      return Status(Code::kMemoryPressure, "prefill aborted under memory pressure L3: " +
                                               std::string(rt.watchdog().state().reason));
    }
    if (wd == WatchdogLevel::kL2Throttle) {
      // Pause new prefill chunks until pressure eases or escalates to L3 (ADR-007 ④).
      const uint32_t max_wait_ms = rt.watchdog().config().l2_prefill_wait_ms;
      uint32_t waited_ms = 0;
      while (rt.watchdog_level() == WatchdogLevel::kL2Throttle && waited_ms < max_wait_ms) {
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        waited_ms += 25;
      }
      const auto after = rt.watchdog_level();
      if (after == WatchdogLevel::kL3Release) {
        release_state();
        return Status(Code::kMemoryPressure, "prefill aborted under memory pressure L3: " +
                                                 std::string(rt.watchdog().state().reason));
      }
      if (after == WatchdogLevel::kL2Throttle) {
        return Status(Code::kMemoryPressure, "prefill paused under memory pressure L2: " +
                                                 std::string(rt.watchdog().state().reason));
      }
    }
    const size_t step = std::min<size_t>(prefill_chunk_, tokens.size() - i);
    if (auto s = forward(tokens.subspan(i, step), false); !s.is_ok()) {
      return s;
    }
    i += step;
  }
  auto& stats = rt.stats();
  stats.prefill_tokens += tokens.size();
  stats.prefill_seconds += monotonic_seconds() - t0;
  return Status::ok();
}

Status Session::prefill_all_logits(std::span<const int32_t> tokens, const LogitsFn& fn) {
  if (!pool_) {
    return Status(Code::kMemoryPressure, "session state was released under memory pressure");
  }
  if (auto s = check_tokens(tokens); !s.is_ok()) {
    return s;
  }
  const auto& st = pool_->gpu_state();
  const size_t chunk = st.max_logit_rows;
  for (size_t i = 0; i < tokens.size(); i += chunk) {
    const auto part = tokens.subspan(i, std::min(chunk, tokens.size() - i));
    if (auto s = forward(part, true); !s.is_ok()) {
      return s;
    }
    fn(i, static_cast<uint32_t>(part.size()), static_cast<const float*>(st.logits->contents()));
  }
  return Status::ok();
}

Status Session::ensure_logits() {
  if (logits_valid_) {
    return Status::ok();
  }
  if (history_.empty()) {
    return {Code::kInvalidArgument, "decode needs a prefilled context"};
  }
  // After truncate the logits of the last kept token are gone: recompute them (its KV entry is
  // rewritten with identical values).
  const int32_t last = history_.back();
  history_.pop_back();
  return forward(std::span<const int32_t>(&last, 1), false);
}

float* Session::logits_row() const {
  const auto& st = pool_->gpu_state();
  if (logits_in_alt_) {
    return static_cast<float*>(st.logits_alt->contents());
  }
  const auto vocab = model_.plan().arch.vocab_size;
  return static_cast<float*>(st.logits->contents()) + static_cast<size_t>(logits_row_) * vocab;
}

backends::metal::BufView Session::logits_view() const {
  const auto& st = pool_->gpu_state();
  if (logits_in_alt_) {
    return {st.logits_alt, 0};
  }
  return {st.logits,
          static_cast<uint64_t>(logits_row_) * model_.plan().arch.vocab_size * sizeof(float)};
}

std::span<const float> Session::pending_logits() const {
  if (!logits_valid_ || !pool_) {
    return {};
  }
  return {logits_row(), model_.plan().arch.vocab_size};
}

bool Session::watchdog_wants_release() {
  auto& rt = model_.runtime();
  // Lock-free atomic check (zero heap allocation on the steady-state L0 decode path).
  const auto wd = rt.watchdog_level();
  if (wd == WatchdogLevel::kL0Normal) {
    return false;
  }
  if (wd == WatchdogLevel::kL3Release) {
    return true;
  }
  if (wd == WatchdogLevel::kL2Throttle) {
    std::this_thread::sleep_for(
        std::chrono::milliseconds(rt.profile() == Profile::kCompanion ? 25 : 10));
  } else if (wd == WatchdogLevel::kL1Tighten && rt.profile() == Profile::kCompanion) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return false;
}

Result<int32_t> Session::decode_step(const sampling::SamplingParams& params,
                                     std::span<const uint32_t> mask) {
  if (!pool_) {
    return Status(Code::kMemoryPressure, "session state was released under memory pressure");
  }
  auto& rt = model_.runtime();
  if (watchdog_wants_release()) {
    release_state();
    return Status(Code::kMemoryPressure, "decode aborted under memory pressure L3: " +
                                             std::string(rt.watchdog().state().reason));
  }
  if (history_.size() + 1 > max_ctx_) {
    return Status(Code::kContextFull, "context full: max_context " + std::to_string(max_ctx_));
  }
  if (auto s = sampling::validate(params); !s.is_ok()) {
    return s;
  }
  if (auto s = ensure_logits(); !s.is_ok()) {
    return s;
  }
  const auto vocab = model_.plan().arch.vocab_size;
  // One draw per position: callers pass one seed per request, and reusing it unmixed would give
  // every token of the reply the same random number.
  auto step = params;
  step.seed = sampling::step_seed(params.seed, history_.size());
  auto token = sampler_.sample(std::span<float>(logits_row(), vocab), step, mask, history_);
  if (!token.is_ok()) {
    return token;
  }
  const int32_t t = token.value();
  if (auto s = forward(std::span<const int32_t>(&t, 1), false); !s.is_ok()) {
    return s;
  }
  return t;
}

Result<int32_t> Session::decode(const sampling::SamplingParams& params,
                                std::span<const uint32_t> mask) {
  const double t0 = monotonic_seconds();
  auto token = decode_step(params, mask);
  if (token.is_ok()) {
    auto& stats = model_.runtime().stats();
    stats.decode_tokens += 1;
    stats.decode_seconds += monotonic_seconds() - t0;
  }
  return token;
}

bool Session::accept_token(int32_t token, const GenerateOptions& options,
                           const TokenCallback& on_token, GenerateResult& result) {
  ++result.n_tokens;
  const bool keep_going = on_token(token);
  if (std::find(options.stop_tokens.begin(), options.stop_tokens.end(), token) !=
      options.stop_tokens.end()) {
    result.reason = FinishReason::kStopToken;
    return true;
  }
  if (!keep_going) {
    result.reason = FinishReason::kCallbackStop;
    return true;
  }
  if (result.n_tokens >= options.max_tokens) {
    result.reason = FinishReason::kMaxTokens;
    return true;
  }
  if (history_.size() >= max_ctx_) {
    result.reason = FinishReason::kContextFull;
    return true;
  }
  return false;
}

Status Session::generate(const GenerateOptions& options, TokenCallback on_token,
                         GenerateResult& result) {
  result = {};
  if (auto s = sampling::validate(options.sampling); !s.is_ok()) {
    return s;
  }
  if (!pool_) {
    result.reason = FinishReason::kMemoryPressure;
    return Status::ok();
  }
  if (options.max_tokens == 0) {
    return Status::ok();
  }
  if (history_.size() >= max_ctx_) {
    result.reason = FinishReason::kContextFull;
    return Status::ok();
  }
  const double t0 = monotonic_seconds();
  // A tap or profiler needs every forward to end synchronously, which the pipeline does not do.
  const bool pipelined =
      sampling::gpu_sampling_supported(options.sampling) && tap_ == nullptr && profiler_ == nullptr;
  const Status status = pipelined ? generate_pipelined(options, on_token, result)
                                  : generate_stepwise(options, on_token, result);
  auto& stats = model_.runtime().stats();
  stats.decode_tokens += result.n_tokens;
  stats.decode_seconds += monotonic_seconds() - t0;
  return status;
}

Status Session::generate_stepwise(const GenerateOptions& options, const TokenCallback& on_token,
                                  GenerateResult& result) {
  for (;;) {
    const auto token = decode_step(options.sampling, {});
    if (!token.is_ok()) {
      if (token.status().code() == Code::kMemoryPressure) {
        result.reason = FinishReason::kMemoryPressure;
        return Status::ok();
      }
      return token.status();
    }
    if (accept_token(token.value(), options, on_token, result)) {
      return Status::ok();
    }
  }
}

Status Session::generate_pipelined(const GenerateOptions& options, const TokenCallback& on_token,
                                   GenerateResult& result) {
  using backends::metal::BufView;
  using backends::metal::kGenSlots;
  using backends::metal::kGenSlotWords;
  static_assert(sampling::kGpuMaxTopK == SDX_SAMPLE_MAX_K);

  const auto& st = pool_->gpu_state();
  const auto& sp = options.sampling;
  const bool sampled = sp.temperature != 0.0F;
  SdxSampleParams sample{};
  sample.vocab = model_.plan().arch.vocab_size;
  sample.k = sampled ? sp.top_k : 1U;
  sample.sampled = sampled ? 1U : 0U;
  sample.inv_temperature = sampled ? 1.0F / sp.temperature : 0.0F;
  sample.top_p = sp.top_p;
  sample.min_p = sp.min_p;

  // Step i draws the token at position n0 + i from the logits the previous step left, runs it,
  // and writes the next logits to buffer i % 2, so that the logits of the last accepted token
  // survive the one step that may already be running behind it.
  const size_t n0 = history_.size();
  const auto logits_of = [&](uint32_t i) {
    return BufView{i % 2 == 0 ? st.logits : st.logits_alt};
  };
  uint32_t submitted = 0;
  uint32_t retired = 0;
  bool release = false;
  bool done = false;
  Status error = Status::ok();

  while (!done) {
    while (submitted - retired < kGenSlots && submitted < options.max_tokens &&
           n0 + submitted + 1 <= max_ctx_) {
      if (watchdog_wants_release()) {
        release = true;
        break;
      }
      if (submitted == 0) {
        error = ensure_logits();
        if (!error.is_ok()) {
          break;
        }
      }
      const uint32_t i = submitted++;
      const size_t position = n0 + i;
      if (sampled) {
        const auto u = static_cast<float>(sampling::step_uniform(sp.seed, position));
        sample.uniform = std::min(u, std::nextafter(1.0F, 0.0F));  // rounding must not reach 1
      }
      const backends::metal::SampledStep step{
          .logits_in = i == 0 ? logits_view() : logits_of(i - 1),
          .token_slot = {st.gen_tokens, (i % kGenSlots) * kGenSlotWords * sizeof(int32_t)},
          .logits_out = logits_of(i),
          .sample = sample};
      error = model_.forward().submit_sampled(st, step, static_cast<uint32_t>(position),
                                              choose_layers_per_cb(1), pending_[i % kGenSlots]);
      if (!error.is_ok()) {
        break;
      }
    }
    if (release || !error.is_ok() || retired == submitted) {
      break;
    }
    // The oldest step: wait for it, then the callback runs while the next step is on the GPU.
    const uint32_t slot = retired % kGenSlots;
    backends::metal::ForwardMetrics metrics;
    const Status waited = model_.forward().wait(pending_[slot], &metrics);
    update_gpu_pacing(1, metrics);
    ++retired;
    if (!waited.is_ok()) {
      error = waited;
      break;
    }
    const int32_t token =
        static_cast<const int32_t*>(st.gen_tokens->contents())[slot * kGenSlotWords];
    history_.push_back(token);
    done = accept_token(token, options, on_token, result);
  }

  // Steps still in flight ran past the end. They are discarded: the history does not grow, and
  // the KV rows they wrote lie beyond it and are overwritten by position.
  for (; retired < submitted; ++retired) {
    backends::metal::ForwardMetrics metrics;
    const Status waited = model_.forward().wait(pending_[retired % kGenSlots], &metrics);
    update_gpu_pacing(1, metrics);
    ++result.discarded_steps;
    if (error.is_ok() && !waited.is_ok()) {
      error = waited;
    }
  }
  if (release) {
    release_state();
    result.reason = FinishReason::kMemoryPressure;
    return Status::ok();
  }
  if (!error.is_ok()) {
    logits_valid_ = false;
    return error;
  }
  if (result.n_tokens > 0) {
    logits_in_alt_ = (result.n_tokens - 1) % 2 == 1;
    logits_row_ = 0;
    logits_valid_ = true;
  } else if (submitted > 0) {
    logits_valid_ = false;  // the discarded step overwrote them
  }
  return Status::ok();
}

Status Session::truncate(size_t keep_tokens) {
  if (keep_tokens > history_.size()) {
    return {Code::kInvalidArgument, "truncate: keep_tokens > n_tokens"};
  }
  if (keep_tokens < history_.size()) {
    history_.resize(keep_tokens);
    logits_valid_ = false;
  }
  return Status::ok();
}

void Session::release_state() {
  pool_.reset();
  history_.clear();
  logits_valid_ = false;
  logits_in_alt_ = false;
  auto& rt = model_.runtime();
  rt.coordinator().update_usage(rt.memory().usage().total, 0);
}

}  // namespace sydrix::runtime
