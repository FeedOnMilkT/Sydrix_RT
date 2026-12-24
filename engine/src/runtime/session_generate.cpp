// Session::generate(): the CPU-sampled loop and the two-step GPU pipeline (ADR-008 ⑤).
#include <algorithm>
#include <cmath>

#include "common/sdx_shared.h"
#include "core/clock.hpp"
#include "runtime/session.hpp"

namespace sydrix::runtime {

using backends::metal::AutoreleaseScope;
using backends::metal::CommandStream;
using backends::metal::GpuTiming;

namespace {

// Adds a CPU event from construction to destruction when there is a trace.
class CpuSpan {
 public:
  CpuSpan(core::Trace* trace, const char* name)
      : trace_(trace), name_(name), start_(trace != nullptr ? core::monotonic_seconds() : 0.0) {}
  CpuSpan(const CpuSpan&) = delete;
  CpuSpan& operator=(const CpuSpan&) = delete;
  ~CpuSpan() {
    if (trace_ != nullptr) {
      trace_->add({core::TraceUnit::kCpu, name_, start_, core::monotonic_seconds()});
    }
  }

 private:
  core::Trace* trace_;
  const char* name_;
  double start_;
};

}  // namespace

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
  const double t0 = core::monotonic_seconds();
  // A tap or profiler needs every forward to end synchronously, which the pipeline does not do.
  const bool pipelined =
      sampling::gpu_sampling_supported(options.sampling) && tap_ == nullptr && profiler_ == nullptr;
  const Status status = pipelined ? generate_pipelined(options, on_token, result)
                                  : generate_stepwise(options, on_token, result);
  auto& stats = model_.runtime().stats();
  stats.decode_tokens += result.n_tokens;
  stats.decode_seconds += core::monotonic_seconds() - t0;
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
      duty_.wait_turn(model_.runtime().gpu_duty_cycle_pct());
      const CpuSpan span(pipeline_trace_, "encode");
      const uint32_t i = submitted++;
      const size_t position = n0 + i;
      written_ = std::max(written_, position + 1);
      if (sampled) {
        const auto u = static_cast<float>(sampling::step_uniform(sp.seed, position));
        sample.uniform = std::min(u, std::nextafter(1.0F, 0.0F));  // rounding must not reach 1
      }
      const runtime::SampledStep step{
          .logits_in = i == 0 ? logits_view() : logits_of(i - 1),
          .token_slot = {st.gen_tokens, (i % kGenSlots) * kGenSlotWords * sizeof(int32_t)},
          .logits_out = logits_of(i),
          .sample = sample,
          .carry = carry_.advance(position, position + 1)};
      error = model_.forward().submit_sampled(st, step, static_cast<uint32_t>(position),
                                              layers_per_cb({}), pending_[i % kGenSlots]);
      if (!error.is_ok()) {
        break;
      }
      model_.weights().used();  // the step is on its way to the GPU, which reads all the weights
    }
    if (release || !error.is_ok() || retired == submitted) {
      break;
    }
    // The oldest step: wait for it, then the callback runs while the next step is on the GPU.
    const uint32_t slot = retired % kGenSlots;
    AutoreleaseScope scope;
    GpuTiming timing;
    const Status waited = CommandStream::wait(pending_[slot], timing, pipeline_trace_);
    record_timing({}, timing);
    ++retired;
    if (!waited.is_ok()) {
      error = waited;
      break;
    }
    const int32_t token =
        static_cast<const int32_t*>(st.gen_tokens->contents())[slot * kGenSlotWords];
    history_.push_back(token);
    const CpuSpan span(pipeline_trace_, "callback");
    done = accept_token(token, options, on_token, result);
  }

  // Steps still in flight ran past the end. They are discarded: the history does not grow, the KV
  // rows they wrote lie beyond it and are overwritten by position, and the recurrent state that
  // they started from is still in its slot.
  for (; retired < submitted; ++retired) {
    AutoreleaseScope scope;
    GpuTiming timing;
    const Status waited = CommandStream::wait(pending_[retired % kGenSlots], timing);
    record_timing({}, timing);
    ++result.discarded_steps;
    if (error.is_ok() && !waited.is_ok()) {
      error = waited;
    }
  }
  carry_.drop_after(history_.size());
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

}  // namespace sydrix::runtime
