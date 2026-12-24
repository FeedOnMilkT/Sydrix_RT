// Session::generate(): the CPU-sampled loop and the two-step GPU pipeline (ADR-008 ⑤).
#include <algorithm>
#include <cmath>
#include <limits>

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
  const Verdict verdict = on_token(token);
  if (verdict == Verdict::kRefuse) {
    result.reason = FinishReason::kRefused;
    return true;
  }
  ++result.n_tokens;
  if (std::find(options.stop_tokens.begin(), options.stop_tokens.end(), token) !=
      options.stop_tokens.end()) {
    result.reason = FinishReason::kStopToken;
    return true;
  }
  if (verdict == Verdict::kStop) {
    result.reason = FinishReason::kCallbackStop;
    return true;
  }
  if (result.n_tokens >= options.max_tokens) {
    result.reason = FinishReason::kMaxTokens;
    return true;
  }
  if (history_.size() + 1 >= max_ctx_) {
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
  Status status = Status::ok();
  bool ended = false;
  if (!pipelined || !options.first_mask.empty()) {  // the GPU draws without a mask
    const uint32_t steps = pipelined ? 1 : std::numeric_limits<uint32_t>::max();
    status = generate_stepwise(options, steps, on_token, result, ended);
  }
  if (pipelined && status.is_ok() && !ended) {
    status = generate_pipelined(options, on_token, result);
  }
  auto& stats = model_.runtime().stats();
  stats.decode_tokens += result.n_tokens;
  stats.decode_seconds += core::monotonic_seconds() - t0;
  return status;
}

Status Session::generate_stepwise(const GenerateOptions& options, uint32_t steps,
                                  const TokenCallback& on_token, GenerateResult& result,
                                  bool& ended) {
  for (uint32_t step = 0; step < steps && !ended; ++step) {
    const auto mask = step == 0 ? options.first_mask : std::span<const uint32_t>();
    const auto token = draw(options.sampling, mask);
    if (!token.is_ok()) {
      if (token.status().code() == Code::kMemoryPressure) {
        result.reason = FinishReason::kMemoryPressure;
        ended = true;
        return Status::ok();
      }
      return token.status();
    }
    const int32_t t = token.value();
    ended = accept_token(t, options, on_token, result);
    if (result.reason == FinishReason::kRefused) {
      break;
    }
    if (auto s = forward(std::span<const int32_t>(&t, 1), Logits::kLast, {}); !s.is_ok()) {
      --result.n_tokens;
      return s;
    }
  }
  return Status::ok();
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
  // and writes the next logits. The steps take turns with one place more than there are steps in
  // flight: the logits that the oldest of them drew from survive until its token is accepted.
  const size_t n0 = history_.size();
  const uint32_t budget = options.max_tokens - result.n_tokens;
  const uint32_t before = result.n_tokens;
  uint32_t start = 0;  // whose turn it was before step 0
  // The recurrent state from before a token is needed again if that token is refused, and the step
  // behind it would write over it. Keeping it takes a slot, that is a place that the next prompt
  // could go back to; so it is kept where a token has been refused already. The first time, the
  // state is computed again.
  const bool spare = !options.first_mask.empty();
  const auto place_of = [&start](uint32_t i) -> LogitsAt {
    const uint32_t turn = (start + 1 + i) % (kGenSlots + 1);
    return turn == 0 ? LogitsAt{} : LogitsAt{.alt = true, .row = turn - 1};
  };
  const auto logits_of = [&](uint32_t i) {
    const LogitsAt at = place_of(i);
    return BufView{at.alt ? st.logits_alt : st.logits,
                   uint64_t{at.row} * sample.vocab * sizeof(float)};
  };
  uint32_t submitted = 0;
  uint32_t retired = 0;
  bool release = false;
  bool done = false;
  Status error = Status::ok();

  while (!done) {
    while (submitted - retired < kGenSlots && submitted < budget &&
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
        start = logits_at_.alt ? logits_at_.row + 1 : 0;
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
          .carry = carry_.advance(position, position + 1, spare && i > 0 ? position - 1 : 0)};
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
    const CpuSpan span(pipeline_trace_, "callback");
    done = accept_token(token, options, on_token, result);
    if (result.reason != FinishReason::kRefused) {
      history_.push_back(token);
    }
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
  if (const uint32_t accepted = result.n_tokens - before; accepted > 0) {
    logits_at_ = place_of(accepted - 1);
  }
  // The state after the last token is gone if the one after it was refused and not `spare`.
  if (carry_.held(history_.size()) != history_.size()) {
    logits_valid_ = false;
    const Status again = ensure_logits();
    if (again.code() == Code::kMemoryPressure) {
      release_state();
      result.reason = FinishReason::kMemoryPressure;
      return Status::ok();
    }
    return again;
  }
  return Status::ok();
}

}  // namespace sydrix::runtime
