#include "runtime/session.hpp"

#include <algorithm>
#include <cstring>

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
  const uint64_t scratch = StatePool::scratch_bytes(plan, shape);
  const uint64_t budget = rt.memory_budget_bytes();
  const uint64_t used = rt.resident_bytes() + scratch;
  const uint64_t avail = budget > used ? budget - used : 0;
  const uint64_t fit = avail / plan.kv_bytes_per_token;
  if (options.max_context == 0) {
    shape.max_ctx = static_cast<uint32_t>(std::min<uint64_t>(plan.arch.context_length, fit));
    if (shape.max_ctx == 0) {
      return Status(Code::kOutOfMemory, "no memory budget left for a KV cache");
    }
  } else {
    if (options.max_context > fit) {
      return Status(Code::kOutOfMemory,
                    "KV cache for max_context " + std::to_string(options.max_context) +
                        " does not fit the memory budget (at most " + std::to_string(fit) + ")");
    }
    shape.max_ctx = options.max_context;
  }
  shape.max_rows = std::min(shape.max_rows, shape.max_ctx);
  shape.max_logit_rows = std::min(shape.max_logit_rows, shape.max_rows);

  const auto inv_freq = model.forward().rope_inv_freq();
  auto pool = StatePool::create(*rt.gpu(), plan, shape, inv_freq);
  if (!pool.is_ok()) {
    return pool.status();
  }
  std::unique_ptr<Session> s(new Session(model, plan.arch.vocab_size));
  s->pool_ = std::move(pool.value());
  s->max_ctx_ = shape.max_ctx;
  s->history_.reserve(shape.max_ctx);
  rt.add_resident(s->pool_->bytes());
  model.attach_session();
  return s;
}

Session::~Session() {
  model_.runtime().sub_resident(pool_->bytes());
  model_.detach_session();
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

Status Session::forward(std::span<const int32_t> tokens, bool all_logits) {
  const auto& st = pool_->gpu_state();
  const auto rows = static_cast<uint32_t>(tokens.size());
  std::memcpy(st.tokens->contents(), tokens.data(), tokens.size_bytes());
  logits_valid_ = false;
  auto& stats = model_.runtime().stats();
  const auto pos0 = static_cast<uint32_t>(history_.size());
  if (auto s = model_.forward().run(st, rows, pos0, all_logits, tap_, &stats.gpu_seconds);
      !s.is_ok()) {
    return s;
  }
  history_.insert(history_.end(), tokens.begin(), tokens.end());
  logits_valid_ = true;
  logits_row_ = all_logits ? rows - 1 : 0;
  return Status::ok();
}

Status Session::prefill(std::span<const int32_t> tokens) {
  if (auto s = check_tokens(tokens); !s.is_ok()) {
    return s;
  }
  const double t0 = monotonic_seconds();
  const size_t chunk = pool_->gpu_state().max_rows;
  for (size_t i = 0; i < tokens.size(); i += chunk) {
    if (auto s = forward(tokens.subspan(i, std::min(chunk, tokens.size() - i)), false);
        !s.is_ok()) {
      return s;
    }
  }
  auto& stats = model_.runtime().stats();
  stats.prefill_tokens += tokens.size();
  stats.prefill_seconds += monotonic_seconds() - t0;
  return Status::ok();
}

Status Session::prefill_all_logits(std::span<const int32_t> tokens, const LogitsFn& fn) {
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

std::span<const float> Session::pending_logits() const {
  if (!logits_valid_) {
    return {};
  }
  const auto vocab = model_.plan().arch.vocab_size;
  const auto* base = static_cast<const float*>(pool_->gpu_state().logits->contents());
  return {base + static_cast<size_t>(logits_row_) * vocab, vocab};
}

Result<int32_t> Session::decode(const sampling::SamplingParams& params,
                                std::span<const uint32_t> mask) {
  if (history_.size() + 1 > max_ctx_) {
    return Status(Code::kContextFull, "context full: max_context " + std::to_string(max_ctx_));
  }
  if (auto s = sampling::validate(params); !s.is_ok()) {
    return s;
  }
  const double t0 = monotonic_seconds();
  if (auto s = ensure_logits(); !s.is_ok()) {
    return s;
  }
  const auto vocab = model_.plan().arch.vocab_size;
  auto* row = static_cast<float*>(pool_->gpu_state().logits->contents()) +
              static_cast<size_t>(logits_row_) * vocab;
  auto token = sampler_.sample(std::span<float>(row, vocab), params, mask, history_);
  if (!token.is_ok()) {
    return token;
  }
  const int32_t t = token.value();
  if (auto s = forward(std::span<const int32_t>(&t, 1), false); !s.is_ok()) {
    return s;
  }
  auto& stats = model_.runtime().stats();
  stats.decode_tokens += 1;
  stats.decode_seconds += monotonic_seconds() - t0;
  return t;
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

}  // namespace sydrix::runtime
