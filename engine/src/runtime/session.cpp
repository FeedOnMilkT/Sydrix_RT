#include "runtime/session.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <utility>

#include "core/clock.hpp"
#include "core/log.hpp"

namespace sydrix::runtime {

Result<std::unique_ptr<Session>> Session::create(Model& model, const SessionOptions& options) {
  const auto& plan = model.plan();
  auto& rt = model.runtime();
  if (options.kv_dtype == KvDtype::kQ8) {
    return Status(Code::kUnsupported, "q8 KV cache is not implemented yet (use f16)");
  }
  if (options.max_logit_rows == 0) {
    return Status(Code::kInvalidArgument, "max_logit_rows must be positive");
  }

  const StatePool::Shape wanted = options.pool_shape(plan);
  const bool clamp = options.allow_clamp_context;
  auto& ledger = rt.memory();
  const resource::MemoryLedger::Room room{.bytes = StatePool::essential_bytes(plan, wanted, clamp),
                                          .need = resource::Need::kEssential};

  // What the size function found out. It runs under the ledger's lock, so it must not ask the
  // ledger anything: the texts of the errors are made once the grant has returned.
  struct Found {
    StatePool::Sizing sized;
    uint64_t available = 0;
    bool no_fit = false;  // not even the context that is the least to ask for fits
    bool yield = false;   // it would, without what the Neural Engine holds
  } found;
  // The Neural Engine's share never costs a session the context it asked for.
  bool sharing = model.ane().loaded();
  const auto attempt = [&] {
    found = {};
    return ledger.grant(
        "a session", room,
        [&](const resource::AdmissionView& v) -> Result<std::vector<resource::MemoryLedger::Part>> {
          auto sized = StatePool::size(plan, wanted, clamp, v.available);
          if (!sized.is_ok()) {
            return sized.status();
          }
          found.sized = sized.value();
          found.available = v.available;
          found.yield = sharing && found.sized.fit_context < std::max(1U, options.max_context);
          found.no_fit = !found.yield && !found.sized.fits;
          if (found.yield || found.no_fit) {
            return Status(Code::kOutOfMemory, "");
          }
          return StatePool::parts(plan, found.sized.shape);
        });
  };
  auto granted = attempt();
  if (!granted.is_ok() && found.yield) {
    model.ane().yield();
    sharing = false;
    granted = attempt();
  }
  if (!granted.is_ok()) {
    if (!found.no_fit) {
      return granted.status();
    }
    if (options.max_context == 0) {
      return Status(Code::kOutOfMemory, "no memory left for a session (" + ledger.describe() + ")");
    }
    return Status(Code::kOutOfMemory,
                  "max_context " + std::to_string(options.max_context) + " needs state " +
                      resource::format_bytes(StatePool::state_bytes(plan, wanted)) + " (up to " +
                      resource::format_bytes(plan.state_bytes_per_position) + " per position) + " +
                      resource::format_bytes(StatePool::fixed_bytes(plan, wanted)) +
                      " activations, but only " + resource::format_bytes(found.available) +
                      " is available (" + ledger.describe() + "); at most " +
                      std::to_string(found.sized.fit_context) + " positions fit");
  }
  const StatePool::Shape shape = found.sized.shape;
  if (options.max_context > shape.max_ctx) {
    log::warn("clamping max_context from " + std::to_string(options.max_context) + " to " +
              std::to_string(found.sized.fit_context) + " to fit memory (" + ledger.describe() +
              ")");
  }

  auto pool = StatePool::create(*rt.gpu(), plan, shape, rope_inv_freq(plan),
                                std::move(granted.value()[0]), std::move(granted.value()[1]));
  if (!pool.is_ok()) {
    return pool.status();
  }
  std::unique_ptr<Session> s(new Session(model, std::move(pool.value()), shape, options));
  model.attach_session();
  model.ane().load();
  return s;
}

Session::Session(Model& model, std::unique_ptr<StatePool> pool, const StatePool::Shape& shape,
                 const SessionOptions& options)
    : model_(model),
      pool_(std::move(pool)),
      sampler_(model.plan().arch.vocab_size),
      carry_(model.plan().carry_bytes != 0 ? shape.carry_slots : 0),
      max_ctx_(shape.max_ctx),
      exact_first_tokens_(options.exact_first_tokens),
      pacer_(static_cast<uint32_t>(model.plan().layers.size()), shape.max_rows,
             model.forward().prefill_times(), model.runtime().max_command_buffer_us() * 1e-6) {
  history_.reserve(max_ctx_);
}

Session::~Session() {
  pool_.reset();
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

std::shared_ptr<AneOffload> Session::sharing(size_t remaining) const {
  auto offload = model_.offload();
  if (offload == nullptr || !pacer_.may_share()) {
    return nullptr;
  }
  const bool fits = std::min<size_t>(remaining, offload->tokens()) <= pool_->gpu_state().max_rows;
  const bool wanted = tap_ != nullptr || offload->pays(remaining, core::monotonic_seconds());
  return fits && wanted ? offload : nullptr;
}

Session::Step Session::product_pass(size_t remaining) const {
  auto products = model_.products();
  if (products == nullptr || !pacer_.may_share()) {
    return {};
  }
  const uint32_t rows = pool_->gpu_state().max_rows;
  if (tap_ != nullptr) {  // a chunk by itself, with the largest graphs
    const uint32_t set = products->sets() - 1;
    if (products->tokens() > rows) {
      return {};
    }
    return {.tokens = std::min<size_t>(products->tokens(), remaining),
            .products = std::move(products),
            .product_set = set};
  }
  const PassPlanner::Pass pass =
      products->next_pass(remaining, history_.size(), core::monotonic_seconds());
  if (!pass.set || products->chunk_rows(*pass.set, pass.tokens) > rows) {
    return {};
  }
  return {.tokens = pass.tokens, .products = std::move(products), .product_set = *pass.set};
}

uint32_t Session::layers_per_cb(const GpuPacer::Pass& pass) const {
  return pacer_.layers_per_cb(pass, model_.runtime().max_command_buffer_us() * 1e-6);
}

void Session::record_timing(const GpuPacer::Pass& pass, const backends::metal::GpuTiming& timing) {
  auto& rt = model_.runtime();
  auto& stats = rt.stats();
  stats.gpu_seconds += timing.gpu_seconds - timing.event_wait_seconds;
  stats.gpu_wait_seconds += timing.event_wait_seconds;
  duty_.note(timing.gpu_seconds - timing.event_wait_seconds);
  stats.max_cb_gpu_seconds = std::max(stats.max_cb_gpu_seconds, timing.max_cb_gpu_seconds);
  stats.cb_gap_seconds += timing.cb_gap_seconds;
  stats.command_buffer_count += timing.cb_count;
  if (pacer_.observe(pass, timing, rt.max_command_buffer_us() * 1e-6)) {
    log::warn("GPU watchdog: command buffer took " +
              std::to_string(static_cast<uint64_t>(timing.max_cb_gpu_seconds * 1e3)) +
              " ms (limit " + std::to_string(rt.max_command_buffer_us() / 1000) + " ms" +
              (timing.impacting_interactivity ? ", ImpactingInteractivity" : "") + "); " +
              (pass.kind == GpuPacer::Kind::kShared
                   ? "prefill runs on the GPU alone for a while"
                   : "prefill chunk is now " + std::to_string(pacer_.prefill_chunk())));
  }
}

Status Session::check_state() const {
  if (!pool_) {
    return {Code::kMemoryPressure, "session state was released under memory pressure"};
  }
  // Passes and truncate() keep what is needed, an import may not have had it.
  if ((whole_from_ != 0 && !holds(history_.size())) ||
      carry_.held(history_.size()) != history_.size()) {
    return {Code::kInvalidArgument, "the imported state lacks what the next token reads"};
  }
  return Status::ok();
}

size_t Session::held_from(uint32_t capacity) const {
  return std::max(whole_from_, written_ > capacity ? written_ - capacity : 0);
}

bool Session::holds(size_t n) const {
  return std::ranges::all_of(pool_->windows(), [&](const StatePool::Window& w) {
    return held_from(w.capacity) <= (n > w.window ? n - w.window : 0);
  });
}

Status Session::pressure_error(const char* what) const {
  return {Code::kMemoryPressure,
          std::string(what) + ": " + std::string(model_.runtime().watchdog().state().reason)};
}

Status Session::forward(std::span<const int32_t> tokens, Logits logits, const Step& step) {
  const auto& [_, offload, products, product_set] = step;
  const auto& st = pool_->gpu_state();
  const auto rows = static_cast<uint32_t>(tokens.size());
  std::memcpy(st.tokens->contents(), tokens.data(), tokens.size_bytes());
  logits_valid_ = false;
  const auto pos0 = static_cast<uint32_t>(history_.size());
  written_ = std::max(written_, size_t{pos0} + rows);  // also if the pass fails
  RunOptions options{.logits = logits,
                     .carry = carry_.advance(pos0, size_t{pos0} + rows),
                     .tap = tap_,
                     .profiler = profiler_};
  const GpuPacer::Pass alone{.kind = rows == 1 ? GpuPacer::Kind::kDecode : GpuPacer::Kind::kPrefill,
                             .rows = rows,
                             .chunk = rows};
  GpuPacer::Pass pass = alone;
  if (offload != nullptr) {
    options.offload = offload.get();
    const bool one_chunk = tap_ != nullptr || logits == Logits::kAll;
    options.chunk_rows = one_chunk ? offload->tokens() : offload->chunk_rows(rows);
    pass = {
        .kind = GpuPacer::Kind::kShared, .rows = rows, .chunk = std::min(rows, options.chunk_rows)};
  }
  if (products != nullptr) {
    options.products = products.get();
    options.product_set = product_set;
    options.chunk_rows =
        tap_ != nullptr ? products->tokens(product_set) : products->chunk_rows(product_set, rows);
    pass = {
        .kind = GpuPacer::Kind::kShared, .rows = rows, .chunk = std::min(rows, options.chunk_rows)};
  }
  options.layers_per_cb = layers_per_cb(pass);
  duty_.wait_turn(model_.runtime().gpu_duty_cycle_pct());
  backends::metal::GpuTiming timing;
  Status s = model_.forward().run(st, rows, pos0, options, timing);
  if (!s.is_ok() && ((options.offload != nullptr && offload->failed()) ||
                     (options.products != nullptr && products->failed()))) {
    // Nothing of the failed pass is kept: the same tokens overwrite the same positions, and what
    // they started from is still in its slot.
    model_.ane().retire(s.message());
    pass = alone;
    options.offload = nullptr;
    options.products = nullptr;
    options.chunk_rows = 0;
    options.layers_per_cb = layers_per_cb(pass);
    timing = {};
    s = model_.forward().run(st, rows, pos0, options, timing);
  }
  if (offload != nullptr) {
    model_.runtime().stats().ane_seconds += offload->take_busy_seconds();
  }
  if (products != nullptr) {
    model_.runtime().stats().ane_seconds += products->take_busy_seconds();
  }
  record_timing(pass, timing);
  if (!s.is_ok()) {
    carry_.drop_after(pos0);
    return s;
  }
  model_.weights().used();
  history_.insert(history_.end(), tokens.begin(), tokens.end());
  logits_valid_ = logits != Logits::kNone;
  logits_at_ = {.alt = false, .row = logits == Logits::kAll ? rows - 1 : 0};
  return Status::ok();
}

// Pauses new prefill chunks while the system is under L2 pressure; fails when that lasts or gets
// worse (ADR-007 ④). Asks for the pressure itself, not for the level, which outlives it by more
// than the longest wait.
Status Session::wait_out_pressure() {
  using resource::WatchdogLevel;
  const auto& watchdog = model_.runtime().watchdog();
  const uint32_t max_wait_ms = watchdog.config().l2_prefill_wait_ms;
  const auto released = [&] { return watchdog.level() == WatchdogLevel::kL3Release; };
  const auto pressing = [&] { return watchdog.sampled_level() == WatchdogLevel::kL2Throttle; };
  if (pressing()) {
    const double start = core::monotonic_seconds();
    const std::string why(watchdog.state().reason);
    for (uint32_t waited_ms = 0; pressing() && !released() && waited_ms < max_wait_ms;
         waited_ms += 25) {
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    const double waited = core::monotonic_seconds() - start;
    model_.runtime().stats().pressure_wait_seconds += waited;
    log::warn("prefill paused for " + std::to_string(static_cast<uint32_t>(waited * 1e3)) +
              " ms: " + why);
  }
  if (released()) {
    release_state();
    return pressure_error("prefill aborted under memory pressure L3");
  }
  if (pressing()) {
    return pressure_error("prefill paused under memory pressure L2");
  }
  return Status::ok();
}

Session::Step Session::next_pass(size_t remaining) const {
  Step shared = product_pass(remaining);
  auto offload = shared.products == nullptr ? sharing(remaining) : nullptr;
  if (shared.products == nullptr && offload == nullptr) {
    return {.tokens = std::min<size_t>(pacer_.prefill_chunk(), remaining)};
  }
  constexpr uint32_t kExactFirstTokens = 8;  // with graphs whose manifest does not say it
  const size_t exact = exact_first_tokens_.value_or(
      shared.products != nullptr ? shared.products->exact_first_tokens() : kExactFirstTokens);
  if (history_.size() < exact && tap_ == nullptr) {
    return {.tokens = std::min(exact - history_.size(), remaining)};
  }
  if (shared.products != nullptr) {
    return shared;
  }
  // Chunks as the Neural Engine is best at, side by side so that it does not wait for the GPU.
  const size_t chunks = tap_ != nullptr ? 1 : kPassChunks;
  const size_t tokens = std::min<size_t>(chunks * offload->tokens(), remaining);
  return {.tokens = tokens, .offload = std::move(offload)};
}

Status Session::prefill(std::span<const int32_t> tokens) {
  if (auto s = check_state(); !s.is_ok()) {
    return s;
  }
  if (auto s = check_tokens(tokens); !s.is_ok()) {
    return s;
  }
  const double t0 = core::monotonic_seconds();
  if (auto s = run_prompt(tokens); !s.is_ok()) {
    return s;
  }
  carry_.mark(history_.size());
  auto& stats = model_.runtime().stats();
  stats.prefill_tokens += tokens.size();
  stats.prefill_seconds += core::monotonic_seconds() - t0;
  return Status::ok();
}

Status Session::run_prompt(std::span<const int32_t> tokens) {
  for (size_t i = 0; i < tokens.size();) {
    if (auto s = wait_out_pressure(); !s.is_ok()) {
      return s;
    }
    const Step step = next_pass(tokens.size() - i);
    const Logits logits = i + step.tokens == tokens.size() ? Logits::kLast : Logits::kNone;
    if (auto s = forward(tokens.subspan(i, step.tokens), logits, step); !s.is_ok()) {
      return s;
    }
    i += step.tokens;
  }
  return Status::ok();
}

Status Session::prefill_all_logits(std::span<const int32_t> tokens, const LogitsFn& fn) {
  if (auto s = check_state(); !s.is_ok()) {
    return s;
  }
  if (auto s = check_tokens(tokens); !s.is_ok()) {
    return s;
  }
  const auto& st = pool_->gpu_state();
  for (size_t i = 0; i < tokens.size();) {
    const size_t most = std::min<size_t>(st.max_logit_rows, tokens.size() - i);
    Step step = product_pass(most);
    if (step.products == nullptr) {
      step.offload = sharing(tokens.size() - i);
      step.tokens = step.offload != nullptr ? std::min<size_t>(step.offload->tokens(), most) : most;
    }
    const auto part = tokens.subspan(i, step.tokens);
    if (auto s = forward(part, Logits::kAll, step); !s.is_ok()) {
      return s;
    }
    fn(i, static_cast<uint32_t>(part.size()), static_cast<const float*>(st.logits->contents()));
    i += part.size();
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
  // rewritten with identical values). A recurrent state may have to start further back.
  const size_t from = carry_.held(history_.size() - 1);
  if (from + 1 == history_.size()) {
    const int32_t last = history_.back();
    history_.pop_back();
    return forward(std::span<const int32_t>(&last, 1), Logits::kLast, {});
  }
  const std::vector<int32_t> again(history_.begin() + static_cast<ptrdiff_t>(from), history_.end());
  history_.resize(from);
  return run_prompt(again);
}

float* Session::logits_row() const {
  const auto view = logits_view();
  return static_cast<float*>(view.buf->contents()) + view.offset / sizeof(float);
}

backends::metal::BufView Session::logits_view() const {
  const auto& st = pool_->gpu_state();
  return {logits_at_.alt ? st.logits_alt : st.logits,
          static_cast<uint64_t>(logits_at_.row) * model_.plan().arch.vocab_size * sizeof(float)};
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
  if (wd == resource::WatchdogLevel::kL0Normal) {
    return false;
  }
  if (wd == resource::WatchdogLevel::kL3Release) {
    return true;
  }
  const uint32_t pause_ms = wd == resource::WatchdogLevel::kL2Throttle
                                ? rt.policy().l2_step_pause_ms
                                : rt.policy().l1_step_pause_ms;
  if (pause_ms != 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(pause_ms));
  }
  return false;
}

Result<int32_t> Session::draw(const sampling::SamplingParams& params,
                              std::span<const uint32_t> mask) {
  if (auto s = check_state(); !s.is_ok()) {
    return s;
  }
  if (watchdog_wants_release()) {
    release_state();
    return pressure_error("decode aborted under memory pressure L3");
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
  // The sampler applies the mask and the penalty in place, so nothing else may be drawn from them.
  logits_valid_ = mask.empty() && params.repetition_penalty == 1.0F;
  return token;
}

Result<int32_t> Session::decode(const sampling::SamplingParams& params,
                                std::span<const uint32_t> mask) {
  const double t0 = core::monotonic_seconds();
  auto token = draw(params, mask);
  if (token.is_ok()) {
    const int32_t t = token.value();
    if (auto s = forward(std::span<const int32_t>(&t, 1), Logits::kLast, {}); !s.is_ok()) {
      return s;
    }
    auto& stats = model_.runtime().stats();
    stats.decode_tokens += 1;
    stats.decode_seconds += core::monotonic_seconds() - t0;
  }
  return token;
}

Result<size_t> Session::truncate(size_t keep_tokens) {
  if (keep_tokens > history_.size()) {
    return Status(Code::kInvalidArgument, "truncate: keep_tokens > n_tokens");
  }
  // Without its window a layer would have to start over, and so would every layer before it.
  const size_t back_to = carry_.held(keep_tokens);
  const size_t kept = pool_ != nullptr && holds(back_to) ? back_to : 0;
  if (kept < history_.size()) {
    history_.resize(kept);
    logits_valid_ = false;
  }
  carry_.drop_after(kept);
  if (kept == 0) {
    written_ = 0;
    whole_from_ = 0;
  }
  return kept;
}

void Session::release_state() {
  pool_.reset();
  history_.clear();
  carry_.drop_after(0);
  written_ = 0;
  whole_from_ = 0;
  logits_valid_ = false;
  logits_at_ = {};
  model_.ane().yield();
}

}  // namespace sydrix::runtime
