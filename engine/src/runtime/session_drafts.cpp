// Session::generate() with drafts: guessed tokens run together with the next one (ADR-025).
#include <algorithm>
#include <array>
#include <cstring>
#include <utility>

#include "common/sdx_shared.h"
#include "runtime/cpu_span.hpp"
#include "runtime/session.hpp"

namespace sydrix::runtime {

using backends::metal::AutoreleaseScope;
using backends::metal::BufView;
using backends::metal::CommandStream;
using backends::metal::GpuTiming;

Draft Session::guess(uint32_t most) {
  Draft draft;
  if (draft_source_) {
    draft.count = std::min(most, draft_source_(history_, draft.tokens));
    return draft;
  }
  draft = draft_index_.find(history_, most);
  if (draft.count == 0) {
    return draft;
  }
  std::array<double, kMaxDraftRows> seconds;
  for (uint32_t i = 0; i < seconds.size(); ++i) {
    seconds[i] = pacer_.decode_seconds(i + 1);
  }
  draft.count = draft_policy_.length(draft.match, draft.count, seconds);
  if (draft.count == 0) {
    draft_policy_.pass_up(draft.match);
  }
  return draft;
}

// A pass runs tokens and then draws the ones after them, so the next token is known before it is
// run: that is where a guess can start. A pass with a guess draws a token from every row of its
// logits, each with the random number of its position. The first of them is right in any case, and
// each of the others is as long as the guess before it was: so all tokens are drawn from the same
// logits with the same numbers as without guesses.
//
// Where there is nothing to guess two passes of one token are in flight, as in
// generate_pipelined(). The second one takes its token from the GPU, so it is not submitted when a
// guess is likely to follow, nor behind a pass that has one: where that ends is not known yet.
Status Session::generate_drafted(const GenerateOptions& options, const TokenCallback& on_token,
                                 GenerateResult& result) {
  const auto& st = pool_->gpu_state();
  const uint64_t row_bytes = uint64_t{model_.plan().arch.vocab_size} * sizeof(float);
  std::array<SdxSampleParams, kMaxDraftRows> draws;
  draws.fill(gpu_draw(options.sampling));

  struct Flight {
    size_t pos0 = 0;
    uint32_t rows = 0;  // none: the first pass only draws
    Draft draft;        // the rows after the first
    LogitsAt logits;    // of the first row
    CarrySlots carry;
    bool rewinds = false;
  };
  std::array<Flight, kGenSlots> flights;
  uint32_t submitted = 0;
  uint32_t retired = 0;
  // The first `ran` tokens of the history have been run and `logits` are those after them. One more
  // may have been accepted; the next pass runs it, or the one that is in flight.
  size_t ran = history_.size();
  size_t sound = ran;  // the last place where the recurrent state is certain to be that of its tokens
  LogitsAt logits;
  DraftPass::Rewind rewind;  // of the state after `ran` tokens, for the next pass
  bool done = false;
  bool release = false;
  Status error = Status::ok();

  const auto view_of = [&](const LogitsAt& at) {
    return BufView{at.alt ? st.logits_alt : st.logits, at.row * row_bytes};
  };
  const auto slot_view = [&](uint32_t pass) {
    return BufView{st.gen_tokens, (pass % kGenSlots) * kGenSlotWords * sizeof(int32_t)};
  };
  // Runs `f.rows` tokens from `tokens` on after bringing the state back if that is due, and draws
  // `n_draws`.
  const auto submit = [&](Flight f, BufView tokens, uint32_t n_draws) {
    duty_.wait_turn(model_.runtime().gpu_duty_cycle_pct());
    const CpuSpan span(pipeline_trace_, "encode");
    const uint32_t i = submitted++;
    if (f.rows != 0) {
      written_ = std::max(written_, f.pos0 + f.rows);
      f.carry = carry_.advance(f.pos0, f.pos0 + f.rows);
      ++draft_stats_.passes;
    }
    f.rewinds = rewind.rows != 0;
    flights[i % kGenSlots] = f;
    for (uint32_t r = 0; r < n_draws; ++r) {
      set_position(draws[r], options.sampling.seed, f.pos0 + std::min(f.rows, 1U) + r);
    }
    const DraftPass pass{.rewind = std::exchange(rewind, {}),
                         .tokens = tokens,
                         .rows = f.rows,
                         .pos0 = static_cast<uint32_t>(f.pos0),
                         .carry = f.carry,
                         .logits = view_of(f.logits),
                         .drawn = slot_view(i),
                         .draws = std::span(draws).first(n_draws)};
    const GpuPacer::Pass shape{.rows = std::max(f.rows, 1U)};
    const Status s =
        model_.forward().submit(st, pass, layers_per_cb(shape), pending_[i % kGenSlots]);
    if (s.is_ok()) {
      model_.weights().used();  // the pass is on its way to the GPU, which reads all the weights
    }
    return s;
  };
  // Logits of one row that are not `at`.
  const auto other = [](const LogitsAt& at) { return LogitsAt{.alt = !at.alt, .row = 0}; };

  // Submits what can be run or drawn now.
  const auto fill = [&]() -> Status {
    while (submitted - retired < kGenSlots) {
      const bool idle = submitted == retired;
      if (!done && watchdog_wants_release()) {
        release = true;
        return Status::ok();
      }
      if (submitted == 0) {
        if (auto s = ensure_logits(); !s.is_ok()) {
          return s;
        }
        logits = logits_at_;
        logits_valid_ = false;
        if (auto s = submit({.pos0 = ran, .logits = logits}, {}, 1); !s.is_ok()) {
          return s;
        }
        continue;
      }
      if (done) {
        // The last token has to be run as well, and the state has to be that after it.
        if (!idle || (history_.size() == ran && rewind.rows == 0)) {
          return Status::ok();
        }
        const auto rows = static_cast<uint32_t>(history_.size() - ran);
        std::memcpy(st.tokens->contents(), history_.data() + ran, rows * sizeof(int32_t));
        return submit({.pos0 = ran, .rows = rows, .logits = other(logits)}, {st.tokens}, 0);
      }
      if (idle) {
        // The token at `ran` is known, and after it there is room for a guess.
        const size_t room =
            std::min<size_t>(max_ctx_ - history_.size(), options.max_tokens - result.n_tokens);
        Flight f{.pos0 = ran, .rows = 1, .logits = other(logits)};
        f.draft = guess(static_cast<uint32_t>(std::min<size_t>(room, st.draft_rows - 1)));
        f.rows += f.draft.count;
        if (f.rows > 1) {
          f.logits = {.alt = true, .row = 0};  // which has room for them
        }
        auto* tokens = static_cast<int32_t*>(st.tokens->contents());
        tokens[0] = history_.back();
        std::copy_n(f.draft.tokens.begin(), f.draft.count, tokens + 1);
        if (auto s = submit(f, {st.tokens}, f.rows); !s.is_ok()) {
          return s;
        }
        continue;
      }
      const Flight& ahead = flights[(submitted - 1) % kGenSlots];
      const size_t next = ahead.pos0 + ahead.rows;
      if (ahead.rows > 1 || next + 1 > max_ctx_ || guess(st.draft_rows - 1).count != 0) {
        return Status::ok();
      }
      if (auto s = submit({.pos0 = next, .rows = 1, .logits = other(ahead.logits)},
                          slot_view(submitted - 1), 1);
          !s.is_ok()) {
        return s;
      }
    }
    return Status::ok();
  };

  while (true) {
    error = fill();
    if (release || !error.is_ok() || retired == submitted) {
      break;
    }
    const uint32_t slot = retired % kGenSlots;
    const Flight f = flights[slot];
    AutoreleaseScope scope;
    GpuTiming timing;
    error = CommandStream::wait(pending_[slot], timing, pipeline_trace_);
    // What else such a pass does says nothing about the time for its tokens.
    record_timing({.rows = std::max(f.rows, 1U)}, timing, /*whole=*/f.rows != 0 && !f.rewinds);
    ++retired;
    if (!error.is_ok()) {
      break;
    }
    if (done && f.rows != 0 && f.pos0 >= history_.size()) {
      ++result.discarded_steps;  // it ran the token that was refused
      continue;
    }
    if (f.rows != 0) {
      ran = f.pos0 + 1;
      logits = f.logits;
    }
    sound = ran;
    if (done) {
      continue;  // nobody wants what comes after the last token
    }
    const auto* drawn = static_cast<const int32_t*>(st.gen_tokens->contents()) +
                        static_cast<size_t>(slot) * kGenSlotWords;
    uint32_t right = 0;
    while (right < f.draft.count && drawn[right] == f.draft.tokens[right]) {
      ++right;
    }
    if (f.draft.count != 0) {
      draft_policy_.learn(f.draft.match, f.draft.count, right);
      draft_stats_.tried += f.draft.count;
      draft_stats_.right += right;
    }
    const CpuSpan span(pipeline_trace_, "callback");
    for (uint32_t i = 0; i <= right && !done; ++i) {
      done = accept_token(drawn[i], options, on_token, result);
      if (result.reason == FinishReason::kRefused) {
        break;
      }
      history_.push_back(drawn[i]);
      if (i < right) {  // it was guessed, so it has been run
        ++ran;
        ++logits.row;
      }
    }
    if (const auto rows = static_cast<uint32_t>(ran - f.pos0); rows < f.rows) {
      // The rows after that wrote to positions that later ones overwrite, but the recurrent state
      // has all of them in it.
      carry_.shorten(f.pos0 + f.rows, ran);
      if (model_.plan().carry_bytes != 0) {
        rewind = {.carry = f.carry, .pos0 = static_cast<uint32_t>(f.pos0), .rows = rows};
        sound = f.pos0;
      }
    } else {
      sound = ran;
    }
  }

  // Only after an error, or when the state is to be released.
  for (; retired < submitted; ++retired) {
    AutoreleaseScope scope;
    GpuTiming timing;
    (void)CommandStream::wait(pending_[retired % kGenSlots], timing);
    record_timing({}, timing, /*whole=*/false);
    ++result.discarded_steps;
  }
  if (release) {
    release_state();
    result.reason = FinishReason::kMemoryPressure;
    return Status::ok();
  }
  if (!error.is_ok()) {
    // A token that has been accepted but not run is taken back, and so is a state that the failed
    // pass may not have brought back: truncate() finds the one before it.
    result.n_tokens -= static_cast<uint32_t>(history_.size() - ran);
    history_.resize(ran);
    draft_index_.drop_after(ran);
    carry_.drop_after(sound);
    logits_valid_ = false;
    return error;
  }
  carry_.drop_after(history_.size());
  logits_at_ = logits;
  logits_valid_ = true;
  return Status::ok();
}

}  // namespace sydrix::runtime
