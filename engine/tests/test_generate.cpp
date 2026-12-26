// ADR-008 ⑤ on synthetic models: Session::generate() (GPU sampling, two steps in flight) against
// repeated decode(), the GPU sampling kernels against the CPU sampler, watchdog behaviour and the
// C ABI. Nothing here loads a real model.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <vector>

#include "core/clock.hpp"
#include "sampling/sampler.hpp"
#include "support/engine_fixture.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::Code;
using sydrix::runtime::FinishReason;
using sydrix::runtime::GenerateOptions;
using sydrix::runtime::GenerateResult;
using sydrix::runtime::Session;
using sydrix::runtime::SessionOptions;
using sydrix::runtime::Verdict;
using sydrix::sampling::SamplingParams;
using sydrix::test::healthy_memory;
using sydrix::test::kGiB;
using sydrix::test::load_tiny;
using sydrix::test::make_session;
using sydrix::test::TinyConfig;
using sydrix::test::token_seq;

std::vector<float> copy_logits(const Session& s) {
  const auto l = s.pending_logits();
  return {l.begin(), l.end()};
}

struct Outcome {
  std::vector<int32_t> tokens;
  GenerateResult result;
  sydrix::Status status;
};

// generate() collecting the accepted tokens; `stop_after` > 0 makes the callback ask to stop once
// that many tokens were accepted.
Outcome run_generate(Session& s, const GenerateOptions& options, uint32_t stop_after = 0) {
  Outcome out;
  auto on_token = [&](int32_t t) {
    out.tokens.push_back(t);
    return stop_after == 0 || out.tokens.size() < stop_after;
  };
  out.status = s.generate(options, on_token, out.result);
  return out;
}

std::vector<int32_t> decode_n(Session& s, const SamplingParams& p, size_t n) {
  std::vector<int32_t> out;
  for (size_t i = 0; i < n; ++i) {
    auto t = s.decode(p, {});
    CHECK(t.is_ok());
    if (!t.is_ok()) {
      break;
    }
    out.push_back(t.value());
  }
  return out;
}

// History, KV and pending logits of `a` equal those of `b`: same tokens and pending logits now,
// and the same continuation with decode() and with prefill().
void check_same_state(Session& a, Session& b, const SamplingParams& greedy, size_t n_decode = 4,
                      bool prefill_too = true) {
  CHECK(a.n_tokens() == b.n_tokens());
  CHECK(std::equal(a.tokens().begin(), a.tokens().end(), b.tokens().begin(), b.tokens().end()));
  const auto la = copy_logits(a);
  const auto lb = copy_logits(b);
  CHECK(!la.empty() && la == lb);
  CHECK(decode_n(a, greedy, n_decode) == decode_n(b, greedy, n_decode));
  if (!prefill_too) {
    return;
  }
  const auto extra = token_seq(3, 96, 17);
  CHECK(a.prefill(extra).is_ok());
  CHECK(b.prefill(extra).is_ok());
  CHECK(copy_logits(a) == copy_logits(b));
  CHECK(decode_n(a, greedy, 2) == decode_n(b, greedy, 2));
}

}  // namespace

TEST_CASE("generate: greedy equals repeated decode for several lengths") {
  TinyConfig c;
  auto fx = load_tiny(c, "gen_greedy.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto prompt = token_seq(9, c.vocab, 3);
  const SamplingParams greedy;
  for (const uint32_t n : {1U, 2U, 3U, 7U, 20U, 41U}) {
    auto a = make_session(*fx->model, 128);
    auto b = make_session(*fx->model, 128);
    CHECK(a->prefill(prompt).is_ok());
    CHECK(b->prefill(prompt).is_ok());
    GenerateOptions options;
    options.sampling = greedy;
    options.max_tokens = n;
    const auto got = run_generate(*a, options);
    CHECK(got.status.is_ok());
    CHECK(got.result.n_tokens == n);
    CHECK(got.result.reason == FinishReason::kMaxTokens);
    CHECK(got.tokens.size() == n);
    CHECK(got.result.discarded_steps == 0);  // nothing is submitted past max_tokens
    CHECK(got.tokens == decode_n(*b, greedy, n));
    check_same_state(*a, *b, greedy);
  }
  const auto stats = fx->runtime->stats();
  CHECK(stats.decode_tokens >= 1 + 2 + 3 + 7 + 20 + 41);
  CHECK(stats.decode_seconds > 0.0);
  CHECK(stats.gpu_seconds > 0.0);
  CHECK(stats.command_buffer_count > 0);
}

TEST_CASE("generate: sampled tokens equal repeated decode (GPU path and CPU fallback)") {
  TinyConfig c;
  auto fx = load_tiny(c, "gen_sampled.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto prompt = token_seq(7, c.vocab, 5);
  struct Case {
    const char* name;
    SamplingParams p;
  };
  std::vector<Case> cases;
  {
    SamplingParams p;
    p.temperature = 0.9F;
    p.top_k = 40;
    p.top_p = 0.95F;
    p.min_p = 0.02F;
    p.seed = 11;
    cases.push_back({"gpu top_k 40 + top_p + min_p", p});
    p.top_k = 1;
    cases.push_back({"gpu top_k 1", p});
    p.top_k = 64;
    p.top_p = 1.0F;
    p.min_p = 0.0F;
    p.temperature = 1.7F;
    p.seed = 99;
    cases.push_back({"gpu top_k 64 hot", p});
    p.top_k = 0;  // no top-k: CPU sampler
    cases.push_back({"cpu top_k off", p});
    p.top_k = 30;
    p.repetition_penalty = 1.2F;  // penalty: CPU sampler
    cases.push_back({"cpu repetition penalty", p});
    p.top_k = 65;
    p.repetition_penalty = 1.0F;
    cases.push_back({"cpu top_k 65", p});
  }
  for (const auto& tc : cases) {
    auto a = make_session(*fx->model, 128);
    auto b = make_session(*fx->model, 128);
    CHECK(a->prefill(prompt).is_ok());
    CHECK(b->prefill(prompt).is_ok());
    GenerateOptions options;
    options.sampling = tc.p;
    options.max_tokens = 24;
    const auto got = run_generate(*a, options);
    CHECK(got.status.is_ok());
    CHECK(got.result.n_tokens == 24);
    const auto want = decode_n(*b, tc.p, 24);
    if (got.tokens != want) {
      std::fprintf(stderr, "  %s: generate and decode differ\n", tc.name);
    }
    CHECK(got.tokens == want);
    SamplingParams greedy;
    check_same_state(*a, *b, greedy);
  }
}

TEST_CASE("generate: stop token at the first, a middle and the last position") {
  TinyConfig c;
  auto fx = load_tiny(c, "gen_stop.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const SamplingParams greedy;
  // Several prompts until the greedy continuation has the shape the test needs: a token that
  // first occurs at the position under test.
  for (uint32_t seed = 1; seed <= 6; ++seed) {
    const auto prompt = token_seq(6 + seed, c.vocab, seed);
    auto ref = make_session(*fx->model, 128);
    CHECK(ref->prefill(prompt).is_ok());
    const auto seq = decode_n(*ref, greedy, 12);
    const auto first_at = [&](size_t i) {
      return std::find(seq.begin(), seq.end(), seq[i]) - seq.begin() == static_cast<long>(i);
    };
    for (const size_t p : {size_t{0}, size_t{5}, size_t{11}}) {
      if (!first_at(p)) {
        continue;
      }
      auto a = make_session(*fx->model, 128);
      auto b = make_session(*fx->model, 128);
      CHECK(a->prefill(prompt).is_ok());
      CHECK(b->prefill(prompt).is_ok());
      const int32_t stop[1] = {seq[p]};
      GenerateOptions options;
      options.sampling = greedy;
      options.max_tokens = 12;
      options.stop_tokens = stop;
      const auto got = run_generate(*a, options);
      CHECK(got.status.is_ok());
      CHECK(got.result.reason == FinishReason::kStopToken);
      CHECK(got.result.n_tokens == p + 1);                           // the stop token is accepted
      CHECK(got.result.discarded_steps == (p + 2 <= 12 ? 1U : 0U));  // the step behind it ran
      CHECK(got.tokens.size() == p + 1);
      CHECK(got.tokens.back() == seq[p]);
      CHECK(std::equal(got.tokens.begin(), got.tokens.end(), seq.begin()));
      CHECK(decode_n(*b, greedy, p + 1) == got.tokens);
      check_same_state(*a, *b, greedy);
    }
  }
}

TEST_CASE("generate: the callback can stop; it sees the stop token too") {
  TinyConfig c;
  auto fx = load_tiny(c, "gen_callback.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto prompt = token_seq(8, c.vocab, 4);
  const SamplingParams greedy;
  for (const uint32_t stop_after : {1U, 2U, 5U, 9U}) {
    auto a = make_session(*fx->model, 128);
    auto b = make_session(*fx->model, 128);
    CHECK(a->prefill(prompt).is_ok());
    CHECK(b->prefill(prompt).is_ok());
    GenerateOptions options;
    options.max_tokens = 50;
    const auto got = run_generate(*a, options, stop_after);
    CHECK(got.status.is_ok());
    CHECK(got.result.reason == FinishReason::kCallbackStop);
    CHECK(got.result.n_tokens == stop_after);
    CHECK(got.result.discarded_steps == 1);
    CHECK(decode_n(*b, greedy, stop_after) == got.tokens);
    check_same_state(*a, *b, greedy);
  }
  // A stop token wins over a stop request on the same token, and the callback saw it.
  auto a = make_session(*fx->model, 128);
  CHECK(a->prefill(prompt).is_ok());
  auto probe = make_session(*fx->model, 128);
  CHECK(probe->prefill(prompt).is_ok());
  const auto first = decode_n(*probe, greedy, 1);
  const int32_t stop[1] = {first[0]};
  GenerateOptions options;
  options.max_tokens = 50;
  options.stop_tokens = stop;
  const auto got = run_generate(*a, options, 1);
  CHECK(got.result.reason == FinishReason::kStopToken);
  CHECK(got.tokens == first);
}

// ADR-022. What is refused was never drawn: not in the history, the caches or the recurrent state.
TEST_CASE("generate: after a refused token the session is as before it, and goes on under a mask") {
  TinyConfig plain;
  TinyConfig recurrent;
  recurrent.mixers = {"kda", "gated_mla"};
  recurrent.context_length = 1024;
  SamplingParams greedy;
  SamplingParams hot;  // on the GPU
  hot.temperature = 0.9F;
  hot.top_k = 40;
  hot.seed = 11;
  SamplingParams cpu = hot;  // one step at a time, and the penalty changes the logits in place
  cpu.repetition_penalty = 1.3F;
  // Refuses the token after `accepted` others.
  const auto refuse = [](Session& s, const GenerateOptions& options, uint32_t accepted,
                         std::vector<int32_t>& tokens) {
    tokens.clear();
    int32_t refused = -1;
    GenerateResult result;
    const auto on_token = [&](int32_t t) {
      if (tokens.size() == accepted) {
        refused = t;
        return Verdict::kRefuse;
      }
      tokens.push_back(t);
      return Verdict::kGoOn;
    };
    CHECK(s.generate(options, on_token, result).is_ok());
    CHECK(result.reason == FinishReason::kRefused);
    CHECK(result.n_tokens == accepted);
    return refused;
  };
  for (const auto& c : {plain, recurrent}) {
    auto fx = load_tiny(c, "gen_refuse.sdx");
    if (!fx) {
      SKIP("GPU runtime / metallib unavailable");
    }
    const auto prompt = token_seq(33, c.vocab, 3);
    const std::vector<uint32_t> any((c.vocab + 31) / 32, 0xFFFFFFFFU);
    std::vector<int32_t> tokens;
    for (const auto& p : {greedy, hot, cpu}) {
      for (const uint32_t accepted : {0U, 1U, 2U, 3U, 4U, 9U}) {
        auto a = make_session(*fx->model, 128);
        auto b = make_session(*fx->model, 128);
        REQUIRE(a && b);
        CHECK(a->prefill(prompt).is_ok());
        CHECK(b->prefill(prompt).is_ok());
        GenerateOptions options;
        options.sampling = p;

        // The first time in a reply the state and the logits may have to be computed again, in
        // other passes than before, which round elsewhere.
        (void)refuse(*a, options, accepted, tokens);
        CHECK(tokens == decode_n(*b, p, accepted));
        CHECK(std::equal(a->tokens().begin(), a->tokens().end(), b->tokens().begin(),
                         b->tokens().end()));
        const auto la = copy_logits(*a);
        const auto lb = copy_logits(*b);
        CHECK(la.empty() == (p.repetition_penalty != 1.0F));
        if (!la.empty() && !lb.empty()) {
          float worst = 0;
          for (size_t t = 0; t < la.size(); ++t) {
            worst = std::max(worst, std::abs(la[t] - lb[t]));
          }
          CHECK(worst < 1e-2F);
        }

        // From then on nothing is computed again. Twice in a row: the second time the pending
        // logits are somewhere else.
        a = make_session(*fx->model, 128);
        b = make_session(*fx->model, 128);
        REQUIRE(a && b);
        CHECK(a->prefill(prompt).is_ok());
        CHECK(b->prefill(prompt).is_ok());
        CHECK(decode_n(*a, greedy, 1) == decode_n(*b, greedy, 1));
        for (int round = 0; round < 2; ++round) {
          options.first_mask = any;
          options.max_tokens = 100;
          const int32_t refused = refuse(*a, options, accepted, tokens);
          CHECK(tokens == decode_n(*b, p, accepted));

          // Everything but that token, as one mask for one token.
          auto mask = any;
          const auto r = static_cast<uint32_t>(refused);
          mask[r / 32] &= ~(1U << (r % 32));
          options.first_mask = mask;
          options.max_tokens = 5;
          const auto more = run_generate(*a, options);
          CHECK(more.status.is_ok());
          const auto first = b->decode(p, mask);
          REQUIRE(first.is_ok());
          CHECK(first.value() != refused);
          std::vector<int32_t> want{first.value()};
          for (const int32_t t : decode_n(*b, p, 4)) {
            want.push_back(t);
          }
          CHECK(more.tokens == want);
        }
        check_same_state(*a, *b, greedy);
      }
    }
  }
}

TEST_CASE("generate: a refused token leaves its logits pending, and a mask can end generation") {
  TinyConfig c;
  auto fx = load_tiny(c, "gen_refuse_ends.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto prompt = token_seq(9, c.vocab, 3);
  auto s = make_session(*fx->model, 12);
  REQUIRE(s != nullptr);
  CHECK(s->prefill(prompt).is_ok());
  const auto before = copy_logits(*s);
  GenerateResult result;
  const auto refuse = [](int32_t) { return Verdict::kRefuse; };
  CHECK(s->generate({}, refuse, result).is_ok());
  CHECK(result.reason == FinishReason::kRefused);
  CHECK(result.n_tokens == 0);
  CHECK(copy_logits(*s) == before);

  // One token allowed: it is that one, whatever the logits say. It can be the last in every way.
  std::vector<uint32_t> only((c.vocab + 31) / 32, 0U);
  only[0] = 1U << 7;
  const std::array<int32_t, 1> stop{7};
  GenerateOptions options;
  options.first_mask = only;
  options.stop_tokens = stop;
  auto got = run_generate(*s, options);
  CHECK(got.tokens == std::vector<int32_t>{7});
  CHECK(got.result.reason == FinishReason::kStopToken);
  options.stop_tokens = {};
  options.max_tokens = 1;
  got = run_generate(*s, options);
  CHECK(got.tokens == std::vector<int32_t>{7});
  CHECK(got.result.reason == FinishReason::kMaxTokens);
  options.max_tokens = 9;
  got = run_generate(*s, options);  // the context has room for one more
  CHECK(got.tokens == std::vector<int32_t>{7});
  CHECK(got.result.reason == FinishReason::kContextFull);

  CHECK(s->truncate(9).is_ok());
  const std::vector<uint32_t> none(only.size(), 0U);
  options.first_mask = none;
  CHECK(run_generate(*s, options).status.code() == Code::kInvalidArgument);
  options.first_mask = std::span(only).first(1);
  CHECK(run_generate(*s, options).status.code() == Code::kInvalidArgument);
  CHECK(copy_logits(*s).empty());  // a mask is applied in place, so they are computed again
  options = {};
  options.max_tokens = 2;
  auto fresh = make_session(*fx->model, 12);
  CHECK(fresh->prefill(prompt).is_ok());
  CHECK(run_generate(*s, options).tokens == decode_n(*fresh, {}, 2));
}

TEST_CASE("generate: context full, max_tokens 0 and 1, and continuing after each") {
  TinyConfig c;
  auto fx = load_tiny(c, "gen_limits.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto prompt = token_seq(10, c.vocab, 6);
  const SamplingParams greedy;

  // max_tokens 0: nothing happens, whatever the state.
  {
    auto a = make_session(*fx->model, 64);
    auto b = make_session(*fx->model, 64);
    CHECK(a->prefill(prompt).is_ok());
    CHECK(b->prefill(prompt).is_ok());
    GenerateOptions options;
    options.max_tokens = 0;
    const auto got = run_generate(*a, options);
    CHECK(got.status.is_ok());
    CHECK(got.result.n_tokens == 0);
    CHECK(got.result.reason == FinishReason::kMaxTokens);
    CHECK(a->n_tokens() == prompt.size());
    check_same_state(*a, *b, greedy);
  }
  // max_tokens 1.
  {
    auto a = make_session(*fx->model, 64);
    auto b = make_session(*fx->model, 64);
    CHECK(a->prefill(prompt).is_ok());
    CHECK(b->prefill(prompt).is_ok());
    GenerateOptions options;
    options.max_tokens = 1;
    const auto got = run_generate(*a, options);
    CHECK(got.result.n_tokens == 1);
    CHECK(got.result.reason == FinishReason::kMaxTokens);
    CHECK(got.tokens == decode_n(*b, greedy, 1));
    check_same_state(*a, *b, greedy);
  }
  // The context fills up: max_context = prompt + 5 leaves room for five tokens, and the step the
  // pipeline would run speculatively past the end must not be submitted.
  {
    const uint32_t room = 5;
    const auto max_ctx = static_cast<uint32_t>(prompt.size()) + room;
    auto a = make_session(*fx->model, max_ctx);
    auto b = make_session(*fx->model, max_ctx);
    CHECK(a->prefill(prompt).is_ok());
    CHECK(b->prefill(prompt).is_ok());
    GenerateOptions options;
    options.max_tokens = 100;
    const auto got = run_generate(*a, options);
    CHECK(got.status.is_ok());
    CHECK(got.result.n_tokens == room);
    CHECK(got.result.reason == FinishReason::kContextFull);
    CHECK(got.result.discarded_steps == 0);  // nothing is submitted past max_context
    CHECK(a->n_tokens() == max_ctx);
    CHECK(got.tokens == decode_n(*b, greedy, room));
    CHECK(copy_logits(*a) == copy_logits(*b));
    // Full: generating again accepts nothing; decode reports the same condition.
    const auto again = run_generate(*a, options);
    CHECK(again.status.is_ok());
    CHECK(again.result.n_tokens == 0);
    CHECK(again.result.reason == FinishReason::kContextFull);
    CHECK(a->decode(greedy, {}).status().code() == Code::kContextFull);
    // Continuing after truncating works like on a decode-built session.
    CHECK(a->truncate(prompt.size() + 2).is_ok());
    CHECK(b->truncate(prompt.size() + 2).is_ok());
    options.max_tokens = 2;
    const auto resumed = run_generate(*a, options);
    CHECK(resumed.result.n_tokens == 2);
    CHECK(resumed.tokens == decode_n(*b, greedy, 2));
    check_same_state(*a, *b, greedy, 1, false);  // one position of room is left
  }
  // max_tokens equal to the room: both limits hit on the same token; max_tokens is reported.
  {
    const auto max_ctx = static_cast<uint32_t>(prompt.size()) + 4;
    auto a = make_session(*fx->model, max_ctx);
    CHECK(a->prefill(prompt).is_ok());
    GenerateOptions options;
    options.max_tokens = 4;
    const auto got = run_generate(*a, options);
    CHECK(got.result.n_tokens == 4);
    CHECK(got.result.reason == FinishReason::kMaxTokens);
    CHECK(a->n_tokens() == max_ctx);
  }
  // Errors: nothing prefilled, bad sampling parameters.
  {
    auto a = make_session(*fx->model, 64);
    GenerateOptions options;
    options.max_tokens = 3;
    const auto empty = run_generate(*a, options);
    CHECK(empty.status.code() == Code::kInvalidArgument);
    CHECK(empty.result.n_tokens == 0);
    CHECK(a->prefill(prompt).is_ok());
    options.sampling.top_p = 0.0F;
    CHECK(run_generate(*a, options).status.code() == Code::kInvalidArgument);
    CHECK(a->n_tokens() == prompt.size());
  }
}

TEST_CASE("generate: after truncate the first step recomputes like decode") {
  TinyConfig c;
  auto fx = load_tiny(c, "gen_truncate.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto prompt = token_seq(14, c.vocab, 8);
  const SamplingParams greedy;
  auto a = make_session(*fx->model, 128);
  auto b = make_session(*fx->model, 128);
  CHECK(a->prefill(prompt).is_ok());
  CHECK(b->prefill(prompt).is_ok());
  CHECK(a->truncate(9).is_ok());
  CHECK(b->truncate(9).is_ok());
  CHECK(a->pending_logits().empty());
  GenerateOptions options;
  options.max_tokens = 6;
  const auto got = run_generate(*a, options);
  CHECK(got.tokens == decode_n(*b, greedy, 6));
  check_same_state(*a, *b, greedy);
  // generate() twice in a row equals one decode run: the logits alternate between two buffers.
  auto x = make_session(*fx->model, 128);
  auto y = make_session(*fx->model, 128);
  CHECK(x->prefill(prompt).is_ok());
  CHECK(y->prefill(prompt).is_ok());
  for (const uint32_t n : {3U, 4U, 1U, 5U}) {
    options.max_tokens = n;
    const auto part = run_generate(*x, options);
    CHECK(part.tokens == decode_n(*y, greedy, n));
    CHECK(copy_logits(*x) == copy_logits(*y));
  }
  check_same_state(*x, *y, greedy);
}

TEST_CASE("generate: the first draw reads the last row after a teacher-forced prefill") {
  TinyConfig c;
  auto fx = load_tiny(c, "gen_rows.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto prompt = token_seq(11, c.vocab, 13);
  const SamplingParams greedy;
  SessionOptions o;
  o.max_context = 128;
  o.max_logit_rows = 4;
  auto a = Session::create(*fx->model, o);
  auto b = Session::create(*fx->model, o);
  REQUIRE(a.is_ok() && b.is_ok());
  const auto ignore = [](size_t, uint32_t, const float*) {};
  CHECK(a.value()->prefill_all_logits(prompt, ignore).is_ok());
  CHECK(b.value()->prefill_all_logits(prompt, ignore).is_ok());
  GenerateOptions options;
  options.max_tokens = 9;
  const auto got = run_generate(*a.value(), options);
  CHECK(got.result.n_tokens == 9);
  CHECK(got.tokens == decode_n(*b.value(), greedy, 9));
  check_same_state(*a.value(), *b.value(), greedy);
}

TEST_CASE("generate: memory pressure L3 during generate releases the state and returns") {
  using sydrix::resource::PressureLevel;
  using sydrix::resource::WatchdogLevel;
  TinyConfig c;
  auto fx = load_tiny(c, "gen_l3.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto& rt = *fx->runtime;
  const auto prompt = token_seq(8, c.vocab, 2);
  const auto critical = [&]() {
    auto crit = healthy_memory();
    crit.pressure = PressureLevel::kCritical;
    rt.watchdog().evaluate_now(crit, sydrix::core::monotonic_seconds() + 1.0);
  };

  // Raised from the callback after the second token: the third step is not submitted, the one
  // still running is discarded, the state is released.
  {
    auto s = make_session(*fx->model, 128);
    CHECK(s->prefill(prompt).is_ok());
    CHECK(rt.memory().usage().of(sydrix::resource::MemCategory::kState) > 0);
    Outcome out;
    auto on_token = [&](int32_t t) {
      out.tokens.push_back(t);
      if (out.tokens.size() == 2) {
        critical();
      }
      return true;
    };
    GenerateOptions options;
    options.max_tokens = 50;
    out.status = s->generate(options, on_token, out.result);
    CHECK(out.status.is_ok());
    CHECK(rt.watchdog_level() == WatchdogLevel::kL3Release);
    CHECK(out.result.reason == FinishReason::kMemoryPressure);
    CHECK(out.result.n_tokens == 2);
    CHECK(s->state_released());
    CHECK(rt.memory().usage().of(sydrix::resource::MemCategory::kState) == 0);
    CHECK(rt.memory().usage().of(sydrix::resource::MemCategory::kActivations) == 0);
    // The released session reports the same on the next call, with no tokens.
    const auto again = run_generate(*s, options);
    CHECK(again.status.is_ok() && again.result.n_tokens == 0);
    CHECK(again.result.reason == FinishReason::kMemoryPressure);
  }
  // Already at L3 when generate starts: nothing is accepted. Same for the CPU sampler path. Each
  // case needs a fresh runtime, because a raised level stays up for the 5 s hysteresis.
  for (const bool cpu_path : {false, true}) {
    auto fresh = load_tiny(c, "gen_l3b.sdx");
    REQUIRE(fresh != nullptr);
    auto s = make_session(*fresh->model, 128);
    CHECK(s->prefill(prompt).is_ok());
    auto crit = healthy_memory();
    crit.pressure = PressureLevel::kCritical;
    fresh->runtime->watchdog().evaluate_now(crit, sydrix::core::monotonic_seconds() + 1.0);
    GenerateOptions options;
    options.max_tokens = 10;
    if (cpu_path) {
      options.sampling.temperature = 1.0F;  // top_k off: CPU sampler
    }
    const auto out = run_generate(*s, options);
    CHECK(out.status.is_ok());
    CHECK(out.result.n_tokens == 0);
    CHECK(out.result.reason == FinishReason::kMemoryPressure);
    CHECK(s->state_released());
  }
}

TEST_CASE("generate: at L2 it slows down but still matches decode") {
  using sydrix::resource::WatchdogLevel;
  TinyConfig c;
  auto fx = load_tiny(c, "gen_l2.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto prompt = token_seq(8, c.vocab, 9);
  const SamplingParams greedy;
  auto a = make_session(*fx->model, 128);
  auto b = make_session(*fx->model, 128);
  CHECK(a->prefill(prompt).is_ok());
  CHECK(b->prefill(prompt).is_ok());
  // Reclaimable memory below half the headroom floor (2 GiB): L2.
  auto low = healthy_memory();
  low.reclaimable_bytes = kGiB / 2;
  fx->runtime->watchdog().evaluate_now(low, sydrix::core::monotonic_seconds() + 1.0);
  CHECK(fx->runtime->watchdog_level() == WatchdogLevel::kL2Throttle);
  GenerateOptions options;
  options.max_tokens = 6;
  const auto t0 = std::chrono::steady_clock::now();
  const auto got = run_generate(*a, options);
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  CHECK(got.status.is_ok());
  CHECK(got.result.n_tokens == 6);
  CHECK(secs >= 6 * 0.010 * 0.9);  // 10 ms before every step (dedicated profile)
  CHECK(got.tokens == decode_n(*b, greedy, 6));
  fx->runtime->watchdog().evaluate_now(healthy_memory(), sydrix::core::monotonic_seconds() + 30.0);
}

TEST_CASE("generate: small command buffer budget splits steps and still matches decode") {
  TinyConfig c;
  c.n_layers = 5;
  auto fx = load_tiny(c, "gen_split.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  sydrix::runtime::Pacing tiny;
  tiny.max_command_buffer_us = 50;  // forces a split after every layer once timing calibrates
  fx->runtime->set_pacing(tiny);
  const auto prompt = token_seq(8, c.vocab, 12);
  const SamplingParams greedy;
  auto a = make_session(*fx->model, 128);
  auto b = make_session(*fx->model, 128);
  CHECK(a->prefill(prompt).is_ok());
  CHECK(b->prefill(prompt).is_ok());
  fx->runtime->reset_stats();
  GenerateOptions options;
  options.max_tokens = 30;
  const auto got = run_generate(*a, options);
  CHECK(got.result.n_tokens == 30);
  CHECK(got.tokens == decode_n(*b, greedy, 30));
  // Prefill chunks adapt to each session's own GPU timing, so only decode is compared further.
  check_same_state(*a, *b, greedy, 4, false);
  CHECK(fx->runtime->stats().command_buffer_count > 30 * 3);
}

TEST_CASE("generate: every step that the pipeline submits renews the hold on the weights") {
  TinyConfig c;
  auto fx = load_tiny(c, "gen_renew.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto s = make_session(*fx->model, 128);
  REQUIRE(s != nullptr);
  REQUIRE(s->prefill(token_seq(8, c.vocab, 3)).is_ok());
  const double before = fx->model->weights().last_used();
  CHECK(before > 0.0);

  // Greedy sampling runs on the GPU, two steps in flight, with nothing but the pipeline to renew.
  constexpr uint32_t kTokens = 12;
  std::vector<double> seen;
  GenerateOptions options;
  options.max_tokens = kTokens;
  GenerateResult result;
  const auto on_token = [&](int32_t) {
    seen.push_back(fx->model->weights().last_used());
    return true;
  };
  CHECK(s->generate(options, on_token, result).is_ok());
  CHECK(result.n_tokens == kTokens);
  REQUIRE(seen.size() == kTokens);
  // The callback of a token runs after the step behind it was submitted; only once the last step
  // is out nothing is left to renew.
  CHECK(seen[0] > before);
  for (size_t i = 1; i + 1 < seen.size(); ++i) {
    CHECK(seen[i] > seen[i - 1]);
  }
}
