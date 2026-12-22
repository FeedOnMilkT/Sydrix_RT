// ADR-008 ⑤ on synthetic models: Session::generate() (GPU sampling, two steps in flight) against
// repeated decode(), the GPU sampling kernels against the CPU sampler, watchdog behaviour and the
// C ABI. Nothing here loads a real model.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "backends/metal/ops.hpp"
#include "common/sdx_shared.h"
#include "runtime/gpu_forward.hpp"
#include "runtime/model.hpp"
#include "runtime/runtime.hpp"
#include "runtime/session.hpp"
#include "sampling/sampler.hpp"
#include "support/tiny_model.hpp"
#include "sydrix/sydrix.h"
#include "test_harness.hpp"

namespace {

using sydrix::Code;
using sydrix::runtime::FinishReason;
using sydrix::runtime::GenerateOptions;
using sydrix::runtime::GenerateResult;
using sydrix::runtime::Model;
using sydrix::runtime::Runtime;
using sydrix::runtime::Session;
using sydrix::runtime::SessionOptions;
using sydrix::sampling::SamplingParams;
using sydrix::test::TinyConfig;

constexpr uint64_t kGiB = 1ULL << 30;

struct Fixture {
  std::unique_ptr<Runtime> runtime;
  std::unique_ptr<Model> model;
};

sydrix::runtime::SystemMemorySnapshot healthy_memory() {
  sydrix::runtime::SystemMemorySnapshot healthy;
  healthy.valid = true;
  healthy.total_bytes = 16 * kGiB;
  healthy.reclaimable_bytes = 10 * kGiB;
  return healthy;
}

std::unique_ptr<Runtime> make_runtime() {
  sydrix::runtime::RuntimeConfig cfg;
  cfg.metallib_path = SYDRIX_TEST_METALLIB;
  auto rt = Runtime::create(cfg);
  if (!rt.is_ok()) {
    return nullptr;
  }
  // Keep synthetic tests independent of the host's desktop memory pressure.
  const auto healthy = healthy_memory();
  rt.value()->watchdog().set_probe([healthy]() { return healthy; });
  rt.value()->watchdog().evaluate_now(healthy, sydrix::runtime::monotonic_seconds() + 10.0);
  rt.value()->memory().set_system_policy([healthy]() { return healthy; }, 2 * kGiB);
  rt.value()->memory().set_growth_veto(false);
  return std::move(rt.value());
}

std::unique_ptr<Fixture> load(const TinyConfig& c, const std::string& name) {
  const auto path = sydrix::test::write_tiny_model(c, name);
  auto fx = std::make_unique<Fixture>();
  fx->runtime = make_runtime();
  if (!fx->runtime) {
    return nullptr;
  }
  auto model = Model::load(*fx->runtime, path, {});
  if (!model.is_ok()) {
    std::fprintf(stderr, "  load failed: %s\n", model.status().message().c_str());
    CHECK(false);
    return nullptr;
  }
  fx->model = std::move(model.value());
  return fx;
}

std::vector<int32_t> token_seq(size_t n, uint32_t vocab, uint32_t seed) {
  std::vector<int32_t> t(n);
  for (size_t i = 0; i < n; ++i) {
    t[i] = static_cast<int32_t>((i * 37 + seed * 11 + (i * i) % 7) % vocab);
  }
  return t;
}

std::unique_ptr<Session> make_session(Model& m, uint32_t max_ctx) {
  SessionOptions o;
  o.max_context = max_ctx;
  auto s = Session::create(m, o);
  return s.is_ok() ? std::move(s.value()) : nullptr;
}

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
  auto fx = load(c, "gen_greedy.sdx");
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
  auto fx = load(c, "gen_sampled.sdx");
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
  auto fx = load(c, "gen_stop.sdx");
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
  auto fx = load(c, "gen_callback.sdx");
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

TEST_CASE("generate: context full, max_tokens 0 and 1, and continuing after each") {
  TinyConfig c;
  auto fx = load(c, "gen_limits.sdx");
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
  auto fx = load(c, "gen_truncate.sdx");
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
  auto fx = load(c, "gen_rows.sdx");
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
  CHECK(a.is_ok() && b.is_ok());
  if (!a.is_ok() || !b.is_ok()) {
    return;
  }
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

// ---- GPU sampling kernels against the CPU sampler ------------------------------------------

namespace {

struct SamplerBench {
  std::unique_ptr<Runtime> rt;
  sydrix::backends::metal::Kernels kernels;
};

// One batch of rows: GPU draw for each, CPU draw for each, compared. Returns the mismatches.
struct Row {
  std::vector<float> logits;
  SamplingParams params;  // seed = the request seed; position below
  uint64_t position = 0;
};

size_t compare_batch(SamplerBench& sb, uint32_t vocab, const std::vector<Row>& rows,
                     std::vector<std::string>* report) {
  using sydrix::backends::metal::BufView;
  auto* gpu = sb.rt->gpu();
  const size_t n = rows.size();
  auto logits = gpu->new_buffer(static_cast<uint64_t>(n) * vocab * sizeof(float));
  auto scratch = gpu->new_buffer(uint64_t{SDX_SAMPLE_GROUPS} * SDX_SAMPLE_MAX_K * sizeof(SdxCand));
  auto out = gpu->new_buffer(n * sizeof(int32_t));
  CHECK(logits.is_ok() && scratch.is_ok() && out.is_ok());
  if (!logits.is_ok() || !scratch.is_ok() || !out.is_ok()) {
    return n;
  }
  auto* dst = static_cast<float*>(logits.value()->contents());
  for (size_t r = 0; r < n; ++r) {
    std::copy(rows[r].logits.begin(), rows[r].logits.end(), dst + r * vocab);
  }
  {
    sydrix::backends::metal::AutoreleaseScope pool;
    sydrix::backends::metal::CommandStream stream(gpu->queue());
    sydrix::backends::metal::MetalOps ops(stream, sb.kernels, nullptr, sb.rt->chip_profile());
    for (size_t r = 0; r < n; ++r) {
      const auto& p = rows[r].params;
      SdxSampleParams sp{};
      sp.vocab = vocab;
      sp.sampled = p.temperature != 0.0F ? 1U : 0U;
      sp.k = sp.sampled != 0 ? p.top_k : 1U;
      sp.inv_temperature = sp.sampled != 0 ? 1.0F / p.temperature : 0.0F;
      sp.top_p = p.top_p;
      sp.min_p = p.min_p;
      sp.uniform =
          std::min(static_cast<float>(sydrix::sampling::step_uniform(p.seed, rows[r].position)),
                   std::nextafter(1.0F, 0.0F));
      ops.sample(BufView{logits.value().get(), r * vocab * sizeof(float)},
                 BufView{scratch.value().get()}, BufView{out.value().get(), r * sizeof(int32_t)},
                 sp);
    }
    CHECK(stream.sync().is_ok());
  }
  const auto* got = static_cast<const int32_t*>(out.value()->contents());
  sydrix::sampling::Sampler cpu(vocab);
  size_t mismatches = 0;
  for (size_t r = 0; r < n; ++r) {
    auto row = rows[r].logits;
    auto p = rows[r].params;
    p.seed = sydrix::sampling::step_seed(p.seed, rows[r].position);
    const auto want = cpu.sample(row, p, {}, {});
    CHECK(want.is_ok());
    if (!want.is_ok() || want.value() != got[r]) {
      ++mismatches;
      if (report != nullptr && report->size() < 8) {
        char buf[200];
        std::snprintf(buf, sizeof(buf),
                      "vocab %u row %zu: gpu %d cpu %d (T %.3f k %u p %.2f minp %.2f)", vocab, r,
                      got[r], want.is_ok() ? want.value() : -1, p.temperature, p.top_k, p.top_p,
                      p.min_p);
        report->push_back(buf);
      }
    }
  }
  return mismatches;
}

}  // namespace

TEST_CASE("generate: GPU top-k sampling equals the CPU sampler on the same logits and seeds") {
  SamplerBench sb;
  sb.rt = make_runtime();
  if (!sb.rt || sb.rt->gpu() == nullptr) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto kernels = sydrix::backends::metal::Kernels::load(*sb.rt->gpu(), sb.rt->chip_profile());
  CHECK(kernels.is_ok());
  if (!kernels.is_ok()) {
    return;
  }
  sb.kernels = kernels.value();

  std::mt19937_64 rng(0x5eed);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::uniform_real_distribution<float> unit(0.0F, 1.0F);
  const float temps[] = {0.3F, 0.7F, 1.0F, 1.3F, 2.0F};
  const float top_ps[] = {1.0F, 1.0F, 0.95F, 0.9F, 0.5F, 0.2F};
  const float min_ps[] = {0.0F, 0.0F, 0.01F, 0.05F, 0.2F};
  const float scales[] = {0.5F, 1.0F, 3.0F, 8.0F};

  struct Plan {
    uint32_t vocab;
    size_t rows;
    size_t batch;
  };
  // The last vocabulary is Qwen3's, 151936 = 64 * 2374; the odd ones leave the last group short.
  const Plan plans[] = {{96, 3000, 1000},   {1000, 5000, 1000}, {4099, 3000, 500},
                        {32001, 2000, 100}, {100003, 1000, 50}, {151936, 800, 50}};
  size_t total = 0;
  size_t mismatches = 0;
  std::vector<std::string> report;
  // SYDRIX_TEST_SAMPLER_SCALE=N multiplies the number of rows, to measure the mismatch rate.
  const char* scale_env = std::getenv("SYDRIX_TEST_SAMPLER_SCALE");
  const size_t row_scale = scale_env != nullptr ? std::max<size_t>(1, std::atoi(scale_env)) : 1;
  for (const auto& plan : plans) {
    for (size_t done = 0; done < plan.rows * row_scale; done += plan.batch) {
      std::vector<Row> rows(plan.batch);
      for (auto& row : rows) {
        row.logits.resize(plan.vocab);
        const float scale = scales[rng() % 4];
        for (auto& v : row.logits) {
          v = normal(rng) * scale;
        }
        auto& p = row.params;
        p.temperature = temps[rng() % 5];
        const auto pick = rng() % 10;
        p.top_k = pick == 0 ? 1U : pick == 1 ? 64U : 1U + static_cast<uint32_t>(rng() % 64);
        p.top_p = top_ps[rng() % 6];
        p.min_p = min_ps[rng() % 5];
        p.seed = rng();
        row.position = rng() % 4096;
      }
      mismatches += compare_batch(sb, plan.vocab, rows, &report);
      total += rows.size();
    }
  }
  std::fprintf(stderr, "  temperature + top_k sampling: %zu of %zu draws differ (rate %.2e)\n",
               mismatches, total, static_cast<double>(mismatches) / static_cast<double>(total));
  for (const auto& line : report) {
    std::fprintf(stderr, "    %s\n", line.c_str());
  }
  // f32 on the GPU against f64 on the CPU: only a draw landing within a few ulps of a top-p,
  // min-p or cumulative boundary can differ.
  CHECK(static_cast<double>(mismatches) <= 1e-3 * static_cast<double>(total));
}

TEST_CASE("generate: GPU argmax and top-k break ties towards the lowest index") {
  SamplerBench sb;
  sb.rt = make_runtime();
  if (!sb.rt || sb.rt->gpu() == nullptr) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto kernels = sydrix::backends::metal::Kernels::load(*sb.rt->gpu(), sb.rt->chip_profile());
  CHECK(kernels.is_ok());
  if (!kernels.is_ok()) {
    return;
  }
  sb.kernels = kernels.value();

  std::mt19937_64 rng(7);
  for (const uint32_t vocab : {96U, 4099U, 151936U}) {
    std::vector<Row> rows;
    const uint32_t slice = (vocab + SDX_SAMPLE_GROUPS - 1) / SDX_SAMPLE_GROUPS;
    // Everything equal; maxima that tie across a slice boundary; maxima in the last slice;
    // coarse values so that many tokens tie at and around the top-k cut.
    for (int kind = 0; kind < 4; ++kind) {
      for (int rep = 0; rep < 40; ++rep) {
        Row row;
        row.logits.assign(vocab, 1.5F);
        if (kind == 1) {
          std::fill(row.logits.begin(), row.logits.end(), 0.0F);
          row.logits[slice - 1] = 2.0F;
          row.logits[slice] = 2.0F;
          row.logits[vocab - 1] = 2.0F;
        } else if (kind == 2) {
          std::fill(row.logits.begin(), row.logits.end(), -1.0F);
          row.logits[vocab - 1] = 3.0F;
          row.logits[vocab - 2] = 3.0F;
        } else if (kind == 3) {
          for (auto& v : row.logits) {
            v = static_cast<float>(static_cast<int>(rng() % 9) - 4) * 0.25F;
          }
        }
        row.params.seed = rng();
        row.position = rng() % 1000;
        if (rep % 2 == 1) {  // sampled: ties inside the top-k and the draw
          row.params.temperature = 1.0F;
          row.params.top_k = 1U + static_cast<uint32_t>(rng() % 64);
          // No top-p here: with ties the probabilities are equal, so their cumulative sum lands
          // exactly on round thresholds, where f32 and f64 may legitimately round differently.
          row.params.min_p = rep % 4 == 1 ? 0.0F : 0.5F;
        }
        rows.push_back(std::move(row));
      }
    }
    std::vector<std::string> report;
    const auto bad = compare_batch(sb, vocab, rows, &report);
    for (const auto& line : report) {
      std::fprintf(stderr, "    %s\n", line.c_str());
    }
    CHECK(bad == 0);
  }
}

// ---- Watchdog ------------------------------------------------------------------------------

TEST_CASE("generate: memory pressure L3 during generate releases the state and returns") {
  using sydrix::runtime::PressureLevel;
  using sydrix::runtime::WatchdogLevel;
  TinyConfig c;
  auto fx = load(c, "gen_l3.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto& rt = *fx->runtime;
  const auto prompt = token_seq(8, c.vocab, 2);
  const auto critical = [&]() {
    auto crit = healthy_memory();
    crit.pressure = PressureLevel::kCritical;
    rt.watchdog().evaluate_now(crit, sydrix::runtime::monotonic_seconds() + 1.0);
  };

  // Raised from the callback after the second token: the third step is not submitted, the one
  // still running is discarded, the state is released.
  {
    auto s = make_session(*fx->model, 128);
    CHECK(s->prefill(prompt).is_ok());
    CHECK(rt.memory().usage().of(sydrix::runtime::MemCategory::kState) > 0);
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
    CHECK(rt.memory().usage().of(sydrix::runtime::MemCategory::kState) == 0);
    CHECK(rt.memory().usage().of(sydrix::runtime::MemCategory::kActivations) == 0);
    // The released session reports the same on the next call, with no tokens.
    const auto again = run_generate(*s, options);
    CHECK(again.status.is_ok() && again.result.n_tokens == 0);
    CHECK(again.result.reason == FinishReason::kMemoryPressure);
  }
  // Already at L3 when generate starts: nothing is accepted. Same for the CPU sampler path. Each
  // case needs a fresh runtime, because a raised level stays up for the 5 s hysteresis.
  for (const bool cpu_path : {false, true}) {
    auto fresh = load(c, "gen_l3b.sdx");
    CHECK(fresh != nullptr);
    if (!fresh) {
      return;
    }
    auto s = make_session(*fresh->model, 128);
    CHECK(s->prefill(prompt).is_ok());
    auto crit = healthy_memory();
    crit.pressure = PressureLevel::kCritical;
    fresh->runtime->watchdog().evaluate_now(crit, sydrix::runtime::monotonic_seconds() + 1.0);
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
  using sydrix::runtime::WatchdogLevel;
  TinyConfig c;
  auto fx = load(c, "gen_l2.sdx");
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
  fx->runtime->watchdog().evaluate_now(low, sydrix::runtime::monotonic_seconds() + 1.0);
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
  fx->runtime->watchdog().evaluate_now(healthy_memory(),
                                       sydrix::runtime::monotonic_seconds() + 30.0);
}

TEST_CASE("generate: small command buffer budget splits steps and still matches decode") {
  TinyConfig c;
  c.n_layers = 5;
  auto fx = load(c, "gen_split.sdx");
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

// ---- C ABI ---------------------------------------------------------------------------------

namespace {

struct Collected {
  std::vector<int32_t> tokens;
  size_t stop_at = 0;  // 0 = never ask to stop
};

int collect_token(int32_t token, void* user) {
  auto* c = static_cast<Collected*>(user);
  c->tokens.push_back(token);
  return c->stop_at != 0 && c->tokens.size() >= c->stop_at ? 1 : 0;
}

}  // namespace

TEST_CASE("generate: C ABI sdx_session_generate") {
  CHECK(SDX_ABI_VERSION == 3);
  TinyConfig c;
  const auto path = sydrix::test::write_tiny_model(c, "gen_capi.sdx");
  sdx_runtime_config cfg;
  sdx_runtime_config_init(&cfg);
  sdx_runtime* rt = nullptr;
  CHECK(sdx_runtime_create(&cfg, &rt) == SDX_OK);
  sdx_model* model = nullptr;
  if (sdx_model_load(rt, path.c_str(), nullptr, &model) != SDX_OK) {
    sdx_runtime_destroy(rt);
    SKIP("model load failed (metallib?)");
  }
  sdx_session_options so;
  sdx_session_options_init(&so);
  so.max_context = 40;
  sdx_session* a = nullptr;
  sdx_session* b = nullptr;
  CHECK(sdx_session_create(model, &so, &a) == SDX_OK);
  CHECK(sdx_session_create(model, &so, &b) == SDX_OK);
  const auto prompt = token_seq(10, c.vocab, 4);
  CHECK(sdx_session_prefill(a, prompt.data(), prompt.size()) == SDX_OK);
  CHECK(sdx_session_prefill(b, prompt.data(), prompt.size()) == SDX_OK);

  sdx_generate_options opts;
  sdx_generate_options_init(&opts);
  CHECK(opts.struct_size == sizeof(sdx_generate_options));
  CHECK(opts.max_tokens == UINT32_MAX);
  Collected got;
  opts.max_tokens = 8;
  opts.on_token = collect_token;
  opts.user = &got;
  uint32_t n = 99;
  sdx_finish_reason why = SDX_FINISH_CALLBACK;
  CHECK(sdx_session_generate(a, &opts, &n, &why) == SDX_OK);
  CHECK(n == 8);
  CHECK(why == SDX_FINISH_MAX_TOKENS);
  CHECK(got.tokens.size() == 8);
  CHECK(sdx_session_n_tokens(a) == prompt.size() + 8);
  std::vector<int32_t> want;
  for (int i = 0; i < 8; ++i) {
    int32_t t = -1;
    CHECK(sdx_session_decode(b, nullptr, nullptr, 0, &t) == SDX_OK);
    want.push_back(t);
  }
  CHECK(got.tokens == want);

  // Stop token (the third of the next tokens), no callback.
  CHECK(sdx_session_truncate(a, prompt.size()) == SDX_OK);
  CHECK(sdx_session_truncate(b, prompt.size()) == SDX_OK);
  const int32_t stop[1] = {want[2]};
  const bool first_occurrence = want[0] != want[2] && want[1] != want[2];
  opts.on_token = nullptr;
  opts.stop_tokens = stop;
  opts.n_stop_tokens = 1;
  CHECK(sdx_session_generate(a, &opts, &n, &why) == SDX_OK);
  if (first_occurrence) {
    CHECK(n == 3);
  }
  CHECK(why == SDX_FINISH_STOP_TOKEN);
  CHECK(sdx_session_n_tokens(a) == prompt.size() + n);

  // Callback stop, a sampling struct, and max_tokens 0.
  CHECK(sdx_session_truncate(a, prompt.size()) == SDX_OK);
  sdx_sampling hot;
  sdx_sampling_init(&hot);
  hot.temperature = 0.8F;
  hot.top_k = 20;
  hot.seed = 5;
  Collected hot_tokens;
  hot_tokens.stop_at = 3;
  opts.sampling = &hot;
  opts.stop_tokens = nullptr;
  opts.n_stop_tokens = 0;
  opts.on_token = collect_token;
  opts.user = &hot_tokens;
  CHECK(sdx_session_generate(a, &opts, &n, &why) == SDX_OK);
  CHECK(n == 3 && why == SDX_FINISH_CALLBACK && hot_tokens.tokens.size() == 3);
  CHECK(sdx_session_truncate(b, prompt.size()) == SDX_OK);
  for (int i = 0; i < 3; ++i) {
    int32_t t = -1;
    CHECK(sdx_session_decode(b, &hot, nullptr, 0, &t) == SDX_OK);
    CHECK(t == hot_tokens.tokens[static_cast<size_t>(i)]);
  }
  opts.max_tokens = 0;
  CHECK(sdx_session_generate(a, &opts, &n, &why) == SDX_OK);
  CHECK(n == 0 && why == SDX_FINISH_MAX_TOKENS);

  // Context full: 40 positions, 13 used.
  opts.max_tokens = 1000;
  opts.sampling = nullptr;
  opts.on_token = nullptr;
  CHECK(sdx_session_generate(a, &opts, &n, &why) == SDX_OK);
  CHECK(why == SDX_FINISH_CONTEXT_FULL);
  CHECK(sdx_session_n_tokens(a) == 40);

  // Argument errors; out parameters are optional; errors leave the counts at zero.
  CHECK(sdx_session_generate(nullptr, &opts, &n, &why) == SDX_ERR_INVALID_ARGUMENT);
  CHECK(sdx_session_generate(a, nullptr, &n, &why) == SDX_ERR_INVALID_ARGUMENT);
  CHECK(sdx_session_generate(a, &opts, nullptr, nullptr) == SDX_OK);
  sdx_generate_options old = opts;
  old.struct_size = 4;
  CHECK(sdx_session_generate(a, &old, &n, &why) == SDX_ERR_INVALID_ARGUMENT);
  sdx_generate_options bad_stop = opts;
  bad_stop.stop_tokens = nullptr;
  bad_stop.n_stop_tokens = 2;
  CHECK(sdx_session_generate(a, &bad_stop, &n, &why) == SDX_ERR_INVALID_ARGUMENT);
  CHECK(sdx_session_truncate(a, prompt.size()) == SDX_OK);
  sdx_sampling invalid = hot;
  invalid.top_p = 0.0F;
  opts.sampling = &invalid;
  n = 5;
  CHECK(sdx_session_generate(a, &opts, &n, &why) == SDX_ERR_INVALID_ARGUMENT);
  CHECK(n == 0);

  sdx_stats stats;
  CHECK(sdx_runtime_stats(rt, &stats, 0) == SDX_OK);
  CHECK(stats.decode_tokens > 0);
  sdx_session_destroy(a);
  sdx_session_destroy(b);
  sdx_model_destroy(model);
  sdx_runtime_destroy(rt);
}
