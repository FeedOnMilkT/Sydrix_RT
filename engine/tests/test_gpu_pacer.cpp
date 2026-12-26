// GpuPacer: command buffer splitting and the adaptive prefill chunk (ADR-007 ⑤): the
// arithmetic alone, then a session that splits its passes.
#include <algorithm>
#include <cmath>
#include <span>
#include <vector>

#include "runtime/gpu_pacer.hpp"
#include "support/compare.hpp"
#include "support/engine_fixture.hpp"
#include "test_harness.hpp"

using sydrix::backends::metal::GpuTiming;
using sydrix::runtime::GpuPacer;
using sydrix::runtime::Model;
using sydrix::runtime::Session;
using sydrix::runtime::SessionOptions;
using sydrix::test::make_runtime;
using sydrix::test::TinyConfig;
using sydrix::test::write_tiny_model;

namespace {

using Pass = GpuPacer::Pass;
using Kind = GpuPacer::Kind;

constexpr Pass kDecode{};

Pass prefill(uint32_t rows) { return {.kind = Kind::kPrefill, .rows = rows, .chunk = rows}; }

GpuTiming pass(double seconds, double max_cb_seconds = 0.0) {
  GpuTiming t;
  t.gpu_seconds = seconds;
  t.max_cb_gpu_seconds = max_cb_seconds;
  return t;
}

}  // namespace

TEST_CASE("pacer: splits conservatively before anything is measured") {
  const GpuPacer p(36, 512);
  CHECK(p.prefill_chunk() == 64);
  CHECK(p.layers_per_cb(prefill(64), 0.050) == 1);
  CHECK(p.layers_per_cb(kDecode, 0.050) == 0);    // a decode step fits the dedicated limit
  CHECK(p.layers_per_cb(kDecode, 0.004) == 2);    // but not the companion one
  CHECK(p.layers_per_cb(prefill(64), 0.0) == 0);  // no limit, no split
  CHECK(GpuPacer(2, 16).prefill_chunk() == 16);
}

TEST_CASE("pacer: learns the layer cost and grows the chunk up to the limit") {
  GpuPacer p(10, 512);
  // 10 us per layer and token: 40 ms (80% of the limit) hold 4000 tokens of one layer.
  CHECK(!p.observe(prefill(64), pass(10 * 64 * 10e-6), 0.050));
  CHECK(p.prefill_chunk() == 512);  // max_rows
  CHECK(p.layers_per_cb(prefill(1000), 0.050) == 4 || p.layers_per_cb(prefill(1000), 0.050) == 3);
  CHECK(p.layers_per_cb(prefill(100), 0.050) == 0);
  for (int i = 0; i < 4; ++i) {
    CHECK(!p.observe(prefill(p.prefill_chunk()), pass(10 * p.prefill_chunk() * 10e-6), 0.050));
  }
  CHECK(p.prefill_chunk() == 512);  // max_rows
  // Decode is learned separately: 1 ms per layer allows 3 layers in 80% of 4 ms.
  CHECK(!p.observe(kDecode, pass(10e-3), 0.004));
  CHECK(p.layers_per_cb(kDecode, 0.004) == 3);
}

TEST_CASE("pacer: starts with the chunk that the measured times allow") {
  // Like a mixture of experts: 3 ms per layer whatever the chunk, and 50 us per token.
  std::vector<sydrix::format::PassTime> measured;
  for (const uint32_t n : {64U, 128U, 256U, 512U}) {
    measured.push_back({n, 10 * (3.0 + n * 0.05)});
  }
  GpuPacer p(10, 512, measured, 0.050);
  CHECK(p.prefill_chunk() == 512);                   // 28.6 ms per layer
  CHECK(p.layers_per_cb(prefill(512), 0.050) == 1);  // and no more in one command buffer
  CHECK(p.layers_per_cb(kDecode, 0.050) == 0);       // nobody has measured that
  // 3.2 ms are 33 tokens, by the cost of the smallest chunk that was measured.
  CHECK(GpuPacer(10, 512, measured, 0.004).prefill_chunk() == 33);
  CHECK(GpuPacer(10, 100, measured, 0.050).prefill_chunk() == 100);  // max_rows
  // Without a limit or a measurement as ever.
  CHECK(GpuPacer(10, 512, measured, 0.0).prefill_chunk() == 64);
  CHECK(GpuPacer(10, 512, {}, 0.050).prefill_chunk() == 64);
  // What it was told is only where it starts: this machine turns out to be four times as slow.
  for (int i = 0; i < 12; ++i) {
    p.observe(prefill(p.prefill_chunk()), pass(4 * 10 * (3e-3 + p.prefill_chunk() * 50e-6)), 0.050);
  }
  CHECK(p.prefill_chunk() < 200);
  GpuPacer blocked(10, 512, measured, 0.050);
  CHECK(blocked.observe(kDecode, pass(0.0, 0.600), 0.050));
  CHECK(blocked.prefill_chunk() == 256);
}

TEST_CASE("pacer: the first prefill gets one layer per command buffer, measured or not") {
  // The measured times are those of weights in memory; the first pass may find them on disk.
  const std::vector<sydrix::format::PassTime> measured{{64, 62.0}, {512, 286.0}};
  GpuPacer p(10, 512, measured, 0.050);
  for (const uint32_t rows : {20U, 64U, 512U}) {
    CHECK(p.layers_per_cb(prefill(rows), 0.050) == 1);
  }
  // Decode and shared passes need not have read every weight that a prefill on the GPU reads.
  p.observe(kDecode, pass(10e-3), 0.050);
  p.observe({.kind = Kind::kShared, .rows = 512, .chunk = 256}, pass(100e-3), 0.050);
  CHECK(p.layers_per_cb(prefill(64), 0.050) == 1);
  p.observe(prefill(64), pass(62e-3), 0.050);
  CHECK(p.layers_per_cb(prefill(64), 0.050) == 6);  // 6.2 ms per layer
  CHECK(p.layers_per_cb(prefill(512), 0.050) == 1);
}

TEST_CASE("pacer: small chunks do not hold back large ones, and the other way round") {
  // Like a mixture of experts: 3 ms per layer whatever the chunk, and 50 us per token.
  GpuPacer p(28, 512);
  const auto run = [&](uint32_t rows) {
    p.observe(prefill(rows), pass(28 * (3e-3 + rows * 50e-6)), 0.050);
  };
  // Of 64 tokens each costs 96.9 us, which allows 412; of those 57.3 us.
  for (const uint32_t next : {412U, 512U, 512U}) {
    run(p.prefill_chunk());
    CHECK(p.prefill_chunk() == next);
  }
  run(30);
  CHECK(p.prefill_chunk() == 512);
  CHECK(p.layers_per_cb(prefill(512), 0.050) == 1);  // 28.6 ms per layer
  CHECK(p.layers_per_cb(prefill(30), 0.050) == 8);   // 4.5 ms per layer
}

TEST_CASE("pacer: a command buffer far over the limit halves the chunk") {
  GpuPacer p(10, 512);
  CHECK(!p.observe(kDecode, pass(0.0, 0.040), 0.004));  // exactly 10x is still tolerated
  CHECK(p.prefill_chunk() == 64);
  CHECK(p.observe(kDecode, pass(0.0, 0.041), 0.004));
  CHECK(p.prefill_chunk() == 32);
  GpuTiming t;
  t.impacting_interactivity = true;
  for (int i = 0; i < 10; ++i) {
    CHECK(p.observe(kDecode, t, 0.0));
  }
  CHECK(p.prefill_chunk() == 1);
  // Back in small steps: what made it slow may still be there.
  for (const uint32_t next : {2U, 4U, 8U}) {
    CHECK(!p.observe(prefill(p.prefill_chunk()), pass(10 * p.prefill_chunk() * 10e-6), 0.050));
    CHECK(p.prefill_chunk() == next);
  }
}

TEST_CASE("pacer: a shared chunk is judged by its own cost, without the waits") {
  GpuPacer p(10, 512);
  const Pass shared{.kind = Kind::kShared, .rows = 512, .chunk = 256};
  CHECK(p.may_share());  // tried before anything is known
  CHECK(p.layers_per_cb(shared, 0.004) == 1);
  // A chunk that costs the GPU alone 15 ms per layer says nothing about shared ones.
  CHECK(!p.observe(prefill(64), pass(10 * 64 * 60e-6), 0.004));
  CHECK(p.may_share());
  // 30 ms for two chunks of 10 layers, half of it waiting: 0.75 ms per layer and chunk.
  GpuTiming t = pass(30e-3);
  t.event_wait_seconds = 15e-3;
  CHECK(!p.observe(shared, t, 0.004));
  CHECK(p.may_share());
  CHECK(p.layers_per_cb(shared, 0.004) == 4);
}

TEST_CASE("pacer: shared chunks may take twice the limit, and are tried again after a pause") {
  const Pass shared{.kind = Kind::kShared, .rows = 512, .chunk = 256};
  GpuPacer p(10, 512);
  CHECK(!p.observe(shared, pass(20 * 7e-3), 0.004));  // 7 ms per layer and chunk
  CHECK(p.may_share());
  CHECK(!p.observe(shared, pass(20 * 60e-3), 0.0));  // no limit, no pause
  CHECK(p.may_share());

  GpuPacer slow(10, 512);
  CHECK(!slow.observe(shared, pass(20 * 9e-3), 0.004));
  GpuPacer blocked(10, 512);  // one command buffer far over the limit
  CHECK(blocked.observe(shared, pass(0.0, 0.041), 0.004));
  for (GpuPacer* q : {&slow, &blocked}) {
    int passes = 0;
    for (; !q->may_share() && passes < 100; ++passes) {
      q->observe(kDecode, pass(1e-3), 0.004);  // decode does not count
      q->observe(prefill(64), pass(10 * 64 * 10e-6), 0.004);
    }
    CHECK(passes == 16);
    CHECK(q->layers_per_cb(shared, 0.004) == 1);  // what made it stop is forgotten
  }
}

TEST_CASE("gpu_pacing: a session starts from the times in the model's schedule") {
  TinyConfig c;
  c.context_length = 256;
  const auto path = write_tiny_model(c, "gpu_pacing_times.sdx");
  auto rt = make_runtime();
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  sydrix::runtime::Pacing pacing;
  pacing.max_command_buffer_us = 50000;
  rt->set_pacing(pacing);
  SessionOptions o;
  o.max_context = 256;
  for (const bool measured : {false, true}) {
    sydrix::runtime::LoadOptions with;
    with.schedule.emplace();
    if (measured) {
      with.schedule->set("passes", "prefill_ms", {{64U, 1.0}, {256U, 2.0}});
    }
    auto model = Model::load(*rt, path, with);
    REQUIRE(model.is_ok());
    auto s = Session::create(*model.value(), o);
    REQUIRE(s.is_ok());
    CHECK((s.value()->adaptive_prefill_chunk() > 64) == measured);
  }
}

TEST_CASE("gpu_pacing: split_point splits CBs bit-identically and adapts prefill chunk") {
  TinyConfig c;
  c.n_layers = 6;
  c.context_length = 256;
  const auto path = write_tiny_model(c, "gpu_pacing_tiny.sdx");
  auto rt = make_runtime();
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto model = Model::load(*rt, path, {});
  REQUIRE(model.is_ok());

  std::vector<int32_t> tokens(96);
  for (size_t i = 0; i < tokens.size(); ++i) {
    tokens[i] = static_cast<int32_t>((i * 7 + 3) % c.vocab);
  }

  // Pass 1: generous budget (single CB per chunk after calibration).
  sydrix::runtime::Pacing big;
  big.max_command_buffer_us = 1000000;  // 1 s
  rt->set_pacing(big);
  rt->reset_stats();
  SessionOptions o;
  o.max_context = 256;
  auto s1 = Session::create(*model.value(), o);
  REQUIRE(s1.is_ok());
  CHECK(s1.value()->adaptive_prefill_chunk() == 64);
  // The first 64 tokens are one chunk whatever the budget; the rest is chunked adaptively, and a
  // different chunking may pick different kernels (ADR-008 ②), so only the first is bit-exact.
  const std::span<const int32_t> all(tokens);
  const auto copy_logits = [](const Session& s) {
    const auto l = s.pending_logits();
    return std::vector<float>(l.begin(), l.end());
  };
  CHECK(s1.value()->prefill(all.first(64)).is_ok());
  const auto first1 = copy_logits(*s1.value());
  CHECK(s1.value()->prefill(all.subspan(64)).is_ok());
  const auto logits1 = copy_logits(*s1.value());
  const uint64_t cbs_big = rt->stats().command_buffer_count;
  CHECK(cbs_big >= 2);
  s1.value().reset();

  // Pass 2: tiny budget (1 us) forces 1-layer split_point() CBs and GPU watchdog chunk halving.
  sydrix::runtime::Pacing tiny;
  tiny.max_command_buffer_us = 1;  // below any layer time -> forces a split every layer
  rt->set_pacing(tiny);
  rt->reset_stats();
  auto s2 = Session::create(*model.value(), o);
  REQUIRE(s2.is_ok());
  CHECK(s2.value()->prefill(all.first(64)).is_ok());
  const auto first2 = copy_logits(*s2.value());
  CHECK(first1.size() == c.vocab);
  CHECK(first1 == first2);
  CHECK(s2.value()->prefill(all.subspan(64)).is_ok());
  const auto logits2 = copy_logits(*s2.value());
  CHECK(logits2.size() == logits1.size());
  const float max_diff = sydrix::test::max_abs_diff(logits1, logits2);
  CHECK(max_diff < 2e-2F);  // k_gemm rounds weights to half, the other kernels do not
  // 6 layers + output head -> >= 7 CBs per chunk, so total CBs strictly exceeds single-CB pass.
  CHECK(rt->stats().command_buffer_count > cbs_big * 3);
  CHECK(rt->stats().max_cb_gpu_seconds > 0.0);
  CHECK(s2.value()->adaptive_prefill_chunk() < 64);
}
