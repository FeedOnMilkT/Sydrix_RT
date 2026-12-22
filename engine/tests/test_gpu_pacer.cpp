// GpuPacer: command buffer splitting and the adaptive prefill chunk (ADR-007 ⑤): the
// arithmetic alone, then a session that splits its passes.
#include <algorithm>
#include <cmath>
#include <span>
#include <vector>

#include "runtime/gpu_pacer.hpp"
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
  CHECK(p.layers_per_cb(64, 0.050) == 1);
  CHECK(p.layers_per_cb(1, 0.050) == 0);  // a decode step fits the dedicated limit
  CHECK(p.layers_per_cb(1, 0.004) == 2);  // but not the companion one
  CHECK(p.layers_per_cb(64, 0.0) == 0);   // no limit, no split
  CHECK(GpuPacer(2, 16).prefill_chunk() == 16);
}

TEST_CASE("pacer: learns the layer cost and grows the chunk up to the limit") {
  GpuPacer p(10, 512);
  // 10 us per layer and token: 40 ms (80% of the limit) hold 4000 tokens of one layer.
  CHECK(!p.observe(64, pass(10 * 64 * 10e-6), 0.050));
  CHECK(p.prefill_chunk() == 128);  // at most doubles
  CHECK(p.layers_per_cb(1000, 0.050) == 4 || p.layers_per_cb(1000, 0.050) == 3);
  CHECK(p.layers_per_cb(100, 0.050) == 0);
  for (int i = 0; i < 4; ++i) {
    CHECK(!p.observe(p.prefill_chunk(), pass(10 * p.prefill_chunk() * 10e-6), 0.050));
  }
  CHECK(p.prefill_chunk() == 512);  // max_rows
  // Decode is learned separately: 1 ms per layer allows 3 layers in 80% of 4 ms.
  CHECK(!p.observe(1, pass(10e-3), 0.004));
  CHECK(p.layers_per_cb(1, 0.004) == 3);
}

TEST_CASE("pacer: a command buffer far over the limit halves the chunk") {
  GpuPacer p(10, 512);
  CHECK(!p.observe(1, pass(0.0, 0.040), 0.004));  // exactly 10x is still tolerated
  CHECK(p.prefill_chunk() == 64);
  CHECK(p.observe(1, pass(0.0, 0.041), 0.004));
  CHECK(p.prefill_chunk() == 32);
  GpuTiming t;
  t.impacting_interactivity = true;
  for (int i = 0; i < 10; ++i) {
    CHECK(p.observe(1, t, 0.0));
  }
  CHECK(p.prefill_chunk() == 1);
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
  CHECK(model.is_ok());
  if (!model.is_ok()) {
    return;
  }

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
  CHECK(s1.is_ok());
  if (!s1.is_ok()) {
    return;
  }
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
  CHECK(s2.is_ok());
  if (!s2.is_ok()) {
    return;
  }
  CHECK(s2.value()->prefill(all.first(64)).is_ok());
  const auto first2 = copy_logits(*s2.value());
  CHECK(first1.size() == c.vocab);
  CHECK(first1 == first2);
  CHECK(s2.value()->prefill(all.subspan(64)).is_ok());
  const auto logits2 = copy_logits(*s2.value());
  CHECK(logits2.size() == logits1.size());
  float max_diff = 0.0F;
  for (size_t i = 0; i < logits1.size(); ++i) {
    max_diff = std::max(max_diff, std::fabs(logits1[i] - logits2[i]));
  }
  CHECK(max_diff < 2e-2F);  // k_gemm rounds weights to half, the other kernels do not
  // 6 layers + output head -> >= 7 CBs per chunk, so total CBs strictly exceeds single-CB pass.
  CHECK(rt->stats().command_buffer_count > cbs_big * 3);
  CHECK(rt->stats().max_cb_gpu_seconds > 0.0);
  CHECK(s2.value()->adaptive_prefill_chunk() < 64);
}
