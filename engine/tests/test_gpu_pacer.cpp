// GpuPacer: command buffer splitting and the adaptive prefill chunk (ADR-007 ⑤), no GPU needed.
#include "runtime/gpu_pacer.hpp"
#include "test_harness.hpp"

using sydrix::backends::metal::GpuTiming;
using sydrix::runtime::GpuPacer;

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
