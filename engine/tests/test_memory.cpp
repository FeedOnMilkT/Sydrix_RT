// ADR-007: the MemoryLedger records and admits every allocation of a runtime.
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "runtime/coordinator.hpp"
#include "runtime/memory.hpp"
#include "runtime/model.hpp"
#include "runtime/runtime.hpp"
#include "runtime/session.hpp"
#include "runtime/watchdog.hpp"
#include "support/tiny_model.hpp"
#include "sydrix/sydrix.h"
#include "test_harness.hpp"

namespace {

using sydrix::Code;
using sydrix::runtime::MemCategory;
using sydrix::runtime::MemoryLedger;
using sydrix::runtime::Model;
using sydrix::runtime::Reservation;
using sydrix::runtime::Runtime;
using sydrix::runtime::Session;
using sydrix::runtime::SessionOptions;

constexpr uint64_t kMiB = 1ULL << 20;

std::unique_ptr<Runtime> make_runtime() {
  sydrix::runtime::RuntimeConfig cfg;
  cfg.metallib_path = SYDRIX_TEST_METALLIB;
  auto rt = Runtime::create(cfg);
  if (!rt.is_ok()) {
    return nullptr;
  }
  // Keep synthetic 1 MiB model unit tests independent of host desktop memory pressure.
  constexpr uint64_t kGiB = 1ULL << 30;
  sydrix::runtime::SystemMemorySnapshot healthy;
  healthy.valid = true;
  healthy.total_bytes = 16 * kGiB;
  healthy.reclaimable_bytes = 10 * kGiB;
  rt.value()->watchdog().set_probe([healthy]() { return healthy; });
  rt.value()->watchdog().evaluate_now(healthy, sydrix::runtime::monotonic_seconds() + 10.0);
  rt.value()->memory().set_system_policy([healthy]() { return healthy; }, 2 * kGiB);
  rt.value()->memory().set_growth_veto(false);
  return std::move(rt.value());
}

}  // namespace

TEST_CASE("memory: ledger grants within the budget and takes back on release") {
  MemoryLedger ledger(100 * kMiB);
  {
    auto a = ledger.reserve(MemCategory::kWeights, 60 * kMiB, "weights");
    CHECK(a.is_ok());
    CHECK(ledger.available() == 40 * kMiB);
    auto b = ledger.reserve(MemCategory::kState, 50 * kMiB, "kv cache");
    CHECK(b.status().code() == Code::kOutOfMemory);
    // The message names the request and the breakdown.
    CHECK(b.status().message().find("kv cache needs 50 MiB") != std::string::npos);
    CHECK(b.status().message().find("weights 60 MiB held") != std::string::npos);

    Reservation moved = std::move(a.value());
    CHECK(moved.bytes() == 60 * kMiB);
    CHECK(ledger.usage().of(MemCategory::kWeights) == 60 * kMiB);
    auto c = ledger.reserve(MemCategory::kState, 40 * kMiB, "kv cache");
    CHECK(c.is_ok());
    CHECK(ledger.available() == 0);
  }
  CHECK(ledger.usage().total == 0);
  CHECK(ledger.usage().peak == 100 * kMiB);
  ledger.set_budget(10 * kMiB);
  CHECK(ledger.available() == 10 * kMiB);
}

TEST_CASE("memory: the ledger matches what Metal actually allocates") {
  sydrix::test::TinyConfig c;
  c.context_length = 4096;
  const auto path = sydrix::test::write_tiny_model(c, "memory_tiny.sdx");
  auto rt = make_runtime();
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto& ledger = rt->memory();
  auto& gpu = *rt->gpu();
  {
    auto model = Model::load(*rt, path, {});
    CHECK(model.is_ok());
    if (!model.is_ok()) {
      return;
    }
    CHECK(ledger.usage().of(MemCategory::kWeights) == model.value()->weight_bytes());

    const uint64_t device_before = gpu.current_allocated_bytes();
    const uint64_t ledger_before = ledger.usage().total;
    SessionOptions o;
    o.max_context = 4096;
    auto s = Session::create(*model.value(), o);
    CHECK(s.is_ok());
    if (!s.is_ok()) {
      return;
    }
    const uint64_t device_delta = gpu.current_allocated_bytes() - device_before;
    const uint64_t ledger_delta = ledger.usage().total - ledger_before;
    std::fprintf(stderr, "  session: ledger %llu B, Metal %llu B\n",
                 static_cast<unsigned long long>(ledger_delta),
                 static_cast<unsigned long long>(device_delta));
    CHECK(ledger_delta > 0);
    // Metal page-aligns large buffers (up to +16 KiB each) and may suballocate small ones from an
    // existing driver heap (up to -16 KiB each); the ledger must match within that slack.
    const uint64_t slack = s.value()->state_pool().buffer_count() * 16384ULL;
    const uint64_t diff =
        device_delta >= ledger_delta ? device_delta - ledger_delta : ledger_delta - device_delta;
    CHECK(diff <= slack);
    CHECK(ledger.usage().of(MemCategory::kState) ==
          sydrix::runtime::StatePool::state_bytes(model.value()->plan(), 4096));
  }
  CHECK(ledger.usage().total == 0);
}

TEST_CASE("memory: sessions are sized and refused by the budget") {
  sydrix::test::TinyConfig c;
  c.context_length = 2048;
  const auto path = sydrix::test::write_tiny_model(c, "memory_budget_tiny.sdx");
  auto rt = make_runtime();
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto model = Model::load(*rt, path, {});
  CHECK(model.is_ok());
  if (!model.is_ok()) {
    return;
  }
  const auto& plan = model.value()->plan();
  const uint64_t weights = model.value()->weight_bytes();

  // A budget that holds the weights and exactly 1000 positions besides the fixed part.
  sydrix::runtime::StatePool::Shape shape;
  shape.max_rows = 512;
  shape.max_logit_rows = 1;
  const uint64_t fixed = sydrix::runtime::StatePool::fixed_bytes(plan, shape);
  sydrix::runtime::Pacing pacing;
  pacing.memory_budget_bytes = weights + fixed + 1000 * plan.state_bytes_per_position;
  rt->set_pacing(pacing);

  SessionOptions o;
  o.max_context = 1001;
  auto too_big = Session::create(*model.value(), o);
  CHECK(too_big.status().code() == Code::kOutOfMemory);
  CHECK(too_big.status().message().find("at most 1000 positions fit") != std::string::npos);

  o.max_context = 0;  // as long as fits
  auto fitted = Session::create(*model.value(), o);
  CHECK(fitted.is_ok());
  if (fitted.is_ok()) {
    CHECK(fitted.value()->max_context() == 1000);
    CHECK(rt->memory().available() == 0);
    // Nothing is left for a second session.
    auto second = Session::create(*model.value(), o);
    CHECK(second.status().code() == Code::kOutOfMemory);
  }
}

TEST_CASE("memory: a model over the budget is refused before it is mapped") {
  sydrix::test::TinyConfig c;
  const auto path = sydrix::test::write_tiny_model(c, "memory_model_tiny.sdx");
  auto rt = make_runtime();
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  sydrix::runtime::Pacing pacing;
  pacing.memory_budget_bytes = 4096;
  rt->set_pacing(pacing);
  const uint64_t device_before = rt->gpu()->current_allocated_bytes();
  auto model = Model::load(*rt, path, {});
  CHECK(model.status().code() == Code::kOutOfMemory);
  CHECK(model.status().message().find("weights of") != std::string::npos);
  CHECK(rt->gpu()->current_allocated_bytes() == device_before);
  CHECK(rt->memory().usage().total == 0);
}

TEST_CASE("memory: SystemMemory::probe reports valid host memory and default headroom") {
  const auto snap = sydrix::runtime::SystemMemory::probe();
  CHECK(snap.valid);
  CHECK(snap.total_bytes > 0);
  CHECK(snap.reclaimable_bytes <= snap.total_bytes);

  constexpr uint64_t kGiB = 1ULL << 30;
  // 16 GiB: dedicated = max(2 GiB, 1.92 GiB) = 2 GiB; companion = max(4 GiB, 4 GiB) = 4 GiB.
  CHECK(sydrix::runtime::SystemMemory::default_headroom_bytes(false, 16 * kGiB) == 2 * kGiB);
  CHECK(sydrix::runtime::SystemMemory::default_headroom_bytes(true, 16 * kGiB) == 4 * kGiB);
  // 64 GiB: dedicated = 12% = 7.68 GiB; companion = 25% = 16 GiB.
  CHECK(sydrix::runtime::SystemMemory::default_headroom_bytes(false, 64 * kGiB) ==
        (64 * kGiB) * 12 / 100);
  CHECK(sydrix::runtime::SystemMemory::default_headroom_bytes(true, 64 * kGiB) == 16 * kGiB);
}

TEST_CASE("memory: admission obeys headroom floor, peers, and pressure veto") {
  constexpr uint64_t kGiB = 1ULL << 30;
  sydrix::runtime::SystemMemorySnapshot fake;
  fake.valid = true;
  fake.total_bytes = 16 * kGiB;
  fake.reclaimable_bytes = 5 * kGiB;
  fake.pressure = sydrix::runtime::PressureLevel::kNormal;
  uint64_t peer_bytes = 0;

  MemoryLedger ledger(10 * kGiB);
  ledger.set_system_policy([&]() { return fake; }, 2 * kGiB);
  ledger.set_peer_reserved_probe([&]() { return peer_bytes; });

  // System caps below profile budget: 5 - 2 = 3 GiB < 10 GiB.
  CHECK(ledger.available() == 3 * kGiB);

  // Peer uncommitted reservation subtracts from system remaining: 5 - 2 - 1 = 2 GiB.
  peer_bytes = 1 * kGiB;
  CHECK(ledger.available() == 2 * kGiB);

  // Reclaimable below headroom + peer -> 0.
  fake.reclaimable_bytes = 2 * kGiB;
  CHECK(ledger.available() == 0);
  auto refused = ledger.reserve(MemCategory::kWeights, 1 * kMiB, "test");
  CHECK(refused.status().code() == Code::kOutOfMemory);
  CHECK(refused.status().message().find("system reclaimable") != std::string::npos);

  // Pressure warn/critical vetoes growth even with ample reclaimable memory.
  fake.reclaimable_bytes = 12 * kGiB;
  peer_bytes = 0;
  CHECK(ledger.available() == 10 * kGiB);
  fake.pressure = sydrix::runtime::PressureLevel::kWarn;
  CHECK(ledger.available() == 0);
  auto warned = ledger.reserve(MemCategory::kWeights, 1 * kMiB, "warn test");
  CHECK(warned.status().code() == Code::kOutOfMemory);
  CHECK(warned.status().message().find("pressure is warn") != std::string::npos);

  fake.pressure = sydrix::runtime::PressureLevel::kCritical;
  CHECK(ledger.available() == 0);

  // Lazy-mapped weights not yet in phys_footprint cannot be double-spent by a subsequent session.
  fake.pressure = sydrix::runtime::PressureLevel::kNormal;
  fake.reclaimable_bytes = 5 * kGiB;
  fake.process_footprint_bytes = 0;
  CHECK(ledger.available() == 3 * kGiB);
  auto w = ledger.reserve(MemCategory::kWeights, 2 * kGiB + 512 * kMiB, "lazy weights");
  CHECK(w.is_ok());
  CHECK(ledger.available() == 512 * kMiB);
  // Once those bytes are physically faulted (footprint rises and reclaimable drops equally),
  // available stays invariant.
  fake.process_footprint_bytes = 2 * kGiB + 512 * kMiB;
  fake.reclaimable_bytes = 2 * kGiB + 512 * kMiB;
  CHECK(ledger.available() == 512 * kMiB);
}

TEST_CASE("memory: reserve_within waits for memory being reclaimed, not for the budget") {
  constexpr uint64_t kGiB = 1ULL << 30;
  sydrix::runtime::SystemMemorySnapshot fake;
  fake.valid = true;
  fake.total_bytes = 16 * kGiB;
  int probes = 0;
  int low_probes = 3;  // short of memory for this many probes, then reclaimed
  MemoryLedger ledger(10 * kGiB);
  ledger.set_system_policy(
      [&]() {
        fake.reclaimable_bytes = ++probes > low_probes ? 8 * kGiB : 3 * kGiB;
        return fake;
      },
      2 * kGiB);
  CHECK(ledger.reserve_within(MemCategory::kWeights, 4 * kGiB, "w", 5.0).is_ok());

  // No wait allowed: a single attempt, as reserve().
  low_probes = 1000000;
  const auto start = std::chrono::steady_clock::now();
  const auto refused = ledger.reserve_within(MemCategory::kWeights, 4 * kGiB, "w", 0.0);
  CHECK(refused.status().code() == Code::kOutOfMemory);
  // Beyond the profile budget: waiting cannot help, so it does not wait either.
  const auto over = ledger.reserve_within(MemCategory::kWeights, 11 * kGiB, "w", 60.0);
  CHECK(over.status().code() == Code::kOutOfMemory);
  const auto instant = std::chrono::steady_clock::now() - start;
  CHECK(instant < std::chrono::seconds(5));
  // Memory that never comes back: refused once the time is up.
  const auto late = ledger.reserve_within(MemCategory::kWeights, 4 * kGiB, "w", 0.25);
  CHECK(late.status().code() == Code::kOutOfMemory);
}

TEST_CASE("memory: Session::create clamps context when allow_clamp_context is set") {
  sydrix::test::TinyConfig c;
  c.context_length = 2048;
  const auto path = sydrix::test::write_tiny_model(c, "memory_clamp_tiny.sdx");
  auto rt = make_runtime();
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto model = Model::load(*rt, path, {});
  CHECK(model.is_ok());
  if (!model.is_ok()) {
    return;
  }
  const auto& plan = model.value()->plan();
  sydrix::runtime::StatePool::Shape shape;
  shape.max_rows = 512;
  shape.max_logit_rows = 1;
  sydrix::runtime::Pacing pacing;
  pacing.memory_budget_bytes = model.value()->weight_bytes() +
                               sydrix::runtime::StatePool::fixed_bytes(plan, shape) +
                               600 * plan.state_bytes_per_position;
  rt->set_pacing(pacing);

  SessionOptions o;
  o.max_context = 1024;
  o.allow_clamp_context = true;
  auto s = Session::create(*model.value(), o);
  CHECK(s.is_ok());
  if (s.is_ok()) {
    CHECK(s.value()->max_context() == 600);
  }
}

TEST_CASE("memory: sdx_memory_estimate reads header without GPU allocation") {
  sydrix::test::TinyConfig c;
  c.context_length = 2048;
  const auto path = sydrix::test::write_tiny_model(c, "memory_est_tiny.sdx");

  sdx_runtime_config cfg;
  sdx_runtime_config_init(&cfg);
  cfg.metallib_path = SYDRIX_TEST_METALLIB;
  sdx_runtime* rt = nullptr;
  if (sdx_runtime_create(&cfg, &rt) != SDX_OK) {
    SKIP("GPU runtime / metallib unavailable");
  }

  sdx_session_options so;
  sdx_session_options_init(&so);
  so.max_context = 1024;
  sdx_memory_plan plan;
  sdx_memory_plan_init(&plan);
  CHECK(sdx_memory_estimate(rt, path.c_str(), &so, &plan) == SDX_OK);
  CHECK(plan.model_context_length == 2048);
  CHECK(plan.max_context == 1024);
  CHECK(plan.weight_bytes > 0);
  CHECK(plan.state_bytes == plan.state_bytes_per_token * 1024);
  CHECK(plan.total_bytes == plan.weight_bytes + plan.state_bytes + plan.activations_bytes);
  CHECK(plan.profile_budget_bytes > 0);
  CHECK(plan.headroom_bytes > 0);

  // Shrink budget so 1024 doesn't fit, verify fits == 0 without failing the call.
  sdx_pacing p;
  sdx_pacing_init(&p);
  p.memory_budget_bytes = 4096;
  CHECK(sdx_runtime_set_pacing(rt, &p) == SDX_OK);
  CHECK(sdx_memory_estimate(rt, path.c_str(), &so, &plan) == SDX_OK);
  CHECK(plan.fits == 0);
  CHECK(plan.fit_context == 0);

  // Extended stats reflect budget and system memory.
  sdx_stats stats{};
  CHECK(sdx_runtime_stats(rt, &stats, 0) == SDX_OK);
  CHECK(stats.memory_budget_bytes == 4096);
  CHECK(stats.headroom_bytes > 0);

  sdx_runtime_destroy(rt);
}

TEST_CASE("watchdog: L1/L2/L3 escalation triggers and 5s step-down hysteresis") {
  using sydrix::runtime::PressureLevel;
  using sydrix::runtime::SystemMemorySnapshot;
  using sydrix::runtime::WatchdogConfig;
  using sydrix::runtime::WatchdogEvaluator;
  using sydrix::runtime::WatchdogLevel;

  constexpr uint64_t kGiB = 1ULL << 30;
  WatchdogConfig cfg;
  cfg.headroom_bytes = 2 * kGiB;
  cfg.hysteresis_seconds = 5.0;
  WatchdogEvaluator ev(cfg);

  auto base = [&]() {
    SystemMemorySnapshot s;
    s.valid = true;
    s.total_bytes = 16 * kGiB;
    s.reclaimable_bytes = 6 * kGiB;
    s.swap_used_bytes = 1 * kGiB;
    s.swapouts_bytes = 0;
    s.pressure = PressureLevel::kNormal;
    return s;
  };

  // Baseline at t=0: L0 normal.
  auto s = base();
  CHECK(!ev.step(s, 0.0));
  CHECK(ev.state().level == WatchdogLevel::kL0Normal);

  // Reclaimable < headroom -> immediate L1.
  s.reclaimable_bytes = 1500 * kMiB;
  CHECK(ev.step(s, 0.25));
  CHECK(ev.state().level == WatchdogLevel::kL1Tighten);

  // Reclaimable < headroom / 2 -> immediate L2.
  s.reclaimable_bytes = 900 * kMiB;
  CHECK(ev.step(s, 0.50));
  CHECK(ev.state().level == WatchdogLevel::kL2Throttle);

  // Swap growth > 1 GiB -> immediate L3.
  s = base();
  s.swap_used_bytes = 2 * kGiB + 100 * kMiB;
  CHECK(ev.step(s, 1.0));
  CHECK(ev.state().level == WatchdogLevel::kL3Release);

  // Normal samples step down one level per 5 s of sustained clearance.
  s = base();
  CHECK(!ev.step(s, 2.0));  // starts cooldown timer at t=2.0
  CHECK(!ev.step(s, 6.9));
  CHECK(ev.state().level == WatchdogLevel::kL3Release);
  CHECK(ev.step(s, 7.0));
  CHECK(ev.state().level == WatchdogLevel::kL2Throttle);
  CHECK(!ev.step(s, 11.9));
  CHECK(ev.step(s, 12.0));
  CHECK(ev.state().level == WatchdogLevel::kL1Tighten);
  CHECK(ev.step(s, 17.0));
  CHECK(ev.state().level == WatchdogLevel::kL0Normal);

  // Swapout averaging more than 64 MiB/s over the last second triggers L2, also when it comes in
  // bursts with idle samples in between (what macOS does under pressure).
  WatchdogEvaluator bursty(cfg);
  s = base();
  bursty.step(s, 20.0);
  const uint64_t burst_mib[] = {40, 40, 80, 80};  // cumulative, at 20.25 .. 21.0
  for (int i = 0; i < 4; ++i) {
    CHECK(bursty.state().level == WatchdogLevel::kL0Normal);
    s.swapouts_bytes = burst_mib[i] * kMiB;
    bursty.step(s, 20.25 + 0.25 * i);
  }
  CHECK(bursty.state().level == WatchdogLevel::kL2Throttle);

  // One 30 MiB burst per second stays below the threshold even when two fall into one window, also
  // with extra event wakeups.
  WatchdogEvaluator slow(cfg);
  s = base();
  for (int i = 0; i <= 400; ++i) {  // 4 s at 10 ms
    s.swapouts_bytes = static_cast<uint64_t>(i / 100) * 30 * kMiB;
    slow.step(s, 30.0 + 0.01 * i);
    CHECK(slow.state().level == WatchdogLevel::kL0Normal);
  }
}

TEST_CASE("watchdog: L3 aborts decode, releases StatePool back to ledger, and fires callback") {
  using sydrix::runtime::PressureLevel;
  using sydrix::runtime::SystemMemorySnapshot;
  using sydrix::runtime::WatchdogLevel;

  sydrix::test::TinyConfig c;
  const auto path = sydrix::test::write_tiny_model(c, "watchdog_l3_tiny.sdx");
  auto rt = make_runtime();
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  // Freeze background polling with a healthy probe so only our injected sample drives transitions.
  constexpr uint64_t kGiB = 1ULL << 30;
  SystemMemorySnapshot healthy;
  healthy.valid = true;
  healthy.total_bytes = 16 * kGiB;
  healthy.reclaimable_bytes = 8 * kGiB;
  rt->watchdog().set_probe([healthy]() { return healthy; });
  rt->memory().set_system_policy([healthy]() { return healthy; }, 2 * kGiB);

  WatchdogLevel seen_level = WatchdogLevel::kL0Normal;
  int cb_calls = 0;
  rt->watchdog().set_callback([&](WatchdogLevel lvl, PressureLevel, const char*) {
    seen_level = lvl;
    ++cb_calls;
  });

  auto model = Model::load(*rt, path, {});
  CHECK(model.is_ok());
  if (!model.is_ok()) {
    return;
  }
  SessionOptions o;
  o.max_context = 128;
  auto session = Session::create(*model.value(), o);
  CHECK(session.is_ok());
  if (!session.is_ok()) {
    return;
  }
  const int32_t prompt[2] = {1, 2};
  CHECK(session.value()->prefill(prompt).is_ok());
  CHECK(rt->memory().usage().of(MemCategory::kState) > 0);
  CHECK(rt->memory().usage().of(MemCategory::kActivations) > 0);

  // Inject critical pressure -> L3 immediately.
  SystemMemorySnapshot crit = healthy;
  crit.pressure = PressureLevel::kCritical;
  rt->watchdog().evaluate_now(crit, sydrix::runtime::monotonic_seconds() + 1.0);
  CHECK(rt->watchdog_level() == WatchdogLevel::kL3Release);
  CHECK(cb_calls >= 1);
  CHECK(seen_level == WatchdogLevel::kL3Release);
  CHECK(rt->memory().available() == 0);  // growth veto active

  // Next decode aborts with kMemoryPressure and frees the session's StatePool.
  sydrix::sampling::SamplingParams greedy;
  auto dec = session.value()->decode(greedy, {});
  CHECK(!dec.is_ok());
  CHECK(dec.status().code() == Code::kMemoryPressure);
  CHECK(session.value()->state_released());
  CHECK(rt->memory().usage().of(MemCategory::kState) == 0);
  CHECK(rt->memory().usage().of(MemCategory::kActivations) == 0);
}

TEST_CASE("gpu_pacing: split_point splits CBs bit-identically and adapts prefill chunk") {
  sydrix::test::TinyConfig c;
  c.n_layers = 6;
  c.context_length = 256;
  const auto path = sydrix::test::write_tiny_model(c, "gpu_pacing_tiny.sdx");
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

TEST_CASE("coordinator: flock registry prunes dead PIDs and serializes the GPU slot") {
  using sydrix::runtime::MachineCoordinator;

  const auto run_dir = sydrix::test::test_tmp_dir() / "coord_test";
  std::error_code ec;
  std::filesystem::remove_all(run_dir, ec);

  // Two distinct live PIDs (self and parent) simulate two concurrent processes sharing run_dir.
  const int32_t pid_a = static_cast<int32_t>(getpid());
  const int32_t pid_b = static_cast<int32_t>(getppid());
  MachineCoordinator coord_a(run_dir, pid_a);
  MachineCoordinator coord_b(run_dir, pid_b);

  // Seed a dead PID row in memory.json and verify it gets pruned automatically.
  {
    std::ofstream out(coord_a.registry_path(), std::ios::trunc);
    out << R"({"version":1,"processes":[{"pid":999999,"command":"dead","reserved_bytes":100,"uncommitted_bytes":100,"holding_gpu_slot":true,"updated_at":0}]})";
  }
  CHECK(coord_a.live_processes().empty());

  // A slot holder that exited but was not reaped by its parent must not block anyone either.
  {
    const pid_t child = fork();
    if (child == 0) {
      _exit(0);
    }
    siginfo_t info{};
    CHECK(waitid(P_PID, static_cast<id_t>(child), &info, WEXITED | WNOWAIT) == 0);
    std::ofstream(coord_a.registry_path(), std::ios::trunc)
        << R"({"version":1,"processes":[{"pid":)" << child
        << R"(,"command":"zombie","reserved_bytes":100,"uncommitted_bytes":100,"holding_gpu_slot":true,"updated_at":0}]})";
    CHECK(kill(child, 0) == 0);
    CHECK(coord_a.live_processes().empty());
    auto lease = coord_a.acquire_gpu_slot(0);
    CHECK(lease.is_ok());
    CHECK(waitpid(child, nullptr, 0) == child);
  }

  // A acquires the GPU slot; B sees it busy when wait=0.
  auto lease_a = coord_a.acquire_gpu_slot(0);
  CHECK(lease_a.is_ok());
  coord_a.update_usage(500 * kMiB, 200 * kMiB);
  CHECK(coord_b.peer_uncommitted_bytes() == 200 * kMiB);

  // Re-entrant within the same PID succeeds.
  auto lease_a2 = coord_a.acquire_gpu_slot(0);
  CHECK(lease_a2.is_ok());

  // Different PID fails immediately with wait=0.
  auto lease_b_fail = coord_b.acquire_gpu_slot(0);
  CHECK(!lease_b_fail.is_ok());
  CHECK(lease_b_fail.status().code() == Code::kDevice);

  // B with wait=3 blocks until A releases its leases in a background thread.
  std::thread releaser([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    lease_a2.value().release();
    lease_a.value().release();
  });
  auto lease_b_ok = coord_b.acquire_gpu_slot(3);
  releaser.join();
  CHECK(lease_b_ok.is_ok());
  lease_b_ok.value().release();
}
