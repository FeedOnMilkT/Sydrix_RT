// MemoryLedger, admission and session sizing (ADR-007 ①-③).
#include <chrono>
#include <cstdio>
#include <string>

#include "runtime/memory.hpp"
#include "support/engine_fixture.hpp"
#include "sydrix/sydrix.h"
#include "test_harness.hpp"

namespace {

using sydrix::Code;
using sydrix::runtime::MemCategory;
using sydrix::runtime::MemoryLedger;
using sydrix::runtime::Model;
using sydrix::runtime::Reservation;
using sydrix::runtime::Session;
using sydrix::runtime::SessionOptions;
using sydrix::test::kGiB;
using sydrix::test::kMiB;
using sydrix::test::make_runtime;
using sydrix::test::TinyConfig;
using sydrix::test::write_tiny_model;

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
  TinyConfig c;
  c.context_length = 4096;
  const auto path = write_tiny_model(c, "memory_tiny.sdx");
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
  TinyConfig c;
  c.context_length = 2048;
  const auto path = write_tiny_model(c, "memory_budget_tiny.sdx");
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
  TinyConfig c;
  const auto path = write_tiny_model(c, "memory_model_tiny.sdx");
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

  // 16 GiB: dedicated = max(2 GiB, 1.92 GiB) = 2 GiB; companion = max(4 GiB, 4 GiB) = 4 GiB.
  CHECK(sydrix::runtime::SystemMemory::default_headroom_bytes(false, 16 * kGiB) == 2 * kGiB);
  CHECK(sydrix::runtime::SystemMemory::default_headroom_bytes(true, 16 * kGiB) == 4 * kGiB);
  // 64 GiB: dedicated = 12% = 7.68 GiB; companion = 25% = 16 GiB.
  CHECK(sydrix::runtime::SystemMemory::default_headroom_bytes(false, 64 * kGiB) ==
        (64 * kGiB) * 12 / 100);
  CHECK(sydrix::runtime::SystemMemory::default_headroom_bytes(true, 64 * kGiB) == 16 * kGiB);
}

TEST_CASE("memory: admission obeys headroom floor, peers, and pressure veto") {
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
  TinyConfig c;
  c.context_length = 2048;
  const auto path = write_tiny_model(c, "memory_clamp_tiny.sdx");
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
  TinyConfig c;
  c.context_length = 2048;
  const auto path = write_tiny_model(c, "memory_est_tiny.sdx");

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
