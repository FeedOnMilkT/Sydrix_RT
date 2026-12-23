// MemoryLedger, admission and session sizing (ADR-007 ①-③).
#include <chrono>
#include <cstdio>
#include <string>

#include "resource/memory.hpp"
#include "support/engine_fixture.hpp"
#include "sydrix/sydrix.h"
#include "test_harness.hpp"

namespace {

using sydrix::Code;
using sydrix::resource::MemCategory;
using sydrix::resource::MemoryLedger;
using sydrix::resource::Reservation;
using sydrix::runtime::Model;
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
    REQUIRE(model.is_ok());
    CHECK(ledger.usage().of(MemCategory::kWeights) == model.value()->weight_bytes());

    const uint64_t device_before = gpu.current_allocated_bytes();
    const uint64_t ledger_before = ledger.usage().total;
    SessionOptions o;
    o.max_context = 4096;
    auto s = Session::create(*model.value(), o);
    REQUIRE(s.is_ok());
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
  REQUIRE(model.is_ok());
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

TEST_CASE("memory: file cache is reclaimable, other programs' data is not") {
  vm_statistics64 vm{};
  vm.free_count = 100;
  vm.speculative_count = 30;     // part of free_count and of external_page_count
  vm.external_page_count = 500;  // active and inactive file cache
  vm.purgeable_count = 7;
  CHECK(sydrix::resource::reclaimable_pages(vm) == 70 + 500 + 7);
  vm.active_count = 900;
  vm.inactive_count = 800;
  vm.internal_page_count = 1200;
  CHECK(sydrix::resource::reclaimable_pages(vm) == 577);
}

TEST_CASE("memory: SystemMemory::probe reports valid host memory") {
  const auto snap = sydrix::resource::SystemMemory::probe();
  CHECK(snap.valid);
  CHECK(snap.total_bytes > 0);
  CHECK(snap.reclaimable_bytes <= snap.total_bytes);
}

TEST_CASE("memory: admission obeys headroom floor, peers, and pressure veto") {
  sydrix::resource::SystemMemorySnapshot fake;
  fake.valid = true;
  fake.total_bytes = 16 * kGiB;
  fake.reclaimable_bytes = 5 * kGiB;
  fake.pressure = sydrix::resource::PressureLevel::kNormal;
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
  fake.pressure = sydrix::resource::PressureLevel::kWarn;
  CHECK(ledger.available() == 0);
  auto warned = ledger.reserve(MemCategory::kWeights, 1 * kMiB, "warn test");
  CHECK(warned.status().code() == Code::kOutOfMemory);
  CHECK(warned.status().message().find("pressure is warn") != std::string::npos);

  fake.pressure = sydrix::resource::PressureLevel::kCritical;
  CHECK(ledger.available() == 0);

  // Weights are mapped lazily: until the GPU has used them, their memory is still among what the
  // system reports, and a session must not be granted it a second time.
  fake.pressure = sydrix::resource::PressureLevel::kNormal;
  fake.reclaimable_bytes = 6 * kGiB;
  auto weights = ledger.reserve(MemCategory::kWeights, 2 * kGiB, "weights");
  CHECK(weights.is_ok());
  CHECK(ledger.available() == 2 * kGiB);
  auto state = ledger.reserve(MemCategory::kState, 1 * kGiB, "state");
  CHECK(state.is_ok());
  CHECK(ledger.available() == 1 * kGiB);
  // Once taken from the system, state shows up in the footprint and weights are marked: neither
  // is subtracted twice.
  fake.reclaimable_bytes = 3 * kGiB;
  fake.process_footprint_bytes = 1 * kGiB;
  weights.value().mark_taken();
  weights.value().mark_taken();
  CHECK(ledger.admission_view().self_uncommitted == 0);
  CHECK(ledger.available() == 1 * kGiB);
  // The mark moves with the reservation and goes with it.
  {
    const auto moved = std::move(weights.value());
    CHECK(ledger.admission_view().self_uncommitted == 0);
  }
  fake.process_footprint_bytes = 0;
  CHECK(ledger.admission_view().self_uncommitted == 1 * kGiB);
}

TEST_CASE("memory: reserve_within waits for memory being reclaimed, not for the budget") {
  sydrix::resource::SystemMemorySnapshot fake;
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
  probes = 0;
  CHECK(!ledger.wait_available(2 * kGiB, 0.0));
  CHECK(ledger.wait_available(2 * kGiB, 5.0));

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
  REQUIRE(model.is_ok());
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
