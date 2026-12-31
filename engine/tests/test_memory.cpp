// MemoryLedger, admission and session sizing (ADR-007 ①-③).
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "resource/memory.hpp"
#include "runtime/memory_estimate.hpp"
#include "runtime/model_source.hpp"
#include "runtime/state_pool.hpp"
#include "support/engine_fixture.hpp"
#include "sydrix/sydrix.h"
#include "test_harness.hpp"

namespace {

using sydrix::Code;
using sydrix::Result;
using sydrix::Status;
using sydrix::resource::AdmissionView;
using sydrix::resource::MemCategory;
using sydrix::resource::MemoryLedger;
using sydrix::resource::Need;
using sydrix::resource::Reservation;
using sydrix::runtime::Model;
using sydrix::runtime::Session;
using sydrix::runtime::SessionOptions;
using sydrix::test::kGiB;
using sydrix::test::kMiB;
using sydrix::test::make_runtime;
using sydrix::test::TinyConfig;
using sydrix::test::write_tiny_model;

using Part = MemoryLedger::Part;
using Room = MemoryLedger::Room;

// A 16 GiB machine with nothing in this process's footprint.
sydrix::resource::SystemMemorySnapshot fake_machine(uint64_t reclaimable) {
  sydrix::resource::SystemMemorySnapshot snap;
  snap.valid = true;
  snap.total_bytes = 16 * kGiB;
  snap.reclaimable_bytes = reclaimable;
  return snap;
}

// The size that follows `label` in the text of an error, in MiB; -1 without one.
double mib_after(const std::string& text, const std::string& label) {
  const size_t at = text.find(label);
  if (at == std::string::npos) {
    return -1.0;
  }
  char* unit = nullptr;
  const double value = std::strtod(text.c_str() + at + label.size(), &unit);
  return std::strncmp(unit, " GiB", 4) == 0 ? value * 1024.0 : value;
}

// Whether what a refusal calls available is what the rest of its text leaves: reclaimable less
// headroom, pending and peers. The text rounds each to 0.01 GiB.
bool adds_up(const std::string& text) {
  const auto part = [&](const char* label) { return std::max(0.0, mib_after(text, label)); };
  const double left =
      part("system reclaimable ") - part(" - headroom ") - part(" - pending ") - part(" - peers ");
  return text.find("system reclaimable ") != std::string::npos &&
         std::abs(part("but only ") - std::max(0.0, left)) <= 30.0;
}

// A SizeFn that takes the given parts whatever is available.
MemoryLedger::SizeFn take(std::vector<Part> parts) {
  return [parts = std::move(parts)](const AdmissionView&) -> Result<std::vector<Part>> {
    return parts;
  };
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
          sydrix::runtime::StatePool::state_bytes(model.value()->plan(), {.max_ctx = 4096}));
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
  ledger.set_system_policy([&]() { return fake; }, 2 * kGiB, 1 * kGiB);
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

TEST_CASE("memory: a growth veto binds what has held memory, not a first load") {
  sydrix::resource::SystemMemorySnapshot fake;
  fake.valid = true;
  fake.total_bytes = 16 * kGiB;
  fake.reclaimable_bytes = 11 * kGiB;
  fake.pressure = sydrix::resource::PressureLevel::kNormal;
  MemoryLedger ledger(10 * kGiB);
  ledger.set_system_policy([&]() { return fake; }, 2 * kGiB, 1 * kGiB);

  // The watchdog's first sample saw the memory of a program that was just exiting.
  ledger.set_growth_veto(true, "reclaimable 1997 MiB < headroom 2048 MiB");
  CHECK(ledger.available() == 9 * kGiB);
  // What the system says right now still counts.
  fake.pressure = sydrix::resource::PressureLevel::kWarn;
  CHECK(ledger.available() == 0);
  fake.pressure = sydrix::resource::PressureLevel::kNormal;
  fake.reclaimable_bytes = 2 * kGiB;
  CHECK(ledger.available() == 0);
  fake.reclaimable_bytes = 11 * kGiB;

  auto weights = ledger.reserve(MemCategory::kWeights, 8 * kGiB, "weights");
  REQUIRE(weights.is_ok());
  CHECK(ledger.available() == 0);
  // Released under pressure: not loaded again before the watchdog has calmed down.
  weights.value() = {};
  CHECK(ledger.available() == 0);
  auto refused = ledger.reserve(MemCategory::kWeights, 8 * kGiB, "weights");
  CHECK(refused.status().message().find("growth blocked") != std::string::npos);
  ledger.set_growth_veto(false);
  CHECK(ledger.available() == 9 * kGiB);
}

TEST_CASE("memory: wait_available waits for memory being reclaimed, not for the budget") {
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
      2 * kGiB, 1 * kGiB);
  probes = 0;
  CHECK(!ledger.wait_available(2 * kGiB, 0.0));
  CHECK(ledger.wait_available(2 * kGiB, 5.0));

  // No wait allowed: a single attempt, as reserve().
  low_probes = 1000000;
  const auto start = std::chrono::steady_clock::now();
  CHECK(!ledger.wait_available(4 * kGiB, 0.0));
  // Beyond the profile budget: waiting cannot help, so it does not wait either.
  CHECK(!ledger.wait_available(11 * kGiB, 60.0));
  const auto instant = std::chrono::steady_clock::now() - start;
  CHECK(instant < std::chrono::seconds(5));
  // Memory that never comes back: refused once the time is up.
  CHECK(!ledger.wait_available(4 * kGiB, 0.25));
}

TEST_CASE("memory: a large model takes the headroom down to its minimum, nothing else does") {
  sydrix::resource::SystemMemorySnapshot fake;
  fake.valid = true;
  fake.total_bytes = 16 * kGiB;
  fake.pressure = sydrix::resource::PressureLevel::kNormal;
  MemoryLedger ledger(10 * kGiB);
  ledger.set_system_policy([&]() { return fake; }, 2 * kGiB, 1 * kGiB);

  // Plenty: the full headroom stays.
  fake.reclaimable_bytes = 12 * kGiB;
  CHECK(ledger.make_room(8 * kGiB) == 2 * kGiB);

  // 9.5 GiB for 8 GiB: what is left over, less the slack, and just enough for the model.
  fake.reclaimable_bytes = 9 * kGiB + 512 * kMiB;
  CHECK(ledger.available() == 7 * kGiB + 512 * kMiB);
  CHECK(ledger.admission_view(8 * kGiB).headroom == kGiB + 448 * kMiB);
  CHECK(ledger.headroom_bytes() == 2 * kGiB);  // only looked
  CHECK(ledger.make_room(8 * kGiB) == kGiB + 448 * kMiB);
  CHECK(ledger.available() == 8 * kGiB + 64 * kMiB);

  // Never below the minimum: this one does not fit the machine at the moment.
  fake.reclaimable_bytes = 8 * kGiB + 512 * kMiB;
  CHECK(ledger.make_room(8 * kGiB) == 1 * kGiB);
  CHECK(!ledger.reserve(MemCategory::kWeights, 8 * kGiB, "w").is_ok());

  // Memory pressure still refuses, and the full headroom comes back.
  fake.reclaimable_bytes = 12 * kGiB;
  fake.pressure = sydrix::resource::PressureLevel::kWarn;
  CHECK(ledger.admission_view(1 * kGiB).available == 0);
  CHECK(ledger.make_room(0) == 2 * kGiB);
}

TEST_CASE("memory: only what a model cannot run without gets below the usual minimum") {
  using sydrix::resource::Need;
  sydrix::resource::SystemMemorySnapshot fake;
  fake.valid = true;
  fake.total_bytes = 16 * kGiB;
  fake.pressure = sydrix::resource::PressureLevel::kNormal;
  MemoryLedger ledger(10 * kGiB);
  ledger.set_system_policy([&]() { return fake; }, 2 * kGiB, 256 * kMiB, 1 * kGiB);

  fake.reclaimable_bytes = 5 * kGiB + 512 * kMiB;
  CHECK(ledger.make_room(5 * kGiB) == 448 * kMiB);
  const auto model = ledger.reserve(MemCategory::kWeights, 5 * kGiB, "w");
  CHECK(model.is_ok());

  // 0.5 GiB is left, then 1.3 and 1.8: the rest is refused as long as it would leave less than 1.
  fake.reclaimable_bytes = 5 * kGiB + 512 * kMiB;
  CHECK(ledger.admission_view(400 * kMiB, Need::kUseful).available == 0);
  CHECK(ledger.make_room(400 * kMiB, Need::kUseful) == 1 * kGiB);
  CHECK(!ledger.reserve(MemCategory::kNeuralEngine, 400 * kMiB, "a").is_ok());
  fake.reclaimable_bytes = 6 * kGiB + 300 * kMiB;
  CHECK(ledger.make_room(400 * kMiB, Need::kUseful) == 1 * kGiB);
  CHECK(!ledger.reserve(MemCategory::kNeuralEngine, 400 * kMiB, "a").is_ok());
  fake.reclaimable_bytes = 6 * kGiB + 800 * kMiB;
  CHECK(ledger.make_room(400 * kMiB, Need::kUseful) == 1 * kGiB + 336 * kMiB);
  CHECK(ledger.reserve(MemCategory::kNeuralEngine, 400 * kMiB, "a").is_ok());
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
  CHECK(sdx_memory_estimate(rt, path.c_str(), nullptr, &so, &plan) == SDX_OK);
  CHECK(plan.model_context_length == 2048);
  CHECK(plan.max_context == 1024);
  CHECK(plan.weight_bytes > 0);
  CHECK(plan.state_bytes == plan.state_bytes_per_token * 1024);
  CHECK(plan.neural_engine_bytes == 0);
  CHECK(plan.total_bytes ==
        plan.weight_bytes + plan.state_bytes + plan.activations_bytes + plan.neural_engine_bytes);
  CHECK(plan.profile_budget_bytes > 0);
  CHECK(plan.headroom_bytes > 0);

  // Shrink budget so 1024 doesn't fit, verify fits == 0 without failing the call.
  sdx_pacing p;
  sdx_pacing_init(&p);
  p.memory_budget_bytes = 4096;
  CHECK(sdx_runtime_set_pacing(rt, &p) == SDX_OK);
  CHECK(sdx_memory_estimate(rt, path.c_str(), nullptr, &so, &plan) == SDX_OK);
  CHECK(plan.fits == 0);
  CHECK(plan.fit_context == 0);

  // Extended stats reflect budget and system memory.
  sdx_stats stats{};
  CHECK(sdx_runtime_stats(rt, &stats, 0) == SDX_OK);
  CHECK(stats.memory_budget_bytes == 4096);
  CHECK(stats.headroom_bytes > 0);

  sdx_runtime_destroy(rt);
}

TEST_CASE("memory: layers that read a window keep no more than a ring") {
  using sydrix::runtime::StatePool;
  TinyConfig c;
  c.n_layers = 3;  // two with the window, one without
  c.window = 100;
  c.rotary_dim = c.head_dim;
  c.context_length = 8192;
  auto fx = sydrix::test::load_tiny(c, "mem_ring.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto& plan = fx->model->plan();
  const uint64_t row = plan.layers[0].state_bytes_per_position;
  REQUIRE(plan.state_bytes_per_position == 3 * row);
  StatePool::Shape shape{.max_ctx = 8000, .max_rows = 512};
  // The window, then what one goes back to or a pass of two chunks writes, in blocks of 32.
  CHECK(StatePool::state_bytes(plan, shape) == (8000 + 2 * 1152) * row);
  shape.max_rows = 800;
  CHECK(StatePool::state_bytes(plan, shape) == (8000 + 2 * 1728) * row);
  shape.max_ctx = 700;  // shorter than the ring: whole groups of 8
  shape.max_rows = 512;
  CHECK(StatePool::state_bytes(plan, shape) == 3 * 704 * row);

  // The longest context that fits, on both sides of the point where rings stop growing.
  const uint64_t fixed = StatePool::fixed_bytes(plan, shape);
  CHECK(StatePool::fit_context(plan, shape, fixed + 3 * 800 * row) == 800);
  CHECK(StatePool::fit_context(plan, shape, fixed + 3 * 800 * row - 1) == 792);
  CHECK(StatePool::fit_context(plan, shape, fixed + (4000 + 2 * 1152) * row) == 4000);
  CHECK(StatePool::fit_context(plan, shape, fixed + (9000 + 2 * 1152) * row) == 8192);
  CHECK(StatePool::fit_context(plan, shape, fixed) == 0);
  CHECK(StatePool::fit_context(plan, shape, fixed - 1) == 0);
}

TEST_CASE("memory: grant sizes the parts from what is really available") {
  MemoryLedger ledger(10 * kGiB);
  uint64_t seen = 0;
  auto granted = ledger.grant("buffers", Room{}, [&](const AdmissionView& v) {
    seen = v.available;
    return Result<std::vector<Part>>(std::vector<Part>{{MemCategory::kState, v.available / 2},
                                                       {MemCategory::kActivations, 100 * kMiB}});
  });
  REQUIRE(granted.is_ok());
  CHECK(seen == 10 * kGiB);
  // One Reservation per part, in the order of the parts.
  REQUIRE(granted.value().size() == 2);
  CHECK(granted.value()[0].bytes() == 5 * kGiB);
  CHECK(granted.value()[1].bytes() == 100 * kMiB);
  CHECK(ledger.usage().of(MemCategory::kState) == 5 * kGiB);
  CHECK(ledger.usage().of(MemCategory::kActivations) == 100 * kMiB);
  CHECK(ledger.usage().total == 5 * kGiB + 100 * kMiB);
  CHECK(ledger.usage().peak == ledger.usage().total);

  // The next one is sized from what is left.
  uint64_t seen_next = 0;
  auto next = ledger.grant("more", Room{}, [&](const AdmissionView& v) {
    seen_next = v.available;
    return Result<std::vector<Part>>(std::vector<Part>{});
  });
  CHECK(next.is_ok());
  CHECK(seen_next == 5 * kGiB - 100 * kMiB);

  // Each part goes back by itself.
  granted.value().erase(granted.value().begin());
  CHECK(ledger.usage().of(MemCategory::kState) == 0);
  CHECK(ledger.usage().total == 100 * kMiB);
  granted.value().clear();
  CHECK(ledger.usage().total == 0);
}

TEST_CASE("memory: grant gives all of its parts or none, and exactly what is available") {
  MemoryLedger ledger(100 * kMiB);
  auto both = ledger.grant(
      "pair", Room{}, take({{MemCategory::kState, 60 * kMiB}, {MemCategory::kWeights, 60 * kMiB}}));
  CHECK(both.status().code() == Code::kOutOfMemory);
  // The same message as reserve() gives, for the sum of the parts.
  CHECK(both.status().message().find("pair needs 120 MiB but only 100 MiB is available") !=
        std::string::npos);
  CHECK(ledger.usage().total == 0);
  CHECK(ledger.usage().peak == 0);

  // One byte more than is available is refused; exactly what is available is granted.
  auto over = ledger.grant("over", Room{}, take({{MemCategory::kState, 100 * kMiB + 1}}));
  CHECK(over.status().code() == Code::kOutOfMemory);
  CHECK(ledger.usage().total == 0);
  auto exact =
      ledger.grant("exact", Room{},
                   take({{MemCategory::kState, 60 * kMiB}, {MemCategory::kWeights, 40 * kMiB}}));
  REQUIRE(exact.is_ok());
  CHECK(ledger.usage().total == 100 * kMiB);
  CHECK(ledger.available() == 0);
  // reserve() is a grant of one part: it refuses with the same words.
  auto reserved = ledger.reserve(MemCategory::kNeuralEngine, 1, "one byte");
  CHECK(reserved.status().code() == Code::kOutOfMemory);
  CHECK(reserved.status().message().find("one byte needs 1 MiB but only 0 MiB is available") !=
        std::string::npos);
  // Parts that add up to more than 64 bits are refused, not wrapped around.
  exact.value().clear();
  auto huge = ledger.grant("huge", Room{},
                           take({{MemCategory::kState, UINT64_MAX}, {MemCategory::kWeights, 2}}));
  CHECK(huge.status().code() == Code::kOutOfMemory);
}

TEST_CASE("memory: an error of the size function comes back as it is") {
  MemoryLedger ledger(100 * kMiB);
  auto failed = ledger.grant("buffers", Room{}, [](const AdmissionView&) {
    return Result<std::vector<Part>>(Status(Code::kContextFull, "no room for that context"));
  });
  CHECK(failed.status().code() == Code::kContextFull);
  CHECK(failed.status().message() == "no room for that context");
  CHECK(ledger.usage().total == 0);
}

TEST_CASE("memory: grant restores the headroom if it grants nothing, and keeps it if it does") {
  auto fake = fake_machine(9 * kGiB + 512 * kMiB);
  MemoryLedger ledger(10 * kGiB);
  ledger.set_system_policy([&]() { return fake; }, 2 * kGiB, 1 * kGiB);
  CHECK(ledger.headroom_bytes() == 2 * kGiB);

  // The size function sees the room that was made: what is left over, less the slack.
  uint64_t seen_headroom = 0;
  uint64_t seen_available = 0;
  const Room room{.bytes = 8 * kGiB, .need = Need::kEssential};
  auto failed = ledger.grant("weights", room, [&](const AdmissionView& v) {
    seen_headroom = v.headroom;
    seen_available = v.available;
    return Result<std::vector<Part>>(Status(Code::kInvalidArgument, "changed my mind"));
  });
  CHECK(failed.status().code() == Code::kInvalidArgument);
  CHECK(seen_headroom == 1 * kGiB + 448 * kMiB);
  CHECK(seen_available == 8 * kGiB + 64 * kMiB);
  CHECK(ledger.headroom_bytes() == 2 * kGiB);

  // One byte too many: refused, and the headroom is as it was.
  auto over = ledger.grant("weights", room, take({{MemCategory::kWeights, seen_available + 1}}));
  CHECK(over.status().code() == Code::kOutOfMemory);
  CHECK(ledger.headroom_bytes() == 2 * kGiB);

  // Exactly enough: granted, and the room stays made.
  auto weights = ledger.grant("weights", room, take({{MemCategory::kWeights, seen_available}}));
  REQUIRE(weights.is_ok());
  CHECK(ledger.headroom_bytes() == 1 * kGiB + 448 * kMiB);

  // A grant that asks for no room leaves the headroom as it is, not at the full one.
  fake.reclaimable_bytes = 20 * kGiB;
  ledger.set_budget(20 * kGiB);
  auto more = ledger.grant("state", Room{}, take({{MemCategory::kState, 1 * kMiB}}));
  REQUIRE(more.is_ok());
  CHECK(ledger.headroom_bytes() == 1 * kGiB + 448 * kMiB);

  // The full headroom is back with the last reservation, and not before.
  more.value().clear();
  CHECK(ledger.headroom_bytes() == 1 * kGiB + 448 * kMiB);
  weights.value().clear();
  CHECK(ledger.headroom_bytes() == 2 * kGiB);
}

TEST_CASE("memory: a refusal shows the numbers that it was judged by") {
  auto fake = fake_machine(4 * kGiB);
  uint64_t peer_bytes = 512 * kMiB;
  MemoryLedger ledger(10 * kGiB);
  ledger.set_system_policy([&]() { return fake; }, 2 * kGiB, 1 * kGiB);
  ledger.set_peer_reserved_probe([&]() { return peer_bytes; });

  // The caller's own size function refuses, as those of a model and a session do.
  const Room room{.bytes = 3 * kGiB, .need = Need::kEssential};
  AdmissionView seen;
  const auto refuse = [&](const AdmissionView& v) {
    seen = v;
    return Result<std::vector<Part>>(Status(Code::kOutOfMemory, ""));
  };
  CHECK(!ledger.grant("weights", room, refuse).is_ok());
  // The grant went down to the least headroom, and the full one is back since.
  CHECK(ledger.headroom_bytes() == 2 * kGiB);
  const Status refused = ledger.refusal("a model", room.bytes, seen);
  CHECK(refused.code() == Code::kOutOfMemory);
  CHECK(refused.message() ==
        "a model needs 3.00 GiB but only 2.50 GiB is available (nothing held of budget 10.00 GiB; "
        "system reclaimable 4.00 GiB - headroom 1.00 GiB - peers 512 MiB)");
  CHECK(adds_up(refused.message()));

  // The same from the grant itself, next to something that the system has not handed out yet.
  peer_bytes = 0;
  auto held = ledger.reserve(MemCategory::kWeights, 1 * kGiB, "weights");
  REQUIRE(held.is_ok());
  const auto more = ledger.grant("state", room, take({{MemCategory::kState, 3 * kGiB}}));
  CHECK(!more.is_ok());
  CHECK(more.status().message().find(" - pending 1.00 GiB") != std::string::npos);
  CHECK(adds_up(more.status().message()));

  // Growth that the watchdog stopped: nothing is available whatever is free, so the text says why.
  ledger.set_growth_veto(true, "swap grows");
  CHECK(!ledger.grant("state", room, refuse).is_ok());
  CHECK(seen.available == 0);
  CHECK(
      ledger.refusal("a session", room.bytes, seen).message().find("growth blocked: swap grows") !=
      std::string::npos);
}

TEST_CASE("memory: grant lets what is useful go only down to the higher minimum") {
  auto fake = fake_machine(5 * kGiB + 512 * kMiB);
  MemoryLedger ledger(10 * kGiB);
  ledger.set_system_policy([&]() { return fake; }, 2 * kGiB, 256 * kMiB, 1 * kGiB);

  const Room essential{.bytes = 5 * kGiB, .need = Need::kEssential};
  auto model = ledger.grant("weights", essential, take({{MemCategory::kWeights, 5 * kGiB}}));
  REQUIRE(model.is_ok());
  CHECK(ledger.headroom_bytes() == 448 * kMiB);

  // 0.5 GiB is left, then 1.3 and 1.8: the rest is refused as long as it would leave less than 1.
  const Room useful{.bytes = 400 * kMiB, .need = Need::kUseful};
  const auto engine = take({{MemCategory::kNeuralEngine, 400 * kMiB}});
  CHECK(!ledger.grant("graphs", useful, engine).is_ok());
  CHECK(ledger.headroom_bytes() == 448 * kMiB);
  fake.reclaimable_bytes = 6 * kGiB + 300 * kMiB;
  CHECK(!ledger.grant("graphs", useful, engine).is_ok());
  CHECK(ledger.headroom_bytes() == 448 * kMiB);
  fake.reclaimable_bytes = 6 * kGiB + 800 * kMiB;
  auto graphs = ledger.grant("graphs", useful, engine);
  CHECK(graphs.is_ok());
  CHECK(ledger.headroom_bytes() == 1 * kGiB + 336 * kMiB);
}

TEST_CASE("memory: taken memory counts as taken until its time is up") {
  double now = 100.0;
  auto fake = fake_machine(8 * kGiB);
  MemoryLedger ledger(10 * kGiB);
  ledger.set_clock([&]() { return now; });
  ledger.set_system_policy([&]() { return fake; }, 2 * kGiB, 1 * kGiB);

  auto weights = ledger.reserve(MemCategory::kWeights, 2 * kGiB, "weights");
  REQUIRE(weights.is_ok());
  CHECK(ledger.self_uncommitted() == 2 * kGiB);
  CHECK(ledger.available() == 4 * kGiB);

  // Before the time the system is known to have handed the memory out.
  weights.value().mark_taken(now + 10.0);
  CHECK(ledger.self_uncommitted() == 0);
  CHECK(ledger.admission_view().self_uncommitted == 0);
  CHECK(ledger.available() == 6 * kGiB);
  now = 109.5;
  CHECK(ledger.self_uncommitted() == 0);
  // At the time and after it, it is still to be handed out again.
  now = 110.0;
  CHECK(ledger.self_uncommitted() == 2 * kGiB);
  CHECK(ledger.available() == 4 * kGiB);

  // Renewing: a later call moves the time forward, or back.
  weights.value().mark_taken(now + 10.0);
  CHECK(ledger.self_uncommitted() == 0);
  now = 119.0;
  weights.value().mark_taken(now + 10.0);
  now = 125.0;
  CHECK(ledger.self_uncommitted() == 0);
  weights.value().mark_taken(now + 1.0);
  now = 126.5;
  CHECK(ledger.self_uncommitted() == 2 * kGiB);

  // The time goes with the Reservation when it moves.
  weights.value().mark_taken(now + 10.0);
  Reservation moved = std::move(weights.value());
  CHECK(ledger.self_uncommitted() == 0);
  now = 130.0;
  CHECK(ledger.self_uncommitted() == 0);
  now = 137.0;
  CHECK(ledger.self_uncommitted() == 2 * kGiB);
  // No time at all means for good.
  moved.mark_taken();
  now = 1e9;
  CHECK(ledger.self_uncommitted() == 0);
  moved = Reservation{};
  CHECK(ledger.usage().total == 0);
}

TEST_CASE("memory: the ledger tells its listener of each change, outside its lock") {
  double now = 50.0;
  auto fake = fake_machine(12 * kGiB);
  MemoryLedger ledger(10 * kGiB);
  ledger.set_clock([&]() { return now; });
  ledger.set_system_policy([&]() { return fake; }, 2 * kGiB, 1 * kGiB);

  int calls = 0;
  uint64_t seen_total = 0;
  uint64_t seen_headroom = 0;
  // Reading the ledger from the listener would not come back if the lock were still held.
  ledger.set_on_change([&]() {
    ++calls;
    seen_total = ledger.usage().total;
    seen_headroom = ledger.headroom_bytes();
    (void)ledger.self_uncommitted();
    (void)ledger.available();
  });

  auto a = ledger.reserve(MemCategory::kWeights, 1 * kGiB, "a");
  REQUIRE(a.is_ok());
  CHECK(calls == 1);
  CHECK(seen_total == 1 * kGiB);

  // One call for a grant of several parts.
  auto parts =
      ledger.grant("parts", Room{},
                   take({{MemCategory::kState, 1 * kMiB}, {MemCategory::kActivations, 1 * kMiB}}));
  REQUIRE(parts.is_ok());
  CHECK(calls == 2);
  CHECK(seen_total == 1 * kGiB + 2 * kMiB);

  // Nothing granted, nothing changed.
  CHECK(!ledger.grant("too big", Room{}, take({{MemCategory::kState, 20 * kGiB}})).is_ok());
  CHECK(!ledger
             .grant("error", Room{},
                    [](const AdmissionView&) {
                      return Result<std::vector<Part>>(Status(Code::kInternal, "no"));
                    })
             .is_ok());
  CHECK(calls == 2);

  // From not taken to taken, once; the same mark again, or a renewal, is not a change.
  a.value().mark_taken(now + 10.0);
  CHECK(calls == 3);
  a.value().mark_taken(now + 10.0);
  a.value().mark_taken(now + 20.0);
  a.value().mark_taken(now + 5.0);
  CHECK(calls == 3);
  // Once the time is up, a mark is a change again.
  now = 80.0;
  a.value().mark_taken(now + 10.0);
  CHECK(calls == 4);
  // A mark that is already over takes nothing.
  a.value().mark_taken(now - 1.0);
  CHECK(calls == 4);

  // The headroom: a change tells, no change does not.
  fake.reclaimable_bytes = 2 * kGiB + 512 * kMiB;
  const int before_room = calls;
  CHECK(ledger.make_room(1 * kGiB) < 2 * kGiB);
  CHECK(calls == before_room + 1);
  CHECK(ledger.make_room(1 * kGiB) < 2 * kGiB);
  CHECK(calls == before_room + 1);
  CHECK(seen_headroom < 2 * kGiB);

  // Giving back tells, and the full headroom is back with the last of it.
  const int before_release = calls;
  parts.value().clear();
  CHECK(calls == before_release + 2);
  CHECK(seen_headroom < 2 * kGiB);
  a.value() = Reservation{};
  CHECK(calls == before_release + 3);
  CHECK(seen_total == 0);
  CHECK(seen_headroom == 2 * kGiB);
  CHECK(ledger.headroom_bytes() == 2 * kGiB);
}

TEST_CASE("memory: the ledger holds together while threads reserve, mark and read") {
  const auto machine = fake_machine(12 * kGiB);
  MemoryLedger ledger(10 * kGiB);
  ledger.set_system_policy([machine]() { return machine; }, 2 * kGiB, 1 * kGiB);

  // The listener serializes itself and reads the ledger inside, as the Runtime does: whichever
  // call comes last has to leave the latest state.
  std::mutex report_mu;
  uint64_t reported_total = ~uint64_t{0};
  ledger.set_on_change([&]() {
    std::lock_guard lock(report_mu);
    reported_total = ledger.usage().total;
    (void)ledger.self_uncommitted();
  });

  std::atomic<bool> stop{false};
  std::thread reader([&]() {
    while (!stop.load()) {
      (void)ledger.usage();
      (void)ledger.admission_view();
    }
  });
  std::vector<std::thread> workers;
  for (int t = 0; t < 4; ++t) {
    workers.emplace_back([&]() {
      for (int i = 0; i < 300; ++i) {
        auto held = ledger.grant(
            "worker", Room{},
            take({{MemCategory::kState, 1 * kMiB}, {MemCategory::kNeuralEngine, 1 * kMiB}}));
        if (!held.is_ok()) {
          continue;
        }
        for (int mark = 0; mark < 10; ++mark) {
          held.value()[0].mark_taken(1e18);
          held.value()[1].mark_taken(static_cast<double>(mark));
        }
      }
    });
  }
  for (auto& w : workers) {
    w.join();
  }
  stop.store(true);
  reader.join();
  CHECK(ledger.usage().total == 0);
  CHECK(ledger.headroom_bytes() == 2 * kGiB);
  std::lock_guard lock(report_mu);
  CHECK(reported_total == 0);
}

TEST_CASE("memory: the runtime reports what the ledger holds to the coordinator") {
  // The coordinator of a Runtime writes to $SYDRIX_HOME/run, which must not be the user's.
  const auto home = sydrix::test::test_tmp_dir() / "ledger_home";
  std::error_code ec;
  std::filesystem::remove_all(home, ec);
  std::filesystem::create_directories(home);
  const char* saved_env = std::getenv("SYDRIX_HOME");
  const std::optional<std::string> saved =
      saved_env != nullptr ? std::optional<std::string>(saved_env) : std::nullopt;
  setenv("SYDRIX_HOME", home.c_str(), 1);
  auto rt = sydrix::test::make_runtime_without_kernels();
  if (saved) {
    setenv("SYDRIX_HOME", saved->c_str(), 1);
  } else {
    unsetenv("SYDRIX_HOME");
  }
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  // A machine whose footprint of this process is nothing, so that what is uncommitted is exactly
  // what is reserved less what is marked as taken.
  const auto machine = fake_machine(12 * kGiB);
  rt->memory().set_system_policy([machine]() { return machine; }, rt->policy().headroom_bytes,
                                 rt->policy().min_headroom_bytes);

  const auto self = static_cast<int32_t>(getpid());
  const auto record = [&]() -> std::optional<sydrix::resource::ProcessRecord> {
    for (const auto& r : rt->coordinator().live_processes()) {
      if (r.pid == self) {
        return r;
      }
    }
    return std::nullopt;
  };
  CHECK(!record());

  {
    auto state = rt->memory().reserve(MemCategory::kState, 64 * kMiB, "state");
    REQUIRE(state.is_ok());
    auto found = record();
    REQUIRE(found.has_value());
    CHECK(found->reserved_bytes == 64 * kMiB);
    // Nothing of it has been handed out by the system yet.
    CHECK(found->uncommitted_bytes == 64 * kMiB);

    state.value().mark_taken();
    found = record();
    REQUIRE(found.has_value());
    CHECK(found->reserved_bytes == 64 * kMiB);
    CHECK(found->uncommitted_bytes == 0);

    auto parts = rt->memory().grant(
        "parts", Room{},
        take({{MemCategory::kWeights, 16 * kMiB}, {MemCategory::kNeuralEngine, 16 * kMiB}}));
    REQUIRE(parts.is_ok());
    found = record();
    REQUIRE(found.has_value());
    CHECK(found->reserved_bytes == 96 * kMiB);
    CHECK(found->uncommitted_bytes == 32 * kMiB);
  }
  // Everything is given back: the coordinator forgets this process.
  CHECK(!record());
  std::filesystem::remove_all(home, ec);
}

TEST_CASE("memory: the estimate equals what a model and a session hold, to the byte") {
  TinyConfig plain;
  plain.context_length = 512;
  TinyConfig window;  // two layers that read a window and one that reads it all
  window.n_layers = 3;
  window.window = 100;
  window.rotary_dim = window.head_dim;
  window.context_length = 4096;
  TinyConfig recurrent;  // a recurrent state in the slots of CarryBook
  recurrent.mixers = {"kda", "gated_mla"};
  recurrent.context_length = 1024;
  recurrent.seed = 50;
  const std::pair<const char*, TinyConfig> cases[] = {{"estimate_plain.sdx", plain},
                                                      {"estimate_window.sdx", window},
                                                      {"estimate_recurrent.sdx", recurrent}};
  for (const auto& [name, c] : cases) {
    auto rt = make_runtime();
    if (!rt) {
      SKIP("GPU runtime / metallib unavailable");
    }
    const auto path = write_tiny_model(c, name);
    for (const uint32_t max_context : {0U, 200U}) {
      SessionOptions o;
      o.max_context = max_context;
      const auto est = sydrix::runtime::estimate_memory(*rt, path, {}, o);
      REQUIRE(est.is_ok());
      CHECK(est.value().fits);
      CHECK(est.value().neural_engine_bytes == 0);
      auto model = Model::load(*rt, path, {});
      REQUIRE(model.is_ok());
      auto session = Session::create(*model.value(), o);
      REQUIRE(session.is_ok());
      const auto usage = rt->memory().usage();
      std::fprintf(stderr, "  %s, max_context %u: weights %llu, activations %llu, state %llu\n",
                   name, max_context,
                   static_cast<unsigned long long>(usage.of(MemCategory::kWeights)),
                   static_cast<unsigned long long>(usage.of(MemCategory::kActivations)),
                   static_cast<unsigned long long>(usage.of(MemCategory::kState)));
      CHECK(usage.of(MemCategory::kWeights) == est.value().weight_bytes);
      CHECK(usage.of(MemCategory::kActivations) == est.value().activations_bytes);
      CHECK(usage.of(MemCategory::kState) == est.value().state_bytes);
      CHECK(usage.of(MemCategory::kNeuralEngine) == est.value().neural_engine_bytes);
      CHECK(usage.total == est.value().total_bytes);
      CHECK(session.value()->max_context() == est.value().max_context);
    }
  }
}

TEST_CASE("memory: a model is refused one byte short of its weights and first session") {
  TinyConfig c;
  c.context_length = 2048;
  const auto path = write_tiny_model(c, "memory_essential_tiny.sdx");
  auto rt = make_runtime();
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto source = sydrix::runtime::find_model(*rt, path, {});
  REQUIRE(source.is_ok());
  const auto& plan = source.value().plan;
  using sydrix::runtime::StatePool;
  // The session that a model is made for is the one that SessionOptions{} asks for.
  const StatePool::Shape shape = StatePool::default_shape(plan);
  const StatePool::Shape asked = SessionOptions{}.pool_shape(plan);
  CHECK(shape.max_ctx == asked.max_ctx);
  CHECK(shape.max_rows == asked.max_rows);
  CHECK(shape.max_logit_rows == asked.max_logit_rows);
  CHECK(shape.rewind == asked.rewind);
  CHECK(shape.carry_slots == asked.carry_slots);

  const uint64_t essential =
      source.value().weight_bytes() + StatePool::essential_bytes(plan, shape, true);
  auto& ledger = rt->memory();
  const uint64_t device_before = rt->gpu()->current_allocated_bytes();
  ledger.set_budget(essential - 1);
  auto refused = Model::load(*rt, path, {});
  CHECK(refused.status().code() == Code::kOutOfMemory);
  CHECK(refused.status().message().find("weights of") != std::string::npos);
  CHECK(ledger.usage().total == 0);
  CHECK(rt->gpu()->current_allocated_bytes() == device_before);

  // Short of what the system has instead: the text counts with the headroom of the admission, which
  // is the least one, not with the full one that is back after it.
  ledger.set_budget(1 * kGiB);
  uint64_t reclaimable = 1 * kGiB + essential - 1;
  ledger.set_system_policy([&]() { return fake_machine(reclaimable); }, 2 * kGiB, 1 * kGiB);
  ledger.set_peer_reserved_probe([]() { return uint64_t{0}; });
  const auto crowded = Model::load(*rt, path, {});
  CHECK(crowded.status().code() == Code::kOutOfMemory);
  CHECK(crowded.status().message().find(" - headroom 1.00 GiB") != std::string::npos);
  CHECK(adds_up(crowded.status().message()));
  reclaimable = 12 * kGiB;

  ledger.set_budget(essential);
  auto model = Model::load(*rt, path, {});
  REQUIRE(model.is_ok());
  CHECK(ledger.usage().of(MemCategory::kWeights) == source.value().weight_bytes());
  // Exactly the room for the session that it is made for.
  auto session = Session::create(*model.value(), {});
  CHECK(session.is_ok());
  if (session.is_ok()) {
    CHECK(session.value()->max_context() == 2048);
  }
}

TEST_CASE("memory: destroying a model leaves the ledger empty and the coordinator without it") {
  const auto home = sydrix::test::test_tmp_dir() / "model_home";
  std::error_code ec;
  std::filesystem::remove_all(home, ec);
  std::filesystem::create_directories(home);
  const char* saved_env = std::getenv("SYDRIX_HOME");
  const std::optional<std::string> saved =
      saved_env != nullptr ? std::optional<std::string>(saved_env) : std::nullopt;
  setenv("SYDRIX_HOME", home.c_str(), 1);
  auto rt = make_runtime();
  if (saved) {
    setenv("SYDRIX_HOME", saved->c_str(), 1);
  } else {
    unsetenv("SYDRIX_HOME");
  }
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto self = static_cast<int32_t>(getpid());
  const auto record = [&]() -> std::optional<sydrix::resource::ProcessRecord> {
    for (const auto& r : rt->coordinator().live_processes()) {
      if (r.pid == self) {
        return r;
      }
    }
    return std::nullopt;
  };
  CHECK(!record());
  const auto path = write_tiny_model(TinyConfig{}, "memory_destroy_tiny.sdx");
  {
    auto model = Model::load(*rt, path, {});
    REQUIRE(model.is_ok());
    {
      auto session = Session::create(*model.value(), {});
      REQUIRE(session.is_ok());
      const auto found = record();
      REQUIRE(found.has_value());
      CHECK(found->reserved_bytes == rt->memory().usage().total);
    }
    // The model alone: what the session held is given back, the weights and the slot are not.
    CHECK(rt->memory().usage().of(MemCategory::kState) == 0);
    CHECK(rt->memory().usage().of(MemCategory::kActivations) == 0);
    const auto found = record();
    REQUIRE(found.has_value());
    CHECK(found->reserved_bytes == model.value()->weight_bytes());
  }
  CHECK(rt->memory().usage().total == 0);
  CHECK(!record());
  std::filesystem::remove_all(home, ec);
}

TEST_CASE("memory: the estimate refuses where the load refuses, whatever chunk the session asks") {
  TinyConfig c;
  c.context_length = 2048;
  const auto path = write_tiny_model(c, "memory_same_refusal.sdx");
  auto rt = make_runtime();
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto source = sydrix::runtime::find_model(*rt, path, {});
  REQUIRE(source.is_ok());
  using sydrix::runtime::StatePool;
  SessionOptions small;
  small.max_chunk = 1;
  const uint64_t own =
      source.value().weight_bytes() +
      StatePool::essential_bytes(source.value().plan, small.pool_shape(source.value().plan), true);
  const uint64_t essential = source.value().essential_bytes();
  std::fprintf(stderr, "  session of its own %llu, essential %llu\n",
               static_cast<unsigned long long>(own), static_cast<unsigned long long>(essential));
  // A small chunk leaves the session of the options cheaper than the one the load counts on.
  REQUIRE(own < essential);

  auto& ledger = rt->memory();
  ledger.set_budget(essential - 1);
  const auto short_by_one = sydrix::runtime::estimate_memory(*rt, path, {}, small);
  REQUIRE(short_by_one.is_ok());
  CHECK(!short_by_one.value().fits);
  CHECK(Model::load(*rt, path, {}).status().code() == Code::kOutOfMemory);

  ledger.set_budget(essential);
  const auto enough = sydrix::runtime::estimate_memory(*rt, path, {}, small);
  REQUIRE(enough.is_ok());
  CHECK(enough.value().fits);
  CHECK(Model::load(*rt, path, {}).is_ok());
}
