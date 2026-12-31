// MemoryWatchdog levels and what they do to a session (ADR-007 ④).

#include "core/clock.hpp"
#include "resource/watchdog.hpp"
#include "support/engine_fixture.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::Code;
using sydrix::resource::MemCategory;
using sydrix::runtime::Model;
using sydrix::runtime::Session;
using sydrix::runtime::SessionOptions;
using sydrix::test::healthy_memory;
using sydrix::test::kGiB;
using sydrix::test::kMiB;
using sydrix::test::make_runtime;
using sydrix::test::TinyConfig;
using sydrix::test::write_tiny_model;

}  // namespace

TEST_CASE("watchdog: a lower headroom ends the L1 it alone had caused, no other") {
  using namespace sydrix::resource;
  WatchdogConfig cfg;
  cfg.headroom_bytes = 2 * kGiB;
  SystemMemorySnapshot s;
  s.valid = true;
  s.total_bytes = 16 * kGiB;
  s.reclaimable_bytes = 1500 * kMiB;

  WatchdogEvaluator ev(cfg);
  CHECK(ev.step(s, 0.0));
  CHECK(ev.state().level == WatchdogLevel::kL1Tighten);
  ev.set_headroom(1 * kGiB);  // a model that needs the memory was let in
  CHECK(ev.state().level == WatchdogLevel::kL0Normal);
  CHECK(!ev.step(s, 0.25));
  s.reclaimable_bytes = 900 * kMiB;
  CHECK(ev.step(s, 0.5) && ev.state().level == WatchdogLevel::kL1Tighten);
  ev.set_headroom(1 * kGiB);  // still below it
  CHECK(ev.state().level == WatchdogLevel::kL1Tighten);

  WatchdogEvaluator warned(cfg);
  s.reclaimable_bytes = 1500 * kMiB;
  s.pressure = PressureLevel::kWarn;
  CHECK(warned.step(s, 0.0));
  warned.set_headroom(512 * kMiB);
  CHECK(warned.state().level == WatchdogLevel::kL1Tighten);
}

TEST_CASE("watchdog: a first load is not held up by what it saw of earlier programs") {
  using namespace sydrix::resource;
  WatchdogConfig cfg;
  cfg.headroom_bytes = 2 * kGiB;
  SystemMemorySnapshot s;
  s.valid = true;
  s.total_bytes = 16 * kGiB;
  MemoryLedger ledger(10 * kGiB);
  ledger.set_system_policy([&] { return s; }, 2 * kGiB, 1 * kGiB);
  MemoryWatchdog watchdog(ledger, {}, cfg);

  s.reclaimable_bytes = 500 * kMiB;  // the program before is exiting
  watchdog.evaluate_now(s, 0.0);
  CHECK(watchdog.level() == WatchdogLevel::kL2Throttle);
  s.reclaimable_bytes = 12 * kGiB;
  watchdog.evaluate_now(s, 0.25);
  CHECK(watchdog.level() == WatchdogLevel::kL2Throttle);
  watchdog.start_over();  // this process begins to hold memory
  CHECK(watchdog.level() == WatchdogLevel::kL0Normal);
  const auto weights = ledger.reserve(MemCategory::kWeights, 8 * kGiB, "weights");
  REQUIRE(weights.is_ok());
  CHECK(ledger.available() == 2 * kGiB);  // and so is its session

  // From here on a level is about what this process does, and stays for its time.
  s.reclaimable_bytes = 500 * kMiB;
  watchdog.evaluate_now(s, 1.0);
  s.reclaimable_bytes = 12 * kGiB;
  watchdog.evaluate_now(s, 1.25);
  watchdog.set_headroom(2 * kGiB);
  CHECK(watchdog.level() == WatchdogLevel::kL2Throttle);
  CHECK(ledger.available() == 0);
}

TEST_CASE("watchdog: swap that grew before a start over is not counted after it") {
  using namespace sydrix::resource;
  WatchdogConfig cfg;
  cfg.headroom_bytes = 2 * kGiB;
  SystemMemorySnapshot s;
  s.valid = true;
  s.total_bytes = 16 * kGiB;
  s.reclaimable_bytes = 6 * kGiB;
  s.swap_used_bytes = 1 * kGiB;

  // Without it, 2 GiB of growth is L3.
  WatchdogEvaluator kept(cfg);
  CHECK(!kept.step(s, 0.0));
  s.swap_used_bytes = 3 * kGiB;
  CHECK(kept.step(s, 0.25));
  CHECK(kept.state().level == WatchdogLevel::kL3Release);

  // Squeezing idle programs into swap came first: it is not what this process does.
  WatchdogEvaluator ev(cfg);
  s.swap_used_bytes = 1 * kGiB;
  CHECK(!ev.step(s, 0.0));
  s.swap_used_bytes = 3 * kGiB;
  ev.start_over();
  CHECK(!ev.step(s, 0.25));
  CHECK(ev.state().level == WatchdogLevel::kL0Normal);
  CHECK(!ev.step(s, 0.5));
  // Growth after it is.
  s.swap_used_bytes = 5 * kGiB;
  CHECK(ev.step(s, 0.75));
  CHECK(ev.state().level == WatchdogLevel::kL3Release);
}

TEST_CASE("watchdog: a level reached before the first reservation does not veto the second") {
  using namespace sydrix::resource;
  WatchdogConfig cfg;
  cfg.headroom_bytes = 2 * kGiB;
  SystemMemorySnapshot s;
  s.valid = true;
  s.total_bytes = 16 * kGiB;
  s.reclaimable_bytes = 500 * kMiB;  // the program before is exiting
  MemoryLedger ledger(10 * kGiB);
  ledger.set_system_policy([&] { return s; }, 2 * kGiB, 1 * kGiB);
  MemoryWatchdog watchdog(ledger, {}, cfg);

  watchdog.evaluate_now(s, 0.0);
  CHECK(watchdog.level() == WatchdogLevel::kL2Throttle);
  s.reclaimable_bytes = 12 * kGiB;
  watchdog.start_over();
  CHECK(watchdog.level() == WatchdogLevel::kL0Normal);

  auto weights = ledger.reserve(MemCategory::kWeights, 8 * kGiB, "weights");
  REQUIRE(weights.is_ok());
  auto session = ledger.reserve(MemCategory::kState, 1 * kGiB, "session");
  CHECK(session.is_ok());

  // The same level, kept, does bind a process that holds memory.
  s.reclaimable_bytes = 500 * kMiB;
  watchdog.evaluate_now(s, 1.0);
  s.reclaimable_bytes = 12 * kGiB;
  watchdog.evaluate_now(s, 1.25);
  CHECK(watchdog.level() == WatchdogLevel::kL2Throttle);
  CHECK(!ledger.reserve(MemCategory::kState, 1 * kMiB, "more").is_ok());
}

TEST_CASE("watchdog: the runtime starts it over when it begins to hold memory, headroom or not") {
  using namespace sydrix::resource;
  auto rt = sydrix::test::make_runtime_without_kernels();
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  // The full headroom of the profile is the one the runtime last reported: the reservations below
  // do not change it, and the start over must not depend on that.
  rt->memory().set_system_policy(healthy_memory, rt->policy().headroom_bytes,
                                 rt->policy().min_headroom_bytes);
  REQUIRE(rt->memory().headroom_bytes() == rt->policy().headroom_bytes);

  SystemMemorySnapshot low = healthy_memory();
  low.reclaimable_bytes = 100 * kMiB;
  rt->watchdog().evaluate_now(low, sydrix::core::monotonic_seconds() + 20.0);
  CHECK(rt->watchdog_level() >= WatchdogLevel::kL2Throttle);

  auto first = rt->memory().reserve(MemCategory::kState, 64 * kMiB, "first");
  REQUIRE(first.is_ok());
  CHECK(rt->memory().headroom_bytes() == rt->policy().headroom_bytes);
  CHECK(rt->watchdog_level() == WatchdogLevel::kL0Normal);
  auto second = rt->memory().reserve(MemCategory::kState, 64 * kMiB, "second");
  CHECK(second.is_ok());

  // Once it holds something, a level that comes stays: nothing starts over for the second one.
  rt->watchdog().evaluate_now(low, sydrix::core::monotonic_seconds() + 40.0);
  CHECK(rt->watchdog_level() >= WatchdogLevel::kL2Throttle);
  auto third = rt->memory().reserve(MemCategory::kState, 64 * kMiB, "third");
  CHECK(!third.is_ok());
  CHECK(rt->watchdog_level() >= WatchdogLevel::kL2Throttle);
}

TEST_CASE("watchdog: L1/L2/L3 escalation triggers and 5s step-down hysteresis") {
  using sydrix::resource::PressureLevel;
  using sydrix::resource::SystemMemorySnapshot;
  using sydrix::resource::WatchdogConfig;
  using sydrix::resource::WatchdogEvaluator;
  using sydrix::resource::WatchdogLevel;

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
  CHECK(!ev.step(s, 2.0));                                // starts cooldown timer at t=2.0
  CHECK(ev.state().sampled == WatchdogLevel::kL0Normal);  // the pressure itself is gone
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

TEST_CASE("watchdog: prefill goes on when L2 pressure is gone and fails when it lasts") {
  using sydrix::resource::WatchdogLevel;
  auto fx = sydrix::test::load_tiny(TinyConfig{}, "watchdog_l2_prefill.sdx");
  if (!fx) {
    SKIP("GPU runtime / metallib unavailable");
  }
  auto session = sydrix::test::make_session(*fx->model, 128);
  REQUIRE(session != nullptr);
  auto& watchdog = fx->runtime->watchdog();
  const int32_t prompt[2] = {1, 2};
  auto low = healthy_memory();
  low.reclaimable_bytes = kGiB / 2;

  watchdog.set_probe([low] { return low; });
  watchdog.evaluate_now(low, sydrix::core::monotonic_seconds());
  CHECK(session->prefill(prompt).code() == Code::kMemoryPressure);

  watchdog.set_probe(healthy_memory);
  watchdog.evaluate_now(healthy_memory(), sydrix::core::monotonic_seconds());
  CHECK(watchdog.level() == WatchdogLevel::kL2Throttle);  // still cooling down
  CHECK(session->prefill(prompt).is_ok());
}

TEST_CASE("watchdog: L3 aborts decode, releases StatePool back to ledger, and fires callback") {
  using sydrix::resource::PressureLevel;
  using sydrix::resource::SystemMemorySnapshot;
  using sydrix::resource::WatchdogLevel;

  TinyConfig c;
  const auto path = write_tiny_model(c, "watchdog_l3_tiny.sdx");
  auto rt = make_runtime();
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  const auto healthy = healthy_memory();

  WatchdogLevel seen_level = WatchdogLevel::kL0Normal;
  int cb_calls = 0;
  rt->watchdog().set_callback([&](WatchdogLevel lvl, PressureLevel, const char*) {
    seen_level = lvl;
    ++cb_calls;
  });

  auto model = Model::load(*rt, path, {});
  REQUIRE(model.is_ok());
  SessionOptions o;
  o.max_context = 128;
  auto session = Session::create(*model.value(), o);
  REQUIRE(session.is_ok());
  const int32_t prompt[2] = {1, 2};
  CHECK(session.value()->prefill(prompt).is_ok());
  CHECK(rt->memory().usage().of(MemCategory::kState) > 0);
  CHECK(rt->memory().usage().of(MemCategory::kActivations) > 0);

  // Inject critical pressure -> L3 immediately.
  SystemMemorySnapshot crit = healthy;
  crit.pressure = PressureLevel::kCritical;
  rt->watchdog().evaluate_now(crit, sydrix::core::monotonic_seconds() + 1.0);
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
