// WeightStore: the weights from the reservation to giving them back, and the one call that renews
// both the keeper and the ledger's time (ADR-020 ④).
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <utility>

#include "format/sdx_file.hpp"
#include "resource/memory.hpp"
#include "runtime/execution_plan.hpp"
#include "runtime/weight_store.hpp"
#include "support/engine_fixture.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::resource::MemCategory;
using sydrix::resource::MemoryLedger;
using sydrix::runtime::WeightStore;
using sydrix::test::kGiB;
using sydrix::test::make_runtime_without_kernels;
using sydrix::test::TinyConfig;
using sydrix::test::write_tiny_model;

// A 16 GiB machine with nothing in this process's footprint, so that what the ledger counts as
// not yet handed out is exactly what is reserved less what is marked as taken.
sydrix::resource::SystemMemorySnapshot idle_machine() {
  sydrix::resource::SystemMemorySnapshot snap;
  snap.valid = true;
  snap.total_bytes = 16 * kGiB;
  snap.reclaimable_bytes = 8 * kGiB;
  return snap;
}

// The weights of a tiny model, reserved in a ledger whose clock is `now`.
struct Fixture {
  explicit Fixture(std::atomic<double>& now) : ledger(10 * kGiB) {
    ledger.set_clock([&now] { return now.load(); });
    ledger.set_system_policy(idle_machine, 2 * kGiB, 1 * kGiB);
  }
  MemoryLedger ledger;
  std::filesystem::path path;
  sydrix::format::SdxHeader header;
  uint64_t weights_end = 0;
  uint64_t bytes = 0;

  // False when the model cannot be written or read; the reason goes to stderr.
  bool prepare(const std::string& file_name) {
    path = write_tiny_model(TinyConfig{}, file_name);
    auto read = sydrix::format::read_sdx_header(path);
    if (!read.is_ok()) {
      std::fprintf(stderr, "  header: %s\n", read.status().message().c_str());
      return false;
    }
    header = std::move(read.value());
    const auto plan = sydrix::runtime::build_execution_plan(header);
    if (!plan.is_ok()) {
      std::fprintf(stderr, "  plan: %s\n", plan.status().message().c_str());
      return false;
    }
    weights_end = plan.value().weights_end;
    bytes = weights_end - header.file.data_offset;
    return true;
  }
};

}  // namespace

TEST_CASE("weight store: the weights count as taken until the time that used() set") {
  auto rt = make_runtime_without_kernels();
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  for (const double keep : {0.0, 30.0}) {
    std::atomic<double> now{100.0};
    Fixture fx(now);
    REQUIRE(fx.prepare("weight_store_clock.sdx"));
    auto reserved = fx.ledger.reserve(MemCategory::kWeights, fx.bytes, "weights");
    REQUIRE(reserved.is_ok());
    WeightStore::Options options;
    options.keep_seconds = keep;
    options.clock = [&now] { return now.load(); };
    auto opened = WeightStore::open(*rt->gpu(), fx.path, fx.header, fx.weights_end,
                                    std::move(reserved.value()), options);
    REQUIRE(opened.is_ok());
    auto& store = *opened.value();
    CHECK(store.bytes() == fx.bytes);
    CHECK(!store.views().buffers().empty());
    CHECK(store.last_used() == 0.0);
    // Without a keeper it is 9 s after the last use that macOS lets go; with one, as long as it
    // holds them.
    const double until = store.keeping() ? keep : WeightStore::kLetGoSeconds;
    std::fprintf(stderr, "  keep %.0f s, keeper %s, taken for %.0f s\n", keep,
                 store.keeping() ? "yes" : "no", until);

    // Not used yet: nothing says that the system has handed the weights out.
    CHECK(fx.ledger.self_uncommitted() == fx.bytes);
    store.used();
    CHECK(store.last_used() == 100.0);
    CHECK(fx.ledger.self_uncommitted() == 0);
    now = 100.0 + until - 0.5;
    CHECK(fx.ledger.self_uncommitted() == 0);
    // Past the time they are to be handed out again, and the next pass says that they are not.
    now = 100.0 + until;
    CHECK(fx.ledger.self_uncommitted() == fx.bytes);
    store.used();
    CHECK(store.last_used() == now.load());
    CHECK(fx.ledger.self_uncommitted() == 0);
  }
}

TEST_CASE("weight store: under pressure the keeper lets go, and the time drops to 9 s") {
  auto rt = make_runtime_without_kernels();
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  std::atomic<double> now{200.0};
  Fixture fx(now);
  REQUIRE(fx.prepare("weight_store_yield.sdx"));
  auto reserved = fx.ledger.reserve(MemCategory::kWeights, fx.bytes, "weights");
  REQUIRE(reserved.is_ok());
  std::atomic<bool> pressing{true};
  WeightStore::Options options;
  options.keep_seconds = 30.0;
  options.throttled = [&pressing] { return pressing.load(); };
  options.clock = [&now] { return now.load(); };
  auto opened = WeightStore::open(*rt->gpu(), fx.path, fx.header, fx.weights_end,
                                  std::move(reserved.value()), options);
  REQUIRE(opened.is_ok());
  auto& store = *opened.value();
  if (!store.keeping()) {
    SKIP("no residency sets before macOS 15");
  }

  // The keeper's thread notices the pressure and says so, which can take a moment.
  store.used();
  now = 210.0;  // past 209, 9 s after the use, but not 230
  bool let_go = false;
  for (int i = 0; i < 300 && !let_go; ++i) {
    let_go = fx.ledger.self_uncommitted() == fx.bytes;
    if (!let_go) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }
  CHECK(let_go);

  // While it lasts, every use is good for 9 s only.
  now = 300.0;
  store.used();
  now = 308.5;
  CHECK(fx.ledger.self_uncommitted() == 0);
  now = 309.0;
  CHECK(fx.ledger.self_uncommitted() == fx.bytes);

  // Once it is over, the next use holds them again.
  pressing = false;
  now = 400.0;
  store.used();
  now = 429.0;
  CHECK(fx.ledger.self_uncommitted() == 0);
}

// The keeper wakes up with the use, lets go at once and says 9 s, while used() says 30 s. Whichever
// comes last, 9 s have to remain; one store shows it only now and then.
TEST_CASE("weight store: a keeper that lets go during a use is not overruled") {
  auto rt = make_runtime_without_kernels();
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  std::atomic<double> now{200.0};
  Fixture fx(now);
  REQUIRE(fx.prepare("weight_store_race.sdx"));
  int overruled = 0;
  for (int i = 0; i < 200; ++i) {
    now = 200.0;
    auto reserved = fx.ledger.reserve(MemCategory::kWeights, fx.bytes, "weights");
    REQUIRE(reserved.is_ok());
    WeightStore::Options options;
    options.keep_seconds = 30.0;
    options.throttled = [] { return true; };
    options.clock = [&now] { return now.load(); };
    auto opened = WeightStore::open(*rt->gpu(), fx.path, fx.header, fx.weights_end,
                                    std::move(reserved.value()), options);
    REQUIRE(opened.is_ok());
    if (!opened.value()->keeping()) {
      SKIP("no residency sets before macOS 15");
    }
    opened.value()->used();
    now = 210.0;  // past 209, not past 230
    bool let_go = false;
    for (int wait = 0; wait < 300 && !let_go; ++wait) {
      let_go = fx.ledger.self_uncommitted() == fx.bytes;
      if (!let_go) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    overruled += let_go ? 0 : 1;
  }
  CHECK(overruled == 0);
}

TEST_CASE("weight store: the ledger gets everything back when it is destroyed") {
  auto rt = make_runtime_without_kernels();
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  std::atomic<double> now{1.0};
  Fixture fx(now);
  REQUIRE(fx.prepare("weight_store_free.sdx"));
  {
    auto reserved = fx.ledger.reserve(MemCategory::kWeights, fx.bytes, "weights");
    REQUIRE(reserved.is_ok());
    WeightStore::Options options;
    options.keep_seconds = 30.0;
    auto opened = WeightStore::open(*rt->gpu(), fx.path, fx.header, fx.weights_end,
                                    std::move(reserved.value()), options);
    REQUIRE(opened.is_ok());
    opened.value()->used();
    CHECK(fx.ledger.usage().of(MemCategory::kWeights) == fx.bytes);
  }
  CHECK(fx.ledger.usage().total == 0);
}

TEST_CASE("weight store: a file that is not what its header says is refused, and gives back") {
  auto rt = make_runtime_without_kernels();
  if (!rt) {
    SKIP("GPU runtime / metallib unavailable");
  }
  std::atomic<double> now{1.0};
  Fixture fx(now);
  REQUIRE(fx.prepare("weight_store_changed.sdx"));
  auto changed = fx.header;
  changed.file.file_bytes += 1;
  auto reserved = fx.ledger.reserve(MemCategory::kWeights, fx.bytes, "weights");
  REQUIRE(reserved.is_ok());
  const auto opened = WeightStore::open(*rt->gpu(), fx.path, changed, fx.weights_end,
                                        std::move(reserved.value()), {});
  CHECK(!opened.is_ok());
  CHECK(fx.ledger.usage().total == 0);
}
