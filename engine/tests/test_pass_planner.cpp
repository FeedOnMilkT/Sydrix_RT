// How a prefill is split into passes, from measured times (ADR-014 ⑧): plain arithmetic, no GPU.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "runtime/pass_planner.hpp"
#include "test_harness.hpp"

namespace {

using sydrix::format::AneProducts;
using sydrix::format::PassTime;
using sydrix::runtime::PassPlanner;

// A GPU that takes 1.2 ms per token, and graphs that take a fixed time whatever they hold on top of
// 0.4 ms per token.
AneProducts measured(double wake_ms = 0.0) {
  AneProducts m;
  m.alone = {{100, 130.0}, {500, 610.0}, {1000, 1210.0}};
  m.wake_ms = wake_ms;
  for (const auto& [tokens, fixed] :
       {std::pair{128U, 100.0}, std::pair{256U, 180.0}, std::pair{512U, 330.0}}) {
    sydrix::format::AneProductSet s;
    s.tokens = tokens;
    for (const uint32_t n : {tokens, 2 * tokens}) {
      s.times.push_back({n, fixed + 0.4 * n});
    }
    m.sets.push_back(s);
  }
  return m;
}

// The least time of all plans whose shared passes are multiples of kStep, by exhaustion.
double least(const AneProducts& m, uint32_t remaining, bool asleep,
             std::map<std::pair<uint32_t, bool>, double>& known) {
  if (remaining == 0) {
    return 0.0;
  }
  if (const auto it = known.find({remaining, asleep}); it != known.end()) {
    return it->second;
  }
  const auto line = [](const std::vector<PassTime>& t, uint32_t n) {
    size_t i = 1;
    while (i + 1 < t.size() && t[i].tokens < n) {
      ++i;
    }
    return t[i - 1].ms + (t[i].ms - t[i - 1].ms) * (double(n) - t[i - 1].tokens) /
                             (double(t[i].tokens) - t[i - 1].tokens);
  };
  double found = std::max(0.0, line(m.alone, remaining));
  for (const auto& s : m.sets) {
    for (uint32_t n = PassPlanner::kStep; n <= std::min(remaining + 63, s.times.back().tokens);
         n += PassPlanner::kStep) {
      const uint32_t tokens = std::min(n, remaining);
      if (tokens >= s.times.front().tokens) {
        found = std::min(found, line(s.times, tokens) + (asleep ? m.wake_ms : 0.0) +
                                    least(m, remaining - tokens, false, known));
      }
    }
  }
  known[{remaining, asleep}] = found;
  return found;
}

}  // namespace

TEST_CASE("pass planner: short prompts stay on the GPU, longer ones get the graphs that fit") {
  const PassPlanner p(measured());
  CHECK(!p.next(60, false).set);
  CHECK(p.next(60, false).tokens == 60);
  CHECK(p.next(250, false).set == 0U);
  CHECK(p.next(500, false).set == 1U);
  const auto full = p.next(1024, false);
  CHECK(full.set == 2U);
  CHECK(full.tokens == 1024);
}

TEST_CASE("pass planner: the plan is within 1% of the best of all plans") {
  for (const double wake : {0.0, 95.0}) {
    const AneProducts m = measured(wake);
    const PassPlanner p(m);
    std::map<std::pair<uint32_t, bool>, double> known;
    double worst = 1.0;
    for (uint32_t n = 1; n <= 3000; n += 7) {
      for (const bool asleep : {false, true}) {
        worst = std::max(worst, p.milliseconds(n, asleep) / least(m, n, asleep, known));
      }
    }
    std::fprintf(stderr, "  waking up takes %.0f ms: at most %.4f times the best\n", wake, worst);
    CHECK(worst <= 1.01);
  }
}

TEST_CASE(
    "pass planner: a sleeping Neural Engine is only woken up for prompts that make up for it") {
  const PassPlanner p(measured(120.0));  // 250 tokens: 310 ms alone, 200 + 120 ms shared
  CHECK(p.next(250, false).set.has_value());
  CHECK(!p.next(250, true).set);
  CHECK(p.next(1024, true).set.has_value());
}

TEST_CASE("pass planner: whatever the measurements, every token is computed once") {
  AneProducts slow = measured();
  for (auto& s : slow.sets) {
    for (auto& t : s.times) {
      t.ms *= 10.0;  // the Neural Engine never pays
    }
  }
  AneProducts single = measured();
  single.alone = {{512, 600.0}};
  for (const auto& m : {measured(), slow, single}) {
    const PassPlanner p(m);
    for (const size_t n : {1U, 63U, 64U, 65U, 1187U, 9000U}) {
      size_t left = n;
      while (left != 0) {
        const auto pass = p.next(left, false);
        REQUIRE(pass.tokens != 0 && pass.tokens <= left);
        CHECK(pass.set.has_value() || pass.tokens == left);
        left -= pass.tokens;
      }
    }
  }
  CHECK(!PassPlanner(slow).next(5000, false).set);
}

TEST_CASE("pass planner: tools can leave sets out") {
  PassPlanner p(measured());
  const uint32_t first[] = {0};
  p.share_only(first);
  for (const size_t n : {1000U, 9000U}) {
    CHECK(p.next(n, false).set == 0U);
    CHECK(p.next(n, false).tokens == 256);
  }
  p.share_only({});
  CHECK(!p.next(9000, false).set);
}
