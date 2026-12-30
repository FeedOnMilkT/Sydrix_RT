#pragma once
// Minimal self-contained test harness (no third-party download needed). Replace with a real
// framework only via an ADR.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace sydrix::test {

struct TestCase {
  const char* name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
  static std::vector<TestCase> tests;
  return tests;
}

// Number of global operator new calls so far in this process (counted in test_main.cpp); used
// to guard the zero-allocation decode loop.
unsigned long long heap_allocations();
// Allocations whose caller lives in the test executable (engine code, not system frameworks);
// only counted while classify_allocations(true) is in effect (it walks the stack).
unsigned long long own_heap_allocations();
void classify_allocations(bool on);

inline int& failures() {
  static int count = 0;
  return count;
}

// Number of SKIP / SKIP_ASSET calls so far; test_main.cpp compares it around each case to report
// "[ SKIP ]" instead of a passing "[  OK  ]" for a case that exercised nothing.
inline int& skips() {
  static int count = 0;
  return count;
}

// SYDRIX_REQUIRE_GPU=1 (set on a machine that has the GPU and the metallib) turns every
// hardware SKIP into a failure, so a broken runtime or a missing metallib cannot pass as "skipped".
inline bool require_gpu() {
  static const bool on = [] {
    const char* v = std::getenv("SYDRIX_REQUIRE_GPU");
    return v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
  }();
  return on;
}

inline void report_skip(const char* reason, bool hardware) {
  if (hardware && require_gpu()) {
    std::fprintf(stderr, "  FAIL (SYDRIX_REQUIRE_GPU=1): would skip: %s\n", reason);
    ++failures();
    return;
  }
  // scripts/run_tests.py reads this kind to group skips; keep the format in step with it.
  std::fprintf(stderr, "  SKIP (%s): %s\n", hardware ? "hardware" : "not installed", reason);
  ++skips();
}

struct Registrar {
  Registrar(const char* name, std::function<void()> fn) {
    registry().push_back({name, std::move(fn)});
  }
};

}  // namespace sydrix::test

#define SDX_CONCAT_(a, b) a##b
#define SDX_CONCAT(a, b) SDX_CONCAT_(a, b)
#define TEST_CASE(name)                                                       \
  static void SDX_CONCAT(sdx_test_fn_, __LINE__)();                           \
  static const ::sydrix::test::Registrar SDX_CONCAT(sdx_test_reg_, __LINE__)( \
      name, SDX_CONCAT(sdx_test_fn_, __LINE__));                              \
  static void SDX_CONCAT(sdx_test_fn_, __LINE__)()

#define CHECK(cond)                                                                    \
  do {                                                                                 \
    if (!(cond)) {                                                                     \
      std::fprintf(stderr, "  CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); \
      ++::sydrix::test::failures();                                                    \
    }                                                                                  \
  } while (0)

// Fails the test and returns from it (void functions and lambdas only). Use it instead of CHECK
// where the next statement would dereference a null pointer or an error Result.
#define REQUIRE(cond)                                                                    \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "  REQUIRE failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); \
      ++::sydrix::test::failures();                                                      \
      return;                                                                            \
    }                                                                                    \
  } while (0)

// The test needs hardware or a built artifact (GPU, metallib) that this machine lacks. Reported
// as a skip, or as a failure under SYDRIX_REQUIRE_GPU=1. Only for an *unavailable* dependency:
// an unexpected error must fail instead of skipping.
#define SKIP(reason)                                          \
  do {                                                        \
    ::sydrix::test::report_skip((reason), /*hardware=*/true); \
    return;                                                   \
  } while (0)

// The test needs optional data (a converted model, golden dumps) that is not installed. Always a
// skip: SYDRIX_REQUIRE_GPU does not apply, since the assets are not part of the repository.
#define SKIP_ASSET(reason)                                     \
  do {                                                         \
    ::sydrix::test::report_skip((reason), /*hardware=*/false); \
    return;                                                    \
  } while (0)
