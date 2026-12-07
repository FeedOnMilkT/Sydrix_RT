#pragma once
// Minimal self-contained test harness (no third-party download needed). Replace with a real
// framework only via an ADR.
#include <cstdio>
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

inline int& failures() {
  static int count = 0;
  return count;
}

struct Registrar {
  Registrar(const char* name, std::function<void()> fn) { registry().push_back({name, std::move(fn)}); }
};

}  // namespace sydrix::test

#define SDX_CONCAT_(a, b) a##b
#define SDX_CONCAT(a, b) SDX_CONCAT_(a, b)
#define TEST_CASE(name)                                                                  \
  static void SDX_CONCAT(sdx_test_fn_, __LINE__)();                                      \
  static const ::sydrix::test::Registrar SDX_CONCAT(sdx_test_reg_, __LINE__)(            \
      name, SDX_CONCAT(sdx_test_fn_, __LINE__));                                         \
  static void SDX_CONCAT(sdx_test_fn_, __LINE__)()

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "  CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__);  \
      ++::sydrix::test::failures();                                                      \
    }                                                                                    \
  } while (0)

// Prints a skip notice; use when a test needs hardware or assets that are absent.
#define SKIP(reason)                                                                     \
  do {                                                                                   \
    std::fprintf(stderr, "  SKIP: %s\n", reason);                                        \
    return;                                                                              \
  } while (0)
