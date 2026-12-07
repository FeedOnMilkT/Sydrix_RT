#include <cstdio>

#include "test_harness.hpp"

int main() {
  int failed_cases = 0;
  for (const auto& tc : sydrix::test::registry()) {
    const int before = sydrix::test::failures();
    std::fprintf(stderr, "[ RUN  ] %s\n", tc.name);
    tc.fn();
    const bool ok = sydrix::test::failures() == before;
    failed_cases += ok ? 0 : 1;
    std::fprintf(stderr, "[ %s ] %s\n", ok ? " OK " : "FAIL", tc.name);
  }
  std::fprintf(stderr, "%zu test case(s), %d failed\n", sydrix::test::registry().size(),
               failed_cases);
  return failed_cases == 0 ? 0 : 1;
}
