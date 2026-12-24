#include <cstdio>
#include <string>
#include <vector>

#include "tokens.hpp"

using Fields = std::vector<std::string>;

static int failed = 0;

static void expect(const char* name, const Fields& got, const Fields& want) {
  if (got == want) return;
  ++failed;
  std::printf("FAILED %s: got %zu fields\n", name, got.size());
}

int main() {
  const Splitter comma(',');
  expect("plain", comma.split("a,b,c"), {"a", "b", "c"});
  expect("quoted", comma.split("\"a,b\",c"), {"a,b", "c"});
  expect("empty at the end", comma.split("a,"), {"a", ""});
  if (failed == 0) std::puts("all passed");
  return failed == 0 ? 0 : 1;
}
