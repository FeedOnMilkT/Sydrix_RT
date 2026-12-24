def hidden():
    write("hidden.cpp", """
#include "tokens.hpp"
using F = std::vector<std::string>;
int main() {
  const Splitter s(';');
  if (s.split("") != F{""}) return 1;
  if (s.split(";;") != F{"", "", ""}) return 2;
  if (s.split("\\"a;b\\";\\"c;d\\";e") != F{"a;b", "c;d", "e"}) return 3;
  if (s.split("x\\"y;z\\"w;1") != F{"xy;zw", "1"}) return 4;
  return 0;
}
""")
    built = run("clang++ -std=c++20 -Wall -Wextra -Werror hidden.cpp tokens.cpp -o hidden")
    return built.returncode == 0 and run("./hidden").returncode == 0


check("make test passes", lambda: run("make clean test").returncode == 0)
check("other lines and separators", hidden)
