HEAD = """
#include "ring_buffer.hpp"
#include <cstdlib>
#include <new>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
struct Counted {
  static inline int alive = 0;
  int v;
  explicit Counted(int x) : v(x) { ++alive; }
  Counted(Counted&& o) noexcept : v(o.v) { ++alive; }
  Counted& operator=(Counted&& o) noexcept { v = o.v; return *this; }
  ~Counted() { --alive; }
};
static int allocated = 0;
void* operator new(std::size_t n) { ++allocated; return std::malloc(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
int main() {
  allocated = 0;
"""


def cpp(body):
    def go():
        write("hidden_test.cpp", HEAD + body + "\nreturn 0; }\n")
        built = run("clang++ -std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined "
                    "-fno-sanitize-recover=all -I. hidden_test.cpp -o hidden_test")
        return built.returncode == 0 and run("./hidden_test").returncode == 0
    return go


check("order, full and wrap around", cpp("""
RingBuffer<int, 3> r;
if (!r.empty() || r.full() || r.pop()) return 1;
for (int i = 0; i < 3; ++i) if (!r.push(i)) return 2;
if (!r.full() || r.push(9) || r.size() != 3) return 3;
for (int i = 3; i < 20; ++i) { if (*r.pop() != i - 3) return 4; if (!r.push(i)) return 5; }
if (*r.pop() != 17 || *r.pop() != 18 || *r.pop() != 19 || r.pop() || !r.empty()) return 6;"""))
check("move-only values", cpp("""
RingBuffer<std::unique_ptr<int>, 2> r;
if (!r.push(std::make_unique<int>(7))) return 1;
auto p = r.pop();
if (!p || **p != 7) return 2;"""))
check("no default constructor, destroyed at once", cpp("""
{ RingBuffer<Counted, 4> r;
  if (Counted::alive != 0) return 1;
  for (int i = 0; i < 4; ++i) (void)r.push(Counted(i));
  if (Counted::alive != 4) return 2;
  (void)r.pop();
  if (Counted::alive != 3) return 3; }
if (Counted::alive != 0) return 4;"""))
check("not copyable", cpp("""
static_assert(!std::is_copy_constructible_v<RingBuffer<int, 2>>);
static_assert(!std::is_copy_assignable_v<RingBuffer<int, 2>>);"""))
check("no heap", cpp("""
RingBuffer<int, 64> r;
for (int i = 0; i < 200; ++i) { (void)r.push(i); if (i % 3 == 0) (void)r.pop(); }
if (allocated != 0) return 1;"""))
