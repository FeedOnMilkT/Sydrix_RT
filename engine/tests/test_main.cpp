#include <dlfcn.h>
#include <execinfo.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

#include "test_harness.hpp"

// Counting replacements of the global allocation functions (zero-allocation tests). An
// allocation is "own" when operator new was called from code in this executable — the engine is
// linked statically, so that covers engine code and the libc++ templates it instantiates — as
// opposed to system frameworks such as the Metal driver.
namespace {
std::atomic<unsigned long long> g_allocations{0};
std::atomic<unsigned long long> g_own_allocations{0};
std::atomic<bool> g_classify{false};
thread_local bool g_in_hook = false;

const void* main_image_base() {
  static const void* base = [] {
    Dl_info info{};
    dladdr(reinterpret_cast<const void*>(&main_image_base), &info);
    return info.dli_fbase;
  }();
  return base;
}

void* counted_alloc(std::size_t n, std::size_t align) {
  g_allocations.fetch_add(1, std::memory_order_relaxed);
  if (g_classify.load(std::memory_order_relaxed) && !g_in_hook) {
    g_in_hook = true;
    void* frames[4];
    // [0] counted_alloc, [1] operator new, [2] its caller.
    if (backtrace(frames, 4) >= 3) {
      Dl_info info{};
      if (dladdr(frames[2], &info) != 0 && info.dli_fbase == main_image_base()) {
        g_own_allocations.fetch_add(1, std::memory_order_relaxed);
      }
    }
    g_in_hook = false;
  }
  void* p = nullptr;
  if (align <= alignof(std::max_align_t)) {
    p = std::malloc(n == 0 ? 1 : n);
  } else if (posix_memalign(&p, align, n == 0 ? 1 : n) != 0) {
    p = nullptr;
  }
  return p;
}
}  // namespace

unsigned long long sydrix::test::heap_allocations() {
  return g_allocations.load(std::memory_order_relaxed);
}

unsigned long long sydrix::test::own_heap_allocations() {
  return g_own_allocations.load(std::memory_order_relaxed);
}

void sydrix::test::classify_allocations(bool on) {
  main_image_base();
  g_classify.store(on);
}

void* operator new(std::size_t n) {
  if (void* p = counted_alloc(n, 0)) {
    return p;
  }
  throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return operator new(n); }
void* operator new(std::size_t n, std::align_val_t a) {
  if (void* p = counted_alloc(n, static_cast<std::size_t>(a))) {
    return p;
  }
  throw std::bad_alloc();
}
void* operator new[](std::size_t n, std::align_val_t a) { return operator new(n, a); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return counted_alloc(n, 0); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return counted_alloc(n, 0); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

int main(int argc, char** argv) {
  // Engine tests default to waiting up to 600 s for the GPU heavy-task slot (ADR-007 ⑥).
  setenv("SYDRIX_MEMORY_WAIT", "600", 0);
  const char* filter = argc > 1 ? argv[1] : nullptr;
  int ran = 0;
  int failed_cases = 0;
  int skipped_cases = 0;
  for (const auto& tc : sydrix::test::registry()) {
    if (filter != nullptr && std::strstr(tc.name, filter) == nullptr) {
      continue;
    }
    ++ran;
    const int before = sydrix::test::failures();
    const int skips_before = sydrix::test::skips();
    std::fprintf(stderr, "[ RUN  ] %s\n", tc.name);
    tc.fn();
    const bool ok = sydrix::test::failures() == before;
    const bool skipped = ok && sydrix::test::skips() != skips_before;
    failed_cases += ok ? 0 : 1;
    skipped_cases += skipped ? 1 : 0;
    std::fprintf(stderr, "[ %s ] %s\n", !ok ? "FAIL" : skipped ? "SKIP" : " OK ", tc.name);
  }
  // Keep "N test case(s), M failed" as a prefix: scripts and people grep for it.
  std::fprintf(stderr, "%d test case(s), %d failed, %d skipped\n", ran, failed_cases,
               skipped_cases);
  return failed_cases == 0 ? 0 : 1;
}
