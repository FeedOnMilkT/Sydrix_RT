#define ACCELERATE_NEW_LAPACK
#include "cpu_bench.hpp"

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>

#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

namespace roofline {

namespace {

constexpr int kWarmup = 1;
constexpr int kReps = 5;

int sysctl_int(const char* name) {
  int value = 0;
  size_t size = sizeof(value);
  if (sysctlbyname(name, &value, &size, nullptr, 0) != 0) {
    return 0;
  }
  return value;
}

// QoS is the only public lever for P/E placement on macOS: USER_INTERACTIVE threads prefer
// P-cores, BACKGROUND threads are confined to E-cores.
void set_qos(bool performance) {
  pthread_set_qos_class_self_np(performance ? QOS_CLASS_USER_INTERACTIVE : QOS_CLASS_BACKGROUND,
                                0);
}

struct AlignedFree {
  void operator()(float* p) const { std::free(p); }
};
using FloatBuffer = std::unique_ptr<float, AlignedFree>;

FloatBuffer alloc_floats(size_t n) {
  void* p = nullptr;
  if (posix_memalign(&p, 16384, n * sizeof(float)) != 0) {
    std::abort();
  }
  std::memset(p, 0, n * sizeof(float));  // fault pages in before timing
  return FloatBuffer(static_cast<float*>(p));
}

std::atomic<float> g_sink{0};

float read_stream(const float* p, size_t n) {
  float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
  size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const float32x4x4_t x = vld1q_f32_x4(p + i);
    const float32x4x4_t y = vld1q_f32_x4(p + i + 16);
    a0 = vaddq_f32(a0, x.val[0]);
    a1 = vaddq_f32(a1, x.val[1]);
    a2 = vaddq_f32(a2, x.val[2]);
    a3 = vaddq_f32(a3, x.val[3]);
    a4 = vaddq_f32(a4, y.val[0]);
    a5 = vaddq_f32(a5, y.val[1]);
    a6 = vaddq_f32(a6, y.val[2]);
    a7 = vaddq_f32(a7, y.val[3]);
  }
  const float32x4_t s =
      vaddq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)),
                vaddq_f32(vaddq_f32(a4, a5), vaddq_f32(a6, a7)));
  return vaddvq_f32(s);
}

// 16 independent FMA chains: enough to cover 4 pipes x 4-cycle latency on Apple P-cores.
// x = c + x * b with b = 0.5, c = 1 converges to 2 (no overflow, no denormals).
float fma_f32(uint64_t iters) {
  const float32x4_t b = vdupq_n_f32(0.5f);
  const float32x4_t c = vdupq_n_f32(1.0f);
  float32x4_t x[16];
  for (int j = 0; j < 16; ++j) {
    x[j] = vdupq_n_f32(static_cast<float>(j));
  }
  for (uint64_t i = 0; i < iters; ++i) {
#pragma clang loop unroll(full)
    for (int j = 0; j < 16; ++j) {
      x[j] = vfmaq_f32(c, x[j], b);
    }
  }
  float32x4_t s = x[0];
  for (int j = 1; j < 16; ++j) {
    s = vaddq_f32(s, x[j]);
  }
  return vaddvq_f32(s);
}

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
float fma_f16(uint64_t iters) {
  const float16x8_t b = vdupq_n_f16(static_cast<__fp16>(0.5f));
  const float16x8_t c = vdupq_n_f16(static_cast<__fp16>(1.0f));
  float16x8_t x[16];
  for (int j = 0; j < 16; ++j) {
    x[j] = vdupq_n_f16(static_cast<__fp16>(j));
  }
  for (uint64_t i = 0; i < iters; ++i) {
#pragma clang loop unroll(full)
    for (int j = 0; j < 16; ++j) {
      x[j] = vfmaq_f16(c, x[j], b);
    }
  }
  float16x8_t s = x[0];
  for (int j = 1; j < 16; ++j) {
    s = vaddq_f16(s, x[j]);
  }
  return static_cast<float>(vgetq_lane_f16(s, 0));
}
#endif

// Runs body(thread_index) on `threads` threads that start together; returns wall seconds.
template <typename Body>
double run_threads(int threads, bool performance, Body&& body) {
  std::atomic<int> ready{0};
  std::atomic<bool> start{false};
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(threads));
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      set_qos(performance);
      ready.fetch_add(1);
      while (!start.load(std::memory_order_acquire)) {
      }
      body(t);
    });
  }
  while (ready.load() < threads) {
  }
  const double t0 = now_seconds();
  start.store(true, std::memory_order_release);
  for (auto& th : pool) {
    th.join();
  }
  return now_seconds() - t0;
}

}  // namespace

CpuTopology query_cpu_topology() {
  return {sysctl_int("hw.perflevel0.physicalcpu"), sysctl_int("hw.perflevel1.physicalcpu")};
}

void cpu_bandwidth(JsonWriter& out, const CpuTopology& topo, size_t bytes) {
  const size_t n = bytes / sizeof(float);
  auto buf = alloc_floats(n);
  const float* data = buf.get();
  const int all = topo.performance_cores + topo.efficiency_cores;

  auto measure = [&](int threads, bool performance) {
    const size_t slice = n / static_cast<size_t>(threads) / 32 * 32;
    return time_runs(kWarmup, kReps, [&] {
      return run_threads(threads, performance, [&](int t) {
        g_sink.fetch_add(read_stream(data + static_cast<size_t>(t) * slice, slice),
                         std::memory_order_relaxed);
      });
    });
  };
  const double total = static_cast<double>(n / 32 * 32) * sizeof(float);

  out.begin("bandwidth");
  out.integer("buffer_bytes", bytes);
  out.rate("read_1p", total, measure(1, true));
  out.rate("read_p", total, measure(topo.performance_cores, true));
  if (topo.efficiency_cores > 0) {
    out.rate("read_e", total, measure(topo.efficiency_cores, false));
  }
  out.rate("read_all", total, measure(all, true));
  out.end();
}

void cpu_compute(JsonWriter& out, const CpuTopology& topo) {
  constexpr uint64_t kIters = 1u << 24;
  const double flops_f32 = static_cast<double>(kIters) * 16 * 4 * 2;  // per thread
  const double flops_f16 = static_cast<double>(kIters) * 16 * 8 * 2;
  const int all = topo.performance_cores + topo.efficiency_cores;

  auto fma_run = [&](int threads, bool performance, auto kernel) {
    return time_runs(kWarmup, kReps, [&] {
      return run_threads(threads, performance, [&](int) {
        g_sink.fetch_add(kernel(kIters), std::memory_order_relaxed);
      });
    });
  };

  out.begin("compute");
  out.rate("neon_f32_1p", flops_f32, fma_run(1, true, fma_f32));
  out.rate("neon_f32_p", flops_f32 * topo.performance_cores,
           fma_run(topo.performance_cores, true, fma_f32));
  out.rate("neon_f32_all", flops_f32 * all, fma_run(all, true, fma_f32));
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
  out.rate("neon_f16_1p", flops_f16, fma_run(1, true, fma_f16));
  out.rate("neon_f16_p", flops_f16 * topo.performance_cores,
           fma_run(topo.performance_cores, true, fma_f16));
  out.rate("neon_f16_all", flops_f16 * all, fma_run(all, true, fma_f16));
#endif

  // Accelerate SGEMM (AMX). Accelerate manages its own threads.
  for (int dim : {1024, 2048, 4096}) {
    const size_t n = static_cast<size_t>(dim) * dim;
    auto a = alloc_floats(n);
    auto b = alloc_floats(n);
    auto c = alloc_floats(n);
    for (size_t i = 0; i < n; ++i) {
      a.get()[i] = static_cast<float>(i % 7) * 0.01f;
      b.get()[i] = static_cast<float>(i % 5) * 0.01f;
    }
    const Timing t = time_runs(kWarmup, kReps, [&] {
      const double t0 = now_seconds();
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dim, dim, dim, 1.0f, a.get(), dim,
                  b.get(), dim, 0.0f, c.get(), dim);
      return now_seconds() - t0;
    });
    g_sink.fetch_add(c.get()[n / 2], std::memory_order_relaxed);
    const std::string key = "accelerate_sgemm_" + std::to_string(dim);
    out.rate(key.c_str(), 2.0 * static_cast<double>(n) * dim, t);
  }
  out.end();
}

double cpu_sustained_read(size_t bytes, int threads, std::atomic<bool>& prepared,
                          const std::atomic<bool>& go, const std::atomic<bool>& stop) {
  const size_t n = bytes / sizeof(float);
  auto buf = alloc_floats(n);
  prepared.store(true, std::memory_order_release);
  const size_t slice = n / static_cast<size_t>(threads) / 32 * 32;
  std::vector<uint64_t> passes(static_cast<size_t>(threads), 0);
  while (!go.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  const double elapsed = run_threads(threads, true, [&](int t) {
    const float* p = buf.get() + static_cast<size_t>(t) * slice;
    while (!stop.load(std::memory_order_relaxed)) {
      g_sink.fetch_add(read_stream(p, slice), std::memory_order_relaxed);
      ++passes[static_cast<size_t>(t)];
    }
  });
  uint64_t total = 0;
  for (auto v : passes) {
    total += v;
  }
  return static_cast<double>(total) * static_cast<double>(slice) * sizeof(float) / elapsed;
}

}  // namespace roofline
