// ADR-007 M6 interactivity & system memory probe:
// Runs as a separate process while stress workloads execute, measuring:
//   1. Every 16 ms: end-to-end latency of a tiny Metal blit command buffer (WindowServer proxy).
//   2. Every 1 ms:  scheduling overshoot of a 1 ms timer (UI event-loop / swap stall proxy).
//   3. Every 250 ms: system swap usage, reclaimable RAM, and memory pressure timeline.
// Stops on SIGTERM / SIGINT or after --duration seconds, and emits JSON to --out (or stdout).

#include <mach/mach.h>
#include <mach/mach_host.h>
#include <signal.h>
#include <sys/sysctl.h>

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

std::atomic<bool> g_stop{false};

void on_signal(int) { g_stop.store(true, std::memory_order_release); }

struct SysSample {
  double t_s = 0.0;
  double reclaimable_mb = 0.0;
  double swap_used_mb = 0.0;
  int pressure = 1;
};

SysSample sample_system(double t_s) {
  SysSample s;
  s.t_s = t_s;
  mach_port_t host = mach_host_self();
  vm_size_t page_size = 0;
  if (host_page_size(host, &page_size) == KERN_SUCCESS && page_size > 0) {
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) ==
        KERN_SUCCESS) {
      const uint64_t pages = static_cast<uint64_t>(vm.free_count) +
                             static_cast<uint64_t>(vm.inactive_count) +
                             static_cast<uint64_t>(vm.purgeable_count);
      s.reclaimable_mb =
          static_cast<double>(pages * static_cast<uint64_t>(page_size)) / (1024.0 * 1024.0);
    }
  }
  struct xsw_usage swap{};
  size_t len = sizeof(swap);
  if (sysctlbyname("vm.swapusage", &swap, &len, nullptr, 0) == 0) {
    s.swap_used_mb = static_cast<double>(swap.xsu_used) / (1024.0 * 1024.0);
  }
  int32_t level = 1;
  len = sizeof(level);
  if (sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &len, nullptr, 0) == 0) {
    s.pressure = level;
  }
  return s;
}

struct LatencySummary {
  size_t count = 0;
  double p50_ms = 0.0;
  double p99_ms = 0.0;
  double max_ms = 0.0;
};

LatencySummary summarize(std::vector<double> samples) {
  LatencySummary out;
  out.count = samples.size();
  if (samples.empty()) {
    return out;
  }
  std::sort(samples.begin(), samples.end());
  auto pct = [&](double q) {
    const size_t idx = std::min(samples.size() - 1,
                                static_cast<size_t>(q * static_cast<double>(samples.size() - 1)));
    return samples[idx];
  };
  out.p50_ms = pct(0.50);
  out.p99_ms = pct(0.99);
  out.max_ms = samples.back();
  return out;
}

const char* pressure_label(int raw) {
  if (raw >= 4) {
    return "critical";
  }
  if (raw >= 2) {
    return "warn";
  }
  return "normal";
}

}  // namespace

int main(int argc, char** argv) {
  double duration_s = 0.0;  // 0 = run until SIGTERM/SIGINT
  std::string out_path;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--duration") == 0 && i + 1 < argc) {
      duration_s = std::atof(argv[++i]);
    } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
      out_path = argv[++i];
    }
  }

  signal(SIGTERM, on_signal);
  signal(SIGINT, on_signal);

  auto* dev = MTL::CreateSystemDefaultDevice();
  if (dev == nullptr) {
    std::fprintf(stderr, "sydrix_stress_probe: no Metal device\n");
    return 1;
  }
  auto* queue = dev->newCommandQueue();
  auto* buf = dev->newBuffer(64, MTL::ResourceStorageModeShared);
  if (queue == nullptr || buf == nullptr) {
    std::fprintf(stderr, "sydrix_stress_probe: failed to initialize Metal queue/buffer\n");
    return 1;
  }

  // One warmup blit so Metal queue cold-start does not skew the interactivity max_ms metric.
  {
    auto* pool = NS::AutoreleasePool::alloc()->init();
    auto* cb = queue->commandBuffer();
    auto* blit = cb->blitCommandEncoder();
    blit->fillBuffer(buf, NS::Range::Make(0, 64), 0x5A);
    blit->endEncoding();
    cb->commit();
    cb->waitUntilCompleted();
    pool->release();
  }

  const auto start_tp = Clock::now();
  std::vector<double> gpu_lat_ms;
  std::vector<double> timer_lat_ms;
  std::vector<SysSample> timeline;
  gpu_lat_ms.reserve(4096);
  timer_lat_ms.reserve(65536);
  timeline.reserve(1024);

  // Thread 1: 1 ms timer scheduling jitter probe.
  std::thread timer_thread([&]() {
    auto next = Clock::now() + std::chrono::milliseconds(1);
    while (!g_stop.load(std::memory_order_acquire)) {
      std::this_thread::sleep_until(next);
      const auto now = Clock::now();
      const double overshoot = std::chrono::duration<double, std::milli>(now - next).count();
      timer_lat_ms.push_back(overshoot > 0.0 ? overshoot : 0.0);
      next = now + std::chrono::milliseconds(1);
    }
  });

  // Thread 2: 250 ms system swap & pressure timeline sampler.
  std::thread sys_thread([&]() {
    while (!g_stop.load(std::memory_order_acquire)) {
      const double elapsed = std::chrono::duration<double>(Clock::now() - start_tp).count();
      timeline.push_back(sample_system(elapsed));
      for (int i = 0; i < 25 && !g_stop.load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
    }
    const double elapsed = std::chrono::duration<double>(Clock::now() - start_tp).count();
    timeline.push_back(sample_system(elapsed));
  });

  // Main thread: every 16 ms submit a tiny GPU blit command and measure completion latency.
  while (!g_stop.load(std::memory_order_acquire)) {
    const auto iter_start = Clock::now();
    if (duration_s > 0.0 &&
        std::chrono::duration<double>(iter_start - start_tp).count() >= duration_s) {
      g_stop.store(true, std::memory_order_release);
      break;
    }
    auto* pool = NS::AutoreleasePool::alloc()->init();
    const auto t0 = Clock::now();
    auto* cb = queue->commandBuffer();
    auto* blit = cb->blitCommandEncoder();
    blit->fillBuffer(buf, NS::Range::Make(0, 64), 0x5A);
    blit->endEncoding();
    cb->commit();
    cb->waitUntilCompleted();
    const auto t1 = Clock::now();
    pool->release();

    gpu_lat_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    const auto next_tick = iter_start + std::chrono::milliseconds(16);
    if (Clock::now() < next_tick) {
      std::this_thread::sleep_until(next_tick);
    }
  }

  g_stop.store(true, std::memory_order_release);
  timer_thread.join();
  sys_thread.join();

  buf->release();
  queue->release();
  dev->release();

  const auto gpu = summarize(gpu_lat_ms);
  const auto timer = summarize(timer_lat_ms);
  double swap_init = timeline.empty() ? 0.0 : timeline.front().swap_used_mb;
  double swap_peak = swap_init;
  double swap_end = timeline.empty() ? 0.0 : timeline.back().swap_used_mb;
  int max_pressure = 1;
  int init_pressure = timeline.empty() ? 1 : timeline.front().pressure;
  for (const auto& s : timeline) {
    swap_peak = std::max(swap_peak, s.swap_used_mb);
    max_pressure = std::max(max_pressure, s.pressure);
  }

  std::ostringstream oss;
  oss << "{\n";
  oss << "  \"gpu_probe\": {\"count\": " << gpu.count << ", \"p50_ms\": " << gpu.p50_ms
      << ", \"p99_ms\": " << gpu.p99_ms << ", \"max_ms\": " << gpu.max_ms << "},\n";
  oss << "  \"timer_probe\": {\"count\": " << timer.count << ", \"p50_ms\": " << timer.p50_ms
      << ", \"p99_ms\": " << timer.p99_ms << ", \"max_ms\": " << timer.max_ms << "},\n";
  oss << "  \"swap_initial_mb\": " << swap_init << ",\n";
  oss << "  \"swap_peak_mb\": " << swap_peak << ",\n";
  oss << "  \"swap_end_mb\": " << swap_end << ",\n";
  oss << "  \"swap_delta_mb\": " << (swap_peak - swap_init) << ",\n";
  oss << "  \"initial_pressure\": \"" << pressure_label(init_pressure) << "\",\n";
  oss << "  \"max_pressure\": \"" << pressure_label(max_pressure) << "\",\n";
  oss << "  \"timeline\": [";
  for (size_t i = 0; i < timeline.size(); ++i) {
    const auto& s = timeline[i];
    if (i > 0) {
      oss << ", ";
    }
    oss << "{\"t_s\": " << s.t_s << ", \"reclaimable_mb\": " << s.reclaimable_mb
        << ", \"swap_mb\": " << s.swap_used_mb << ", \"pressure\": \"" << pressure_label(s.pressure)
        << "\"}";
  }
  oss << "]\n}\n";

  if (!out_path.empty()) {
    std::ofstream out(out_path, std::ios::trunc);
    out << oss.str();
  } else {
    std::cout << oss.str();
  }
  return 0;
}
