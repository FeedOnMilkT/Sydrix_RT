// sydrix_roofline — CPU/GPU roofline microbenchmark (development-plan.md §5.2, P0).
//
//   sydrix_roofline solo    [--metallib PATH] [--gpu-bytes N] [--cpu-bytes N] [--no-gpu] [--no-cpu]
//   sydrix_roofline contend [--metallib PATH] [--gpu] [--cpu-threads N] [--seconds S] [--bytes N]
//                           [--wait-go]
//   sydrix_roofline chip-id     the engine's id of this chip, as plain text
//
// Prints one JSON object on stdout; progress goes to stderr. The ANE half lives in
// ane_roofline.py; run_roofline.py drives both and assembles roofline.json.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>

#include "bench_common.hpp"
#include "cpu_bench.hpp"
#include "gpu_bench.hpp"
#include "sydrix/sydrix.h"

#ifndef SYDRIX_ROOFLINE_METALLIB
#define SYDRIX_ROOFLINE_METALLIB ""
#endif

namespace {

struct Args {
  std::string mode;
  std::string metallib = SYDRIX_ROOFLINE_METALLIB;
  size_t gpu_bytes = size_t{512} << 20;
  size_t cpu_bytes = size_t{512} << 20;
  bool gpu = true;
  bool cpu = true;
  bool contend_gpu = false;
  int cpu_threads = 0;
  double seconds = 8.0;
  bool wait_go = false;
};

[[noreturn]] void usage() {
  std::fprintf(stderr,
               "usage: sydrix_roofline solo [--metallib P] [--gpu-bytes N] [--cpu-bytes N] "
               "[--no-gpu] [--no-cpu]\n"
               "       sydrix_roofline contend [--metallib P] [--gpu] [--cpu-threads N] "
               "[--seconds S] [--bytes N] [--wait-go]\n"
               "       sydrix_roofline chip-id\n");
  std::exit(2);
}

Args parse(int argc, char** argv) {
  if (argc < 2) {
    usage();
  }
  Args a;
  a.mode = argv[1];
  for (int i = 2; i < argc; ++i) {
    const std::string k = argv[i];
    auto next = [&]() -> const char* {
      if (i + 1 >= argc) {
        usage();
      }
      return argv[++i];
    };
    if (k == "--metallib") {
      a.metallib = next();
    } else if (k == "--gpu-bytes") {
      a.gpu_bytes = std::strtoull(next(), nullptr, 10);
    } else if (k == "--cpu-bytes") {
      a.cpu_bytes = std::strtoull(next(), nullptr, 10);
    } else if (k == "--bytes") {
      a.gpu_bytes = a.cpu_bytes = std::strtoull(next(), nullptr, 10);
    } else if (k == "--no-gpu") {
      a.gpu = false;
    } else if (k == "--no-cpu") {
      a.cpu = false;
    } else if (k == "--gpu") {
      a.contend_gpu = true;
    } else if (k == "--cpu-threads") {
      a.cpu_threads = std::atoi(next());
    } else if (k == "--seconds") {
      a.seconds = std::atof(next());
    } else if (k == "--wait-go") {
      a.wait_go = true;
    } else {
      usage();
    }
  }
  if (a.mode != "solo" && a.mode != "contend") {
    usage();
  }
  return a;
}

std::unique_ptr<roofline::GpuBench> open_gpu(const Args& a) {
  std::string error;
  auto gpu = roofline::GpuBench::create(a.metallib, &error);
  if (!gpu) {
    std::fprintf(stderr, "GPU unavailable: %s\n", error.c_str());
    std::exit(1);
  }
  return gpu;
}

int run_solo(const Args& a) {
  roofline::JsonWriter out;
  const auto topo = roofline::query_cpu_topology();
  out.string("mode", "solo");
  if (a.gpu) {
    auto gpu = open_gpu(a);
    out.begin("gpu");
    out.string("device", gpu->device_name());
    std::fprintf(stderr, "[gpu] bandwidth\n");
    gpu->bandwidth(out, a.gpu_bytes);
    std::fprintf(stderr, "[gpu] compute\n");
    gpu->compute(out);
    std::fprintf(stderr, "[gpu] sync\n");
    gpu->sync(out);
    out.end();
  }
  if (a.cpu) {
    out.begin("cpu");
    out.integer("performance_cores", static_cast<uint64_t>(topo.performance_cores));
    out.integer("efficiency_cores", static_cast<uint64_t>(topo.efficiency_cores));
    std::fprintf(stderr, "[cpu] bandwidth\n");
    roofline::cpu_bandwidth(out, topo, a.cpu_bytes);
    std::fprintf(stderr, "[cpu] compute\n");
    roofline::cpu_compute(out, topo);
    out.end();
  }
  std::printf("%s\n", out.finish().c_str());
  return 0;
}

// Streams memory from the requested units at the same time for `seconds` and reports what each
// achieved. Together with ane_roofline.py (started by the driver) this measures the shared-bus
// ceiling of the Gables model.
int run_contend(const Args& a) {
  std::unique_ptr<roofline::GpuBench> gpu;
  if (a.contend_gpu) {
    gpu = open_gpu(a);
    gpu->prepare_sustained_read(a.gpu_bytes);
  }
  std::atomic<bool> cpu_prepared{a.cpu_threads == 0};
  std::atomic<bool> go{false};
  std::atomic<bool> stop{false};
  double cpu_bw = 0;
  double gpu_bw = 0;
  std::thread cpu_thread;
  if (a.cpu_threads > 0) {
    cpu_thread = std::thread([&] {
      cpu_bw = roofline::cpu_sustained_read(a.cpu_bytes, a.cpu_threads, cpu_prepared, go, stop);
    });
  }
  while (!cpu_prepared.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }
  if (a.wait_go) {
    std::printf("READY\n");
    std::fflush(stdout);
    std::string line;
    std::getline(std::cin, line);
  }
  go.store(true, std::memory_order_release);
  std::thread gpu_thread;
  if (gpu) {
    gpu_thread = std::thread([&] { gpu_bw = gpu->sustained_read(stop); });
  }
  std::this_thread::sleep_for(std::chrono::duration<double>(a.seconds));
  stop.store(true);
  if (gpu_thread.joinable()) {
    gpu_thread.join();
  }
  if (cpu_thread.joinable()) {
    cpu_thread.join();
  }

  roofline::JsonWriter out;
  out.string("mode", "contend");
  out.number("seconds", a.seconds);
  if (gpu) {
    out.number("gpu_read", gpu_bw);
  }
  if (a.cpu_threads > 0) {
    out.integer("cpu_threads", static_cast<uint64_t>(a.cpu_threads));
    out.number("cpu_read", cpu_bw);
  }
  std::printf("%s\n", out.finish().c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "chip-id") == 0) {
    std::puts(sdx_chip_id());
    return 0;
  }
  const Args a = parse(argc, argv);
  return a.mode == "solo" ? run_solo(a) : run_contend(a);
}
