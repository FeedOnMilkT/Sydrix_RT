// Do the hardware counters count right on this Mac? Known loads (ADR-013): the bytes a CPU thread,
// a GPU kernel and a blit are made to move against what the counters say, in windows as short as
// the evaluation uses. Run it after an OS update; counters that are off by more than 10% must not
// be taken for absolute numbers.
//
//   sydrix_hw_check            (no root; nothing else may use the GPU meanwhile)
#include <Metal/Metal.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "hw_counters.hpp"

namespace {

using sydrix::eval::HwCounters;
using sydrix::eval::HwValues;

constexpr size_t kGiB = size_t{1} << 30;

const char* kSource = R"(
#include <metal_stdlib>
using namespace metal;
kernel void read_all(device const uint4* a [[buffer(0)]], device uint* out [[buffer(1)]],
                     constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]],
                     uint size [[threads_per_grid]]) {
  uint4 s = 0;
  for (uint i = gid; i < n; i += size) { s += a[i]; }
  out[gid] = s.x ^ s.y ^ s.z ^ s.w;
}
kernel void write_all(device uint4* a [[buffer(0)]], constant uint& n [[buffer(1)]],
                      uint gid [[thread_position_in_grid]], uint size [[threads_per_grid]]) {
  for (uint i = gid; i < n; i += size) { a[i] = uint4(i, gid, 1, 2); }
}
)";

double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Row {
  std::string what;
  std::string quantity;
  double expected = 0.0;
  double measured = 0.0;
  double seconds = 0.0;
};

std::vector<Row> g_rows;

void report(const std::string& what, const std::string& quantity, double expected, double measured,
            double seconds) {
  g_rows.push_back({what, quantity, expected, measured, seconds});
}

struct Gpu {
  NS::SharedPtr<MTL::Device> device;
  NS::SharedPtr<MTL::CommandQueue> queue;
  NS::SharedPtr<MTL::ComputePipelineState> read, write;
  NS::SharedPtr<MTL::Buffer> data, out, other;
  uint32_t groups = 4096;  // x 256 threads
};

NS::SharedPtr<MTL::ComputePipelineState> pipeline(MTL::Device* d, MTL::Library* lib,
                                                  const char* name) {
  NS::Error* error = nullptr;
  auto fn = NS::TransferPtr(lib->newFunction(NS::String::string(name, NS::UTF8StringEncoding)));
  auto state = NS::TransferPtr(d->newComputePipelineState(fn.get(), &error));
  if (!state) {
    std::fprintf(stderr, "pipeline %s failed\n", name);
    std::exit(1);
  }
  return state;
}

// One command buffer with `times` dispatches that read (or write) the whole buffer; seconds.
double run_kernel(Gpu& g, bool reading, uint32_t times) {
  auto* cb = g.queue->commandBuffer();
  const uint32_t n = static_cast<uint32_t>(kGiB / 16);
  const double start = now();
  for (uint32_t i = 0; i < times; ++i) {
    auto* enc = cb->computeCommandEncoder();
    if (reading) {
      enc->setComputePipelineState(g.read.get());
      enc->setBuffer(g.data.get(), 0, 0);
      enc->setBuffer(g.out.get(), 0, 1);
      enc->setBytes(&n, sizeof n, 2);
    } else {
      enc->setComputePipelineState(g.write.get());
      enc->setBuffer(g.data.get(), 0, 0);
      enc->setBytes(&n, sizeof n, 1);
    }
    enc->dispatchThreadgroups(MTL::Size(g.groups, 1, 1), MTL::Size(256, 1, 1));
    enc->endEncoding();
  }
  cb->commit();
  cb->waitUntilCompleted();
  return now() - start;
}

double run_copy(Gpu& g, uint32_t times) {
  auto* cb = g.queue->commandBuffer();
  const double start = now();
  auto* blit = cb->blitCommandEncoder();
  for (uint32_t i = 0; i < times; ++i) {
    blit->copyFromBuffer(g.data.get(), 0, g.other.get(), 0, kGiB);
  }
  blit->endEncoding();
  cb->commit();
  cb->waitUntilCompleted();
  return now() - start;
}

volatile uint64_t g_sink = 0;

double cpu_read(const std::vector<char*>& regions, size_t bytes) {
  const double start = now();
  std::vector<std::thread> threads;
  for (char* region : regions) {
    threads.emplace_back([=] {
      uint64_t sum = 0;
      const auto* p = reinterpret_cast<const uint64_t*>(region);
      for (size_t i = 0; i < bytes / 8; i += 8) {
        sum += p[i] + p[i + 1] + p[i + 2] + p[i + 3] + p[i + 4] + p[i + 5] + p[i + 6] + p[i + 7];
      }
      g_sink = g_sink + sum;
    });
  }
  for (auto& t : threads) {
    t.join();
  }
  return now() - start;
}

}  // namespace

int main() {
  std::string why;
  const auto hw = HwCounters::open(&why);
  if (!hw) {
    std::printf("no counters: %s\n", why.c_str());
    return 1;
  }
  for (const auto& m : hw->missing()) {
    std::printf("missing: %s\n", m.c_str());
  }

  // What a snapshot costs.
  std::vector<double> cost;
  for (int i = 0; i < 100; ++i) {
    const double t0 = now();
    const auto s = hw->snapshot();
    cost.push_back(now() - t0);
  }
  std::ranges::sort(cost);
  std::printf("snapshot: median %.3f ms, worst of 100 %.3f ms\n", cost[50] * 1e3,
              cost.back() * 1e3);

  Gpu g;
  g.device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
  g.queue = NS::TransferPtr(g.device->newCommandQueue());
  NS::Error* error = nullptr;
  auto lib = NS::TransferPtr(
      g.device->newLibrary(NS::String::string(kSource, NS::UTF8StringEncoding), nullptr, &error));
  if (!lib) {
    std::fprintf(stderr, "metal source failed\n");
    return 1;
  }
  g.read = pipeline(g.device.get(), lib.get(), "read_all");
  g.write = pipeline(g.device.get(), lib.get(), "write_all");
  g.data = NS::TransferPtr(g.device->newBuffer(kGiB, MTL::ResourceStorageModeShared));
  g.other = NS::TransferPtr(g.device->newBuffer(kGiB, MTL::ResourceStorageModeShared));
  g.out = NS::TransferPtr(
      g.device->newBuffer(size_t{g.groups} * 256 * 4, MTL::ResourceStorageModeShared));
  std::memset(g.data->contents(), 1, kGiB);
  std::memset(g.other->contents(), 2, kGiB);
  run_kernel(g, true, 2);  // pipelines and clocks warm

  const auto measure = [&](auto&& load) {
    const auto a = hw->snapshot();
    const double seconds = load();
    const auto b = hw->snapshot();
    return std::pair{hw->delta(a, b), seconds};
  };
  const auto get = [](const HwValues& v, const char* key) {
    const auto it = v.find(key);
    return it == v.end() ? -1.0 : it->second;
  };

  for (const uint32_t times : {1U, 4U, 16U}) {
    const double bytes = static_cast<double>(times) * kGiB;
    auto [d, s] = measure([&] { return run_kernel(g, true, times); });
    const std::string what = "GPU kernel reads " + std::to_string(times) + " GiB";
    report(what, "gpu read", bytes, get(d, "dram_read_bytes.gpu"), s);
    report(what, "total read", bytes, get(d, "dram_read_bytes.total"), s);
    report(what, "cpu read", 0.0, get(d, "dram_read_bytes.cpu"), s);
    report(what, "ane read", 0.0, get(d, "dram_read_bytes.ane"), s);
    report(what, "gpu write", 0.0, get(d, "dram_write_bytes.gpu"), s);
    if (times == 16) {
      report(what, "gpu energy J", -1.0, get(d, "gpu_energy_j"), s);
      report(what, "gpu mean MHz", -1.0, get(d, "gpu_mean_mhz"), s);
      report(what, "gpu top state", -1.0, get(d, "gpu_top_state"), s);
      report(what, "gpu active", -1.0, get(d, "gpu_active"), s);
    }
  }
  for (const uint32_t times : {1U, 8U}) {
    const double bytes = static_cast<double>(times) * kGiB;
    auto [d, s] = measure([&] { return run_kernel(g, false, times); });
    const std::string what = "GPU kernel writes " + std::to_string(times) + " GiB";
    report(what, "gpu write", bytes, get(d, "dram_write_bytes.gpu"), s);
    report(what, "gpu read", 0.0, get(d, "dram_read_bytes.gpu"), s);
  }
  {
    auto [d, s] = measure([&] { return run_copy(g, 4); });
    const std::string what = "GPU blit copies 4 GiB";
    report(what, "gpu read", 4.0 * kGiB, get(d, "dram_read_bytes.gpu"), s);
    report(what, "gpu write", 4.0 * kGiB, get(d, "dram_write_bytes.gpu"), s);
  }
  {
    std::vector<char*> regions;
    const size_t each = kGiB / 4;
    for (int i = 0; i < 4; ++i) {
      regions.push_back(static_cast<char*>(std::malloc(each)));
      std::memset(regions.back(), i + 1, each);
    }
    cpu_read(regions, each);  // pages resident and uncompressed before the window opens
    for (const int times : {1, 1, 1, 4}) {
      auto [d, s] = measure([&] {
        double total = 0.0;
        for (int i = 0; i < times; ++i) {
          total += cpu_read(regions, each);
        }
        return total;
      });
      const std::string what = "4 CPU threads read " + std::to_string(times) + " GiB";
      report(what, "cpu read", static_cast<double>(times) * kGiB, get(d, "dram_read_bytes.cpu"), s);
      report(what, "total read", static_cast<double>(times) * kGiB, get(d, "dram_read_bytes.total"),
             s);
      report(what, "gpu read", 0.0, get(d, "dram_read_bytes.gpu"), s);
    }
    for (char* r : regions) {
      std::free(r);
    }
  }
  {
    auto [d, s] = measure([] {
      std::this_thread::sleep_for(std::chrono::seconds(2));
      return 2.0;
    });
    report("idle 2 s", "total read", 0.0, get(d, "dram_read_bytes.total"), s);
    report("idle 2 s", "gpu energy J", -1.0, get(d, "gpu_energy_j"), s);
    report("idle 2 s", "ane powered", -1.0, get(d, "ane_powered"), s);
  }

  std::printf("\n%-28s %-14s %12s %12s %8s %8s\n", "load", "counter", "expected", "measured",
              "error", "seconds");
  for (const auto& r : g_rows) {
    const bool bytes = r.quantity.find("read") != std::string::npos ||
                       r.quantity.find("write") != std::string::npos;
    const double scale = bytes ? 1.0 / kGiB : 1.0;
    char error[32] = "";
    if (r.expected > 0.0) {
      std::snprintf(error, sizeof error, "%+.1f%%", (r.measured / r.expected - 1.0) * 100.0);
    }
    std::printf("%-28s %-14s %12.4f %12.4f %8s %8.3f\n", r.what.c_str(), r.quantity.c_str(),
                r.expected >= 0.0 ? r.expected * scale : 0.0, r.measured * scale, error, r.seconds);
  }
  std::printf("(bytes in GiB)\n");
  return 0;
}
