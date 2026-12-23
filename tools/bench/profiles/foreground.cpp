// The foreground load of the resource profile benchmark (ADR-012): what an app in use asks of the
// machine, always the same amount.
//
//   GPU: 60 frames a second, each a compute pass of a fixed size (4-5 ms on an M2 Pro alone).
//        A frame that is not done after 16.7 ms is late, the next one starts at the next tick.
//   CPU: two user-interactive threads that work through a 48 MiB array each as fast as they can,
//        half memory traffic, half arithmetic.
//
//   sydrix_foreground --seconds 15   prints one JSON object
#include <pthread.h>

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr auto kFrame = std::chrono::microseconds(16667);
constexpr uint32_t kPixels = 1920 * 1080;
constexpr uint32_t kRounds = 240;  // of arithmetic per pixel: sets the length of a frame
constexpr const char* kShader = R"(
#include <metal_stdlib>
using namespace metal;
kernel void frame(device float4* image [[buffer(0)]], constant uint& rounds [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
  float4 c = image[i];
  for (uint r = 0; r < rounds; ++r) {
    c = fma(c, float4(0.999f), c.yzwx * 0.001f);
  }
  image[i] = c;
})";

double ms(Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }

double percentile(std::vector<double> v, double q) {
  if (v.empty()) {
    return 0.0;
  }
  std::sort(v.begin(), v.end());
  return v[static_cast<size_t>(q * static_cast<double>(v.size() - 1))];
}

// Array passes finished by all threads until `stop`.
uint64_t cpu_work(const std::atomic<bool>& stop) {
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  constexpr size_t kBlock = 64 * 1024;  // floats
  std::vector<float> data(12 * 1024 * 1024, 1.0F);
  uint64_t blocks = 0;
  for (size_t at = 0; !stop.load(std::memory_order_relaxed); at = (at + kBlock) % data.size()) {
    float* x = data.data() + at;
    for (size_t i = 0; i < kBlock; ++i) {
      float v = x[i];
      for (int r = 0; r < 4; ++r) {
        v = v * 0.999F + 0.001F;
      }
      x[i] = v;
    }
    ++blocks;
  }
  return blocks;
}

}  // namespace

int main(int argc, char** argv) {
  double seconds = 15.0;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (std::string_view(argv[i]) == "--seconds") {
      seconds = std::strtod(argv[i + 1], nullptr);
    }
  }
  auto* pool = NS::AutoreleasePool::alloc()->init();
  auto device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
  NS::Error* error = nullptr;
  auto library = NS::TransferPtr(device->newLibrary(
      NS::String::string(kShader, NS::UTF8StringEncoding), nullptr, &error));
  if (!library) {
    std::fprintf(stderr, "sydrix_foreground: the shader does not compile\n");
    return 1;
  }
  auto fn = NS::TransferPtr(
      library->newFunction(NS::String::string("frame", NS::UTF8StringEncoding)));
  auto pso = NS::TransferPtr(device->newComputePipelineState(fn.get(), &error));
  auto queue = NS::TransferPtr(device->newCommandQueue());
  auto image = NS::TransferPtr(
      device->newBuffer(uint64_t{kPixels} * 16, MTL::ResourceStorageModePrivate));

  std::atomic<bool> stop{false};
  uint64_t blocks[2] = {};
  std::thread cpu[2];
  for (int i = 0; i < 2; ++i) {
    cpu[i] = std::thread([&, i] { blocks[i] = cpu_work(stop); });
  }

  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  std::vector<double> latency;
  std::vector<double> gpu;
  uint32_t late = 0;
  uint32_t ticks = 0;
  const auto start = Clock::now();
  const auto end = start + std::chrono::duration_cast<Clock::duration>(
                               std::chrono::duration<double>(seconds));
  for (auto tick = start; tick < end;) {
    std::this_thread::sleep_until(tick);
    auto* frame_pool = NS::AutoreleasePool::alloc()->init();
    const auto begin = Clock::now();
    auto* cmd = queue->commandBuffer();
    auto* enc = cmd->computeCommandEncoder();
    enc->setComputePipelineState(pso.get());
    enc->setBuffer(image.get(), 0, 0);
    enc->setBytes(&kRounds, sizeof(kRounds), 1);
    enc->dispatchThreads(MTL::Size(kPixels, 1, 1), MTL::Size(pso->threadExecutionWidth(), 1, 1));
    enc->endEncoding();
    cmd->commit();
    cmd->waitUntilCompleted();
    const auto done = Clock::now();
    latency.push_back(ms(done - begin));
    gpu.push_back((cmd->GPUEndTime() - cmd->GPUStartTime()) * 1e3);
    frame_pool->release();
    // Ticks that passed while this frame was running are lost.
    do {
      tick += kFrame;
      ++ticks;
    } while (tick < done);
    late += done - begin > kFrame ? 1 : 0;
  }
  stop.store(true);
  for (auto& t : cpu) {
    t.join();
  }
  const double wall = ms(Clock::now() - start) / 1e3;
  std::printf(
      "{\"seconds\": %.3f, \"fps\": %.2f, \"frames\": %zu, \"ticks\": %u, \"late\": %u, "
      "\"latency_ms\": {\"p50\": %.3f, \"p95\": %.3f, \"max\": %.3f}, "
      "\"gpu_ms\": {\"p50\": %.3f, \"p95\": %.3f}, \"cpu_blocks_per_s\": %.1f}\n",
      wall, static_cast<double>(latency.size()) / wall, latency.size(), ticks, late,
      percentile(latency, 0.5), percentile(latency, 0.95), percentile(latency, 1.0),
      percentile(gpu, 0.5), percentile(gpu, 0.95),
      static_cast<double>(blocks[0] + blocks[1]) / wall);
  pool->release();
  return 0;
}
