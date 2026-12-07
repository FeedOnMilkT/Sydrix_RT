#include "gpu_bench.hpp"

#include <Foundation/Foundation.hpp>
#include <Metal/Metal.hpp>

#include <chrono>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <thread>

// metal-cpp's implementation symbols live in libsydrix (engine/src/backends/metal/metal_impl.cpp).

namespace roofline {

namespace {

class ScopedPool {
 public:
  ScopedPool() : pool_(NS::AutoreleasePool::alloc()->init()) {}
  ~ScopedPool() { pool_->release(); }
  ScopedPool(const ScopedPool&) = delete;
  ScopedPool& operator=(const ScopedPool&) = delete;

 private:
  NS::AutoreleasePool* pool_;
};

constexpr int kWarmup = 2;
constexpr int kReps = 7;

}  // namespace

struct GpuBench::Impl {
  NS::SharedPtr<MTL::Device> device;
  NS::SharedPtr<MTL::CommandQueue> queue;
  NS::SharedPtr<MTL::Library> library;
  std::map<std::string, NS::SharedPtr<MTL::ComputePipelineState>> pipelines;

  // Contention-mode state.
  NS::SharedPtr<MTL::Buffer> sustained_src;
  NS::SharedPtr<MTL::Buffer> sustained_sink;
  size_t sustained_bytes = 0;

  MTL::ComputePipelineState* pipeline(const char* name) {
    auto it = pipelines.find(name);
    if (it != pipelines.end()) {
      return it->second.get();
    }
    ScopedPool pool;
    auto fn = NS::TransferPtr(
        library->newFunction(NS::String::string(name, NS::UTF8StringEncoding)));
    if (!fn) {
      std::fprintf(stderr, "kernel %s missing from roofline.metallib\n", name);
      std::abort();
    }
    NS::Error* error = nullptr;
    auto pso = NS::TransferPtr(device->newComputePipelineState(fn.get(), &error));
    if (!pso) {
      std::fprintf(stderr, "cannot build pipeline %s\n", name);
      std::abort();
    }
    return pipelines.emplace(name, pso).first->second.get();
  }

  NS::SharedPtr<MTL::Buffer> buffer(size_t bytes, bool zero = true) {
    auto buf = NS::TransferPtr(device->newBuffer(bytes, MTL::ResourceStorageModeShared));
    if (!buf) {
      std::fprintf(stderr, "cannot allocate %zu-byte Metal buffer\n", bytes);
      std::abort();
    }
    if (zero) {
      std::memset(buf->contents(), 0, bytes);  // also faults every page in before timing
    }
    return buf;
  }

  // Encodes one compute pass, waits, returns GPU execution time in seconds.
  double run(const std::function<void(MTL::ComputeCommandEncoder*)>& encode) {
    ScopedPool pool;
    auto* cb = queue->commandBuffer();
    auto* enc = cb->computeCommandEncoder();
    encode(enc);
    enc->endEncoding();
    cb->commit();
    cb->waitUntilCompleted();
    return cb->GPUEndTime() - cb->GPUStartTime();
  }

  void encode_read(MTL::ComputeCommandEncoder* enc, MTL::Buffer* src, MTL::Buffer* sink,
                   uint32_t n4, size_t threads) {
    auto* pso = pipeline("k_bw_read");
    enc->setComputePipelineState(pso);
    enc->setBuffer(src, 0, 0);
    enc->setBuffer(sink, 0, 1);
    enc->setBytes(&n4, sizeof(n4), 2);
    enc->dispatchThreads(MTL::Size(threads, 1, 1), MTL::Size(256, 1, 1));
  }
};

GpuBench::GpuBench() : impl_(std::make_unique<Impl>()) {}
GpuBench::~GpuBench() = default;

std::unique_ptr<GpuBench> GpuBench::create(const std::string& metallib_path, std::string* error) {
  ScopedPool pool;
  std::unique_ptr<GpuBench> self(new GpuBench());
  auto& d = *self->impl_;
  d.device = NS::TransferPtr(MTL::CreateSystemDefaultDevice());
  if (!d.device) {
    *error = "no Metal device";
    return nullptr;
  }
  d.queue = NS::TransferPtr(d.device->newCommandQueue());
  NS::Error* err = nullptr;
  d.library = NS::TransferPtr(d.device->newLibrary(
      NS::String::string(metallib_path.c_str(), NS::UTF8StringEncoding), &err));
  if (!d.library) {
    *error = "cannot load " + metallib_path;
    return nullptr;
  }
  return self;
}

std::string GpuBench::device_name() const {
  return impl_->device->name() != nullptr ? impl_->device->name()->utf8String() : "unknown";
}

void GpuBench::bandwidth(JsonWriter& out, size_t bytes) {
  auto& d = *impl_;
  const auto n4 = static_cast<uint32_t>(bytes / 16);
  auto src = d.buffer(bytes);
  auto dst = d.buffer(bytes);
  auto sink = d.buffer(sizeof(float) << 22);

  // Pick the grid size that streams fastest; it differs between chips with different core counts.
  size_t best_threads = 0;
  Timing read{};
  for (size_t threads : {size_t{1} << 18, size_t{1} << 20, size_t{1} << 22}) {
    const Timing t = time_runs(kWarmup, kReps, [&] {
      return d.run([&](auto* enc) { d.encode_read(enc, src.get(), sink.get(), n4, threads); });
    });
    if (best_threads == 0 || t.best < read.best) {
      read = t;
      best_threads = threads;
    }
  }
  const Timing write = time_runs(kWarmup, kReps, [&] {
    return d.run([&](auto* enc) {
      enc->setComputePipelineState(d.pipeline("k_bw_write"));
      enc->setBuffer(dst.get(), 0, 0);
      enc->setBytes(&n4, sizeof(n4), 2);
      enc->dispatchThreads(MTL::Size(best_threads, 1, 1), MTL::Size(256, 1, 1));
    });
  });
  const Timing copy = time_runs(kWarmup, kReps, [&] {
    return d.run([&](auto* enc) {
      enc->setComputePipelineState(d.pipeline("k_bw_copy"));
      enc->setBuffer(src.get(), 0, 0);
      enc->setBuffer(dst.get(), 0, 1);
      enc->setBytes(&n4, sizeof(n4), 2);
      enc->dispatchThreads(MTL::Size(best_threads, 1, 1), MTL::Size(256, 1, 1));
    });
  });

  out.begin("bandwidth");
  out.integer("buffer_bytes", bytes);
  out.integer("read_grid_threads", best_threads);
  out.rate("read", static_cast<double>(bytes), read);
  out.rate("write", static_cast<double>(bytes), write);
  out.rate("copy", 2.0 * static_cast<double>(bytes), copy);  // read + write traffic
  out.end();
}

void GpuBench::compute(JsonWriter& out) {
  auto& d = *impl_;
  constexpr size_t kThreads = size_t{1} << 20;
  constexpr uint32_t kFmaIters = 2048;
  constexpr uint32_t kMmaIters = 1024;
  constexpr size_t kMmaThreads = size_t{1} << 19;
  constexpr size_t kMmaGroups = kMmaThreads / 32;

  auto sink = d.buffer(kMmaGroups * 64 * sizeof(float) > kThreads * sizeof(float)
                           ? kMmaGroups * 64 * sizeof(float)
                           : kThreads * sizeof(float));
  auto coef32 = d.buffer(2 * sizeof(float), false);
  static_cast<float*>(coef32->contents())[0] = 0.5f;
  static_cast<float*>(coef32->contents())[1] = 1.0f;
  auto coef16 = d.buffer(2 * sizeof(__fp16), false);
  static_cast<__fp16*>(coef16->contents())[0] = static_cast<__fp16>(0.5f);
  static_cast<__fp16*>(coef16->contents())[1] = static_cast<__fp16>(1.0f);
  auto zeros = d.buffer(64 * sizeof(float));  // A operand of the MMA chains

  auto fma = [&](const char* kernel, MTL::Buffer* coef) {
    return time_runs(kWarmup, kReps, [&] {
      return d.run([&](auto* enc) {
        enc->setComputePipelineState(d.pipeline(kernel));
        enc->setBuffer(sink.get(), 0, 0);
        enc->setBuffer(coef, 0, 1);
        enc->setBytes(&kFmaIters, sizeof(kFmaIters), 2);
        enc->dispatchThreads(MTL::Size(kThreads, 1, 1), MTL::Size(256, 1, 1));
      });
    });
  };
  auto mma = [&](const char* kernel) {
    return time_runs(kWarmup, kReps, [&] {
      return d.run([&](auto* enc) {
        enc->setComputePipelineState(d.pipeline(kernel));
        enc->setBuffer(sink.get(), 0, 0);
        enc->setBuffer(zeros.get(), 0, 1);
        enc->setBytes(&kMmaIters, sizeof(kMmaIters), 2);
        enc->dispatchThreads(MTL::Size(kMmaThreads, 1, 1), MTL::Size(256, 1, 1));
      });
    });
  };

  const double fma_flops = static_cast<double>(kThreads) * kFmaIters * 64.0;
  const double mma_flops = static_cast<double>(kMmaGroups) * kMmaIters * 8.0 * 1024.0;
  out.begin("compute");
  out.rate("fma_f32", fma_flops, fma("k_fma_f32", coef32.get()));
  out.rate("fma_f16", fma_flops, fma("k_fma_f16", coef16.get()));
  out.rate("mma_f32", mma_flops, mma("k_mma_f32"));
  out.rate("mma_f16", mma_flops, mma("k_mma_f16"));
  out.end();
}

void GpuBench::sync(JsonWriter& out) {
  auto& d = *impl_;
  constexpr int kIters = 200;

  // 1. Empty command buffer: commit -> completed, as seen from the CPU.
  const Timing empty = time_runs(10, kIters, [&] {
    ScopedPool pool;
    const double t0 = now_seconds();
    auto* cb = d.queue->commandBuffer();
    cb->commit();
    cb->waitUntilCompleted();
    return now_seconds() - t0;
  });

  // 2. Smallest real dispatch (one threadgroup) round trip.
  auto tiny = d.buffer(4096);
  const uint32_t one = 1;
  const Timing dispatch = time_runs(10, kIters, [&] {
    ScopedPool pool;
    const double t0 = now_seconds();
    auto* cb = d.queue->commandBuffer();
    auto* enc = cb->computeCommandEncoder();
    enc->setComputePipelineState(d.pipeline("k_bw_write"));
    enc->setBuffer(tiny.get(), 0, 0);
    enc->setBytes(&one, sizeof(one), 2);
    enc->dispatchThreads(MTL::Size(32, 1, 1), MTL::Size(32, 1, 1));
    enc->endEncoding();
    cb->commit();
    cb->waitUntilCompleted();
    return now_seconds() - t0;
  });

  // 3. MTLSharedEvent ping-pong: the GPU is already parked on a wait; the CPU signals, the GPU
  //    signals back, the CPU spins on signaledValue. This is the per-hop cost the Scheduler pays
  //    for every cross-unit dependency.
  auto event = NS::TransferPtr(d.device->newSharedEvent());
  uint64_t value = 0;
  const Timing pingpong = time_runs(10, kIters, [&] {
    ScopedPool pool;
    auto* cb = d.queue->commandBuffer();
    cb->encodeWait(event.get(), value + 1);
    cb->encodeSignalEvent(event.get(), value + 2);
    cb->commit();
    // A command buffer parked on an event wait does not report Scheduled, so just give the GPU
    // ample time to reach the wait before starting the clock.
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const double t0 = now_seconds();
    event->setSignaledValue(value + 1);
    while (event->signaledValue() < value + 2) {
      if (now_seconds() - t0 > 1.0) {
        std::fprintf(stderr, "shared-event ping-pong timed out\n");
        std::abort();
      }
    }
    const double dt = now_seconds() - t0;
    cb->waitUntilCompleted();
    value += 2;
    return dt;
  });

  out.begin("sync");
  out.number("empty_cb_roundtrip_s", empty.median);
  out.number("dispatch_roundtrip_s", dispatch.median);
  out.number("shared_event_pingpong_s", pingpong.median);
  out.number("shared_event_pingpong_best_s", pingpong.best);
  out.end();
}

void GpuBench::prepare_sustained_read(size_t bytes) {
  auto& d = *impl_;
  d.sustained_bytes = bytes;
  d.sustained_src = d.buffer(bytes);
  d.sustained_sink = d.buffer(sizeof(float) << 20);
  // Warm the pipeline so its compile time is not inside the measurement window.
  d.run([&](auto* enc) {
    d.encode_read(enc, d.sustained_src.get(), d.sustained_sink.get(),
                  static_cast<uint32_t>(bytes / 16), size_t{1} << 20);
  });
}

double GpuBench::sustained_read(const std::atomic<bool>& stop) {
  auto& d = *impl_;
  const auto n4 = static_cast<uint32_t>(d.sustained_bytes / 16);
  std::deque<MTL::CommandBuffer*> in_flight;
  uint64_t passes = 0;
  const double t0 = now_seconds();
  auto retire = [&] {
    in_flight.front()->waitUntilCompleted();
    in_flight.front()->release();
    in_flight.pop_front();
    ++passes;
  };
  while (!stop.load(std::memory_order_relaxed)) {
    ScopedPool pool;
    auto* cb = d.queue->commandBuffer();
    cb->retain();
    auto* enc = cb->computeCommandEncoder();
    d.encode_read(enc, d.sustained_src.get(), d.sustained_sink.get(), n4, size_t{1} << 20);
    enc->endEncoding();
    cb->commit();
    in_flight.push_back(cb);
    if (in_flight.size() >= 2) {
      retire();
    }
  }
  while (!in_flight.empty()) {
    retire();
  }
  const double elapsed = now_seconds() - t0;
  return static_cast<double>(passes) * static_cast<double>(d.sustained_bytes) / elapsed;
}

}  // namespace roofline
