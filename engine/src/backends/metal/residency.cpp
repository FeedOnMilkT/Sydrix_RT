#include "backends/metal/residency.hpp"

#include <chrono>
#include <utility>

#include "core/clock.hpp"
#include "core/log.hpp"

namespace sydrix::backends::metal {

namespace {

// Far below the 10 s after which macOS lets go, and rare enough to cost nothing.
constexpr std::chrono::milliseconds kInterval{1000};

}  // namespace

std::unique_ptr<ResidencyKeeper> ResidencyKeeper::create(MetalDevice& gpu,
                                                         std::span<MTL::Buffer* const> buffers,
                                                         double keep_seconds, YieldFn must_yield) {
  if (keep_seconds <= 0.0) {
    return nullptr;
  }
  if (__builtin_available(macOS 15.0, *)) {
    AutoreleaseScope pool;
    auto desc = NS::TransferPtr(MTL::ResidencySetDescriptor::alloc()->init());
    desc->setInitialCapacity(buffers.size());
    NS::Error* error = nullptr;
    auto set = NS::TransferPtr(gpu.device()->newResidencySet(desc.get(), &error));
    if (!set) {  // the model works without, only slower after a pause
      log::warn("no residency set: the first tokens after a pause will be slow");
      return nullptr;
    }
    for (auto* buffer : buffers) {
      set->addAllocation(buffer);
    }
    set->commit();
    return std::unique_ptr<ResidencyKeeper>(
        new ResidencyKeeper(std::move(set), keep_seconds, std::move(must_yield)));
  }
  return nullptr;
}

ResidencyKeeper::ResidencyKeeper(NS::SharedPtr<MTL::ResidencySet> set, double keep_seconds,
                                 YieldFn must_yield)
    : set_(std::move(set)), keep_seconds_(keep_seconds), must_yield_(std::move(must_yield)) {
  thread_ = std::thread([this] { run(); });
}

ResidencyKeeper::~ResidencyKeeper() {
  {
    std::lock_guard lock(mu_);
    stop_ = true;
  }
  cv_.notify_one();
  thread_.join();
}

void ResidencyKeeper::used() {
  // Both sequentially consistent: either run() sees the new time or this sees it asleep.
  until_.store(core::monotonic_seconds() + keep_seconds_);
  if (asleep_.load()) {
    {
      std::lock_guard lock(mu_);
    }  // it is past its check and really waits
    cv_.notify_one();
  }
}

void ResidencyKeeper::run() {
  std::unique_lock lock(mu_);
  while (!stop_) {
    asleep_.store(true);
    cv_.wait(lock, [this] { return stop_ || core::monotonic_seconds() < until_.load(); });
    asleep_.store(false);
    while (!stop_ && core::monotonic_seconds() < until_.load()) {
      if (must_yield_ && must_yield_()) {
        until_.store(0.0);
        break;
      }
      lock.unlock();
      {
        AutoreleaseScope pool;
        set_->requestResidency();
      }
      holding_.store(true, std::memory_order_release);
      lock.lock();
      cv_.wait_for(lock, kInterval, [this] { return stop_; });
    }
    if (holding_.exchange(false)) {
      AutoreleaseScope pool;
      set_->endResidency();
    }
  }
}

}  // namespace sydrix::backends::metal
