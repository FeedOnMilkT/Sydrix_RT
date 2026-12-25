#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <thread>

#include "backends/metal/metal_device.hpp"

namespace sydrix::backends::metal {

// Keeps buffers wired while the GPU is idle. macOS lets go of what the GPU has not touched for
// about 10 s, and the next command buffer then waits until all of it is wired again: 1 to 2.5 s for
// 7.5 GiB on a tight M2 Pro, which is a pause for a tool call in the middle of a conversation.
//
// Works on a thread of its own, the only one that touches the residency set (its methods are not
// thread-safe).
class ResidencyKeeper {
 public:
  // Asked about once a second and before every new hold: true makes the keeper let go until the
  // next used().
  using YieldFn = std::function<bool()>;

  // Holds `buffers` for `keep_seconds` after each used(). Null when there is nothing to do: no time
  // to keep it for, or a macOS before 15, which has no residency sets.
  static std::unique_ptr<ResidencyKeeper> create(MetalDevice& gpu,
                                                 std::span<MTL::Buffer* const> buffers,
                                                 double keep_seconds, YieldFn must_yield);
  ~ResidencyKeeper();
  ResidencyKeeper(const ResidencyKeeper&) = delete;
  ResidencyKeeper& operator=(const ResidencyKeeper&) = delete;

  // The GPU has just used the buffers. Cheap enough for every decode step.
  void used();
  [[nodiscard]] bool holding() const { return holding_.load(std::memory_order_acquire); }

 private:
  ResidencyKeeper(NS::SharedPtr<MTL::ResidencySet> set, double keep_seconds, YieldFn must_yield);
  void run();

  const NS::SharedPtr<MTL::ResidencySet> set_;
  const double keep_seconds_;
  const YieldFn must_yield_;
  std::atomic<double> until_{0.0};
  std::atomic<bool> asleep_{false};
  std::atomic<bool> holding_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::thread thread_;
};

}  // namespace sydrix::backends::metal
