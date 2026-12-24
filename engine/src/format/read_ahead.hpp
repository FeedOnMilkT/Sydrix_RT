#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <thread>

namespace sydrix::format {

// Brings the first bytes of a file into the page cache, in file order, on a thread of its own. The
// GPU's own faults read a mapped file page by page, at a third of the speed of the disk. Only the
// cache grows, which the system takes back whenever it wants: nothing is locked. An optimization
// alone, so that no failure is reported.
class ReadAhead {
 public:
  using StopFn = std::function<bool()>;
  // Ends early, for good, once `must_stop` says so.
  ReadAhead(const std::filesystem::path& path, uint64_t bytes, StopFn must_stop);
  ~ReadAhead();  // waits for one step at most
  ReadAhead(const ReadAhead&) = delete;
  ReadAhead& operator=(const ReadAhead&) = delete;

  [[nodiscard]] bool finished() const { return finished_.load(std::memory_order_acquire); }
  // How far it has come.
  [[nodiscard]] uint64_t bytes() const { return done_.load(std::memory_order_relaxed); }

 private:
  void run(int fd, uint64_t bytes);

  const StopFn must_stop_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> finished_{false};
  std::atomic<uint64_t> done_{0};
  std::thread thread_;
};

}  // namespace sydrix::format
