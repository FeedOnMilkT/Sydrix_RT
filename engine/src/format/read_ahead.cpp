#include "format/read_ahead.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <utility>

namespace sydrix::format {

namespace {
constexpr uint64_t kStep = 64ULL << 20;  // some 20 ms of a fast disk
}

ReadAhead::ReadAhead(const std::filesystem::path& path, uint64_t bytes, StopFn must_stop)
    : must_stop_(std::move(must_stop)) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    finished_.store(true, std::memory_order_release);
    return;
  }
  thread_ = std::thread([this, fd, bytes] { run(fd, bytes); });
}

ReadAhead::~ReadAhead() {
  stop_.store(true, std::memory_order_relaxed);
  if (thread_.joinable()) {
    thread_.join();
  }
}

void ReadAhead::run(int fd, uint64_t bytes) {
  for (uint64_t at = 0; at < bytes; at += kStep) {
    if (stop_.load(std::memory_order_relaxed) || (must_stop_ && must_stop_())) {
      break;
    }
    const uint64_t n = std::min(kStep, bytes - at);
    // Pages that are in the cache already cost next to nothing.
    radvisory advice{static_cast<off_t>(at), static_cast<int>(n)};
    if (::fcntl(fd, F_RDADVISE, &advice) != 0) {
      break;
    }
    done_.store(at + n, std::memory_order_relaxed);
  }
  ::close(fd);
  finished_.store(true, std::memory_order_release);
}

}  // namespace sydrix::format
