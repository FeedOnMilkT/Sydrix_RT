cat > ring_buffer.hpp <<'EOF'
#pragma once

#include <cstddef>
#include <memory>
#include <new>
#include <optional>
#include <utility>

template <typename T, std::size_t N>
class RingBuffer {
 public:
  RingBuffer() = default;
  RingBuffer(const RingBuffer&) = delete;
  RingBuffer& operator=(const RingBuffer&) = delete;
  ~RingBuffer() {
    while (pop()) {
    }
  }

  bool push(T value) {
    if (full()) return false;
    std::construct_at(slot((head_ + size_) % N), std::move(value));
    ++size_;
    return true;
  }

  std::optional<T> pop() {
    if (empty()) return std::nullopt;
    T* front = slot(head_);
    std::optional<T> out(std::move(*front));
    std::destroy_at(front);
    head_ = (head_ + 1) % N;
    --size_;
    return out;
  }

  std::size_t size() const { return size_; }
  bool empty() const { return size_ == 0; }
  bool full() const { return size_ == N; }

 private:
  T* slot(std::size_t i) { return std::launder(reinterpret_cast<T*>(raw_ + i * sizeof(T))); }

  alignas(T) std::byte raw_[N * sizeof(T)];
  std::size_t head_ = 0;
  std::size_t size_ = 0;
};
EOF
