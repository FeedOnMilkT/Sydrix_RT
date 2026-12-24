#pragma once

#include <cstdint>

#include "backends/metal/buf_view.hpp"

namespace sydrix::blocks {

// Cuts the scratch of a Block invocation into regions, one after another. A Block describes its
// regions once, in a function that takes a Regions: with the real scratch the function gives the
// views that encode() uses, with none (a default Regions) it only counts, which gives
// Block::scratch_bytes() from the very same code.
class Regions {
 public:
  // Every region starts at a multiple of this, as Metal wants buffer offsets to.
  static constexpr uint64_t kAlign = 256;

  Regions() = default;
  explicit Regions(backends::metal::BufView base) : base_(base) {}

  // The next region of `bytes`.
  backends::metal::BufView take(uint64_t bytes) {
    const backends::metal::BufView v = base_.bytes_at(taken_);
    taken_ += (bytes + kAlign - 1) / kAlign * kAlign;
    return v;
  }
  // The next region of `elements` f32 values.
  backends::metal::BufView take_f32(uint64_t elements) { return take(elements * sizeof(float)); }

  // What has been taken so far, the alignment included.
  [[nodiscard]] uint64_t bytes() const { return taken_; }

 private:
  backends::metal::BufView base_;
  uint64_t taken_ = 0;
};

// The bytes that `layout`, a function of a Regions, takes: Block::scratch_bytes() from the function
// that encode() cuts its views with.
template <typename Layout>
[[nodiscard]] uint64_t counted_bytes(const Layout& layout) {
  Regions counted;
  static_cast<void>(layout(counted));
  return counted.bytes();
}

}  // namespace sydrix::blocks
