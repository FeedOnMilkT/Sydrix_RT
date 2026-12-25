#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "backends/metal/buf_view.hpp"
#include "backends/metal/metal_device.hpp"

namespace sydrix::backends::metal {

// Mapped weights as several Metal buffers side by side, each around a part of the same memory.
// Nothing is copied. A command buffer then names only the parts that it reads. With the 7.5 GiB of
// Mellum in a single buffer, some builds of the engine spent 3.5 ms of kernel time and 20 MB of CPU
// reads on every submission and others next to none, with no difference in what they submit; in
// views all of them are fast (ADR-007).
class WeightViews {
 public:
  // 256 MiB to 1 GiB measure the same; at 64 MiB the many buffers cost time again.
  static constexpr uint64_t kViewBytes = 1ULL << 30;

  // `data` is page-aligned and holds `bytes`, whole pages, which outlive the views. A view may
  // begin only at one of `starts` (ascending offsets of the tensors), so that every tensor lies in
  // one view; it is larger than `view_bytes` only for a tensor that is. What comes before the
  // first start has a view of its own: an absent weight has offset 0 and is bound but never read,
  // which must not name any weights.
  static Result<std::unique_ptr<WeightViews>> create(MetalDevice& gpu, const void* data,
                                                     uint64_t bytes,
                                                     std::span<const uint64_t> starts,
                                                     uint64_t view_bytes = kViewBytes);

  struct View {
    uint64_t begin = 0;  // offset of its first byte, on a page boundary
    MTL::Buffer* buffer = nullptr;
  };
  [[nodiscard]] std::span<const View> views() const { return views_; }
  [[nodiscard]] std::span<MTL::Buffer* const> buffers() const { return raw_; }

 private:
  WeightViews() = default;
  std::vector<NS::SharedPtr<MTL::Buffer>> owned_;
  std::vector<MTL::Buffer*> raw_;  // owned_[i].get()
  std::vector<View> views_;        // ascending
};

// Where an op finds the weights: in one buffer or in views. Does not own them.
class WeightSource {
 public:
  WeightSource(MTL::Buffer* whole) : whole_(whole) {}  // NOLINT(google-explicit-constructor)
  WeightSource(const WeightViews& views)               // NOLINT(google-explicit-constructor)
      : views_(views.views()) {}

  // The weights from `offset` to the end of the tensor that it lies in.
  [[nodiscard]] BufView at(uint64_t offset) const;

 private:
  MTL::Buffer* whole_ = nullptr;
  std::span<const WeightViews::View> views_;
};

}  // namespace sydrix::backends::metal
