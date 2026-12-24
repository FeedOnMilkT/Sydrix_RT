#pragma once

#include <Metal/Metal.hpp>
#include <cstdint>

namespace sydrix::backends::metal {

// A position inside a Metal buffer. Offsets are bytes; f32_at() steps in f32 elements, so call
// sites never mix the two.
struct BufView {
  MTL::Buffer* buf = nullptr;
  uint64_t offset = 0;

  [[nodiscard]] BufView f32_at(uint64_t elements) const {
    return {buf, offset + elements * sizeof(float)};
  }
  [[nodiscard]] BufView bytes_at(uint64_t bytes) const { return {buf, offset + bytes}; }
};

}  // namespace sydrix::backends::metal
