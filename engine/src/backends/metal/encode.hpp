#pragma once

#include <cstdint>

#include "backends/metal/buf_view.hpp"
#include "backends/metal/op_encoder.hpp"

// What the source files of MetalOps share.
namespace sydrix::backends::metal {

inline constexpr uint32_t kSimdWidth = 32;

inline uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

inline void set(OpEncoder* enc, BufView v, NS::UInteger index) {
  enc->setBuffer(v.buf, v.offset, index);
}

template <typename P>
void set_params(OpEncoder* enc, const P& params, NS::UInteger index) {
  enc->setBytes(&params, sizeof(P), index);
}

}  // namespace sydrix::backends::metal
