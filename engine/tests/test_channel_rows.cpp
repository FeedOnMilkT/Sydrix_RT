// The hand-over between rows per token (f32) and rows per channel (f16): every value arrives, and
// nothing outside [tokens, channels] is written, whatever the sizes.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include "backends/metal/command_stream.hpp"
#include "backends/metal/kernels.hpp"
#include "backends/metal/ops.hpp"
#include "test_harness.hpp"

using sydrix::backends::metal::BufView;
using sydrix::backends::metal::CommandStream;
using sydrix::backends::metal::Kernels;
using sydrix::backends::metal::MetalDevice;
using sydrix::backends::metal::MetalOps;

namespace {

using Half = _Float16;

struct Sizes {
  uint32_t tokens;
  uint32_t channels;
  uint32_t stride;    // of the rows per channel, >= tokens
  uint32_t x_stride;  // of the rows per token, >= channels
};

constexpr uint32_t kGuardRows = 5;
constexpr float kSentinel = -4096.0F;

// Whole numbers that f16 holds exactly; neighbours in both directions differ.
float value_at(uint32_t t, uint32_t c) {
  return static_cast<float>((t * 131 + c * 7) % 2048) - 1024.0F;
}

}  // namespace

TEST_CASE("channel rows: all values, and none outside, at sizes that are no multiples of 4") {
  auto made = MetalDevice::create(SYDRIX_TEST_METALLIB);
  if (!made.is_ok()) {
    SKIP("no Metal device");
  }
  const std::unique_ptr<MetalDevice> gpu(made.value());
  auto kernels = Kernels::load(*gpu, {.any_dtype = true});
  REQUIRE(kernels.is_ok());

  constexpr std::array<Sizes, 8> kSizes = {{{1, 1, 1, 1},
                                            {3, 5, 32, 9},
                                            {4, 4, 4, 4},
                                            {4, 4, 32, 11},
                                            {130, 67, 160, 70},
                                            {129, 128, 256, 191},
                                            {131, 258, 131, 258},
                                            {256, 200, 256, 333}}};
  for (const Sizes& s : kSizes) {
    const size_t x_cells = static_cast<size_t>(s.tokens + kGuardRows) * s.x_stride;
    const size_t y_cells = static_cast<size_t>(s.channels + kGuardRows) * s.stride;
    auto xbuf = gpu->new_buffer(x_cells * sizeof(float)).value();
    auto ybuf = gpu->new_buffer(y_cells * sizeof(Half)).value();
    auto* x = static_cast<float*>(xbuf->contents());
    auto* y = static_cast<Half*>(ybuf->contents());
    const auto inside_x = [&](size_t i) {
      return i / s.x_stride < s.tokens && i % s.x_stride < s.channels;
    };
    const auto inside_y = [&](size_t i) {
      return i / s.stride < s.channels && i % s.stride < s.tokens;
    };

    // Tokens to channels.
    for (size_t i = 0; i < x_cells; ++i) {
      x[i] = value_at(static_cast<uint32_t>(i / s.x_stride), static_cast<uint32_t>(i % s.x_stride));
    }
    std::fill_n(y, y_cells, static_cast<Half>(kSentinel));
    if (s.x_stride == s.channels) {  // to_channel_rows() reads dense rows
      CommandStream stream(gpu->queue());
      MetalOps ops(stream, kernels.value(), nullptr);
      ops.to_channel_rows(BufView{xbuf.get()}, BufView{ybuf.get()}, s.tokens, s.channels, s.stride);
      REQUIRE(stream.sync().is_ok());
      size_t wrong = 0;
      for (size_t i = 0; i < y_cells; ++i) {
        const float want = inside_y(i) ? value_at(static_cast<uint32_t>(i % s.stride),
                                                  static_cast<uint32_t>(i / s.stride))
                                       : kSentinel;
        wrong += static_cast<float>(y[i]) != want ? 1 : 0;
      }
      CHECK(wrong == 0);
    }

    // Channels to tokens.
    for (size_t i = 0; i < y_cells; ++i) {
      y[i] = static_cast<Half>(
          value_at(static_cast<uint32_t>(i % s.stride), static_cast<uint32_t>(i / s.stride)));
    }
    std::fill_n(x, x_cells, kSentinel);
    {
      CommandStream stream(gpu->queue());
      MetalOps ops(stream, kernels.value(), nullptr);
      ops.from_channel_rows(BufView{xbuf.get()}, BufView{ybuf.get()}, s.tokens, s.channels,
                            s.stride, s.x_stride);
      REQUIRE(stream.sync().is_ok());
    }
    size_t wrong = 0;
    for (size_t i = 0; i < x_cells; ++i) {
      const float want = inside_x(i) ? value_at(static_cast<uint32_t>(i / s.x_stride),
                                                static_cast<uint32_t>(i % s.x_stride))
                                     : kSentinel;
      wrong += x[i] != want ? 1 : 0;
    }
    CHECK(wrong == 0);

    // The same, added to what is there.
    if (s.x_stride == s.channels) {
      CommandStream stream(gpu->queue());
      MetalOps ops(stream, kernels.value(), nullptr);
      ops.add_channel_rows(BufView{xbuf.get()}, BufView{ybuf.get()}, s.tokens, s.channels,
                           s.stride);
      REQUIRE(stream.sync().is_ok());
      wrong = 0;
      for (size_t i = 0; i < x_cells; ++i) {
        const float want = inside_x(i) ? 2 * value_at(static_cast<uint32_t>(i / s.x_stride),
                                                      static_cast<uint32_t>(i % s.x_stride))
                                       : kSentinel;
        wrong += x[i] != want ? 1 : 0;
      }
      CHECK(wrong == 0);
    }
  }
}
