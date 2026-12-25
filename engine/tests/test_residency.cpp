#include <atomic>
#include <chrono>
#include <memory>
#include <thread>

#include "backends/metal/metal_device.hpp"
#include "backends/metal/residency.hpp"
#include "test_harness.hpp"

using sydrix::backends::metal::MetalDevice;
using sydrix::backends::metal::ResidencyKeeper;

namespace {

bool becomes(const ResidencyKeeper& keeper, bool holding, double seconds) {
  const auto step = std::chrono::milliseconds(10);
  for (double t = 0.0; t < seconds; t += 0.01) {
    if (keeper.holding() == holding) {
      return true;
    }
    std::this_thread::sleep_for(step);
  }
  return keeper.holding() == holding;
}

}  // namespace

TEST_CASE("residency: holds after a use, for as long as asked, and yields under pressure") {
  auto made = MetalDevice::create("");
  if (!made.is_ok()) {
    SKIP("no Metal device");
  }
  const std::unique_ptr<MetalDevice> gpu(made.value());
  auto buffer = gpu->new_buffer(1 << 20);
  REQUIRE(buffer.is_ok());
  MTL::Buffer* const held[] = {buffer.value().get()};
  CHECK(ResidencyKeeper::create(*gpu, held, 0.0, {}) == nullptr);

  std::atomic<bool> pressing{false};
  auto keeper = ResidencyKeeper::create(*gpu, held, 1.5, [&] { return pressing.load(); });
  if (keeper == nullptr) {
    SKIP("no residency sets before macOS 15");
  }
  CHECK(!keeper->holding());  // not before the first use
  keeper->used();
  CHECK(becomes(*keeper, true, 1.0));
  CHECK(becomes(*keeper, false, 4.0));  // 1.5 s are over

  keeper->used();
  CHECK(becomes(*keeper, true, 1.0));
  pressing = true;
  CHECK(becomes(*keeper, false, 3.0));
  keeper->used();  // still pressing: does not take it back
  CHECK(!becomes(*keeper, true, 0.3));
  pressing = false;
  keeper->used();
  CHECK(becomes(*keeper, true, 1.0));
}
