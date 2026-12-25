#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

#include "backends/metal/weight_views.hpp"
#include "test_harness.hpp"

using sydrix::backends::metal::MetalDevice;
using sydrix::backends::metal::WeightSource;
using sydrix::backends::metal::WeightViews;

namespace {

struct Mapping {
  explicit Mapping(uint64_t n)
      : bytes(n),
        data(static_cast<uint8_t*>(
            mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0))) {}
  ~Mapping() { munmap(data, bytes); }
  Mapping(const Mapping&) = delete;
  Mapping& operator=(const Mapping&) = delete;
  uint64_t bytes;
  uint8_t* data;
};

}  // namespace

TEST_CASE("weight views: every tensor lies in one view, at its own address") {
  auto made = MetalDevice::create("");
  if (!made.is_ok()) {
    SKIP("no Metal device");
  }
  const std::unique_ptr<MetalDevice> gpu(made.value());
  const auto page = static_cast<uint64_t>(getpagesize());
  const Mapping map(40 * page);
  REQUIRE(map.data != MAP_FAILED);

  // A header of two pages, then tensors that begin and end inside pages; the fourth is larger
  // than a view, and the last begins after the mapping ends (a layer of another stage).
  const std::vector<uint64_t> starts = {2 * page,        3 * page + 256,  3 * page + 512,
                                        9 * page + 1024, 30 * page + 768, 31 * page,
                                        44 * page};
  const uint64_t limit = 8 * page;
  auto created = WeightViews::create(*gpu, map.data, map.bytes, starts, limit);
  REQUIRE(created.is_ok());
  const WeightViews& views = *created.value();
  const WeightSource source(views);

  for (size_t i = 0; i + 1 < starts.size(); ++i) {
    const uint64_t end = std::min(starts[i + 1], map.bytes);
    for (const uint64_t offset : {starts[i], (starts[i] + end) / 2 / 256 * 256, end - 256}) {
      const auto at = source.at(offset);
      REQUIRE(at.buf != nullptr);
      CHECK(static_cast<const uint8_t*>(at.buf->contents()) + at.offset == map.data + offset);
      CHECK(at.offset + (end - offset) <= at.buf->length());
    }
  }

  // An absent weight (offset 0) names the header and nothing else.
  CHECK(source.at(0).buf->length() == 2 * page);
  // Nothing is mapped twice but the pages in which a cut lies, and only the big tensor is over.
  uint64_t total = 0;
  size_t over = 0;
  for (const auto& view : views.views()) {
    total += view.buffer->length();
    over += view.buffer->length() > limit + page ? 1 : 0;
  }
  CHECK(total <= map.bytes + (views.views().size() - 1) * page);
  CHECK(over == 1);
  CHECK(views.views().size() >= 4);
}

TEST_CASE("weight views: a single buffer serves as well") {
  auto* buffer = reinterpret_cast<MTL::Buffer*>(uintptr_t{64});  // never touched
  const auto at = WeightSource(buffer).at(4096);
  CHECK(at.buf == buffer);
  CHECK(at.offset == 4096);
}
