#include "backends/metal/weight_views.hpp"

#include <unistd.h>

#include <algorithm>
#include <utility>

namespace sydrix::backends::metal {

Result<std::unique_ptr<WeightViews>> WeightViews::create(MetalDevice& gpu, const void* data,
                                                         uint64_t bytes,
                                                         std::span<const uint64_t> starts,
                                                         uint64_t view_bytes) {
  std::vector<uint64_t> cuts = {0};
  for (size_t i = 0; i < starts.size() && starts[i] < bytes; ++i) {
    const uint64_t end = i + 1 < starts.size() ? std::min(starts[i + 1], bytes) : bytes;
    const bool first = i == 0;
    if (starts[i] > cuts.back() && (first || end - cuts.back() > view_bytes)) {
      cuts.push_back(starts[i]);
    }
  }

  // Neighbours share the page that a cut lies in.
  const auto page = static_cast<uint64_t>(::getpagesize());
  std::unique_ptr<WeightViews> made(new WeightViews());
  for (size_t i = 0; i < cuts.size(); ++i) {
    const uint64_t begin = cuts[i] / page * page;
    const uint64_t end = i + 1 < cuts.size() ? (cuts[i + 1] + page - 1) / page * page : bytes;
    auto wrapped = gpu.wrap_host_memory(static_cast<const uint8_t*>(data) + begin, end - begin);
    if (!wrapped.is_ok()) {
      return wrapped.status();
    }
    made->owned_.push_back(std::move(wrapped.value()));
    made->raw_.push_back(made->owned_.back().get());
    made->views_.push_back({begin, made->raw_.back()});
  }
  return made;
}

BufView WeightSource::at(uint64_t offset) const {
  if (views_.empty()) {
    return {whole_, offset};
  }
  // The last view that begins at or before `offset`. In a page that two views share it is the
  // later one, which holds the rest of an earlier tensor as well.
  const auto next = std::upper_bound(
      views_.begin(), views_.end(), offset,
      [](uint64_t value, const WeightViews::View& view) { return value < view.begin; });
  const auto& view = *(next - 1);
  return {view.buffer, offset - view.begin};
}

}  // namespace sydrix::backends::metal
