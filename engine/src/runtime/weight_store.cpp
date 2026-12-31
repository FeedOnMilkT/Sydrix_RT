#include "runtime/weight_store.hpp"

#include <utility>
#include <vector>

#include "core/clock.hpp"
#include "core/xxh64.hpp"

namespace sydrix::runtime {

namespace {

// Of the tensors that end before `end`, an offset in the file.
Status verify_checksums(const format::SdxHeader& header, const format::MappedFile& file,
                        uint64_t end) {
  for (const auto& t : header.tensors) {
    if (header.file.data_offset + t.offset + t.bytes > end) {
      continue;
    }
    const uint8_t* p = file.data() + header.file.data_offset + t.offset;
    const auto got = core::xxh64_hex(core::xxh64(p, t.bytes));
    if (got != t.xxh64) {
      return {Code::kFormat,
              "checksum mismatch for tensor \"" + t.name + "\": " + got + " != " + t.xxh64};
    }
  }
  return Status::ok();
}

}  // namespace

Result<std::unique_ptr<WeightStore>> WeightStore::open(backends::metal::MetalDevice& gpu,
                                                       const std::filesystem::path& path,
                                                       const format::SdxHeader& header,
                                                       uint64_t weights_end,
                                                       resource::Reservation reservation,
                                                       const Options& options) {
  std::unique_ptr<WeightStore> store(new WeightStore(std::move(reservation), options));
  auto file = format::MappedFile::open(path, weights_end);
  if (!file.is_ok()) {
    return file.status();
  }
  store->file_ = std::move(file.value());
  if (store->file_->size() != header.file.file_bytes) {
    return Status(Code::kIo, path.string() + " changed while loading");
  }
  if (options.verify_checksums) {
    if (auto st = verify_checksums(header, *store->file_, weights_end); !st.is_ok()) {
      return st;
    }
  }
  format::ReadAhead::StopFn stop = options.throttled;
  if (!stop) {
    stop = [] { return false; };
  }
  store->read_ahead_ = std::make_unique<format::ReadAhead>(path, weights_end, std::move(stop));
  std::vector<uint64_t> starts;
  starts.reserve(header.tensors.size());
  for (const auto& t : header.tensors) {
    starts.push_back(header.file.data_offset + t.offset);
  }
  auto views = backends::metal::WeightViews::create(gpu, store->file_->data(),
                                                    store->file_->mapped_size(), starts);
  if (!views.is_ok()) {
    return views.status();
  }
  store->views_ = std::move(views.value());
  WeightStore* self = store.get();
  store->keeper_ =
      backends::metal::ResidencyKeeper::create(gpu, store->views_->buffers(), options.keep_seconds,
                                               [self] { return self->yield_under_pressure(); });
  return store;
}

double WeightStore::now() const { return clock_ ? clock_() : core::monotonic_seconds(); }

void WeightStore::used() {
  const double t = now();
  last_used_.store(t, std::memory_order_relaxed);
  if (keeper_ != nullptr) {
    // While it is letting go under pressure the system takes the memory back after its own 9 s; a
    // keeper woken now would only let go again.
    if (yielded_.load(std::memory_order_relaxed) && throttled_ && !throttled_()) {
      yielded_.store(false, std::memory_order_relaxed);
    }
    if (!yielded_.load(std::memory_order_relaxed)) {
      reservation_.mark_taken(t + keep_seconds_);
      keeper_->used();
      // The keeper may let go at any time, also since the mark above, which would then hide its
      // own. Either it is seen here, or its mark is still to come: the last one is the short one.
      if (!yielded_.load(std::memory_order_relaxed)) {
        return;
      }
    }
  }
  reservation_.mark_taken(t + kLetGoSeconds);
}

bool WeightStore::yield_under_pressure() {
  if (!throttled_ || !throttled_()) {
    return false;
  }
  yielded_.store(true, std::memory_order_relaxed);
  reservation_.mark_taken(last_used_.load(std::memory_order_relaxed) + kLetGoSeconds);
  return true;
}

}  // namespace sydrix::runtime
