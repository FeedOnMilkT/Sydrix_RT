#include "runtime/model.hpp"

#include <algorithm>
#include <optional>
#include <utility>

#include "core/clock.hpp"
#include "core/home.hpp"
#include "core/log.hpp"
#include "core/xxh64.hpp"
#include "format/sdx_file.hpp"
#include "runtime/state_pool.hpp"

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

// Longest wait for the system to reclaim the memory of the previous GPU slot holder. The watchdog
// may have seen that memory in use, and then refuses growth for a while.
constexpr double kReclaimSettleSeconds = 8.0;
static_assert(kReclaimSettleSeconds > resource::WatchdogConfig{}.hysteresis_seconds + 1.0);

constexpr double kPressureSettleSeconds = 3.0;

// Where the Neural Engine graphs that `options` asks for would be; empty: nowhere.
std::filesystem::path ane_dir(const Runtime& runtime, const std::filesystem::path& path,
                              const format::SdxHeader& header, const LoadOptions& options) {
  if (options.ane_weight_bits == 0 || (runtime.device_info().available_units & kUnitAne) == 0) {
    return {};
  }
  auto dir = options.calib_dir;
  if (dir.empty()) {
    const auto home = core::sydrix_home();
    if (home.empty()) {
      return {};
    }
    dir = home / "calib" / chip_id() / header.model_id;
  }
  return dir / "ane" / path.stem();
}

}  // namespace

Result<std::unique_ptr<Model>> Model::load(Runtime& runtime, const std::filesystem::path& path,
                                           const LoadOptions& options) {
  auto* gpu = runtime.gpu();
  if (gpu == nullptr) {
    return Status(Code::kUnsupported, "the GPU unit is required to run models (P1 plan)");
  }
  auto header = format::read_sdx_header(path);
  if (!header.is_ok()) {
    return header.status();
  }
  const auto graphs = ane_dir(runtime, path, header.value(), options);
  std::optional<ProductsArtifact> products;
  std::optional<OffloadArtifact> split;
  if (!graphs.empty()) {
    products = find_products(graphs, options.ane_weight_bits, options.ane_frameworks);
    if (!products) {
      split = find_offload(graphs, options.ane_weight_bits, header.value(), options.ane_frameworks);
    }
  }
  auto plan = build_execution_plan(header.value(), split ? &split->manifest : nullptr);
  if (!plan.is_ok() && split) {
    log::warn("not using the Neural Engine graphs in " + split->dir.string() + ": " +
              plan.status().message());
    split.reset();
    plan = build_execution_plan(header.value());
  }
  if (!plan.is_ok()) {
    return plan.status();
  }

  std::unique_ptr<Model> model(new Model(runtime));
  model->plan_ = std::move(plan.value());
  if (products) {
    for (const auto& set : products->manifest.sets) {
      model->plan_.prefill_rows = std::max(model->plan_.prefill_rows, set.tokens);
    }
  }
  model->products_found_ = std::move(products);
  model->model_id_ = header.value().model_id;
  model->weight_bytes_ = model->plan_.weights_end - header.value().file.data_offset;

  // Acquire the machine-wide GPU heavy-task slot before mapping weights (ADR-007 ⑥).
  auto slot = runtime.coordinator().acquire_gpu_slot(runtime.memory_wait_seconds());
  if (!slot.is_ok()) {
    return slot.status();
  }
  model->gpu_slot_ = std::move(slot.value());

  // Counted in full: the GPU wires whatever it reads (ADR-007 ②).
  // A caller that queues for the slot gets it the moment the previous holder exits, before the
  // system has reclaimed that process's weights, so it also waits for the memory to come back.
  // So do the Neural Engine graphs, until the same moment.
  const double settle =
      std::min(static_cast<double>(runtime.memory_wait_seconds()), kReclaimSettleSeconds);
  model->reclaimed_by_ = core::monotonic_seconds() + settle;
  const uint64_t essential =
      model->weight_bytes_ + StatePool::essential_bytes(model->plan_, StatePool::Shape{}, true);
  runtime.memory().wait_available(essential, settle);
  // With room for the Neural Engine graphs too: they come later, when it is too late to squeeze.
  const bool squeezed = runtime.squeeze_for(
      essential,
      model->products_found_ ? AneProducts::bytes_of(*model->products_found_, model->plan_) : 0);
  runtime.make_room(essential);
  if (squeezed) {
    // Pressure that the squeezing caused is over in a moment.
    runtime.memory().wait_available(model->weight_bytes_, kPressureSettleSeconds);
  }
  auto reserved = runtime.memory().reserve(resource::MemCategory::kWeights, model->weight_bytes_,
                                           "weights of " + model->model_id_);
  if (!reserved.is_ok()) {
    return reserved.status();
  }
  model->weights_reservation_ = std::move(reserved.value());
  runtime.coordinator().update_usage(runtime.memory().usage().total, model->weight_bytes_);

  auto file = format::MappedFile::open(path, model->plan_.weights_end);
  if (!file.is_ok()) {
    return file.status();
  }
  model->file_ = std::move(file.value());
  if (model->file_->size() != header.value().file.file_bytes) {
    return Status(Code::kIo, path.string() + " changed while loading");
  }
  if (options.verify_checksums) {
    if (auto st = verify_checksums(header.value(), *model->file_, model->plan_.weights_end);
        !st.is_ok()) {
      return st;
    }
  }

  const auto throttled = [&runtime] {
    return runtime.watchdog_level() >= resource::WatchdogLevel::kL2Throttle;
  };
  model->read_ahead_ =
      std::make_unique<format::ReadAhead>(path, model->plan_.weights_end, throttled);

  auto weights = gpu->wrap_host_memory(model->file_->data(), model->file_->mapped_size());
  if (!weights.is_ok()) {
    return weights.status();
  }
  model->weights_ = std::move(weights.value());
  model->keeper_ = backends::metal::ResidencyKeeper::create(
      *gpu, model->weights_.get(), runtime.policy().keep_weights_s, throttled);
  auto forward = runtime::GpuForward::create(*gpu, model->plan_, model->weights_.get(),
                                             runtime.chip_profile());
  if (!forward.is_ok()) {
    return forward.status();
  }
  model->forward_ = std::move(forward.value());
  model->split_ = std::move(split);
  log::info("loaded " + model->model_id_ + " (" + std::to_string(model->plan_.layers.size()) +
            " layers, " + std::to_string(model->weight_bytes_ >> 20) + " MiB)");
  return model;
}

void Model::load_offload() {
  const auto wait_for = [&](uint64_t bytes) {
    runtime_.memory().wait_available(bytes,
                                     std::max(0.0, reclaimed_by_ - core::monotonic_seconds()));
  };
  if (products_found_) {
    const size_t sets = products_found_->manifest.sets.size();
    const uint64_t all = AneProducts::bytes_of(*products_found_, plan_);
    if (const auto part = products(); part != nullptr) {
      if (part->sets() == sets) {
        return;
      }
      // Some sets are loaded already; it takes room for all of them to start over.
      const uint64_t more = all - std::min(all, part->bytes());
      if (runtime_.memory().admission_view(more, resource::Need::kUseful).available < more) {
        return;
      }
      std::lock_guard lock(offload_mutex_);
      products_.reset();
    }
    wait_for(all);
    // Next to a model that fills the machine they would never fit otherwise (ADR-016 ⑥). They hold
    // no weights, so it is some hundred MiB, whatever the size of the model.
    runtime_.make_room(all, resource::Need::kUseful);
    auto products =
        AneProducts::create(*runtime_.gpu(), runtime_.memory(), plan_, *products_found_);
    if (!products.is_ok()) {
      log::warn("prefill runs on the GPU alone: " + products.status().message());
      if (products.status().code() != Code::kOutOfMemory) {
        products_found_.reset();
      }
      return;
    }
    const bool complete = products.value()->sets() == sets;
    log::info("the Neural Engine takes matrix products of prefill (" +
              products_found_->manifest.framework + ", graphs for " +
              std::to_string(products.value()->sets()) + " chunk sizes, " +
              resource::format_bytes(products.value()->bytes()) +
              (complete ? ")" : "; no memory for all " + std::to_string(sets) + ")"));
    {
      std::lock_guard lock(offload_mutex_);
      products_ = std::move(products.value());
    }
    runtime_.coordinator().update_usage(runtime_.memory().usage().total, 0);
    return;
  }
  if (!split_) {
    return;
  }
  const auto& m = split_->manifest;
  if (const auto part = offload(); part != nullptr) {
    // Some graphs are loaded already; it takes room for all of them to start over.
    if (runtime_.memory().available() + part->bytes() < m.bytes()) {
      return;
    }
    std::lock_guard lock(offload_mutex_);
    offload_.reset();
  }
  wait_for(m.bytes());
  auto offload = AneOffload::create(*runtime_.gpu(), runtime_.memory(), *split_);
  if (!offload.is_ok()) {
    log::warn("prefill runs on the GPU alone: " + offload.status().message());
    if (offload.status().code() != Code::kOutOfMemory) {
      split_.reset();
    }
    return;
  }
  const bool all = offload.value()->graphs() == m.graphs.size();
  log::info("prefill shares " + std::to_string(offload.value()->layers()) +
            " layers with the Neural Engine (" + m.framework + ", " +
            std::to_string(offload.value()->graphs()) + " graphs, " +
            std::to_string(m.weight_bits) + "-bit weights, " +
            resource::format_bytes(offload.value()->bytes()) +
            (all ? ")" : "; no memory for all " + std::to_string(m.graphs.size()) + ")"));
  {
    std::lock_guard lock(offload_mutex_);
    offload_ = std::move(offload.value());
  }
  if (all) {
    split_.reset();
  }
  runtime_.coordinator().update_usage(runtime_.memory().usage().total, 0);
}

void Model::yield_offload() {
  if (products() == nullptr) {
    drop_offload("its memory is needed for the context");
    return;
  }
  std::shared_ptr<AneProducts> products;  // freed outside the lock, or by the pass that uses it
  {
    std::lock_guard lock(offload_mutex_);
    products = std::move(products_);
  }
}

void Model::drop_offload(std::string_view reason) {
  split_.reset();
  products_found_.reset();
  std::shared_ptr<AneOffload> dropped;  // freed outside the lock, or by the pass that still uses it
  std::shared_ptr<AneProducts> products;
  {
    std::lock_guard lock(offload_mutex_);
    dropped = std::move(offload_);
    products = std::move(products_);
  }
  if (dropped != nullptr || products != nullptr) {
    log::warn("prefill runs on the GPU alone from now on: " + std::string(reason));
  }
}

Model::~Model() {
  if (live_sessions_ != 0) {
    log::error("model " + model_id_ + " destroyed with " + std::to_string(live_sessions_) +
               " live session(s); destroy sessions first");
  }
  // Explicitly unmap and return ledger bytes before updating the coordinator and freeing the slot.
  offload_.reset();
  products_.reset();
  forward_.reset();
  weights_.reset();
  file_.reset();
  weights_reservation_ = resource::Reservation{};
  gpu_slot_.release();
  const uint64_t held = runtime_.memory().usage().total;
  runtime_.coordinator().update_usage(held, 0);
  if (held == 0) {
    runtime_.make_room(0);
  }
}

}  // namespace sydrix::runtime
