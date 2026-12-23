#include "runtime/model.hpp"

#include <algorithm>
#include <optional>
#include <utility>

#include "core/clock.hpp"
#include "core/home.hpp"
#include "core/log.hpp"
#include "core/xxh64.hpp"
#include "format/sdx_file.hpp"

namespace sydrix::runtime {

namespace {

Status verify_checksums(const format::SdxHeader& header, const format::MappedFile& file) {
  for (const auto& t : header.tensors) {
    const uint8_t* p = file.data() + header.file.data_offset + t.offset;
    const auto got = core::xxh64_hex(core::xxh64(p, t.bytes));
    if (got != t.xxh64) {
      return {Code::kFormat,
              "checksum mismatch for tensor \"" + t.name + "\": " + got + " != " + t.xxh64};
    }
  }
  return Status::ok();
}

// Longest wait for the system to reclaim the memory of the previous GPU slot holder.
constexpr double kReclaimSettleSeconds = 5.0;

// The Neural Engine graphs `options` asks for, if this machine has them for this very file.
std::optional<OffloadArtifact> wanted_offload(const Runtime& runtime,
                                              const std::filesystem::path& path,
                                              const format::SdxHeader& header,
                                              const LoadOptions& options) {
  if (options.ane_weight_bits == 0 || (runtime.device_info().available_units & kUnitAne) == 0) {
    return std::nullopt;
  }
  auto dir = options.calib_dir;
  if (dir.empty()) {
    const auto home = core::sydrix_home();
    if (home.empty()) {
      return std::nullopt;
    }
    dir = home / "calib" / chip_id() / header.model_id;
  }
  return find_offload(dir / "ane" / path.stem(), options.ane_weight_bits, header,
                      options.ane_frameworks);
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
  auto split = wanted_offload(runtime, path, header.value(), options);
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
  model->model_id_ = header.value().model_id;
  model->weight_bytes_ = header.value().file.file_bytes - header.value().file.data_offset;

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
  auto reserved =
      runtime.memory().reserve_within(resource::MemCategory::kWeights, model->weight_bytes_,
                                      "weights of " + model->model_id_, settle);
  if (!reserved.is_ok()) {
    return reserved.status();
  }
  model->weights_reservation_ = std::move(reserved.value());
  runtime.coordinator().update_usage(runtime.memory().usage().total, model->weight_bytes_);

  auto file = format::MappedFile::open(path);
  if (!file.is_ok()) {
    return file.status();
  }
  model->file_ = std::move(file.value());
  if (model->file_->size() != header.value().file.file_bytes) {
    return Status(Code::kIo, path.string() + " changed while loading");
  }
  if (options.verify_checksums) {
    if (auto st = verify_checksums(header.value(), *model->file_); !st.is_ok()) {
      return st;
    }
  }

  auto weights = gpu->wrap_host_memory(model->file_->data(), model->file_->mapped_size());
  if (!weights.is_ok()) {
    return weights.status();
  }
  model->weights_ = std::move(weights.value());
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
  if (!split_) {
    return;
  }
  const auto& m = split_->manifest;
  if (const auto part = offload(); part != nullptr) {
    // Some layers are shared already; it takes room for all of them to start over.
    if (runtime_.memory().available() + part->bytes() < m.weight_bytes) {
      return;
    }
    std::lock_guard lock(offload_mutex_);
    offload_.reset();
  }
  runtime_.memory().wait_available(m.weight_bytes,
                                   std::max(0.0, reclaimed_by_ - core::monotonic_seconds()));
  auto offload = FfnOffload::create(*runtime_.gpu(), runtime_.memory(), *split_);
  if (!offload.is_ok()) {
    log::warn("prefill runs on the GPU alone: " + offload.status().message());
    if (offload.status().code() != Code::kOutOfMemory) {
      split_.reset();
    }
    return;
  }
  const uint32_t layers = offload.value()->layers();
  const bool all = layers == m.layers.size();
  log::info("prefill shares the FFNs of " + std::to_string(layers) + " layers with the Neural Engine (" +
            m.framework + ", " + std::to_string(m.weight_bits) + "-bit weights, " +
            resource::format_bytes(offload.value()->bytes()) +
            (all ? ")" : "; no memory for all " + std::to_string(m.layers.size()) + ")"));
  {
    std::lock_guard lock(offload_mutex_);
    offload_ = std::move(offload.value());
  }
  if (all) {
    split_.reset();
  }
  runtime_.coordinator().update_usage(runtime_.memory().usage().total, 0);
}

void Model::drop_offload(std::string_view reason) {
  split_.reset();
  std::shared_ptr<FfnOffload> dropped;  // freed outside the lock, or by the pass that still uses it
  {
    std::lock_guard lock(offload_mutex_);
    dropped = std::move(offload_);
  }
  if (dropped != nullptr) {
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
  forward_.reset();
  weights_.reset();
  file_.reset();
  weights_reservation_ = resource::Reservation{};
  gpu_slot_.release();
  runtime_.coordinator().update_usage(runtime_.memory().usage().total, 0);
}

}  // namespace sydrix::runtime
