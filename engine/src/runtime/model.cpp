#include "runtime/model.hpp"

#include <algorithm>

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
  auto plan = build_execution_plan(header.value());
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
  const double settle =
      std::min(static_cast<double>(runtime.memory_wait_seconds()), kReclaimSettleSeconds);
  auto reserved = runtime.memory().reserve_within(MemCategory::kWeights, model->weight_bytes_,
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
  if (!options.calib_dir.empty()) {
    log::debug("calib_dir is ignored: the P1 placement plan is GPU-only");
  }

  auto weights = gpu->wrap_host_memory(model->file_->data(), model->file_->mapped_size());
  if (!weights.is_ok()) {
    return weights.status();
  }
  model->weights_ = std::move(weights.value());
  auto forward = backends::metal::GpuForward::create(*gpu, model->plan_, model->weights_.get(),
                                                     runtime.chip_profile());
  if (!forward.is_ok()) {
    return forward.status();
  }
  model->forward_ = std::move(forward.value());
  log::info("loaded " + model->model_id_ + " (" + std::to_string(model->plan_.layers.size()) +
            " layers, " + std::to_string(model->weight_bytes_ >> 20) + " MiB)");
  return model;
}

Model::~Model() {
  if (live_sessions_ != 0) {
    log::error("model " + model_id_ + " destroyed with " + std::to_string(live_sessions_) +
               " live session(s); destroy sessions first");
  }
  // Explicitly unmap and return ledger bytes before updating the coordinator and freeing the slot.
  forward_.reset();
  weights_.reset();
  file_.reset();
  weights_reservation_ = Reservation{};
  gpu_slot_.release();
  runtime_.coordinator().update_usage(runtime_.memory().usage().total, 0);
}

}  // namespace sydrix::runtime
