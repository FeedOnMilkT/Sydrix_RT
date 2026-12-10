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

  const uint64_t budget = runtime.memory_budget_bytes();
  if (runtime.resident_bytes() + model->weight_bytes_ > budget) {
    return Status(Code::kOutOfMemory,
                  "model weights (" + std::to_string(model->weight_bytes_ >> 20) +
                      " MiB) exceed the remaining memory budget (" +
                      std::to_string((budget - std::min(budget, runtime.resident_bytes())) >> 20) +
                      " MiB)");
  }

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
  auto forward = backends::metal::GpuForward::create(*gpu, model->plan_, model->weights_.get());
  if (!forward.is_ok()) {
    return forward.status();
  }
  model->forward_ = std::move(forward.value());
  runtime.add_resident(model->weight_bytes_);
  log::info("loaded " + model->model_id_ + " (" + std::to_string(model->plan_.layers.size()) +
            " layers, " + std::to_string(model->weight_bytes_ >> 20) + " MiB)");
  return model;
}

Model::~Model() {
  if (live_sessions_ != 0) {
    log::error("model " + model_id_ + " destroyed with " + std::to_string(live_sessions_) +
               " live session(s); destroy sessions first");
  }
  if (forward_) {
    runtime_.sub_resident(weight_bytes_);
  }
}

}  // namespace sydrix::runtime
