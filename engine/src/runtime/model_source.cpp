#include "runtime/model_source.hpp"

#include <algorithm>
#include <tuple>
#include <utility>

#include "core/home.hpp"
#include "core/log.hpp"
#include "runtime/state_pool.hpp"

namespace sydrix::runtime {

uint64_t ModelSource::essential_bytes() const {
  return weight_bytes() + StatePool::essential_bytes(plan, StatePool::default_shape(plan), true);
}

namespace {

// Where calibration leaves what it found out about a model; empty: nowhere.
std::filesystem::path calib_dir(const format::SdxHeader& header, const LoadOptions& options) {
  if (!options.calib_dir.empty()) {
    return options.calib_dir;
  }
  const auto home = core::sydrix_home();
  return home.empty() ? home : home / "calib" / chip_id() / header.model_id;
}

// Empty, with an empty path, if there is none for the file, or none that can be read.
std::pair<format::Schedule, std::filesystem::path> find_schedule(const std::filesystem::path& calib,
                                                                 const std::filesystem::path& sdx) {
  const auto file = calib / (sdx.stem().string() + ".schedule.json");
  std::error_code ec;
  if (calib.empty() || !std::filesystem::exists(file, ec)) {
    return {};
  }
  auto schedule = format::Schedule::read(file);
  if (!schedule.is_ok()) {
    log::warn("ignoring a schedule: " + schedule.status().message());
    return {};
  }
  return {std::move(schedule.value()), file};
}

}  // namespace

Result<ModelSource> find_model(const Runtime& runtime, const std::filesystem::path& path,
                               const LoadOptions& options) {
  auto header = format::read_sdx_header(path);
  if (!header.is_ok()) {
    return header.status();
  }
  ModelSource source;
  source.path = path;
  source.header = std::move(header.value());
  const auto calib = calib_dir(source.header, options);
  std::tie(source.schedule, source.schedule_file) = find_schedule(calib, path);
  if (!calib.empty() && options.ane_weight_bits != 0 &&
      (runtime.device_info().available_units & kUnitAne) != 0) {
    const auto graphs = calib / "ane" / path.stem();
    source.products = find_products(source.schedule.neural_engine(), graphs,
                                    options.ane_weight_bits, options.ane_frameworks);
    if (!source.products) {
      source.split =
          find_offload(graphs, options.ane_weight_bits, source.header, options.ane_frameworks);
    }
  }
  if (options.schedule) {
    source.schedule = *options.schedule;
    source.schedule_file.clear();
  }
  auto plan = build_execution_plan(source.header, source.split ? &source.split->manifest : nullptr);
  if (!plan.is_ok() && source.split) {
    log::warn("not using the Neural Engine graphs in " + source.split->dir.string() + ": " +
              plan.status().message());
    source.split.reset();
    plan = build_execution_plan(source.header);
  }
  if (!plan.is_ok()) {
    return plan.status();
  }
  source.plan = std::move(plan.value());
  if (source.products) {
    for (const auto& set : source.products->manifest.sets) {
      source.plan.prefill_rows = std::max(source.plan.prefill_rows, set.tokens);
    }
  }
  return source;
}

}  // namespace sydrix::runtime
