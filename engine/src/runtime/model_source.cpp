#include "runtime/model_source.hpp"

#include <algorithm>
#include <utility>

#include "core/home.hpp"
#include "core/log.hpp"
#include "runtime/state_pool.hpp"

namespace sydrix::runtime {

uint64_t ModelSource::essential_bytes() const {
  return weight_bytes() + StatePool::essential_bytes(plan, StatePool::default_shape(plan), true);
}

namespace {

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

Result<ModelSource> find_model(const Runtime& runtime, const std::filesystem::path& path,
                               const LoadOptions& options) {
  auto header = format::read_sdx_header(path);
  if (!header.is_ok()) {
    return header.status();
  }
  ModelSource source;
  source.path = path;
  source.header = std::move(header.value());
  const auto graphs = ane_dir(runtime, path, source.header, options);
  if (!graphs.empty()) {
    source.products = find_products(graphs, options.ane_weight_bits, options.ane_frameworks);
    if (!source.products) {
      source.split =
          find_offload(graphs, options.ane_weight_bits, source.header, options.ane_frameworks);
    }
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
