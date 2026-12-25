#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>

#include "backends/ane/graph_set.hpp"
#include "core/status.hpp"
#include "format/schedule.hpp"
#include "format/sdx_file.hpp"
#include "runtime/ane_offload.hpp"
#include "runtime/ane_products.hpp"
#include "runtime/execution_plan.hpp"
#include "runtime/runtime.hpp"

namespace sydrix::runtime {

struct LoadOptions {
  bool verify_checksums = false;  // xxh64 of every tensor (slow)
  // Measured and compiled data for this chip and model; empty = calib/<chip-id>/<model-id> under
  // core::sydrix_home(). The schedule of a file <name>.sdx is <name>.schedule.json there.
  std::filesystem::path calib_dir;
  // Share the FFNs of prefill with the Neural Engine, using the graphs whose weights are this wide
  // in <calib_dir>/ane/<.sdx file stem>/ (docs/specs/ane-artifacts.md). Without usable graphs the
  // model runs on the GPU alone, as with 0.
  uint32_t ane_weight_bits = 0;
  std::span<const backends::ane::Framework> ane_frameworks = backends::ane::frameworks();
  // How the GPU does its work (ADR-024), instead of what calib_dir says about it. What the Neural
  // Engine takes off it still comes from there.
  std::optional<format::Schedule> schedule;
};

// What loading a file would bring in, known from its header and the calibration data alone: maps no
// weights and reserves nothing. Model::load() and estimate_memory() both start from it, so that
// they cannot disagree about the plan.
struct ModelSource {
  std::filesystem::path path;
  format::SdxHeader header;
  ExecutionPlan plan;  // its prefill_rows suit the graphs
  // At most one of these two: matrix products with weights at run time take the place of graphs
  // that hold a copy of weights.
  std::optional<ProductsArtifact> products;
  std::optional<OffloadArtifact> split;
  // Of the GPU's work, and where it was found: empty if nobody has measured any for this model, or
  // the caller gave one.
  format::Schedule schedule;
  std::filesystem::path schedule_file;

  // Of the weights that the plan maps.
  [[nodiscard]] uint64_t weight_bytes() const { return plan.weights_end - header.file.data_offset; }
  // What the model cannot run without: its weights, and the session that is made for it unless the
  // caller asks for another. Loading is refused when the ledger cannot grant this much.
  [[nodiscard]] uint64_t essential_bytes() const;
};

// kUnsupported or kFormat for a file that cannot be run. Graphs that do not fit the model are
// logged and left out.
Result<ModelSource> find_model(const Runtime& runtime, const std::filesystem::path& path,
                               const LoadOptions& options);

}  // namespace sydrix::runtime
