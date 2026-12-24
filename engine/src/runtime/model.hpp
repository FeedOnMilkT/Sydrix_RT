#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "backends/ane/graph_set.hpp"
#include "backends/metal/residency.hpp"
#include "core/status.hpp"
#include "format/mapped_file.hpp"
#include "format/read_ahead.hpp"
#include "resource/memory.hpp"
#include "runtime/ane_offload.hpp"
#include "runtime/ane_products.hpp"
#include "runtime/execution_plan.hpp"
#include "runtime/gpu_forward.hpp"
#include "runtime/runtime.hpp"

namespace sydrix::runtime {

struct LoadOptions {
  bool verify_checksums = false;  // xxh64 of every tensor (slow)
  // Measured and compiled data for this chip and model; empty = calib/<chip-id>/<model-id> under
  // core::sydrix_home().
  std::filesystem::path calib_dir;
  // Share the FFNs of prefill with the Neural Engine, using the graphs whose weights are this wide
  // in <calib_dir>/ane/<.sdx file stem>/ (docs/specs/ane-artifacts.md). Without usable graphs the
  // model runs on the GPU alone, as with 0.
  uint32_t ane_weight_bits = 0;
  std::span<const backends::ane::Framework> ane_frameworks = backends::ane::frameworks();
};

// A loaded .sdx: the read-only mapping, the validated ExecutionPlan, the weights wrapped as one
// no-copy Metal buffer, and the GPU forward pass bound to them (c-abi.md §4.2).
class Model {
 public:
  static Result<std::unique_ptr<Model>> load(Runtime& runtime, const std::filesystem::path& path,
                                             const LoadOptions& options);
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  [[nodiscard]] Runtime& runtime() const { return runtime_; }
  [[nodiscard]] const ExecutionPlan& plan() const { return plan_; }
  [[nodiscard]] const std::string& model_id() const { return model_id_; }
  [[nodiscard]] uint64_t weight_bytes() const { return weight_bytes_; }
  // The GPU has run over the weights: from now on they are out of the system's hands.
  void note_weights_used() {
    weights_reservation_.mark_taken();
    if (keeper_ != nullptr) {
      keeper_->used();
    }
  }
  [[nodiscard]] uint32_t placed_units() const {
    return kUnitGpu | (offload() != nullptr || products() != nullptr ? kUnitAne : 0U);
  }
  [[nodiscard]] const runtime::GpuForward& forward() const { return *forward_; }

  // The Neural Engine's share of prefill; null while the model runs on the GPU alone. It is an
  // extra that takes only memory nobody else asked for: loaded once a session has its state,
  // dropped when it fails or its memory is needed elsewhere, and then not brought back.
  [[nodiscard]] std::shared_ptr<AneOffload> offload() const {
    std::lock_guard lock(offload_mutex_);
    return offload_;
  }
  // The same for matrix products with weights at run time, which take the place of the graphs
  // above.
  [[nodiscard]] std::shared_ptr<AneProducts> products() const {
    std::lock_guard lock(offload_mutex_);
    return products_;
  }
  // Loads the graphs found by load(), for as many layers as fit now; a later call tries again for
  // those that did not.
  void load_offload();
  void drop_offload(std::string_view reason);
  // Gives the memory back for a session's state. The next load_offload() takes what that has left,
  // but not for graphs that hold a copy of weights: those are dropped.
  void yield_offload();

  // Sessions register themselves so destroying a model under a live session can be reported.
  void attach_session() { ++live_sessions_; }
  void detach_session() { --live_sessions_; }

 private:
  explicit Model(Runtime& runtime) : runtime_(runtime) {}

  Runtime& runtime_;
  resource::GpuSlotLease gpu_slot_;  // declared first: released last, after mapping is gone
  resource::Reservation weights_reservation_;  // released after file_ is unmapped
  std::unique_ptr<format::MappedFile> file_;
  std::unique_ptr<format::ReadAhead> read_ahead_;  // of the weights
  ExecutionPlan plan_;
  std::string model_id_;
  uint64_t weight_bytes_ = 0;
  NS::SharedPtr<MTL::Buffer> weights_;
  std::unique_ptr<backends::metal::ResidencyKeeper> keeper_;  // of weights_
  std::unique_ptr<runtime::GpuForward> forward_;
  mutable std::mutex offload_mutex_;
  std::optional<OffloadArtifact> split_;  // until all of its graphs are loaded
  // When the system has taken back the memory of the GPU slot's previous holder, at the latest.
  double reclaimed_by_ = 0.0;
  std::shared_ptr<AneOffload> offload_;
  std::optional<ProductsArtifact> products_found_;  // until they are dropped
  std::shared_ptr<AneProducts> products_;
  int live_sessions_ = 0;
};

}  // namespace sydrix::runtime
