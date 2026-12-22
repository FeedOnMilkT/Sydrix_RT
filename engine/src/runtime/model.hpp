#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "backends/metal/gpu_forward.hpp"
#include "core/status.hpp"
#include "format/mapped_file.hpp"
#include "runtime/execution_plan.hpp"
#include "runtime/memory.hpp"
#include "runtime/runtime.hpp"

namespace sydrix::runtime {

struct LoadOptions {
  bool verify_checksums = false;  // xxh64 of every tensor (slow)
  std::string calib_dir;          // P3; ignored while the plan is GPU-only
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
  [[nodiscard]] uint32_t placed_units() const { return kUnitGpu; }
  [[nodiscard]] const backends::metal::GpuForward& forward() const { return *forward_; }

  // Sessions register themselves so destroying a model under a live session can be reported.
  void attach_session() { ++live_sessions_; }
  void detach_session() { --live_sessions_; }
  [[nodiscard]] int live_sessions() const { return live_sessions_; }

 private:
  explicit Model(Runtime& runtime) : runtime_(runtime) {}

  Runtime& runtime_;
  GpuSlotLease gpu_slot_;            // declared first: released last, after mapping is gone
  Reservation weights_reservation_;  // released after file_ is unmapped
  std::unique_ptr<format::MappedFile> file_;
  ExecutionPlan plan_;
  std::string model_id_;
  uint64_t weight_bytes_ = 0;
  NS::SharedPtr<MTL::Buffer> weights_;
  std::unique_ptr<backends::metal::GpuForward> forward_;
  int live_sessions_ = 0;
};

}  // namespace sydrix::runtime
